"""Offline Direct Preference Optimization (DPO) for Stage 4 IndicBARTSS Normalizer.

Self-contained PyTorch seq2seq DPO loop (no trl.DPOTrainer dependency):
- Applies LoRA to the policy model so reference log-probs are computed via
  `with model.disable_adapter():` (saving 50% VRAM).
- Computes sequence sum log P(y | x) over non-padded target tokens.
- Optimizes: -logsigmoid(beta * ((log_pi_w - log_ref_w) - (log_pi_l - log_ref_l))).
- Merges LoRA weights back (merge_and_unload()) and saves to model_repository/normalizer_dpo/.
"""

import argparse
import json
import sys
import unicodedata
from pathlib import Path

import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

BASE_DIR = Path(__file__).resolve().parent.parent
BACKEND_DIR = BASE_DIR / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.pipeline.stage4_normalize import format_indicbart_input  # noqa: E402


class DPOPairDataset(Dataset):
    """Dataset of (prompt, chosen, rejected) triples from JSONL."""

    def __init__(self, jsonl_path: Path) -> None:
        self.records: list[dict[str, str]] = []
        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    self.records.append(json.loads(line))

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, str]:
        return self.records[idx]


def _seq_logprob(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    labels: torch.Tensor,
) -> torch.Tensor:
    """Compute sum of log P(y_t | x, y_<t) over non-ignored (-100) target tokens."""
    outputs = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        labels=labels,
    )
    logits = outputs.logits  # (B, T, V)
    log_probs = F.log_softmax(logits, dim=-1)

    valid_mask = labels != -100
    safe_labels = labels.masked_fill(~valid_mask, 0)
    token_log_probs = torch.gather(
        log_probs, dim=-1, index=safe_labels.unsqueeze(-1)
    ).squeeze(-1)
    return (token_log_probs * valid_mask.float()).sum(dim=-1)


def _encode_batch(
    batch: list[dict[str, str]],
    tokenizer: AutoTokenizer,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    prompts = [
        format_indicbart_input(unicodedata.normalize("NFC", b["prompt"]), tokenizer)[0]
        for b in batch
    ]
    chosen_texts = [
        f"{unicodedata.normalize('NFC', b['chosen'].strip())} </s>" for b in batch
    ]
    rejected_texts = [
        f"{unicodedata.normalize('NFC', b['rejected'].strip())} </s>" for b in batch
    ]

    enc = tokenizer(
        prompts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=256,
        add_special_tokens=False,
    )
    pad_id = tokenizer.pad_token_id or 0

    def encode_targets(texts: list[str]) -> torch.Tensor:
        tok = tokenizer(
            texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=128,
            add_special_tokens=False,
        )
        return tok["input_ids"].masked_fill(tok["input_ids"] == pad_id, -100)

    return {
        "input_ids": enc["input_ids"].to(device),
        "attention_mask": enc["attention_mask"].to(device),
        "chosen_labels": encode_targets(chosen_texts).to(device),
        "rejected_labels": encode_targets(rejected_texts).to(device),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Offline DPO alignment for IndicBARTSS.")
    parser.add_argument("--jsonl", type=Path, default=BASE_DIR / "dataset" / "dpo_pairs.jsonl")
    parser.add_argument(
        "--sft-dir",
        type=Path,
        default=BASE_DIR / "model_repository" / "normalizer_sft",
    )
    parser.add_argument("--base-model", type=str, default="ai4bharat/IndicBARTSS")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=BASE_DIR / "model_repository" / "normalizer_dpo",
    )
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()

    if not args.jsonl.exists():
        raise FileNotFoundError(f"DPO JSONL not found: {args.jsonl}")

    dataset = DPOPairDataset(args.jsonl)
    if len(dataset) == 0:
        raise ValueError(f"No preference pairs found in {args.jsonl}")

    init_model = (
        str(args.sft_dir)
        if args.sft_dir.exists() and (args.sft_dir / "config.json").exists()
        else args.base_model
    )
    epochs = 1 if args.smoke_test else args.epochs
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tokenizer = AutoTokenizer.from_pretrained(
        init_model, do_lower_case=False, use_fast=False, keep_accents=True
    )
    base_seq2seq = AutoModelForSeq2SeqLM.from_pretrained(init_model)

    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=["q_proj", "v_proj"],
        bias="none",
        task_type="SEQ_2_SEQ_LM",
    )
    model = get_peft_model(base_seq2seq, lora_cfg).to(device)

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=lambda b: b,
    )
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=args.lr
    )

    final_metrics: dict[str, float] = {}
    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()
        total_loss = 0.0
        reward_hits = 0
        total_items = 0

        for step, raw_batch in enumerate(loader):
            batch = _encode_batch(raw_batch, tokenizer, device)

            with torch.no_grad():
                with model.disable_adapter():
                    log_ref_w = _seq_logprob(
                        model,
                        batch["input_ids"],
                        batch["attention_mask"],
                        batch["chosen_labels"],
                    )
                    log_ref_l = _seq_logprob(
                        model,
                        batch["input_ids"],
                        batch["attention_mask"],
                        batch["rejected_labels"],
                    )

            log_pi_w = _seq_logprob(
                model,
                batch["input_ids"],
                batch["attention_mask"],
                batch["chosen_labels"],
            )
            log_pi_l = _seq_logprob(
                model,
                batch["input_ids"],
                batch["attention_mask"],
                batch["rejected_labels"],
            )

            chosen_reward = log_pi_w - log_ref_w
            rejected_reward = log_pi_l - log_ref_l
            logits_diff = args.beta * (chosen_reward - rejected_reward)
            loss = -F.logsigmoid(logits_diff).mean() / args.grad_accum

            loss.backward()
            total_loss += float(loss.item() * args.grad_accum)
            reward_hits += int((chosen_reward > rejected_reward).sum().item())
            total_items += len(raw_batch)

            if (step + 1) % args.grad_accum == 0 or (step + 1) == len(loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad()

        avg_loss = total_loss / max(1, len(loader))
        reward_acc = reward_hits / max(1, total_items)
        final_metrics = {
            "epoch": epoch,
            "dpo_loss": round(avg_loss, 4),
            "reward_accuracy": round(reward_acc, 4),
            "num_pairs": total_items,
        }
        print(
            f"Epoch {epoch:02d}/{epochs:02d} | dpo_loss={avg_loss:.4f} | reward_acc={reward_acc:.4f}"
        )

    merged_model = model.merge_and_unload()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    merged_model.save_pretrained(str(args.output_dir))
    tokenizer.save_pretrained(str(args.output_dir))
    (args.output_dir / "dpo_metrics.json").write_text(
        json.dumps(final_metrics, indent=2), encoding="utf-8"
    )
    print(f"Saved DPO-aligned normalizer -> {args.output_dir}")


if __name__ == "__main__":
    main()
