"""Train dialect-specific PEFT LoRA adapters for Whisper Stage 3 ASR.

Saves ONLY the adapter weights to:
  model_repository/lora_adapters/lora_<dialect>.safetensors
plus sidecar metadata:
  model_repository/lora_adapters/lora_<dialect>.json
and companion metrics:
  model_repository/lora_adapters/lora_<dialect>_metrics.json
"""

import argparse
import json
import sys
import unicodedata
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import torch
from jiwer import cer, wer
from peft import LoraConfig, get_peft_model, get_peft_model_state_dict
from safetensors.torch import save_file
from sklearn.model_selection import GroupShuffleSplit
from torch.utils.data import DataLoader, Dataset
from transformers import WhisperForConditionalGeneration, WhisperProcessor

BASE_DIR = Path(__file__).resolve().parent.parent
BACKEND_DIR = BASE_DIR / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.pipeline.stage3_asr import get_whisper_lora_target_modules  # noqa: E402


class WhisperDialectDataset(Dataset):
    """Dataset yielding Whisper log-Mel features and Malayalam token IDs."""

    def __init__(self, rows: pd.DataFrame, processor: WhisperProcessor) -> None:
        self.rows = rows.reset_index(drop=True)
        self.processor = processor

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor | str]:
        row = self.rows.iloc[idx]
        audio_path = Path(str(row["audio_path"]))
        if not audio_path.is_absolute():
            audio_path = BASE_DIR / audio_path

        audio, _ = sf.read(str(audio_path), dtype="float32")
        if audio.ndim > 1:
            audio = np.mean(audio, axis=1)

        feats = self.processor.feature_extractor(
            audio, sampling_rate=16000, return_tensors="pt"
        ).input_features.squeeze(0)

        target_text = unicodedata.normalize("NFC", str(row["verbatim_text"]).strip())
        labels = self.processor.tokenizer(target_text).input_ids
        return {
            "input_features": feats,
            "labels": torch.tensor(labels, dtype=torch.long),
            "reference": target_text,
        }


def collate_whisper(batch: list[dict], pad_token_id: int) -> dict:
    """Pad variable-length decoder labels with -100 for CrossEntropyLoss."""
    input_features = torch.stack([b["input_features"] for b in batch])
    max_len = max(b["labels"].shape[0] for b in batch)
    labels = torch.full((len(batch), max_len), -100, dtype=torch.long)
    for i, b in enumerate(batch):
        seq = b["labels"]
        labels[i, : seq.shape[0]] = seq
    return {
        "input_features": input_features,
        "labels": labels,
        "references": [b["reference"] for b in batch],
    }


def _speaker_split(df: pd.DataFrame, smoke_test: bool) -> tuple[pd.DataFrame, pd.DataFrame]:
    if smoke_test or len(df) < 4 or df["speaker_id"].nunique() < 2:
        warnings.warn(
            "Using all rows for both train and val (small dataset or --smoke-test).",
            stacklevel=2,
        )
        return df.reset_index(drop=True), df.reset_index(drop=True)

    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_idx, val_idx = next(splitter.split(df, groups=df["speaker_id"]))
    return df.iloc[train_idx].reset_index(drop=True), df.iloc[val_idx].reset_index(drop=True)


def evaluate_wer_cer(
    model: torch.nn.Module,
    loader: DataLoader,
    processor: WhisperProcessor,
    device: torch.device,
) -> dict[str, float]:
    """Evaluate WER and CER on validation split."""
    model.eval()
    preds: list[str] = []
    refs: list[str] = []
    with torch.no_grad():
        for batch in loader:
            feats = batch["input_features"].to(device)
            try:
                gen_ids = model.generate(
                    feats, language="malayalam", task="transcribe", max_new_tokens=256
                )
            except (TypeError, ValueError):
                gen_ids = model.generate(feats, max_new_tokens=256)
            decoded = processor.batch_decode(gen_ids, skip_special_tokens=True)
            preds.extend(unicodedata.normalize("NFC", d.strip()) for d in decoded)
            refs.extend(batch["references"])

    return {
        "wer": round(float(wer(refs, preds)), 4),
        "cer": round(float(cer(refs, preds)), 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Whisper LoRA adapter per dialect.")
    parser.add_argument(
        "--dialect",
        required=True,
        choices=["malabar", "thrissur", "travancore"],
    )
    parser.add_argument("--csv", type=Path, default=BASE_DIR / "dataset" / "metadata.csv")
    parser.add_argument("--backbone", type=str, default="sajilck/whisper-small-malayalam-v2")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--r", type=int, default=32)
    parser.add_argument("--alpha", type=int, default=64)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=BASE_DIR / "model_repository" / "lora_adapters",
    )
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()

    if not args.csv.exists():
        raise FileNotFoundError(f"Metadata CSV not found: {args.csv}")

    df = pd.read_csv(args.csv, encoding="utf-8")
    df = df[df["dialect"] == args.dialect].drop_duplicates(
        subset=["audio_path", "verbatim_text"]
    ).reset_index(drop=True)
    if df.empty:
        raise ValueError(f"No rows found for dialect '{args.dialect}' in {args.csv}")

    epochs = 1 if args.smoke_test else args.epochs
    train_df, val_df = _speaker_split(df, args.smoke_test)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    processor = WhisperProcessor.from_pretrained(args.backbone)
    base_model = WhisperForConditionalGeneration.from_pretrained(args.backbone)
    for p in base_model.parameters():
        p.requires_grad = False

    target_modules = get_whisper_lora_target_modules(base_model)
    lora_cfg = LoraConfig(
        r=args.r,
        lora_alpha=args.alpha,
        lora_dropout=0.05,
        target_modules=target_modules,
        bias="none",
    )
    model = get_peft_model(base_model, lora_cfg).to(device)
    model.print_trainable_parameters()

    pad_id = processor.tokenizer.pad_token_id or 0
    train_loader = DataLoader(
        WhisperDialectDataset(train_df, processor),
        batch_size=min(args.batch_size, len(train_df)),
        shuffle=True,
        collate_fn=lambda b: collate_whisper(b, pad_id),
    )
    val_loader = DataLoader(
        WhisperDialectDataset(val_df, processor),
        batch_size=min(args.batch_size, len(val_df)),
        shuffle=False,
        collate_fn=lambda b: collate_whisper(b, pad_id),
    )

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=args.lr
    )
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()
        total_loss = 0.0
        for step, batch in enumerate(train_loader):
            feats = batch["input_features"].to(device)
            labels = batch["labels"].to(device)

            with torch.amp.autocast("cuda", enabled=use_amp):
                outputs = model(input_features=feats, labels=labels)
                loss = outputs.loss / args.grad_accum

            scaler.scale(loss).backward()
            total_loss += float(outputs.loss.item())

            if (step + 1) % args.grad_accum == 0 or (step + 1) == len(train_loader):
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()

        avg_loss = total_loss / max(1, len(train_loader))
        print(f"Epoch {epoch:02d}/{epochs:02d} | train_loss={avg_loss:.4f}")

    metrics = evaluate_wer_cer(model, val_loader, processor, device)
    print(f"Validation metrics ({args.dialect}): {metrics}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    safetensors_path = args.output_dir / f"lora_{args.dialect}.safetensors"
    sidecar_path = args.output_dir / f"lora_{args.dialect}.json"
    metrics_path = args.output_dir / f"lora_{args.dialect}_metrics.json"

    adapter_state = get_peft_model_state_dict(model)
    cpu_state = {k: v.detach().cpu().contiguous() for k, v in adapter_state.items()}
    save_file(cpu_state, str(safetensors_path))

    sidecar_path.write_text(
        json.dumps(
            {
                "dialect": args.dialect,
                "base_model_id": args.backbone,
                "r": args.r,
                "lora_alpha": args.alpha,
                "target_modules": target_modules,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"Saved adapter -> {safetensors_path}")


if __name__ == "__main__":
    main()
