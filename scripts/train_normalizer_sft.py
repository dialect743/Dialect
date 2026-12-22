"""Supervised Fine-Tuning (SFT) for Stage 4 IndicBARTSS Dialect Normalizer.

Fine-tunes ai4bharat/IndicBARTSS on (verbatim_text -> standard_text) pairs using
native-script <2ml> formatting and saves the best model + tokenizer to:
  model_repository/normalizer_sft/
along with BLEU & chrF metrics in metrics.json.
"""

import argparse
import json
import sys
import unicodedata
import warnings
from pathlib import Path

import pandas as pd
import sacrebleu
import torch
from sklearn.model_selection import GroupShuffleSplit
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

BASE_DIR = Path(__file__).resolve().parent.parent
BACKEND_DIR = BASE_DIR / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.pipeline.stage4_normalize import format_indicbart_input  # noqa: E402


class NormalizerSFTDataset(Dataset):
    """Dataset of (verbatim_text, standard_text) pairs formatted for IndicBARTSS."""

    def __init__(self, df: pd.DataFrame, tokenizer: AutoTokenizer) -> None:
        self.df = df.reset_index(drop=True)
        self.tokenizer = tokenizer

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> dict:
        row = self.df.iloc[idx]
        src_text = unicodedata.normalize("NFC", str(row["verbatim_text"]).strip())
        tgt_text = unicodedata.normalize("NFC", str(row["standard_text"]).strip())

        formatted_src, _ = format_indicbart_input(src_text, self.tokenizer)
        enc = self.tokenizer(
            formatted_src, max_length=256, truncation=True, add_special_tokens=False
        )
        tgt_formatted = f"{tgt_text} </s>"
        dec = self.tokenizer(
            tgt_formatted, max_length=128, truncation=True, add_special_tokens=False
        )
        return {
            "input_ids": torch.tensor(enc["input_ids"], dtype=torch.long),
            "attention_mask": torch.tensor(enc["attention_mask"], dtype=torch.long),
            "labels": torch.tensor(dec["input_ids"], dtype=torch.long),
            "reference": tgt_text,
        }


def collate_sft(batch: list[dict], pad_token_id: int) -> dict:
    max_src = max(b["input_ids"].shape[0] for b in batch)
    max_tgt = max(b["labels"].shape[0] for b in batch)

    input_ids = torch.full((len(batch), max_src), pad_token_id, dtype=torch.long)
    attention_mask = torch.zeros((len(batch), max_src), dtype=torch.long)
    labels = torch.full((len(batch), max_tgt), -100, dtype=torch.long)

    for i, b in enumerate(batch):
        s_len = b["input_ids"].shape[0]
        t_len = b["labels"].shape[0]
        input_ids[i, :s_len] = b["input_ids"]
        attention_mask[i, :s_len] = b["attention_mask"]
        labels[i, :t_len] = b["labels"]

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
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


def evaluate_bleu_chrf(
    model: AutoModelForSeq2SeqLM,
    loader: DataLoader,
    tokenizer: AutoTokenizer,
    device: torch.device,
) -> dict[str, float]:
    """Compute BLEU and chrF using sacrebleu."""
    model.eval()
    preds: list[str] = []
    refs: list[str] = []
    _, dec_start_id = format_indicbart_input("", tokenizer)

    with torch.no_grad():
        for batch in loader:
            gen_kwargs = {"num_beams": 4, "max_new_tokens": 128}
            if dec_start_id is not None:
                gen_kwargs["decoder_start_token_id"] = dec_start_id
            out_ids = model.generate(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
                **gen_kwargs,
            )
            decoded = tokenizer.batch_decode(out_ids, skip_special_tokens=True)
            preds.extend(unicodedata.normalize("NFC", d.strip()) for d in decoded)
            refs.extend(batch["references"])

    bleu = sacrebleu.corpus_bleu(preds, [refs]).score
    chrf = sacrebleu.corpus_chrf(preds, [refs]).score
    return {"bleu": round(float(bleu), 4), "chrf": round(float(chrf), 4)}


def main() -> None:
    parser = argparse.ArgumentParser(description="SFT IndicBARTSS dialect normalizer.")
    parser.add_argument("--csv", type=Path, default=BASE_DIR / "dataset" / "metadata.csv")
    parser.add_argument("--base-model", type=str, default="ai4bharat/IndicBARTSS")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=BASE_DIR / "model_repository" / "normalizer_sft",
    )
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()

    if not args.csv.exists():
        raise FileNotFoundError(f"Metadata CSV not found: {args.csv}")

    df = pd.read_csv(args.csv, encoding="utf-8").dropna(
        subset=["verbatim_text", "standard_text"]
    )
    if df.empty:
        raise ValueError("No valid (verbatim_text, standard_text) rows found.")

    epochs = 1 if args.smoke_test else args.epochs
    train_df, val_df = _speaker_split(df, args.smoke_test)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(
        args.base_model, do_lower_case=False, use_fast=False, keep_accents=True
    )
    model = AutoModelForSeq2SeqLM.from_pretrained(args.base_model).to(device)
    pad_id = tokenizer.pad_token_id or 0

    train_loader = DataLoader(
        NormalizerSFTDataset(train_df, tokenizer),
        batch_size=min(args.batch_size, len(train_df)),
        shuffle=True,
        collate_fn=lambda b: collate_sft(b, pad_id),
    )
    val_loader = DataLoader(
        NormalizerSFTDataset(val_df, tokenizer),
        batch_size=min(args.batch_size, len(val_df)),
        shuffle=False,
        collate_fn=lambda b: collate_sft(b, pad_id),
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    best_chrf = -1.0
    best_metrics: dict[str, float] = {}

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for batch in train_loader:
            optimizer.zero_grad()
            out = model(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
                labels=batch["labels"].to(device),
            )
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += float(out.loss.item())

        metrics = evaluate_bleu_chrf(model, val_loader, tokenizer, device)
        avg_loss = total_loss / max(1, len(train_loader))
        print(
            f"Epoch {epoch:02d}/{epochs:02d} | loss={avg_loss:.4f} | "
            f"BLEU={metrics['bleu']:.2f} | chrF={metrics['chrf']:.2f}"
        )

        if metrics["chrf"] >= best_chrf or args.smoke_test:
            best_chrf = metrics["chrf"]
            best_metrics = metrics
            args.output_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(str(args.output_dir))
            tokenizer.save_pretrained(str(args.output_dir))

    (args.output_dir / "metrics.json").write_text(
        json.dumps(best_metrics, indent=2), encoding="utf-8"
    )
    print(f"Saved SFT normalizer -> {args.output_dir}")


if __name__ == "__main__":
    main()
