"""Train Stage 2 DialectLIDClassifier (BiLSTM + Multi-Head Temporal Self-Attention).

Features:
- Speaker-wise Train/Val split via sklearn GroupShuffleSplit (with safe fallback)
- Pre-extracts & caches frozen WavLM 768-dim embeddings in dataset/lid_embeddings_cache/
- Trains with AdamW, CrossEntropyLoss, and gradient clipping (1.0)
- Saves best checkpoint to model_repository/lid_bilstm/best_model.pt
- Writes metrics.json (Accuracy, Precision, Recall, Macro-F1, Confusion Matrix)
"""

import argparse
import hashlib
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GroupShuffleSplit, StratifiedShuffleSplit
from torch.utils.data import DataLoader, Dataset

BASE_DIR = Path(__file__).resolve().parent.parent
BACKEND_DIR = BASE_DIR / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.pipeline.stage2_lid import (  # noqa: E402
    DIALECT_ORDER,
    DialectLIDClassifier,
    extract_embedding,
    save_model_checkpoint,
)

LABEL_TO_IDX = {name: i for i, name in enumerate(DIALECT_ORDER)}


class CachedEmbeddingDataset(Dataset):
    """Dataset of pre-extracted (T', 768) encoder embeddings and integer labels."""

    def __init__(self, items: list[tuple[torch.Tensor, int]]) -> None:
        self.items = items

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        return self.items[idx]


def collate_padded(
    batch: list[tuple[torch.Tensor, int]],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pad variable-length (T', 768) sequences and build attention masks."""
    max_len = max(feat.shape[0] for feat, _ in batch)
    feat_dim = batch[0][0].shape[1]

    padded = torch.zeros((len(batch), max_len, feat_dim), dtype=torch.float32)
    masks = torch.zeros((len(batch), max_len), dtype=torch.bool)
    labels = torch.tensor([label for _, label in batch], dtype=torch.long)

    for i, (feat, _) in enumerate(batch):
        seq_len = feat.shape[0]
        padded[i, :seq_len, :] = feat
        masks[i, :seq_len] = True

    return padded, masks, labels


def _load_or_extract_embedding(audio_path: Path, cache_dir: Path) -> torch.Tensor:
    """Return cached (T', 768) tensor or extract and cache it."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    key = hashlib.md5(str(audio_path.resolve()).encode("utf-8")).hexdigest()[:12]
    cache_file = cache_dir / f"{audio_path.stem}_{key}.pt"

    if cache_file.exists():
        return torch.load(str(cache_file), map_location="cpu", weights_only=True)

    emb = extract_embedding(audio_path)
    torch.save(emb, str(cache_file))
    return emb


def _speaker_wise_split(
    df: pd.DataFrame,
    smoke_test: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split DataFrame by speaker_id when possible; fall back cleanly on tiny datasets."""
    if len(df) < 4 or smoke_test:
        warnings.warn(
            "Dataset too small or --smoke-test enabled; using all samples for both train and val.",
            stacklevel=2,
        )
        return df.reset_index(drop=True), df.reset_index(drop=True)

    unique_speakers = df["speaker_id"].nunique()
    if unique_speakers >= 2:
        splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
        train_idx, val_idx = next(splitter.split(df, df["dialect"], groups=df["speaker_id"]))
        return df.iloc[train_idx].reset_index(drop=True), df.iloc[val_idx].reset_index(drop=True)

    warnings.warn(
        "Fewer than 2 unique speakers found; falling back to stratified split.",
        stacklevel=2,
    )
    try:
        strat = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
        train_idx, val_idx = next(strat.split(df, df["dialect"]))
        return df.iloc[train_idx].reset_index(drop=True), df.iloc[val_idx].reset_index(drop=True)
    except ValueError:
        return df.reset_index(drop=True), df.reset_index(drop=True)


def evaluate(
    model: DialectLIDClassifier,
    loader: DataLoader,
    device: torch.device,
) -> dict:
    """Compute Accuracy, Precision, Recall, Macro-F1, and Confusion Matrix."""
    model.eval()
    all_preds: list[int] = []
    all_targets: list[int] = []

    with torch.no_grad():
        for feats, masks, labels in loader:
            logits = model(feats.to(device), attention_mask=masks.to(device))
            preds = torch.argmax(logits, dim=-1).cpu().tolist()
            all_preds.extend(preds)
            all_targets.extend(labels.tolist())

    acc = float(accuracy_score(all_targets, all_preds))
    prec = float(precision_score(all_targets, all_preds, average="macro", zero_division=0))
    rec = float(recall_score(all_targets, all_preds, average="macro", zero_division=0))
    macro_f1 = float(f1_score(all_targets, all_preds, average="macro", zero_division=0))
    cm = confusion_matrix(
        all_targets,
        all_preds,
        labels=list(range(len(DIALECT_ORDER))),
    ).tolist()

    return {
        "accuracy": round(acc, 4),
        "precision_macro": round(prec, 4),
        "recall_macro": round(rec, 4),
        "macro_f1": round(macro_f1, 4),
        "confusion_matrix": cm,
        "labels": DIALECT_ORDER,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train Stage 2 BiLSTM + Multi-Head Attention Dialect LID classifier."
    )
    parser.add_argument("--csv", type=Path, default=BASE_DIR / "dataset" / "metadata.csv")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument(
        "--output",
        type=Path,
        default=BASE_DIR / "model_repository" / "lid_bilstm" / "best_model.pt",
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run 2 fast epochs on tiny dummy data without failing on small speaker counts.",
    )
    args = parser.parse_args()

    if not args.csv.exists():
        raise FileNotFoundError(f"Metadata CSV not found: {args.csv}")

    df = pd.read_csv(args.csv, encoding="utf-8")
    df = df[df["dialect"].isin(LABEL_TO_IDX)].reset_index(drop=True)
    if df.empty:
        raise ValueError("No valid dialect rows found in metadata CSV.")

    epochs = 2 if args.smoke_test else args.epochs
    cache_dir = BASE_DIR / "dataset" / "lid_embeddings_cache"

    train_df, val_df = _speaker_wise_split(df, smoke_test=args.smoke_test)

    def build_items(sub_df: pd.DataFrame) -> list[tuple[torch.Tensor, int]]:
        items: list[tuple[torch.Tensor, int]] = []
        for _, row in sub_df.iterrows():
            audio_path = Path(str(row["audio_path"]))
            if not audio_path.is_absolute():
                audio_path = BASE_DIR / audio_path
            emb = _load_or_extract_embedding(audio_path, cache_dir)
            items.append((emb, LABEL_TO_IDX[str(row["dialect"])]))
        return items

    train_loader = DataLoader(
        CachedEmbeddingDataset(build_items(train_df)),
        batch_size=min(args.batch_size, len(train_df)),
        shuffle=True,
        collate_fn=collate_padded,
    )
    val_loader = DataLoader(
        CachedEmbeddingDataset(build_items(val_df)),
        batch_size=min(args.batch_size, len(val_df)),
        shuffle=False,
        collate_fn=collate_padded,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = DialectLIDClassifier().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    criterion = nn.CrossEntropyLoss()

    best_score = -1.0
    best_train_loss = float("inf")
    best_metrics: dict = {}

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for feats, masks, labels in train_loader:
            optimizer.zero_grad()
            logits = model(feats.to(device), attention_mask=masks.to(device))
            loss = criterion(logits, labels.to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            total_loss += float(loss.item())

        avg_loss = total_loss / max(1, len(train_loader))
        val_metrics = evaluate(model, val_loader, device)

        print(
            f"Epoch {epoch:02d}/{epochs:02d} | train_loss={avg_loss:.4f} | "
            f"val_acc={val_metrics['accuracy']:.4f} | val_macro_f1={val_metrics['macro_f1']:.4f}"
        )

        improved = (
            avg_loss < best_train_loss
            if args.smoke_test
            else val_metrics["macro_f1"] >= best_score
        )
        if improved:
            best_score = val_metrics["macro_f1"]
            best_train_loss = avg_loss
            best_metrics = val_metrics
            save_model_checkpoint(
                model,
                args.output,
                metadata={"epoch": epoch, **val_metrics},
            )

    metrics_path = args.output.parent / "metrics.json"
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(best_metrics, f, indent=2)

    print(f"Saved best checkpoint -> {args.output}")
    print(f"Saved evaluation metrics -> {metrics_path}")


if __name__ == "__main__":
    main()
