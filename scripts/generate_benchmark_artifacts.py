"""Generate high-DPI Matplotlib PNG charts, Markdown summary, and LaTeX tables for Viva/Report."""

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_REPO = BASE_DIR / "model_repository"
STORAGE_DIR = BASE_DIR / "storage"


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _plot_lid_charts(lid_metrics: dict[str, Any], out_dir: Path, dpi: int) -> list[str]:
    generated: list[str] = []
    labels = lid_metrics.get("labels", ["malabar", "thrissur", "travancore"])
    cm = lid_metrics.get("confusion_matrix")
    if cm:
        arr = np.array(cm, dtype=float)
        fig, ax = plt.subplots(figsize=(5.5, 4.5))
        im = ax.imshow(arr, cmap="Blues")
        ax.set_xticks(range(len(labels)), [l.title() for l in labels])
        ax.set_yticks(range(len(labels)), [l.title() for l in labels])
        ax.set_xlabel("Predicted Dialect")
        ax.set_ylabel("True Dialect")
        ax.set_title("Stage 2 Dialect LID Confusion Matrix")
        for i in range(arr.shape[0]):
            for j in range(arr.shape[1]):
                ax.text(j, i, f"{int(arr[i, j])}", ha="center", va="center", color="black")
        fig.colorbar(im, ax=ax, fraction=0.046)
        fig.tight_layout()
        p = out_dir / "lid_confusion_matrix.png"
        fig.savefig(p, dpi=dpi)
        plt.close(fig)
        generated.append(p.name)

    scores = {
        "Accuracy": lid_metrics.get("accuracy", 0.0),
        "Precision": lid_metrics.get("precision_macro", 0.0),
        "Recall": lid_metrics.get("recall_macro", 0.0),
        "Macro-F1": lid_metrics.get("macro_f1", 0.0),
    }
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(list(scores.keys()), list(scores.values()), color=["#1f77b4", "#2ca02c", "#ff7f0e", "#9467bd"])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("Stage 2 LID Evaluation Metrics")
    fig.tight_layout()
    p2 = out_dir / "lid_per_dialect_f1.png"
    fig.savefig(p2, dpi=dpi)
    plt.close(fig)
    generated.append(p2.name)
    return generated


def _plot_asr_comparison(reports: dict[str, dict[str, Any]], out_dir: Path, dpi: int) -> str | None:
    entries: list[tuple[str, float, float]] = []
    for fname, rep in reports.items():
        asr = rep.get("stage3_asr", {})
        if not asr:
            continue
        base_wers = [v["base_whisper"]["wer"] for v in asr.values() if "base_whisper" in v]
        lora_wers = [v["lora_adapted"]["wer"] for v in asr.values() if "lora_adapted" in v]
        if base_wers and lora_wers:
            entries.append((fname.replace(".json", ""), float(np.mean(base_wers)), float(np.mean(lora_wers))))

    if not entries:
        return None

    x = np.arange(len(entries))
    width = 0.35
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.bar(x - width / 2, [e[1] for e in entries], width, label="Base Whisper", color="#7f7f7f")
    ax.bar(x + width / 2, [e[2] for e in entries], width, label="LoRA Adapted", color="#1f77b4")
    ax.set_xticks(x, [e[0] for e in entries], rotation=12)
    ax.set_ylabel("Word Error Rate (WER)")
    ax.set_title("Stage 3 ASR WER Comparison (Base vs LoRA)")
    ax.legend()
    fig.tight_layout()
    p = out_dir / "asr_wer_cer_comparison.png"
    fig.savefig(p, dpi=dpi)
    plt.close(fig)
    return p.name


def _plot_normalizer_comparison(
    sft_metrics: dict[str, Any] | None,
    dpo_metrics: dict[str, Any] | None,
    reports: dict[str, dict[str, Any]],
    out_dir: Path,
    dpi: int,
) -> str | None:
    labels: list[str] = []
    bleus: list[float] = []
    chrfs: list[float] = []

    if sft_metrics:
        labels.append("SFT Normalizer")
        bleus.append(float(sft_metrics.get("bleu", 0.0)))
        chrfs.append(float(sft_metrics.get("chrf", 0.0)))

    for fname, rep in reports.items():
        norm = rep.get("stage4_normalization")
        if norm:
            labels.append(f"{norm.get('normalizer_stage', 'eval').upper()} ({fname[:14]})")
            bleus.append(float(norm.get("bleu", 0.0)))
            chrfs.append(float(norm.get("chrf", 0.0)))
            break

    if not labels:
        return None

    x = np.arange(len(labels))
    width = 0.35
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.bar(x - width / 2, bleus, width, label="BLEU", color="#2ca02c")
    ax.bar(x + width / 2, chrfs, width, label="chrF", color="#ff7f0e")
    ax.set_xticks(x, labels)
    ax.set_ylabel("Score")
    ax.set_title("Stage 4 Normalization Quality (BLEU / chrF)")
    ax.legend()
    fig.tight_layout()
    p = out_dir / "normalizer_bleu_chrf.png"
    fig.savefig(p, dpi=dpi)
    plt.close(fig)
    return p.name


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate benchmark charts and LaTeX tables.")
    parser.add_argument("--out-dir", type=Path, default=STORAGE_DIR / "report_assets")
    parser.add_argument("--dpi", type=int, default=220)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    generated_files: list[str] = []

    lid_metrics = _read_json(MODEL_REPO / "lid_bilstm" / "metrics.json")
    if lid_metrics:
        generated_files.extend(_plot_lid_charts(lid_metrics, args.out_dir, args.dpi))
    else:
        print("Skipping LID charts (model_repository/lid_bilstm/metrics.json not found).")

    reports: dict[str, dict[str, Any]] = {}
    for p in sorted(STORAGE_DIR.glob("eval_report*.json")):
        data = _read_json(p)
        if data:
            reports[p.name] = data

    asr_chart = _plot_asr_comparison(reports, args.out_dir, args.dpi)
    if asr_chart:
        generated_files.append(asr_chart)
    else:
        print("Skipping ASR comparison chart (no eval_report*.json found).")

    sft_metrics = _read_json(MODEL_REPO / "normalizer_sft" / "metrics.json")
    dpo_metrics = _read_json(MODEL_REPO / "normalizer_dpo" / "dpo_metrics.json")
    norm_chart = _plot_normalizer_comparison(sft_metrics, dpo_metrics, reports, args.out_dir, args.dpi)
    if norm_chart:
        generated_files.append(norm_chart)

    # Markdown summary
    md_lines = [
        "# Benchmark & Evaluation Summary",
        "",
        "> **Note:** Metrics generated on the 3 dummy sine-wave clips (`num_samples <= 3`) are smoke-test baselines only, not real Malayalam evaluation scores.",
        "",
    ]
    if lid_metrics:
        md_lines.extend([
            "## Stage 2: Dialect LID",
            f"- Accuracy: `{lid_metrics.get('accuracy')}` | Macro-F1: `{lid_metrics.get('macro_f1')}`",
            "",
        ])
    if sft_metrics or dpo_metrics:
        md_lines.append("## Stage 4: Normalizer")
        if sft_metrics:
            md_lines.append(f"- SFT BLEU: `{sft_metrics.get('bleu')}` | chrF: `{sft_metrics.get('chrf')}`")
        if dpo_metrics:
            md_lines.append(f"- DPO Reward Accuracy: `{dpo_metrics.get('reward_accuracy')}` | Loss: `{dpo_metrics.get('dpo_loss')}`")
        md_lines.append("")

    (args.out_dir / "results_summary.md").write_text("\n".join(md_lines), encoding="utf-8")

    # LaTeX booktabs table
    tex_lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Malayalam Dialect Speech Processing Evaluation Summary}",
        r"\begin{tabular}{lccc}",
        r"\toprule",
        r"Component / Report & Metric 1 & Metric 2 & Notes \\",
        r"\midrule",
    ]
    if lid_metrics:
        tex_lines.append(
            f"Stage 2 LID (BiLSTM) & Acc: {lid_metrics.get('accuracy', 0):.3f} & F1: {lid_metrics.get('macro_f1', 0):.3f} & 3-class \\\\"
        )
    if sft_metrics:
        tex_lines.append(
            f"Stage 4 SFT (IndicBARTSS) & BLEU: {sft_metrics.get('bleu', 0):.2f} & chrF: {sft_metrics.get('chrf', 0):.2f} & Normalization \\\\"
        )
    if dpo_metrics:
        tex_lines.append(
            f"Stage 4 DPO Alignment & Loss: {dpo_metrics.get('dpo_loss', 0):.3f} & RewAcc: {dpo_metrics.get('reward_accuracy', 0):.3f} & Offline DPO \\\\"
        )
    tex_lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    (args.out_dir / "results_tables.tex").write_text("\n".join(tex_lines), encoding="utf-8")

    print(f"Generated {len(generated_files)} chart(s) + Markdown/LaTeX tables in {args.out_dir}")


if __name__ == "__main__":
    main()
