"""Evaluate Stages 2, 3, 4, and 5 on a labeled CSV and write storage/eval_report*.json."""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import sacrebleu
import soundfile as sf
from jiwer import cer, wer
from sklearn.metrics import accuracy_score, f1_score

BASE_DIR = Path(__file__).resolve().parent.parent
BACKEND_DIR = BASE_DIR / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.config import CONFIG_LOCK, settings  # noqa: E402
from app.pipeline import (  # noqa: E402
    stage1_audio,
    stage2_lid,
    stage3_asr,
    stage4_normalize,
    stage5_tts,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Malayalam dialect pipeline.")
    parser.add_argument("--csv", type=Path, default=BASE_DIR / "dataset" / "metadata.csv")
    parser.add_argument("--backbone", type=str, default=None, help="Optional ASR backbone override.")
    parser.add_argument(
        "--adapters-dir", type=Path, default=None, help="Optional LoRA adapters directory override."
    )
    parser.add_argument(
        "--output", type=Path, default=BASE_DIR / "storage" / "eval_report.json"
    )
    parser.add_argument("--skip-tts", action="store_true", help="Skip Stage 5 TTS sanity checks.")
    args = parser.parse_args()

    if not args.csv.exists():
        raise FileNotFoundError(f"Evaluation CSV not found: {args.csv}")

    with CONFIG_LOCK:
        if args.backbone:
            settings.ASR_BACKBONE_MODEL_ID = args.backbone
        if args.adapters_dir:
            adapters_path = args.adapters_dir
            if not adapters_path.is_absolute():
                adapters_path = BASE_DIR / adapters_path
            settings.LORA_ADAPTERS_DIR = adapters_path

    df = pd.read_csv(args.csv, encoding="utf-8")
    if df.empty:
        raise ValueError("Evaluation CSV is empty.")

    lid_true: list[str] = []
    lid_pred: list[str] = []

    asr_refs_by_dialect: dict[str, list[str]] = {}
    asr_base_preds: dict[str, list[str]] = {}
    asr_lora_preds: dict[str, list[str]] = {}

    norm_refs: list[str] = []
    norm_preds: list[str] = []

    tts_times_ms: list[float] = []
    tts_durations: list[float] = []
    tts_valid_wavs = 0
    tts_non_silent = 0
    total_times_ms: list[float] = []

    for idx, row in df.iterrows():
        t_row = time.perf_counter()
        audio_path = Path(str(row["audio_path"]))
        if not audio_path.is_absolute():
            audio_path = BASE_DIR / audio_path

        dialect = str(row["dialect"]).strip()
        verbatim_ref = str(row["verbatim_text"]).strip()
        standard_ref = str(row["standard_text"]).strip()

        s1 = stage1_audio.run(audio_path, f"eval_{idx}")
        s2 = stage2_lid.run(s1)
        lid_true.append(dialect)
        lid_pred.append(s2["route_id"])

        s3_base = stage3_asr.run(s1, {"route_id": dialect, "low_confidence_fallback": True})
        s3_lora = stage3_asr.run(s1, {"route_id": dialect, "low_confidence_fallback": False})

        asr_refs_by_dialect.setdefault(dialect, []).append(verbatim_ref)
        asr_base_preds.setdefault(dialect, []).append(s3_base["verbatim_text"])
        asr_lora_preds.setdefault(dialect, []).append(s3_lora["verbatim_text"])

        s4 = stage4_normalize.run(verbatim_ref, route_id=dialect)
        norm_refs.append(standard_ref)
        norm_preds.append(s4["standard_text"])

        if not args.skip_tts:
            s5 = stage5_tts.run(s4["standard_text"], job_id=f"eval_{idx}", route_id=dialect)
            tts_times_ms.append(float(s5["inference_ms"]))
            tts_durations.append(float(s5["tts_duration_sec"]))
            wav_p = Path(s5["tts_audio_path"])
            if wav_p.exists():
                wav_data, _ = sf.read(str(wav_p), dtype="float32")
                if wav_data.size > 0:
                    tts_valid_wavs += 1
                    rms = float(np.sqrt(np.mean(np.square(wav_data))))
                    if rms > 1e-5:
                        tts_non_silent += 1

        total_times_ms.append((time.perf_counter() - t_row) * 1000.0)

    lid_metrics = {
        "checkpoint_present": settings.LID_CHECKPOINT_PATH.exists(),
        "accuracy": round(float(accuracy_score(lid_true, lid_pred)), 4),
        "macro_f1": round(float(f1_score(lid_true, lid_pred, average="macro", zero_division=0)), 4),
    }

    asr_metrics: dict[str, dict] = {}
    for dialect, refs in asr_refs_by_dialect.items():
        base_p = asr_base_preds[dialect]
        lora_p = asr_lora_preds[dialect]
        asr_metrics[dialect] = {
            "base_whisper": {
                "wer": round(float(wer(refs, base_p)), 4),
                "cer": round(float(cer(refs, base_p)), 4),
            },
            "lora_adapted": {
                "wer": round(float(wer(refs, lora_p)), 4),
                "cer": round(float(cer(refs, lora_p)), 4),
            },
        }

    norm_metrics = {
        "normalizer_stage": stage4_normalize.resolve_normalizer_checkpoint()[1],
        "bleu": round(float(sacrebleu.corpus_bleu(norm_preds, [norm_refs]).score), 4),
        "chrf": round(float(sacrebleu.corpus_chrf(norm_preds, [norm_refs]).score), 4),
    }

    tts_metrics = None
    if not args.skip_tts:
        tts_metrics = {
            "engine": settings.TTS_ENGINE,
            "model_id": settings.TTS_MODEL_ID,
            "avg_tts_ms": round(float(np.mean(tts_times_ms)), 2) if tts_times_ms else 0.0,
            "avg_duration_sec": round(float(np.mean(tts_durations)), 3) if tts_durations else 0.0,
            "valid_wav_count": tts_valid_wavs,
            "non_silent_count": tts_non_silent,
        }

    report = {
        "num_samples": len(df),
        "asr_backbone": settings.ASR_BACKBONE_MODEL_ID,
        "lora_adapters_dir": str(settings.LORA_ADAPTERS_DIR),
        "avg_total_ms": round(float(np.mean(total_times_ms)), 2) if total_times_ms else 0.0,
        "stage2_lid": lid_metrics,
        "stage3_asr": asr_metrics,
        "stage4_normalization": norm_metrics,
        "stage5_tts": tts_metrics,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"Saved evaluation report -> {args.output}")


if __name__ == "__main__":
    main()
