"""Validate Malayalam dialect dataset integrity, audio duration, NFC text, and speaker balance."""

import argparse
import hashlib
import json
import re
import sys
import unicodedata
from pathlib import Path
from typing import Any

import pandas as pd
import soundfile as sf

BASE_DIR = Path(__file__).resolve().parent.parent
ALLOWED_DIALECTS = ("malabar", "thrissur", "travancore")
REQUIRED_COLUMNS = ("audio_path", "speaker_id", "dialect", "verbatim_text", "standard_text")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def validate_dataset(
    csv_path: Path,
    audio_dir: Path | None = None,
) -> dict[str, Any]:
    """Run all dataset integrity checks and return a structured report."""
    errors: list[str] = []
    warnings: list[str] = []

    if not csv_path.exists():
        return {
            "valid": False,
            "critical_errors": [f"Metadata CSV not found: {csv_path}"],
            "warnings": [],
            "total_rows": 0,
            "per_dialect": {},
        }

    df = pd.read_csv(csv_path, encoding="utf-8-sig")
    missing_cols = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing_cols:
        return {
            "valid": False,
            "critical_errors": [f"Missing required columns: {missing_cols}"],
            "warnings": [],
            "total_rows": len(df),
            "per_dialect": {},
        }

    seen_pairs: set[tuple[str, str]] = set()
    seen_hashes: dict[str, str] = {}
    durations: list[float] = []
    sample_rates: set[int] = set()

    per_dialect: dict[str, dict[str, Any]] = {
        d: {"clips": 0, "speakers": set(), "total_sec": 0.0} for d in ALLOWED_DIALECTS
    }

    for idx, row in df.iterrows():
        row_num = int(idx) + 2
        raw_audio = str(row["audio_path"]).strip()
        speaker_id = str(row["speaker_id"]).strip()
        dialect = str(row["dialect"]).strip().lower()
        verbatim = "" if pd.isna(row["verbatim_text"]) else unicodedata.normalize("NFC", str(row["verbatim_text"]).strip())
        standard = "" if pd.isna(row["standard_text"]) else unicodedata.normalize("NFC", str(row["standard_text"]).strip())

        if dialect not in ALLOWED_DIALECTS:
            errors.append(f"Row {row_num}: invalid dialect '{dialect}'")

        if not verbatim:
            errors.append(f"Row {row_num}: empty verbatim_text")
        elif not re.search(r"[\u0D00-\u0D7F]", verbatim):
            warnings.append(f"Row {row_num}: verbatim_text contains no Malayalam script")

        if not standard:
            warnings.append(f"Row {row_num}: empty standard_text")

        pair_key = (raw_audio, verbatim)
        if pair_key in seen_pairs:
            warnings.append(f"Row {row_num}: duplicate (audio_path, verbatim_text)")
        seen_pairs.add(pair_key)

        audio_path = Path(raw_audio)
        if not audio_path.is_absolute():
            candidate = BASE_DIR / audio_path
            if not candidate.exists() and audio_dir is not None:
                candidate = audio_dir / audio_path.name
            audio_path = candidate

        if not audio_path.exists():
            errors.append(f"Row {row_num}: audio file not found ({raw_audio})")
            continue

        try:
            info = sf.info(str(audio_path))
            if info.frames <= 0:
                errors.append(f"Row {row_num}: audio has 0 frames ({raw_audio})")
                continue
            dur = float(info.frames) / float(info.samplerate)
            durations.append(dur)
            sample_rates.add(int(info.samplerate))
            if dur < 1.5:
                warnings.append(f"Row {row_num}: short clip ({dur:.2f}s < 1.5s): {raw_audio}")
            elif dur > 25.0:
                warnings.append(
                    f"Row {row_num}: long clip ({dur:.2f}s > 25.0s; Stage 3 will auto-slice >14s chunks): {raw_audio}"
                )

            fhash = _sha256_file(audio_path)
            if fhash in seen_hashes:
                warnings.append(
                    f"Row {row_num}: duplicate audio SHA-256 matching {seen_hashes[fhash]}"
                )
            else:
                seen_hashes[fhash] = raw_audio

            if dialect in per_dialect:
                per_dialect[dialect]["clips"] += 1
                if speaker_id and speaker_id.lower() != "nan":
                    per_dialect[dialect]["speakers"].add(speaker_id)
                per_dialect[dialect]["total_sec"] += dur
        except Exception as exc:
            errors.append(f"Row {row_num}: failed reading audio '{raw_audio}': {exc}")

    summary_dialects: dict[str, Any] = {}
    for d, stats in per_dialect.items():
        spk_count = len(stats["speakers"])
        if stats["clips"] > 0 and spk_count < 5:
            warnings.append(
                f"Dialect '{d}' has only {spk_count} unique speaker(s) (< 5); risk of speaker overfitting."
            )
        summary_dialects[d] = {
            "clips": stats["clips"],
            "unique_speakers": spk_count,
            "total_minutes": round(stats["total_sec"] / 60.0, 2),
        }

    return {
        "valid": len(errors) == 0,
        "total_rows": len(df),
        "sample_rates": sorted(sample_rates),
        "duration_stats_sec": {
            "min": round(min(durations), 2) if durations else 0.0,
            "max": round(max(durations), 2) if durations else 0.0,
            "avg": round(sum(durations) / len(durations), 2) if durations else 0.0,
        },
        "per_dialect": summary_dialects,
        "critical_errors": errors,
        "warnings": warnings,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate Malayalam dialect dataset.")
    parser.add_argument("--csv", type=Path, default=BASE_DIR / "dataset" / "metadata.csv")
    parser.add_argument("--audio-dir", type=Path, default=BASE_DIR / "dataset" / "audio")
    parser.add_argument(
        "--output", type=Path, default=BASE_DIR / "dataset" / "validation_report.json"
    )
    parser.add_argument("--strict", action="store_true")
    args = parser.parse_args()

    report = validate_dataset(args.csv, args.audio_dir)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print("=== Dataset Validation Summary ===")
    print(f"Total rows: {report['total_rows']} | Valid: {report['valid']}")
    print(f"{'Dialect':<12} {'Clips':>6} {'Speakers':>9} {'Minutes':>9}")
    for d, st in report.get("per_dialect", {}).items():
        print(f"{d:<12} {st['clips']:>6} {st['unique_speakers']:>9} {st['total_minutes']:>9.2f}")
    print(f"Critical errors: {len(report['critical_errors'])} | Warnings: {len(report['warnings'])}")
    if report["critical_errors"]:
        for err in report["critical_errors"][:10]:
            print("  [ERROR]", err)
    print(f"Saved report -> {args.output}")

    if args.strict and not report["valid"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
