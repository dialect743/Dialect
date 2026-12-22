"""Dataset preparation script: runs Stage 1 audio conditioning on dataset/metadata.csv.

Reads dataset/metadata.csv, conditions every audio clip via Stage 1
(ffmpeg 16 kHz mono, -20 dBFS RMS norm, Silero VAD v5, 200ms Hann SOS),
writes conditioned WAVs to dataset/processed_audio/, and writes
dataset/processed_metadata.csv.
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
BACKEND_DIR = BASE_DIR / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.pipeline import stage1_audio  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Condition dataset audio clips with Stage 1 (VAD + Hann SOS)."
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=BASE_DIR / "dataset" / "metadata.csv",
        help="Input metadata CSV path.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=BASE_DIR / "dataset" / "processed_audio",
        help="Directory for conditioned 16 kHz WAV files.",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=BASE_DIR / "dataset" / "processed_metadata.csv",
        help="Output metadata CSV path.",
    )
    args = parser.parse_args()

    if not args.csv.exists():
        raise FileNotFoundError(f"Metadata CSV not found: {args.csv}")

    df = pd.read_csv(args.csv, encoding="utf-8")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    processed_rows: list[dict] = []
    for idx, row in df.iterrows():
        raw_path = Path(str(row["audio_path"]))
        if not raw_path.is_absolute():
            raw_path = BASE_DIR / raw_path

        clip_id = f"{row['dialect']}_{idx:04d}_{raw_path.stem}"
        stats = stage1_audio.run(
            audio_path=raw_path,
            job_id=clip_id,
            output_dir=args.output_dir,
        )

        rel_conditioned = Path(stats["conditioned_audio_path"]).relative_to(BASE_DIR)
        row_dict = row.to_dict()
        row_dict["audio_path"] = rel_conditioned.as_posix()
        row_dict["original_duration_sec"] = stats["original_duration_sec"]
        row_dict["conditioned_duration_sec"] = stats["conditioned_duration_sec"]
        row_dict["num_segments"] = stats["num_segments"]
        row_dict["vad_fallback"] = stats["vad_fallback"]
        processed_rows.append(row_dict)

    out_df = pd.DataFrame(processed_rows)
    out_df.to_csv(args.output_csv, index=False, encoding="utf-8")
    print(f"Processed {len(out_df)} clips -> {args.output_dir}")
    print(f"Saved processed metadata -> {args.output_csv}")


if __name__ == "__main__":
    main()
