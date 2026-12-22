"""Auto-prelabel raw dialect recordings into dataset/audio/ and dataset/metadata_draft.csv."""

import argparse
import csv
import subprocess
import sys
import unicodedata
from pathlib import Path

import soundfile as sf
import torch

BASE_DIR = Path(__file__).resolve().parent.parent
BACKEND_DIR = BASE_DIR / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.config import settings  # noqa: E402

RAW_EXTENSIONS = {".wav", ".mp3", ".m4a", ".ogg", ".flac", ".webm"}
DIALECTS = ("malabar", "thrissur", "travancore")


def _convert_to_16k_mono(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(src),
        "-ac",
        "1",
        "-ar",
        "16000",
        "-acodec",
        "pcm_s16le",
        "-f",
        "wav",
        str(dst),
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg failed on {src}: {proc.stderr.decode(errors='ignore')}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Pre-label raw audio with base Whisper.")
    parser.add_argument("--raw-dir", type=Path, default=BASE_DIR / "dataset" / "raw")
    parser.add_argument(
        "--out-csv", type=Path, default=BASE_DIR / "dataset" / "metadata_draft.csv"
    )
    parser.add_argument("--speaker-prefix", type=str, default="spk")
    parser.add_argument(
        "--backbone", type=str, default="sajilck/whisper-small-malayalam-v2"
    )
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = (
        torch.float16
        if device.type == "cuda" and settings.LOW_VRAM_MODE
        else torch.float32
    )

    processor = WhisperProcessor.from_pretrained(args.backbone)
    model = WhisperForConditionalGeneration.from_pretrained(
        args.backbone, dtype=dtype
    ).to(device)
    model.eval()

    audio_out_dir = BASE_DIR / "dataset" / "audio"
    audio_out_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, str]] = []
    processed = 0

    for dialect in DIALECTS:
        d_dir = args.raw_dir / dialect
        if not d_dir.exists():
            continue
        files = sorted(
            p for p in d_dir.iterdir() if p.is_file() and p.suffix.lower() in RAW_EXTENSIONS
        )
        for idx, raw_file in enumerate(files):
            if args.limit > 0 and processed >= args.limit:
                break
            out_wav = audio_out_dir / f"raw_{dialect}_{idx:04d}.wav"
            _convert_to_16k_mono(raw_file, out_wav)
            audio, _ = sf.read(str(out_wav), dtype="float32")
            inputs = processor(audio, sampling_rate=16000, return_tensors="pt")
            feats = inputs.input_features.to(device=device, dtype=dtype)
            with torch.no_grad():
                try:
                    ids = model.generate(
                        feats, language="malayalam", task="transcribe", max_new_tokens=256
                    )
                except (TypeError, ValueError):
                    ids = model.generate(feats, max_new_tokens=256)
            draft_text = unicodedata.normalize(
                "NFC", processor.batch_decode(ids, skip_special_tokens=True)[0].strip()
            )
            rows.append(
                {
                    "audio_path": f"dataset/audio/{out_wav.name}",
                    "speaker_id": f"{args.speaker_prefix}_{dialect}_{idx:02d}",
                    "dialect": dialect,
                    "verbatim_text": draft_text,
                    "standard_text": "",
                    "needs_review": "true",
                }
            )
            processed += 1

    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_csv, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "audio_path",
                "speaker_id",
                "dialect",
                "verbatim_text",
                "standard_text",
                "needs_review",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    print(f"Pre-labeled {len(rows)} clip(s) -> {args.out_csv}")


if __name__ == "__main__":
    main()
