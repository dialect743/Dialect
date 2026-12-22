"""Generate 3 valid 16 kHz mono .wav clips and populate dataset/metadata.csv."""

import csv
import math
import struct
import wave
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = BASE_DIR / "dataset"
AUDIO_DIR = DATASET_DIR / "audio"
METADATA_PATH = DATASET_DIR / "metadata.csv"

SAMPLES = [
    {
        "filename": "malabar_001.wav",
        "speaker_id": "spk_malabar_01",
        "dialect": "malabar",
        "verbatim_text": "ഇയ്യ് എവടാ പോണ്?",
        "standard_text": "നീ എവിടെയാണ് പോകുന്നത്?",
        "freq_hz": 392.0,
    },
    {
        "filename": "thrissur_001.wav",
        "speaker_id": "spk_thrissur_01",
        "dialect": "thrissur",
        "verbatim_text": "എന്തൂട്ടാ ഗഡീ വിശേഷം?",
        "standard_text": "എന്താണ് സുഹൃത്തേ വിശേഷം?",
        "freq_hz": 440.0,
    },
    {
        "filename": "travancore_001.wav",
        "speaker_id": "spk_travancore_01",
        "dialect": "travancore",
        "verbatim_text": "അവിടെ എന്തോന്ന് പറ്റി?",
        "standard_text": "അവിടെ എന്താണ് സംഭവിച്ചത്?",
        "freq_hz": 493.88,
    },
]


def write_wav_16k_mono(path: Path, freq_hz: float, duration_sec: float = 1.5) -> None:
    """Write a 16 kHz, 16-bit PCM mono .wav file with a gentle sine tone."""
    sample_rate = 16000
    num_samples = int(sample_rate * duration_sec)
    amplitude = 9000

    with wave.open(str(path), "w") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)

        frames = bytearray()
        for i in range(num_samples):
            t = i / sample_rate
            env = min(1.0, t / 0.05) * min(1.0, (duration_sec - t) / 0.05)
            val = int(amplitude * env * math.sin(2.0 * math.pi * freq_hz * t))
            frames.extend(struct.pack("<h", val))

        wav_file.writeframes(bytes(frames))


def main() -> None:
    AUDIO_DIR.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, str]] = []
    for item in SAMPLES:
        clip_path = AUDIO_DIR / item["filename"]
        write_wav_16k_mono(clip_path, freq_hz=item["freq_hz"])
        rows.append(
            {
                "audio_path": f"dataset/audio/{item['filename']}",
                "speaker_id": item["speaker_id"],
                "dialect": item["dialect"],
                "verbatim_text": item["verbatim_text"],
                "standard_text": item["standard_text"],
            }
        )

    with open(METADATA_PATH, "w", encoding="utf-8", newline="") as csv_file:
        writer = csv.DictWriter(
            csv_file,
            fieldnames=[
                "audio_path",
                "speaker_id",
                "dialect",
                "verbatim_text",
                "standard_text",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    print(f"Generated {len(rows)} WAV clips in {AUDIO_DIR}")
    print(f"Populated {METADATA_PATH}")


if __name__ == "__main__":
    main()
