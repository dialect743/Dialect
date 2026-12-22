"""Package dataset, scripts, and pipeline modules into storage/colab_bundle.zip."""

import argparse
import hashlib
import json
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR / "scripts") not in sys.path:
    sys.path.insert(0, str(BASE_DIR / "scripts"))

from validate_dataset import validate_dataset  # noqa: E402

CLOUD_REQUIREMENTS = """transformers
peft
accelerate
safetensors
sentencepiece
protobuf
datasets
jiwer
sacrebleu
soundfile
scipy
numpy
scikit-learn
pandas
silero-vad==5.1.2
onnxruntime
matplotlib
"""


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _should_skip(rel_parts: tuple[str, ...]) -> bool:
    blocked = {"venv", ".venv", "node_modules", "storage", "model_repository", ".git", "__pycache__"}
    if any(part in blocked for part in rel_parts):
        return True
    if rel_parts and rel_parts[-1].endswith(".db"):
        return True
    return False


def main() -> None:
    parser = argparse.ArgumentParser(description="Build colab_bundle.zip for cloud training.")
    parser.add_argument(
        "--output", type=Path, default=BASE_DIR / "storage" / "colab_bundle.zip"
    )
    parser.add_argument(
        "--include-dpo",
        action="store_true",
        help="Include dataset/dpo_pairs.jsonl if present.",
    )
    args = parser.parse_args()

    meta_csv = BASE_DIR / "dataset" / "metadata.csv"
    if not meta_csv.exists():
        raise FileNotFoundError(f"Missing {meta_csv}")

    val_report = validate_dataset(meta_csv, BASE_DIR / "dataset" / "audio")
    print(
        f"Dataset check: rows={val_report['total_rows']}, valid={val_report['valid']}, "
        f"errors={len(val_report['critical_errors'])}, warnings={len(val_report['warnings'])}"
    )

    files_to_pack: list[Path] = [meta_csv]
    audio_dir = BASE_DIR / "dataset" / "audio"
    if audio_dir.exists():
        files_to_pack.extend(
            p for p in sorted(audio_dir.rglob("*")) if p.is_file() and p.name != ".gitkeep"
        )

    dpo_jsonl = BASE_DIR / "dataset" / "dpo_pairs.jsonl"
    if args.include_dpo and dpo_jsonl.exists():
        files_to_pack.append(dpo_jsonl)

    for folder in (BASE_DIR / "scripts", BASE_DIR / "backend" / "app"):
        if folder.exists():
            for p in sorted(folder.rglob("*")):
                if p.is_file() and not _should_skip(p.relative_to(BASE_DIR).parts):
                    files_to_pack.append(p)

    manifest_files: dict[str, str] = {}
    args.output.parent.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(args.output, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for file_path in files_to_pack:
            rel = file_path.relative_to(BASE_DIR).as_posix()
            zf.write(file_path, arcname=rel)
            manifest_files[rel] = _sha256(file_path)

        zf.writestr("requirements_cloud.txt", CLOUD_REQUIREMENTS)
        manifest = {
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "metadata_rows": val_report["total_rows"],
            "file_count": len(manifest_files),
            "sha256": manifest_files,
        }
        zf.writestr("bundle_manifest.json", json.dumps(manifest, indent=2))

    print(f"Created cloud bundle ({len(manifest_files)} files) -> {args.output}")


if __name__ == "__main__":
    main()
