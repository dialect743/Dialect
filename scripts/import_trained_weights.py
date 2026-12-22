"""Safely validate and import trained_weights.zip from Colab/Kaggle into model_repository/."""

import argparse
import json
import shutil
import tempfile
import zipfile
from datetime import datetime
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_REPO_DIR = BASE_DIR / "model_repository"
STORAGE_DIR = BASE_DIR / "storage"

DIALECTS = ("malabar", "thrissur", "travancore")


def safe_extract_zip(zip_path: Path, dest_dir: Path) -> None:
    """Extract zip archive with strict zip-slip path traversal protection."""
    dest_root = dest_dir.resolve()
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.infolist():
            target = (dest_root / member.filename).resolve()
            if not target.is_relative_to(dest_root):
                raise ValueError(f"Blocked unsafe zip path (zip-slip): {member.filename}")
        zf.extractall(dest_root)


def _check_lora_folder(folder: Path, expected_backbone: str) -> list[str]:
    issues: list[str] = []
    if not folder.exists():
        return [f"Missing folder: {folder.name}"]
    for d in DIALECTS:
        st = folder / f"lora_{d}.safetensors"
        js = folder / f"lora_{d}.json"
        if not st.exists():
            issues.append(f"{folder.name}: missing lora_{d}.safetensors")
        if not js.exists():
            issues.append(f"{folder.name}: missing lora_{d}.json sidecar")
        else:
            try:
                meta = json.loads(js.read_text(encoding="utf-8"))
                if meta.get("base_model_id") != expected_backbone:
                    issues.append(
                        f"{folder.name}/lora_{d}.json: base_model_id={meta.get('base_model_id')} != {expected_backbone}"
                    )
            except Exception as exc:
                issues.append(f"{folder.name}/lora_{d}.json invalid JSON: {exc}")
    return issues


def _backup_and_copy_dir(src: Path, dst: Path, backup_root: Path | None) -> None:
    if dst.exists() and backup_root is not None:
        backup_root.mkdir(parents=True, exist_ok=True)
        shutil.copytree(dst, backup_root / dst.name, dirs_exist_ok=True)
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)


def main() -> None:
    parser = argparse.ArgumentParser(description="Import trained_weights.zip safely.")
    parser.add_argument("--zip", required=True, type=Path, help="Path to trained_weights.zip")
    parser.add_argument("--dry-run", action="store_true", help="Validate without modifying files.")
    parser.add_argument("--no-backup", action="store_true", help="Skip backup of existing weights.")
    args = parser.parse_args()

    if not args.zip.exists():
        raise FileNotFoundError(f"Zip archive not found: {args.zip}")

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        safe_extract_zip(args.zip, tmp_dir)

        repo_src = tmp_dir / "model_repository"
        if not repo_src.exists():
            repo_src = tmp_dir

        issues: list[str] = []
        lid_src = repo_src / "lid_bilstm"
        if not (lid_src / "best_model.pt").exists():
            issues.append("Missing lid_bilstm/best_model.pt")

        issues.extend(
            _check_lora_folder(
                repo_src / "lora_adapters_small_v2",
                "sajilck/whisper-small-malayalam-v2",
            )
        )
        if (repo_src / "lora_adapters_turbo").exists():
            issues.extend(
                _check_lora_folder(
                    repo_src / "lora_adapters_turbo",
                    "openai/whisper-large-v3-turbo",
                )
            )
        if not (repo_src / "normalizer_sft" / "config.json").exists():
            issues.append("Missing normalizer_sft/config.json")

        eval_reports = list(tmp_dir.rglob("eval_report*.json"))

        print("=== Import Validation Summary ===")
        print(f"Found eval reports: {[p.name for p in eval_reports]}")
        if issues:
            print("Warnings / Missing items:")
            for iss in issues:
                print("  -", iss)
        else:
            print("All expected Stage 2-4 artifacts verified cleanly.")

        if args.dry_run:
            print("[DRY RUN] No files modified.")
            return

        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        backup_root = None if args.no_backup else (MODEL_REPO_DIR / "_backups" / ts)

        for folder_name in (
            "lid_bilstm",
            "lora_adapters_small_v2",
            "lora_adapters_turbo",
            "lora_adapters",
            "normalizer_sft",
            "normalizer_dpo",
        ):
            src_sub = repo_src / folder_name
            if src_sub.exists():
                _backup_and_copy_dir(src_sub, MODEL_REPO_DIR / folder_name, backup_root)
                print(f"Imported -> model_repository/{folder_name}")

        # Sync small_v2 to default lora_adapters/ if default wasn't explicitly included
        if not (repo_src / "lora_adapters").exists() and (repo_src / "lora_adapters_small_v2").exists():
            _backup_and_copy_dir(
                repo_src / "lora_adapters_small_v2",
                MODEL_REPO_DIR / "lora_adapters",
                backup_root,
            )
            print("Synced lora_adapters_small_v2 -> model_repository/lora_adapters")

        STORAGE_DIR.mkdir(parents=True, exist_ok=True)
        for rep in eval_reports:
            shutil.copy2(rep, STORAGE_DIR / rep.name)
            print(f"Imported eval report -> storage/{rep.name}")


if __name__ == "__main__":
    main()
