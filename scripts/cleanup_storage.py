"""Clean up old temporary job artifacts inside storage/ without touching models or eval reports."""

import argparse
import time
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
STORAGE_DIR = BASE_DIR / "storage"
TARGET_SUBDIRS = ("uploads", "conditioned", "synthesized", "outputs", "tmp_test")


def main() -> None:
    parser = argparse.ArgumentParser(description="Remove old temporary job files in storage/.")
    parser.add_argument("--days", type=float, default=7.0, help="Retention period in days.")
    parser.add_argument("--dry-run", action="store_true", help="List files without deleting.")
    args = parser.parse_args()

    cutoff = time.time() - (args.days * 86400.0)
    removed = 0
    reclaimed_bytes = 0

    for sub in TARGET_SUBDIRS:
        sub_path = STORAGE_DIR / sub
        if not sub_path.exists():
            continue
        for item in sub_path.rglob("*"):
            if not item.is_file() or item.name == ".gitkeep":
                continue
            if item.name.startswith("eval_report"):
                continue
            if item.stat().st_mtime < cutoff:
                size = item.stat().st_size
                if args.dry_run:
                    print(f"[DRY RUN] Would delete: {item} ({size} bytes)")
                else:
                    item.unlink(missing_ok=True)
                    print(f"Deleted: {item}")
                removed += 1
                reclaimed_bytes += size

    action = "Would remove" if args.dry_run else "Removed"
    print(f"{action} {removed} file(s), {reclaimed_bytes / 1024:.1f} KB reclaimed.")


if __name__ == "__main__":
    main()
