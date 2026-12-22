"""Export human-in-the-loop FeedbackPair rows from SQLite to dataset/dpo_pairs.jsonl."""

import argparse
import json
import sqlite3
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
BACKEND_DIR = BASE_DIR / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.config import settings  # noqa: E402

DUMMY_DPO_TRIPLES = [
    {
        "prompt": "ഇയ്യ് എവടാ പോണ്?",
        "chosen": "നീ എവിടെയാണ് പോകുന്നത്?",
        "rejected": "നീ എവിടെ പോണ്?",
    },
    {
        "prompt": "എന്തൂട്ടാ ഗഡീ വിശേഷം?",
        "chosen": "എന്താണ് സുഹൃത്തേ വിശേഷം?",
        "rejected": "എന്തൂട്ടാ സുഹൃത്തേ വിശേഷം?",
    },
    {
        "prompt": "അവിടെ എന്തോന്ന് പറ്റി?",
        "chosen": "അവിടെ എന്താണ് സംഭവിച്ചത്?",
        "rejected": "അവിടെ എന്തോന്ന് സംഭവിച്ചു?",
    },
]


def _default_db_path() -> Path:
    url = settings.DATABASE_URL
    if url.startswith("sqlite:///"):
        return Path(url.replace("sqlite:///", "", 1))
    return BACKEND_DIR / "dialect_system.db"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export SQLite FeedbackPair preferences to JSONL for offline DPO."
    )
    parser.add_argument("--db", type=Path, default=_default_db_path())
    parser.add_argument(
        "--output", type=Path, default=BASE_DIR / "dataset" / "dpo_pairs.jsonl"
    )
    parser.add_argument(
        "--seed-dummy",
        action="store_true",
        help="Write 3 Malayalam dummy preference triples if DB is empty/missing.",
    )
    args = parser.parse_args()

    records: list[dict[str, str]] = []
    if args.db.exists():
        conn = sqlite3.connect(str(args.db))
        try:
            cur = conn.cursor()
            cur.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name='feedback_pairs'"
            )
            if cur.fetchone():
                cur.execute(
                    "SELECT verbatim_input, chosen_standard, rejected_standard FROM feedback_pairs"
                )
                for prompt, chosen, rejected in cur.fetchall():
                    p = (prompt or "").strip()
                    c = (chosen or "").strip()
                    r = (rejected or "").strip()
                    if p and c and r and c != r:
                        records.append({"prompt": p, "chosen": c, "rejected": r})
        finally:
            conn.close()

    if not records and args.seed_dummy:
        records = list(DUMMY_DPO_TRIPLES)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(f"Exported {len(records)} DPO preference pairs -> {args.output}")


if __name__ == "__main__":
    main()
