"""Tests for Stage 4 DPO export filtering and UTF-8 JSONL validity."""

import json
import sqlite3
import subprocess
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent


def test_export_dpo_dataset_filters_empty_and_identical(tmp_path):
    db_path = tmp_path / "test_dpo.db"
    out_jsonl = tmp_path / "dpo_pairs.jsonl"

    conn = sqlite3.connect(str(db_path))
    conn.execute(
        "CREATE TABLE feedback_pairs (id INTEGER PRIMARY KEY, job_id TEXT, verbatim_input TEXT, chosen_standard TEXT, rejected_standard TEXT)"
    )
    conn.executemany(
        "INSERT INTO feedback_pairs (job_id, verbatim_input, chosen_standard, rejected_standard) VALUES (?, ?, ?, ?)",
        [
            ("1", "ഇയ്യ് എവടാ പോണ്?", "നീ എവിടെയാണ് പോകുന്നത്?", "നീ എവിടെ പോണ്?"),
            ("2", "എന്തൂട്ടാ ഗഡീ?", "എന്താണ് സുഹൃത്തേ?", "എന്താണ് സുഹൃത്തേ?"),  # identical -> filtered
            ("3", "", "valid", "other"),  # empty -> filtered
        ],
    )
    conn.commit()
    conn.close()

    proc = subprocess.run(
        [
            sys.executable,
            str(BASE_DIR / "scripts" / "export_dpo_dataset.py"),
            "--db",
            str(db_path),
            "--output",
            str(out_jsonl),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Exported 1 DPO preference pairs" in proc.stdout
    lines = out_jsonl.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    obj = json.loads(lines[0])
    assert obj["prompt"] == "ഇയ്യ് എവടാ പോണ്?"
