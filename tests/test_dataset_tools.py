"""Tests for dataset validation and zip-slip protection in import_trained_weights."""

import sys
import zipfile
from pathlib import Path

import pytest

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR / "scripts"))

from import_trained_weights import safe_extract_zip  # noqa: E402
from validate_dataset import validate_dataset  # noqa: E402


def test_validate_dataset_catches_errors(tmp_path):
    csv_path = tmp_path / "bad.csv"
    csv_path.write_text(
        "audio_path,speaker_id,dialect,verbatim_text,standard_text\n"
        "missing.wav,spk1,invalid_dialect,,std\n",
        encoding="utf-8",
    )
    rep = validate_dataset(csv_path, tmp_path)
    assert rep["valid"] is False
    assert any("invalid dialect" in e for e in rep["critical_errors"])
    assert any("empty verbatim_text" in e for e in rep["critical_errors"])
    assert any("audio file not found" in e for e in rep["critical_errors"])


def test_safe_extract_zip_blocks_zip_slip(tmp_path):
    evil_zip = tmp_path / "evil.zip"
    with zipfile.ZipFile(evil_zip, "w") as zf:
        zf.writestr("../../outside.txt", "pwned")

    extract_dir = tmp_path / "extract"
    extract_dir.mkdir()
    with pytest.raises(ValueError, match="zip-slip"):
        safe_extract_zip(evil_zip, extract_dir)
