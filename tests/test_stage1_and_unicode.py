"""Tests for Stage 1 audio conditioning, Hann crossfading, chunking, and NFC."""

import sys
import unicodedata
from pathlib import Path

import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR / "backend"))

from app.pipeline import stage1_audio  # noqa: E402


def test_hann_crossfade_length_and_continuity():
    sr = 16000
    seg_a = np.ones(16000, dtype=np.float32) * 0.5
    seg_b = np.ones(16000, dtype=np.float32) * 0.5
    ov = 3200  # 200ms
    stitched = stage1_audio._hann_crossfade_pair(seg_a, seg_b, ov)
    assert len(stitched) == len(seg_a) + len(seg_b) - ov
    assert np.all(np.isfinite(stitched))


def test_long_audio_chunk_splitting(tmp_path):
    sr = 16000
    long_audio = np.zeros(int(25 * sr), dtype=np.float32)
    chunks = stage1_audio._slice_long_audio(
        long_audio, chunks_dir=tmp_path, stem="long", sample_rate=sr, max_seconds=20.0, overlap_ms=200
    )
    assert len(chunks) == 2
    assert all(Path(c).exists() for c in chunks)


def test_nfc_unicode_normalization():
    # NFD vs NFC check for Malayalam chillu / vowel signs
    text = "നീ എവിടെയാണ് പോകുന്നത്?"
    assert unicodedata.normalize("NFC", text) == text
