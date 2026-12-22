"""Tests for Stage 5 Malayalam TTS chunking, mock WAV validity, and empty fallback."""

import sys
from pathlib import Path

import soundfile as sf

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR / "backend"))

from app.config import settings  # noqa: E402
from app.pipeline import stage5_tts  # noqa: E402


def test_tts_sentence_chunker():
    text = "നീ എവിടെയാണ് പോകുന്നത്? " + ("ഇത് ഒരു നീണ്ട മലയാളം വാക്യമാണ്. " * 10)
    chunks = stage5_tts._split_tts_chunks(text, max_chars=200)
    assert len(chunks) >= 2
    assert all(len(c) <= 200 for c in chunks)


def test_tts_mock_mode_produces_valid_pcm16_wav():
    prev_mode = settings.TTS_MODE
    try:
        settings.TTS_MODE = "mock"
        res = stage5_tts.run("നീ എവിടെയാണ് പോകുന്നത്?", job_id="pytest_tts_mock", route_id="malabar")
        wav_path = Path(res["tts_audio_path"])
        assert wav_path.exists()
        info = sf.info(str(wav_path))
        assert info.samplerate == 16000
        assert info.frames > 0
        assert info.subtype == "PCM_16"
    finally:
        settings.TTS_MODE = prev_mode


def test_tts_empty_text_writes_silence_fallback():
    prev_mode = settings.TTS_MODE
    try:
        settings.TTS_MODE = "real"
        res = stage5_tts.run("   ", job_id="pytest_tts_empty")
        assert res["tts_fallback_used"] is True
        wav_path = Path(res["tts_audio_path"])
        assert wav_path.exists()
        info = sf.info(str(wav_path))
        assert info.frames > 0
    finally:
        settings.TTS_MODE = prev_mode
