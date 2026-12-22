"""Stage 5: Standard Malayalam Text-to-Speech (TTS).

Implements:
- Primary engine ('mms_vits'): Hugging Face `facebook/mms-tts-mal` (VitsModel + AutoTokenizer)
  in float32 for clean waveform stability (with automatic CPU fallback on CUDA OOM)
- Pluggable local Indic-TTS hook ('indic_tts_local') checking model_repository/tts/
  for loader.py exposing `synthesize(text) -> (np.ndarray, int)`
- Malayalam NFC normalization, sentence/200-char chunking, np.nan_to_num sanitization,
  10 ms linear fade-in/out, 180 ms inter-chunk silence, peak normalization to 0.90
- Saves PCM_16 WAV to storage/outputs/{job_id}_tts.wav
- Graceful fallback to playable mock/silent WAV if offline or text is empty
"""

import gc
import importlib.util
import logging
import math
import re
import struct
import time
import unicodedata
import wave
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch

from app.config import CONFIG_LOCK, settings

logger = logging.getLogger(__name__)

DEFAULT_SAMPLE_RATE = 16000
MAX_TTS_CHARS = 200
CHUNK_SILENCE_MS = 180
CHUNK_FADE_MS = 10

DIALECT_TONE_HZ: dict[str, float] = {
    "malabar": 440.0,
    "thrissur": 523.25,
    "travancore": 587.33,
}

_TTS_SINGLETON: dict[str, Any] = {}


def _resolve_device(device_pref: str) -> torch.device:
    pref = (device_pref or "auto").lower()
    if pref == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    if pref == "cpu":
        return torch.device("cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def unload_tts_model() -> None:
    """Release cached TTS model and tokenizer from memory/VRAM."""
    with CONFIG_LOCK:
        _TTS_SINGLETON.clear()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _load_mms_vits_bundle() -> dict[str, Any]:
    """Load and cache VitsModel + AutoTokenizer singleton in float32."""
    model_id = settings.TTS_MODEL_ID
    device = _resolve_device(settings.TTS_DEVICE)
    cache_key = f"{model_id}::{device.type}"

    if _TTS_SINGLETON.get("cache_key") == cache_key:
        return _TTS_SINGLETON

    from transformers import AutoTokenizer, VitsModel

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    try:
        model = VitsModel.from_pretrained(model_id, dtype=torch.float32).to(device)
    except torch.OutOfMemoryError:
        if settings.LOW_VRAM_MODE and device.type == "cuda":
            logger.warning("CUDA OOM loading VitsModel; falling back to CPU.")
            torch.cuda.empty_cache()
            device = torch.device("cpu")
            model = VitsModel.from_pretrained(model_id, dtype=torch.float32).to(device)
        else:
            raise

    model.eval()
    for p in model.parameters():
        p.requires_grad = False

    sample_rate = int(getattr(model.config, "sampling_rate", DEFAULT_SAMPLE_RATE))

    _TTS_SINGLETON.clear()
    _TTS_SINGLETON.update(
        {
            "cache_key": cache_key,
            "model_id": model_id,
            "tokenizer": tokenizer,
            "model": model,
            "device": device,
            "sample_rate": sample_rate,
        }
    )
    return _TTS_SINGLETON


def _preprocess_malayalam_text(text: str) -> str:
    """Normalize Unicode NFC and strip control characters."""
    cleaned = unicodedata.normalize("NFC", text or "")
    cleaned = "".join(ch for ch in cleaned if ch == "\n" or ord(ch) >= 32)
    cleaned = re.sub(r"[ \t]+", " ", cleaned).strip()
    return cleaned


def _split_tts_chunks(text: str, max_chars: int = MAX_TTS_CHARS) -> list[str]:
    """Split text on sentence boundaries and cap each chunk near max_chars."""
    sentences = [s.strip() for s in re.split(r"[.?!।\n]+", text) if s.strip()]
    chunks: list[str] = []

    for sent in sentences:
        if len(sent) <= max_chars:
            chunks.append(sent)
            continue
        words = sent.split()
        buf: list[str] = []
        buf_len = 0
        for w in words:
            add_len = len(w) + (1 if buf else 0)
            if buf and buf_len + add_len > max_chars:
                chunks.append(" ".join(buf))
                buf = [w]
                buf_len = len(w)
            else:
                buf.append(w)
                buf_len += add_len
        if buf:
            chunks.append(" ".join(buf))

    return chunks


def _apply_fade(wav: np.ndarray, sample_rate: int, fade_ms: int = CHUNK_FADE_MS) -> np.ndarray:
    """Apply a 10 ms linear fade-in and fade-out to prevent boundary clicks."""
    fade_samples = min(int((fade_ms / 1000.0) * sample_rate), len(wav) // 2)
    if fade_samples <= 1:
        return wav
    out = wav.copy()
    ramp = np.linspace(0.0, 1.0, fade_samples, dtype=np.float32)
    out[:fade_samples] *= ramp
    out[-fade_samples:] *= ramp[::-1]
    return out


def _stitch_chunks(chunks_wav: list[np.ndarray], sample_rate: int) -> np.ndarray:
    """Sanitize, fade, and stitch audio chunks with 180 ms silence."""
    silence = np.zeros(int((CHUNK_SILENCE_MS / 1000.0) * sample_rate), dtype=np.float32)
    parts: list[np.ndarray] = []

    for idx, chunk in enumerate(chunks_wav):
        clean = np.nan_to_num(chunk, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        if clean.ndim > 1:
            clean = np.mean(clean, axis=0)
        clean = _apply_fade(clean, sample_rate)
        if idx > 0:
            parts.append(silence)
        parts.append(clean)

    stitched = np.concatenate(parts) if parts else np.zeros(int(0.5 * sample_rate), dtype=np.float32)
    peak = float(np.max(np.abs(stitched))) if stitched.size else 0.0
    if peak > 1e-4:
        stitched = stitched * (0.90 / peak)
    return stitched.astype(np.float32)


def _write_silent_wav(output_path: Path, sample_rate: int = DEFAULT_SAMPLE_RATE, duration_sec: float = 0.5) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    silence = np.zeros(int(sample_rate * duration_sec), dtype=np.float32)
    sf.write(str(output_path), silence, sample_rate, subtype="PCM_16")


def _write_mock_wav(output_path: Path, route_id: str = "malabar") -> tuple[int, float]:
    """Generate a playable 16 kHz mono chime WAV as mock/fallback audio."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sample_rate = DEFAULT_SAMPLE_RATE
    duration_sec = 1.6
    num_samples = int(sample_rate * duration_sec)
    base_freq = DIALECT_TONE_HZ.get(route_id, 440.0)
    amplitude = 10000

    with wave.open(str(output_path), "w") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        frames = bytearray()
        for i in range(num_samples):
            t = i / sample_rate
            env = 1.0
            if t < 0.08:
                envelope = t / 0.08
            elif t > duration_sec - 0.15:
                envelope = max(0.0, (duration_sec - t) / 0.15)
            else:
                envelope = env
            freq = base_freq if t < 0.75 else base_freq * 1.25
            sample_val = int(
                amplitude
                * envelope
                * (
                    0.75 * math.sin(2.0 * math.pi * freq * t)
                    + 0.25 * math.sin(2.0 * math.pi * (freq * 1.5) * t)
                )
            )
            frames.extend(struct.pack("<h", sample_val))
        wav_file.writeframes(bytes(frames))

    return sample_rate, duration_sec


def synthesize_speech(
    standard_text: str,
    job_id: str,
    route_id: str = "malabar",
) -> Path:
    """Backward-compatible wrapper returning Path to synthesized WAV."""
    res = run(standard_text=standard_text, job_id=job_id, route_id=route_id)
    return Path(res["tts_audio_path"])


def _try_local_indic_tts(text: str) -> tuple[np.ndarray, int] | None:
    """Attempt local Indic-TTS synthesis via model_repository/tts/loader.py."""
    loader_path = settings.TTS_LOCAL_DIR / "loader.py"
    if not loader_path.exists():
        logger.warning(
            "indic_tts_local selected, but '%s' not found; falling back to mms_vits.",
            loader_path,
        )
        return None
    try:
        spec = importlib.util.spec_from_file_location("local_indic_tts_loader", loader_path)
        if spec is None or spec.loader is None:
            return None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        wav, sr = mod.synthesize(text)
        return np.asarray(wav, dtype=np.float32), int(sr)
    except Exception as exc:
        logger.warning("Local Indic-TTS loader failed (%s); falling back to mms_vits.", exc)
        return None


def run(
    standard_text: str,
    job_id: str,
    route_id: str = "malabar",
) -> dict[str, Any]:
    """Synthesize Standard Literary Malayalam speech to storage/outputs/{job_id}_tts.wav."""
    t0 = time.perf_counter()
    settings.OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    output_path = settings.OUTPUTS_DIR / f"{job_id}_tts.wav"

    tts_mode = settings.TTS_MODE.lower()
    tts_engine = settings.TTS_ENGINE.lower()
    clean_text = _preprocess_malayalam_text(standard_text)

    if tts_mode == "mock" or tts_engine == "mock":
        sr, dur = _write_mock_wav(output_path, route_id=route_id)
        return {
            "tts_audio_path": str(output_path),
            "tts_model_used": "mock_chime",
            "tts_engine_used": "mock",
            "tts_sample_rate": sr,
            "tts_duration_sec": dur,
            "tts_fallback_used": False,
            "tts_error": None,
            "inference_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    if not clean_text:
        logger.warning("Stage 5 received empty standard_text for job '%s'; writing 0.5s silence.", job_id)
        _write_silent_wav(output_path, DEFAULT_SAMPLE_RATE, 0.5)
        return {
            "tts_audio_path": str(output_path),
            "tts_model_used": settings.TTS_MODEL_ID,
            "tts_engine_used": tts_engine,
            "tts_sample_rate": DEFAULT_SAMPLE_RATE,
            "tts_duration_sec": 0.5,
            "tts_fallback_used": True,
            "tts_error": "Empty text input",
            "inference_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    fallback_used = False
    active_engine = tts_engine
    active_model = settings.TTS_MODEL_ID

    if tts_engine == "indic_tts_local":
        local_res = _try_local_indic_tts(clean_text)
        if local_res is not None:
            wav, sr = local_res
            stitched = _stitch_chunks([wav], sr)
            sf.write(str(output_path), stitched, sr, subtype="PCM_16")
            return {
                "tts_audio_path": str(output_path),
                "tts_model_used": str(settings.TTS_LOCAL_DIR),
                "tts_engine_used": "indic_tts_local",
                "tts_sample_rate": sr,
                "tts_duration_sec": round(len(stitched) / sr, 3),
                "tts_fallback_used": False,
                "tts_error": None,
                "inference_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }
        fallback_used = True
        active_engine = "mms_vits"

    try:
        bundle = _load_mms_vits_bundle()
        tokenizer = bundle["tokenizer"]
        model = bundle["model"]
        device = bundle["device"]
        sr = bundle["sample_rate"]

        chunks = _split_tts_chunks(clean_text, max_chars=MAX_TTS_CHARS)
        wav_parts: list[np.ndarray] = []

        for chunk in chunks:
            inputs = tokenizer(chunk, return_tensors="pt")
            inputs = {k: v.to(device) for k, v in inputs.items()}
            with torch.no_grad():
                waveform = model(**inputs).waveform
            wav_parts.append(waveform.squeeze().detach().cpu().numpy())

        stitched = _stitch_chunks(wav_parts, sr)
        sf.write(str(output_path), stitched, sr, subtype="PCM_16")
        duration_sec = round(len(stitched) / sr, 3)

        return {
            "tts_audio_path": str(output_path),
            "tts_model_used": active_model,
            "tts_engine_used": active_engine,
            "tts_sample_rate": sr,
            "tts_duration_sec": duration_sec,
            "tts_fallback_used": fallback_used,
            "tts_error": None,
            "inference_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }
    except Exception as exc:
        logger.warning("Stage 5 TTS failed (%s); falling back to mock WAV.", exc)
        sr, dur = _write_mock_wav(output_path, route_id=route_id)
        return {
            "tts_audio_path": str(output_path),
            "tts_model_used": active_model,
            "tts_engine_used": "mock",
            "tts_sample_rate": sr,
            "tts_duration_sec": dur,
            "tts_fallback_used": True,
            "tts_error": str(exc),
            "inference_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }
