"""Stage 1: Real Front-End Audio Conditioning & Speech Segmentation.

Implements:
- Format conversion to 16 kHz mono PCM WAV via ffmpeg subprocess (with soundfile/scipy fallback)
- RMS loudness normalization (-20 dBFS target) with peak clipping protection (-1 dBFS)
- Silero VAD v5 (ONNX) with 512-sample frame windows and threshold > 0.55
- Synthetic Overlap Stitching (SOS) with 200 ms Hann-window crossfading
- >20s chunking with 200 ms overlap and safe fallback on silent/synthetic clips
"""

import math
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly

from app.config import settings

TARGET_SAMPLE_RATE = 16000
VAD_WINDOW_SAMPLES = 512  # ~32 ms at 16 kHz (Silero VAD v5 requirement)
MAX_CHUNK_SECONDS = 20.0

_VAD_MODEL = None


def _get_vad_model():
    """Load and cache Silero VAD v5 ONNX model as a singleton."""
    global _VAD_MODEL
    if _VAD_MODEL is None:
        from silero_vad import load_silero_vad

        _VAD_MODEL = load_silero_vad(onnx=True)
    return _VAD_MODEL


def load_audio_16k_mono(input_path: str | Path) -> np.ndarray:
    """Convert any supported audio file to 16 kHz mono float32 numpy array.

    Uses ffmpeg subprocess first; falls back to soundfile + scipy.signal.resample_poly
    if ffmpeg is unavailable.
    """
    src = Path(input_path)
    if not src.exists():
        raise FileNotFoundError(f"Input audio file not found: {src}")

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp_wav = Path(tmp.name)

    try:
        cmd = [
            "ffmpeg",
            "-y",
            "-i",
            str(src),
            "-ac",
            "1",
            "-ar",
            str(TARGET_SAMPLE_RATE),
            "-acodec",
            "pcm_s16le",
            "-f",
            "wav",
            str(tmp_wav),
        ]
        try:
            proc = subprocess.run(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                check=False,
            )
            if proc.returncode == 0 and tmp_wav.exists() and tmp_wav.stat().st_size > 44:
                audio, sr = sf.read(str(tmp_wav), dtype="float32")
                if audio.ndim > 1:
                    audio = np.mean(audio, axis=1)
                if sr != TARGET_SAMPLE_RATE:
                    gcd = math.gcd(sr, TARGET_SAMPLE_RATE)
                    audio = resample_poly(
                        audio, TARGET_SAMPLE_RATE // gcd, sr // gcd
                    ).astype(np.float32)
                return audio.astype(np.float32)
        except FileNotFoundError:
            pass

        # Fallback if ffmpeg is missing
        audio, sr = sf.read(str(src), dtype="float32")
        if audio.ndim > 1:
            audio = np.mean(audio, axis=1)
        if sr != TARGET_SAMPLE_RATE:
            gcd = math.gcd(sr, TARGET_SAMPLE_RATE)
            audio = resample_poly(
                audio, TARGET_SAMPLE_RATE // gcd, sr // gcd
            ).astype(np.float32)
        return audio.astype(np.float32)
    finally:
        if tmp_wav.exists():
            tmp_wav.unlink(missing_ok=True)


def normalize_rms_dbfs(
    audio: np.ndarray,
    target_dbfs: float = -20.0,
    peak_limit_dbfs: float = -1.0,
) -> np.ndarray:
    """Normalize audio RMS to target_dbfs with peak clipping protection."""
    if audio.size == 0:
        return audio

    rms = float(np.sqrt(np.mean(np.square(audio, dtype=np.float64))))
    if rms > 1e-8:
        target_rms = 10.0 ** (target_dbfs / 20.0)
        audio = audio * (target_rms / rms)

    peak_limit = 10.0 ** (peak_limit_dbfs / 20.0)
    peak = float(np.max(np.abs(audio)))
    if peak > peak_limit and peak > 0.0:
        audio = audio * (peak_limit / peak)

    return audio.astype(np.float32)


def _hann_crossfade_pair(seg_a: np.ndarray, seg_b: np.ndarray, overlap_samples: int) -> np.ndarray:
    """Crossfade the tail of seg_a with the head of seg_b using a symmetric Hann window."""
    ov = min(overlap_samples, len(seg_a) // 2, len(seg_b) // 2)
    if ov <= 1:
        return np.concatenate([seg_a, seg_b])

    hann = np.hanning(2 * ov).astype(np.float32)
    fade_in = hann[:ov]
    fade_out = hann[ov:]

    blended = seg_a[-ov:] * fade_out + seg_b[:ov] * fade_in
    return np.concatenate([seg_a[:-ov], blended, seg_b[ov:]])


def _synthetic_overlap_stitch(
    audio: np.ndarray,
    timestamps: list[dict[str, int]],
    sample_rate: int = TARGET_SAMPLE_RATE,
    overlap_ms: int = 200,
) -> tuple[np.ndarray, int]:
    """Expand VAD segments by 200 ms padding and stitch with Hann crossfading."""
    total_len = len(audio)
    pad_samples = int((overlap_ms / 1000.0) * sample_rate)

    expanded: list[tuple[int, int]] = []
    for ts in timestamps:
        s = max(0, int(ts["start"]) - pad_samples)
        e = min(total_len, int(ts["end"]) + pad_samples)
        if e > s:
            if expanded and s <= expanded[-1][1]:
                prev_s, prev_e = expanded[-1]
                expanded[-1] = (prev_s, max(prev_e, e))
            else:
                expanded.append((s, e))

    if not expanded:
        return audio, 0

    stitched = audio[expanded[0][0] : expanded[0][1]]
    for s, e in expanded[1:]:
        next_seg = audio[s:e]
        stitched = _hann_crossfade_pair(stitched, next_seg, pad_samples)

    return stitched.astype(np.float32), len(expanded)


def _slice_long_audio(
    audio: np.ndarray,
    chunks_dir: Path,
    stem: str,
    sample_rate: int = TARGET_SAMPLE_RATE,
    max_seconds: float = MAX_CHUNK_SECONDS,
    overlap_ms: int = 200,
) -> list[str]:
    """Slice audio longer than max_seconds into overlapping chunks."""
    max_samples = int(max_seconds * sample_rate)
    if len(audio) <= max_samples:
        return []

    chunks_dir.mkdir(parents=True, exist_ok=True)
    overlap_samples = int((overlap_ms / 1000.0) * sample_rate)
    step = max(1, max_samples - overlap_samples)

    chunk_paths: list[str] = []
    idx = 0
    start = 0
    while start < len(audio):
        end = min(len(audio), start + max_samples)
        chunk = audio[start:end]
        chunk_path = chunks_dir / f"{stem}_chunk_{idx:03d}.wav"
        sf.write(str(chunk_path), chunk, sample_rate, subtype="PCM_16")
        chunk_paths.append(str(chunk_path))
        if end >= len(audio):
            break
        start += step
        idx += 1

    return chunk_paths


def run(
    audio_path: str | Path,
    job_id: str,
    output_dir: Path | None = None,
    vad_threshold: float | None = None,
    overlap_ms: int | None = None,
) -> dict[str, Any]:
    """Run Stage 1 audio conditioning on an input audio file.

    Returns:
        Structured dictionary with conditioned_audio_path, chunk_paths, sample_rate,
        original_duration_sec, conditioned_duration_sec, num_segments,
        vad_threshold, overlap_ms, and vad_fallback.
    """
    threshold = float(
        vad_threshold if vad_threshold is not None else settings.VAD_THRESHOLD
    )
    ov_ms = int(overlap_ms if overlap_ms is not None else settings.OVERLAP_MS)
    dest_dir = output_dir or settings.CONDITIONED_DIR
    dest_dir.mkdir(parents=True, exist_ok=True)

    # 1. Convert & resample to 16 kHz mono float32
    audio = load_audio_16k_mono(audio_path)
    original_duration_sec = round(len(audio) / TARGET_SAMPLE_RATE, 3)

    # 2. Normalize RMS to -20 dBFS with -1 dBFS peak protection
    audio = normalize_rms_dbfs(audio, target_dbfs=-20.0, peak_limit_dbfs=-1.0)

    # 3. Silero VAD v5 (ONNX) with 512-sample frame windows & p_speech > 0.55
    from silero_vad import get_speech_timestamps

    vad_model = _get_vad_model()
    audio_tensor = torch.from_numpy(audio)
    timestamps = get_speech_timestamps(
        audio_tensor,
        vad_model,
        sampling_rate=TARGET_SAMPLE_RATE,
        threshold=threshold,
        window_size_samples=VAD_WINDOW_SAMPLES,
        return_seconds=False,
    )

    # 4. Synthetic Overlap Stitching (SOS) or safe fallback
    if not timestamps:
        conditioned = audio
        num_segments = 0
        vad_fallback = True
    else:
        conditioned, num_segments = _synthetic_overlap_stitch(
            audio,
            timestamps,
            sample_rate=TARGET_SAMPLE_RATE,
            overlap_ms=ov_ms,
        )
        vad_fallback = False

    conditioned_duration_sec = round(len(conditioned) / TARGET_SAMPLE_RATE, 3)

    # 5. Save conditioned WAV and optional >20s overlapping chunks
    conditioned_path = dest_dir / f"{job_id}.wav"
    sf.write(str(conditioned_path), conditioned, TARGET_SAMPLE_RATE, subtype="PCM_16")

    chunks_dir = dest_dir / f"{job_id}_chunks"
    chunk_paths = _slice_long_audio(
        conditioned,
        chunks_dir=chunks_dir,
        stem=job_id,
        sample_rate=TARGET_SAMPLE_RATE,
        max_seconds=MAX_CHUNK_SECONDS,
        overlap_ms=ov_ms,
    )

    return {
        "conditioned_audio_path": str(conditioned_path),
        "chunk_paths": chunk_paths,
        "sample_rate": TARGET_SAMPLE_RATE,
        "original_duration_sec": original_duration_sec,
        "conditioned_duration_sec": conditioned_duration_sec,
        "num_segments": num_segments,
        "vad_threshold": threshold,
        "overlap_ms": ov_ms,
        "vad_fallback": vad_fallback,
    }
