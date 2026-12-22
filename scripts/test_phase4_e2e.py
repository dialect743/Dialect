"""End-to-end Phase 4 verification script (direct pipeline or live FastAPI server)."""

import argparse
import json
import math
import struct
import sys
import time
import urllib.request
import uuid
import wave
from pathlib import Path

import numpy as np
import soundfile as sf

BASE_DIR = Path(__file__).resolve().parent.parent
BACKEND_DIR = BASE_DIR / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))


def _get_sample_wav() -> Path:
    audio_dir = BASE_DIR / "dataset" / "audio"
    wavs = sorted(audio_dir.glob("*.wav"))
    if wavs:
        return wavs[0]

    tmp_dir = BASE_DIR / "storage" / "tmp_test"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    tmp_wav = tmp_dir / "synthetic_e2e_test.wav"
    sr = 16000
    dur = 2.0
    with wave.open(str(tmp_wav), "w") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        frames = bytearray()
        for i in range(int(sr * dur)):
            val = int(9000 * math.sin(2.0 * math.pi * 440.0 * (i / sr)))
            frames.extend(struct.pack("<h", val))
        wf.writeframes(bytes(frames))
    return tmp_wav


def run_direct(sample_wav: Path) -> None:
    from app.pipeline import (
        stage1_audio,
        stage2_lid,
        stage3_asr,
        stage4_normalize,
        stage5_tts,
    )

    job_id = f"e2e_{uuid.uuid4().hex[:8]}"
    print(f"[Direct Mode] Sample WAV: {sample_wav}")

    t1 = time.perf_counter()
    s1 = stage1_audio.run(sample_wav, job_id)
    print(f"Stage 1 ({(time.perf_counter()-t1)*1000:.1f}ms):", s1)

    t2 = time.perf_counter()
    s2 = stage2_lid.run(s1)
    print(f"Stage 2 ({(time.perf_counter()-t2)*1000:.1f}ms):", s2)

    t3 = time.perf_counter()
    s3 = stage3_asr.run(s1, s2)
    print(f"Stage 3 ({(time.perf_counter()-t3)*1000:.1f}ms):", s3)

    t4 = time.perf_counter()
    s4 = stage4_normalize.run(s3["verbatim_text"], route_id=s2["route_id"])
    print(f"Stage 4 ({(time.perf_counter()-t4)*1000:.1f}ms):", s4)

    t5 = time.perf_counter()
    s5 = stage5_tts.run(s4["standard_text"], job_id=job_id, route_id=s2["route_id"])
    print(f"Stage 5 ({(time.perf_counter()-t5)*1000:.1f}ms):", s5)

    tts_path = Path(s5["tts_audio_path"])
    assert tts_path.exists(), f"Missing TTS WAV: {tts_path}"
    data, sr = sf.read(str(tts_path), dtype="float32")
    assert data.size > 0, "Empty TTS WAV!"
    rms = float(np.sqrt(np.mean(np.square(data))))
    print(f"Verified TTS WAV: sr={sr} Hz, duration={len(data)/sr:.2f}s, rms={rms:.5f}")


def run_api(sample_wav: Path, api_url: str) -> None:
    base = api_url.rstrip("/")
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    for ep in ("/api/health", "/api/system/info"):
        with opener.open(f"{base}{ep}") as r:
            print(ep, "->", r.read().decode())

    wav_bytes = sample_wav.read_bytes()
    boundary = uuid.uuid4().hex
    header = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="file"; filename="{sample_wav.name}"\r\n'
        "Content-Type: audio/wav\r\n\r\n"
    ).encode()
    body = header + wav_bytes + f"\r\n--{boundary}--\r\n".encode()

    req = urllib.request.Request(
        f"{base}/api/process",
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        method="POST",
    )
    with opener.open(req) as r:
        proc = json.loads(r.read().decode())
    job_id = proc["job_id"]
    print("Enqueued job:", proc)

    status_data = {}
    for _ in range(120):
        time.sleep(1.0)
        with opener.open(f"{base}/api/status/{job_id}") as r:
            status_data = json.loads(r.read().decode())
        print(f"Poll: {status_data['status']} ({status_data.get('progress_pct')}%) - {status_data.get('current_stage_label')}")
        if status_data["status"] in ("completed", "failed"):
            break

    assert status_data.get("status") == "completed", status_data
    with opener.open(f"{base}/api/audio/{job_id}/tts") as r:
        assert r.status == 200
        tts_bytes = r.read()
    print(f"TTS Audio HTTP 200 OK ({len(tts_bytes)} bytes)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 4 end-to-end verification.")
    parser.add_argument("--api-url", type=str, default=None, help="Optional FastAPI URL (e.g. http://localhost:8000)")
    args = parser.parse_args()

    sample_wav = _get_sample_wav()
    if args.api_url:
        run_api(sample_wav, args.api_url)
    else:
        run_direct(sample_wav)


if __name__ == "__main__":
    main()
