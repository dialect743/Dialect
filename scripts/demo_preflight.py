"""One-command Demo Preflight readiness audit for Malayalam Dialect System."""

import argparse
import json
import shutil
import sqlite3
import sys
import urllib.request
from pathlib import Path

import torch

BASE_DIR = Path(__file__).resolve().parent.parent
BACKEND_DIR = BASE_DIR / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.config import settings  # noqa: E402


def _check_hf_cached(model_id: str) -> bool:
    hub_dir = Path.home() / ".cache" / "huggingface" / "hub"
    slug = "models--" + model_id.replace("/", "--")
    return (hub_dir / slug).exists()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run pre-demo system readiness checks.")
    parser.add_argument("--check-api", type=str, default=None, help="Optional API URL e.g. http://localhost:8000")
    args = parser.parse_args()

    print("=== Malayalam Dialect System — Demo Preflight ===")
    print(f"[PASS] Python: {sys.version.split()[0]}")
    print(f"[{'PASS' if shutil.which('ffmpeg') else 'FAIL'}] ffmpeg binary")
    free_gb = shutil.disk_usage(BASE_DIR).free / (1024**3)
    print(f"[{'PASS' if free_gb > 2.0 else 'WARN'}] Disk free: {free_gb:.1f} GB")

    if torch.cuda.is_available():
        free_b, total_b = torch.cuda.mem_get_info()
        print(
            f"[PASS] CUDA: {torch.cuda.get_device_name(0)} "
            f"({free_b / (1024**2):.0f}/{total_b / (1024**2):.0f} MB free)"
        )
    else:
        print("[WARN] CUDA not available — running on CPU")

    db_path = BACKEND_DIR / "dialect_system.db"
    if db_path.exists():
        conn = sqlite3.connect(str(db_path))
        try:
            cols = {r[1] for r in conn.execute("PRAGMA table_info(processing_jobs)").fetchall()}
            fb_count = conn.execute("SELECT COUNT(*) FROM feedback_pairs").fetchone()[0]
            print(f"[PASS] SQLite DB: {len(cols)} columns in processing_jobs, {fb_count} FeedbackPair(s)")
        finally:
            conn.close()
    else:
        print("[WARN] SQLite DB not created yet (will auto-create on first backend start)")

    print(f"[{'PASS' if settings.LID_CHECKPOINT_PATH.exists() else 'WARN'}] Stage 2 LID: {settings.LID_CHECKPOINT_PATH}")
    for label, folder in (
        ("default", settings.MODEL_REPO_DIR / "lora_adapters"),
        ("small_v2", settings.LORA_ADAPTERS_SMALL_DIR),
        ("turbo", settings.LORA_ADAPTERS_TURBO_DIR),
    ):
        found = [d for d in ("malabar", "thrissur", "travancore") if (folder / f"lora_{d}.safetensors").exists()]
        print(f"[{'PASS' if found else 'WARN'}] Stage 3 LoRA ({label}): {len(found)}/3 adapters {found}")

    print(
        f"[{'PASS' if (settings.NORM_SFT_DIR / 'config.json').exists() else 'WARN'}] Stage 4 SFT | "
        f"[{'PASS' if (settings.NORM_DPO_DIR / 'config.json').exists() else 'WARN'}] Stage 4 DPO"
    )
    print(f"[PASS] Stage 5 TTS: engine={settings.TTS_ENGINE}, model={settings.TTS_MODEL_ID}")

    print("\n--- Cached Hugging Face Backbones ---")
    for mid in (
        "microsoft/wavlm-base-plus",
        "sajilck/whisper-small-malayalam-v2",
        "openai/whisper-large-v3-turbo",
        "ai4bharat/IndicBARTSS",
        "facebook/mms-tts-mal",
    ):
        print(f"  [{'CACHED' if _check_hf_cached(mid) else 'NOT CACHED'}] {mid}")

    if args.check_api:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        for ep in ("/api/health", "/api/system/info"):
            try:
                with opener.open(f"{args.check_api.rstrip('/')}{ep}") as r:
                    print(f"[PASS] API {ep}: HTTP {r.status}")
            except Exception as exc:
                print(f"[FAIL] API {ep}: {exc}")

    print("\n--- Recommended Launch Commands ---")
    print("Backend (d:\\Dialect\\backend):")
    print("  .\\.venv\\Scripts\\python.exe -m uvicorn app.main:app --reload --reload-dir app --port 8000")
    print("Frontend (d:\\Dialect\\frontend):")
    print("  npm run dev")


if __name__ == "__main__":
    main()
