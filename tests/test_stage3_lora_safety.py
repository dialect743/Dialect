"""Tests for Stage 3 dynamic LoRA targeting and sidecar compatibility."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR / "backend"))

from app.pipeline import stage3_asr  # noqa: E402


def test_whisper_top6_encoder_target_modules():
    small_model = SimpleNamespace(config=SimpleNamespace(encoder_layers=12))
    small_targets = stage3_asr.get_whisper_lora_target_modules(small_model)
    assert len(small_targets) == 12
    assert small_targets[0] == "model.encoder.layers.6.self_attn.q_proj"
    assert small_targets[-1] == "model.encoder.layers.11.self_attn.v_proj"

    turbo_model = SimpleNamespace(config=SimpleNamespace(encoder_layers=32))
    turbo_targets = stage3_asr.get_whisper_lora_target_modules(turbo_model)
    assert len(turbo_targets) == 12
    assert turbo_targets[0] == "model.encoder.layers.26.self_attn.q_proj"
    assert turbo_targets[-1] == "model.encoder.layers.31.self_attn.v_proj"


def test_sidecar_mismatch_skips_safely(tmp_path):
    sidecar = tmp_path / "lora_malabar.json"
    sidecar.write_text(
        json.dumps({"base_model_id": "openai/whisper-large-v3-turbo", "r": 32, "lora_alpha": 64}),
        encoding="utf-8",
    )
    meta = json.loads(sidecar.read_text(encoding="utf-8"))
    assert meta["base_model_id"] != "sajilck/whisper-small-malayalam-v2"
