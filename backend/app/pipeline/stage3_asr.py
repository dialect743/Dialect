"""Stage 3: Dialect-Routed LoRA Automatic Speech Recognition (ASR).

Implements:
- Frozen Whisper backbone singleton (default: sajilck/whisper-small-malayalam-v2)
- Dynamic PEFT LoRA adapter hot-swapping (lora_malabar/thrissur/travancore.safetensors)
  targeting q_proj and v_proj of the top 6 encoder transformer blocks (r=32, alpha=64)
- Sidecar JSON compatibility check (base_model_id) and low-confidence fallback
- 14-second sub-slicing with 200 ms overlap to stay safely below Whisper's 448-token cap
- NFC Unicode normalization and ASR_MODE=real|mock toggle
"""

import gc
import json
import logging
import time
import unicodedata
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch

from app.config import CONFIG_LOCK, settings

logger = logging.getLogger(__name__)

SAMPLE_RATE = 16000
MAX_WHISPER_SUBCHUNK_SEC = 14.0
SUBCHUNK_OVERLAP_MS = 200

LORA_ADAPTER_MAP: dict[str, str] = {
    "malabar": "lora_malabar.safetensors",
    "thrissur": "lora_thrissur.safetensors",
    "travancore": "lora_travancore.safetensors",
}

MOCK_VERBATIM_TRANSCRIPTS: dict[str, str] = {
    "malabar": "ഇയ്യ് എവടാ പോണ്?",
    "thrissur": "എന്തൂട്ടാ ഗഡീ വിശേഷം?",
    "travancore": "അവിടെ എന്തോന്ന് പറ്റി?",
}

_ASR_SINGLETON: dict[str, Any] = {}


def resolve_device(device_pref: str) -> torch.device:
    """Resolve 'auto', 'cuda', or 'cpu' into a torch.device."""
    pref = (device_pref or "auto").lower()
    if pref == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    if pref == "cpu":
        return torch.device("cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def get_whisper_lora_target_modules(model: Any) -> list[str]:
    """Return q_proj/v_proj module names for the top 6 Whisper encoder layers."""
    num_enc = int(getattr(model.config, "encoder_layers", 12))
    start_layer = max(0, num_enc - 6)
    targets: list[str] = []
    for i in range(start_layer, num_enc):
        targets.append(f"model.encoder.layers.{i}.self_attn.q_proj")
        targets.append(f"model.encoder.layers.{i}.self_attn.v_proj")
    return targets


def _subslice_audio_14s(audio: np.ndarray) -> list[np.ndarray]:
    """Sub-slice audio longer than 14s with 200 ms overlap for Malayalam token safety."""
    max_samples = int(MAX_WHISPER_SUBCHUNK_SEC * SAMPLE_RATE)
    if len(audio) <= max_samples:
        return [audio]

    overlap_samples = int((SUBCHUNK_OVERLAP_MS / 1000.0) * SAMPLE_RATE)
    step = max(1, max_samples - overlap_samples)
    slices: list[np.ndarray] = []
    start = 0
    while start < len(audio):
        end = min(len(audio), start + max_samples)
        seg = audio[start:end]
        if len(seg) > 0:
            slices.append(seg)
        if end >= len(audio):
            break
        start += step
    return slices


def unload_asr_model() -> None:
    """Release cached Whisper model, PEFT adapters, and processor from memory/VRAM."""
    with CONFIG_LOCK:
        _ASR_SINGLETON.clear()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def load_asr_model() -> dict[str, Any]:
    """Load and cache frozen Whisper backbone + compatible PEFT LoRA adapters.

    Reads live settings.ASR_BACKBONE_MODEL_ID and settings.LORA_ADAPTERS_DIR
    and reloads automatically if either changed.
    """
    with CONFIG_LOCK:
        backbone_id = settings.ASR_BACKBONE_MODEL_ID
        adapters_dir = Path(settings.LORA_ADAPTERS_DIR)
        cache_key = f"{backbone_id}::{adapters_dir}"

        if _ASR_SINGLETON.get("cache_key") == cache_key:
            return _ASR_SINGLETON

        if _ASR_SINGLETON:
            _ASR_SINGLETON.clear()
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
    from safetensors.torch import load_file
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    device = resolve_device(settings.ASR_DEVICE)
    dtype = (
        torch.float16
        if device.type == "cuda" and settings.LOW_VRAM_MODE
        else torch.float32
    )

    processor = WhisperProcessor.from_pretrained(backbone_id)
    base_model = WhisperForConditionalGeneration.from_pretrained(
        backbone_id,
        torch_dtype=dtype,
    ).to(device)
    base_model.eval()
    for param in base_model.parameters():
        param.requires_grad = False

    default_targets = get_whisper_lora_target_modules(base_model)
    loaded_adapters: set[str] = set()
    active_model: Any = base_model
    has_peft = False

    for dialect, filename in LORA_ADAPTER_MAP.items():
        adapter_path = adapters_dir / filename
        if not adapter_path.exists():
            continue

        sidecar_path = adapters_dir / f"lora_{dialect}.json"
        r_val = 32
        alpha_val = 64
        target_modules = default_targets

        if sidecar_path.exists():
            try:
                meta = json.loads(sidecar_path.read_text(encoding="utf-8"))
                sidecar_base = meta.get("base_model_id")
                if sidecar_base and sidecar_base != backbone_id:
                    logger.warning(
                        "Skipping LoRA adapter '%s': trained on '%s', active backbone is '%s'.",
                        filename,
                        sidecar_base,
                        backbone_id,
                    )
                    continue
                r_val = int(meta.get("r", 32))
                alpha_val = int(meta.get("lora_alpha", 64))
                if meta.get("target_modules"):
                    target_modules = list(meta["target_modules"])
            except Exception as exc:
                logger.warning("Failed reading sidecar '%s': %s", sidecar_path, exc)
                continue

        lora_cfg = LoraConfig(
            r=r_val,
            lora_alpha=alpha_val,
            lora_dropout=0.05,
            target_modules=target_modules,
            bias="none",
        )

        try:
            state_dict = load_file(str(adapter_path))
            if not has_peft:
                active_model = get_peft_model(
                    base_model, lora_cfg, adapter_name=dialect
                )
                has_peft = True
            else:
                active_model.add_adapter(dialect, lora_cfg)
            set_peft_model_state_dict(active_model, state_dict, adapter_name=dialect)
            loaded_adapters.add(dialect)
            logger.info("Loaded Stage 3 LoRA adapter '%s' for dialect '%s'.", filename, dialect)
        except Exception as exc:
            logger.warning("Could not load LoRA adapter '%s': %s", filename, exc)

    active_model.eval()

    _ASR_SINGLETON.clear()
    _ASR_SINGLETON.update(
        {
            "cache_key": cache_key,
            "backbone_id": backbone_id,
            "processor": processor,
            "model": active_model,
            "has_peft": has_peft,
            "loaded_adapters": loaded_adapters,
            "device": device,
            "dtype": dtype,
        }
    )
    return _ASR_SINGLETON


def _generate_chunk_text(
    bundle: dict[str, Any],
    audio_slice: np.ndarray,
) -> str:
    """Run Whisper generation on a single <=14s 16 kHz mono audio slice."""
    processor = bundle["processor"]
    model = bundle["model"]
    device = bundle["device"]
    dtype = bundle["dtype"]

    inputs = processor(
        audio_slice,
        sampling_rate=SAMPLE_RATE,
        return_tensors="pt",
    )
    input_features = inputs.input_features.to(device=device, dtype=dtype)

    max_target_pos = int(getattr(model.config, "max_target_positions", 448))
    safe_max_new_tokens = min(400, max(64, max_target_pos - 16))

    with torch.no_grad():
        try:
            predicted_ids = model.generate(
                input_features,
                language="malayalam",
                task="transcribe",
                max_new_tokens=safe_max_new_tokens,
            )
        except (TypeError, ValueError):
            predicted_ids = model.generate(
                input_features,
                max_new_tokens=safe_max_new_tokens,
            )

    text = processor.batch_decode(predicted_ids, skip_special_tokens=True)[0]
    return unicodedata.normalize("NFC", text.strip())


def run(
    stage1_result: dict[str, Any],
    stage2_result: dict[str, Any],
) -> dict[str, Any]:
    """Run Stage 3 dialect-routed LoRA ASR (or mock mode if ASR_MODE=mock)."""
    t0 = time.perf_counter()
    route_id = stage2_result.get("route_id", "malabar")
    low_conf = bool(stage2_result.get("low_confidence_fallback", False))

    if settings.ASR_MODE.lower() == "mock":
        verbatim = MOCK_VERBATIM_TRANSCRIPTS.get(
            route_id, MOCK_VERBATIM_TRANSCRIPTS["malabar"]
        )
        return {
            "verbatim_text": unicodedata.normalize("NFC", verbatim),
            "asr_model_used": f"mock:{settings.ASR_BACKBONE_MODEL_ID}",
            "lora_adapter_used": LORA_ADAPTER_MAP.get(route_id, "lora_malabar.safetensors"),
            "adapter_is_trained": False,
            "lora_fallback_used": low_conf,
            "chunks_transcribed": 1,
            "inference_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    bundle = load_asr_model()
    model = bundle["model"]
    has_peft = bundle["has_peft"]
    loaded_adapters = bundle["loaded_adapters"]

    use_lora = (not low_conf) and (route_id in loaded_adapters)
    if use_lora:
        model.set_adapter(route_id)
        lora_adapter_used = LORA_ADAPTER_MAP[route_id]
        adapter_is_trained = True
        lora_fallback_used = False
    else:
        lora_adapter_used = "base_whisper"
        adapter_is_trained = False
        lora_fallback_used = True

    chunk_paths = stage1_result.get("chunk_paths") or []
    audio_files = (
        chunk_paths if chunk_paths else [stage1_result["conditioned_audio_path"]]
    )

    transcripts: list[str] = []
    chunks_transcribed = 0

    for wav_path in audio_files:
        audio, sr = sf.read(str(wav_path), dtype="float32")
        if audio.ndim > 1:
            audio = np.mean(audio, axis=1)
        sub_slices = _subslice_audio_14s(audio)

        for sub in sub_slices:
            if not use_lora and has_peft:
                with model.disable_adapter():
                    part = _generate_chunk_text(bundle, sub)
            else:
                part = _generate_chunk_text(bundle, sub)
            if part:
                transcripts.append(part)
            chunks_transcribed += 1

    verbatim_text = unicodedata.normalize("NFC", " ".join(transcripts).strip())
    inference_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    return {
        "verbatim_text": verbatim_text,
        "asr_model_used": bundle["backbone_id"],
        "lora_adapter_used": lora_adapter_used,
        "adapter_is_trained": adapter_is_trained,
        "lora_fallback_used": lora_fallback_used,
        "chunks_transcribed": chunks_transcribed,
        "inference_ms": inference_ms,
    }
