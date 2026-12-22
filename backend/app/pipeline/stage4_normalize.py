"""Stage 4: Context-Aware Dialect-to-Standard Malayalam Normalization.

Implements:
- Checkpoint priority loading:
  1. model_repository/normalizer_dpo/  (normalizer_stage="dpo", normalizer_is_trained=True)
  2. model_repository/normalizer_sft/  (normalizer_stage="sft", normalizer_is_trained=True)
  3. NORM_BASE_MODEL_ID (ai4bharat/IndicBARTSS, normalizer_stage="base", normalizer_is_trained=False)
- Indic-SentencePiece tokenizer (use_fast=False, keep_accents=True, do_lower_case=False)
- Native-script <2ml> formatting + beam search (num_beams=4, max_new_tokens=128)
- Safe fallback to verbatim_text when untrained base IndicBARTSS produces empty/corrupted text
- NORM_MODE=real|mock toggle (DPO is strictly offline training only)
"""

import re
import time
import unicodedata
from pathlib import Path
from typing import Any

import torch

from app.config import settings

MOCK_STANDARD_MALAYALAM: dict[str, str] = {
    "malabar": "നീ എവിടെയാണ് പോകുന്നത്?",
    "thrissur": "എന്താണ് സുഹൃത്തേ വിശേഷം?",
    "travancore": "അവിടെ എന്താണ് സംഭവിച്ചത്?",
}

_NORM_SINGLETON: dict[str, Any] = {}


def _resolve_device(device_pref: str) -> torch.device:
    pref = (device_pref or "auto").lower()
    if pref == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    if pref == "cpu":
        return torch.device("cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def resolve_normalizer_checkpoint() -> tuple[str, str, bool]:
    """Return (model_path_or_id, normalizer_stage, normalizer_is_trained)."""
    dpo_dir = settings.NORM_DPO_DIR
    sft_dir = settings.NORM_SFT_DIR

    if dpo_dir.exists() and (dpo_dir / "config.json").exists():
        return str(dpo_dir), "dpo", True
    if sft_dir.exists() and (sft_dir / "config.json").exists():
        return str(sft_dir), "sft", True
    return settings.NORM_BASE_MODEL_ID, "base", False


def _load_normalizer_bundle() -> dict[str, Any]:
    """Load and cache the IndicBARTSS tokenizer + Seq2Seq model as a singleton."""
    model_path, stage_name, is_trained = resolve_normalizer_checkpoint()
    cache_key = f"{model_path}::{stage_name}"

    if _NORM_SINGLETON.get("cache_key") == cache_key:
        return _NORM_SINGLETON

    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    device = _resolve_device(settings.NORM_DEVICE)
    dtype = (
        torch.float16
        if device.type == "cuda" and settings.LOW_VRAM_MODE
        else torch.float32
    )

    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        do_lower_case=False,
        use_fast=False,
        keep_accents=True,
    )
    model = AutoModelForSeq2SeqLM.from_pretrained(
        model_path,
        torch_dtype=dtype,
    ).to(device)
    model.eval()
    for param in model.parameters():
        param.requires_grad = False

    _NORM_SINGLETON.clear()
    _NORM_SINGLETON.update(
        {
            "cache_key": cache_key,
            "model_path": model_path,
            "stage_name": stage_name,
            "is_trained": is_trained,
            "tokenizer": tokenizer,
            "model": model,
            "device": device,
        }
    )
    return _NORM_SINGLETON


def _has_token(tokenizer: Any, token: str) -> bool:
    """Check whether a special token like <2ml> exists in the tokenizer vocabulary."""
    vocab = tokenizer.get_vocab()
    if token in vocab:
        return True
    return token in getattr(tokenizer, "additional_special_tokens", [])


def format_indicbart_input(text: str, tokenizer: Any) -> tuple[str, int | None]:
    """Format NFC text with </s> <2ml> if <2ml> exists in tokenizer vocab."""
    clean_text = unicodedata.normalize("NFC", text.strip())
    if _has_token(tokenizer, "<2ml>"):
        formatted = f"{clean_text} </s> <2ml>"
        dec_start_id = tokenizer.convert_tokens_to_ids("<2ml>")
        return formatted, int(dec_start_id)
    return clean_text, None


def _looks_corrupted(generated: str) -> bool:
    """Detect empty, replacement-char, or non-informative garbage output."""
    if not generated or not generated.strip():
        return True
    if "\ufffd" in generated:
        return True
    # Must contain at least one Malayalam or alphanumeric character
    if not re.search(r"[\u0D00-\u0D7F\w]", generated):
        return True
    return False


def run(
    verbatim_text: str,
    route_id: str = "malabar",
) -> dict[str, Any]:
    """Normalize Level 1 regional Malayalam verbatim text to Standard Malayalam."""
    t0 = time.perf_counter()
    clean_verbatim = unicodedata.normalize("NFC", (verbatim_text or "").strip())

    if settings.NORM_MODE.lower() == "mock":
        standard = MOCK_STANDARD_MALAYALAM.get(
            route_id, MOCK_STANDARD_MALAYALAM["malabar"]
        )
        return {
            "standard_text": unicodedata.normalize("NFC", standard),
            "normalizer_model_used": f"mock:{settings.NORM_BASE_MODEL_ID}",
            "normalizer_stage": "mock",
            "normalizer_is_trained": False,
            "normalization_fallback_used": False,
            "inference_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    if not clean_verbatim:
        model_path, stage_name, is_trained = resolve_normalizer_checkpoint()
        return {
            "standard_text": "",
            "normalizer_model_used": model_path,
            "normalizer_stage": stage_name,
            "normalizer_is_trained": is_trained,
            "normalization_fallback_used": True,
            "inference_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    bundle = _load_normalizer_bundle()
    tokenizer = bundle["tokenizer"]
    model = bundle["model"]
    device = bundle["device"]
    is_trained = bundle["is_trained"]
    stage_name = bundle["stage_name"]

    formatted_input, dec_start_id = format_indicbart_input(clean_verbatim, tokenizer)
    inputs = tokenizer(
        formatted_input,
        return_tensors="pt",
        max_length=256,
        truncation=True,
        add_special_tokens=False,
    ).to(device)

    gen_kwargs: dict[str, Any] = {
        "num_beams": 4,
        "max_new_tokens": 128,
        "early_stopping": True,
        "no_repeat_ngram_size": 3,
    }
    if dec_start_id is not None:
        gen_kwargs["decoder_start_token_id"] = dec_start_id
    elif getattr(model.config, "decoder_start_token_id", None) is not None:
        gen_kwargs["decoder_start_token_id"] = model.config.decoder_start_token_id

    with torch.no_grad():
        output_ids = model.generate(**inputs, **gen_kwargs)

    decoded = tokenizer.batch_decode(output_ids, skip_special_tokens=True)[0]
    decoded = re.sub(r"</?s>|<2[a-z]{2}>|<pad>", "", decoded)
    decoded = unicodedata.normalize("NFC", decoded.strip())

    fallback_used = False
    if not is_trained and _looks_corrupted(decoded):
        decoded = clean_verbatim
        fallback_used = True
    elif _looks_corrupted(decoded):
        decoded = clean_verbatim
        fallback_used = True

    return {
        "standard_text": decoded,
        "normalizer_model_used": bundle["model_path"],
        "normalizer_stage": stage_name,
        "normalizer_is_trained": is_trained,
        "normalization_fallback_used": fallback_used,
        "inference_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }
