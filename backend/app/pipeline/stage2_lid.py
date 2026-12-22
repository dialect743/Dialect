"""Stage 2: Deep Acoustic Dialect ID & Routing.

Implements:
- DialectFeatureExtractor wrapping Hugging Face AutoModel (default: microsoft/wavlm-base-plus)
  in frozen eval() mode with zero-mean unit-variance waveform normalization
- DialectLIDClassifier(nn.Module):
  - BiLSTM (input_size=768, hidden_size=256, bidirectional=True -> 512)
  - Multi-Head Temporal Self-Attention (embed_dim=512, num_heads=4, dropout=0.1) + residual LayerNorm
  - Masked Attention Pooling -> context vector (batch, 512)
  - Dropout(0.2) + Linear(512, 3) -> ["malabar", "thrissur", "travancore"]
- Checkpoint loading from model_repository/lid_bilstm/best_model.pt (with graceful
  untrained forward-pass fallback when checkpoint does not yet exist)
"""

from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn

from app.config import settings

DIALECT_ORDER: list[str] = ["malabar", "thrissur", "travancore"]

DIALECT_LABELS: dict[str, str] = {
    "malabar": "Northern - Malabar",
    "thrissur": "Central - Thrissur",
    "travancore": "Southern - Travancore",
}

MAX_ENCODER_SAMPLES = 15 * 16000  # 15 seconds max per window to protect 4 GB VRAM

_EXTRACTOR_CACHE: dict[str, "DialectFeatureExtractor"] = {}
_CLASSIFIER_CACHE: dict[str, tuple["DialectLIDClassifier", bool]] = {}


class DialectLIDClassifier(nn.Module):
    """BiLSTM + Multi-Head Temporal Self-Attention Pooling classifier for 3 dialects."""

    def __init__(
        self,
        input_dim: int = 768,
        hidden_dim: int = 256,
        num_heads: int = 4,
        num_classes: int = 3,
    ) -> None:
        super().__init__()
        self.bilstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        embed_dim = hidden_dim * 2  # 512
        self.self_attn = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=0.1,
            batch_first=True,
        )
        self.norm = nn.LayerNorm(embed_dim)
        self.attn_pool = nn.Linear(embed_dim, 1)
        self.dropout = nn.Dropout(0.2)
        self.classifier = nn.Linear(embed_dim, num_classes)

    def forward(
        self,
        features: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Forward pass.

        Args:
            features: Tensor of shape (batch, T', 768).
            attention_mask: Optional bool/float mask of shape (batch, T') where
                1/True indicates valid frames and 0/False indicates padding.

        Returns:
            Logits tensor of shape (batch, 3).
        """
        lstm_out, _ = self.bilstm(features)  # (batch, T', 512)

        key_padding_mask = None
        if attention_mask is not None:
            key_padding_mask = ~attention_mask.bool()  # True = ignore padded frame

        attn_out, _ = self.self_attn(
            lstm_out,
            lstm_out,
            lstm_out,
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )
        hidden = self.norm(lstm_out + attn_out)  # (batch, T', 512)

        pool_scores = self.attn_pool(hidden).squeeze(-1)  # (batch, T')
        if attention_mask is not None:
            pool_scores = pool_scores.masked_fill(~attention_mask.bool(), -1e9)

        alpha_t = torch.softmax(pool_scores, dim=-1).unsqueeze(-1)  # (batch, T', 1)
        context = torch.sum(hidden * alpha_t, dim=1)  # (batch, 512)

        logits = self.classifier(self.dropout(context))
        return logits


class DialectFeatureExtractor:
    """Frozen Hugging Face speech encoder wrapper (WavLM / IndicWav2Vec)."""

    def __init__(self, model_id: str | None = None) -> None:
        from transformers import AutoModel

        self.model_id = model_id or settings.LID_ENCODER_MODEL_ID
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = AutoModel.from_pretrained(self.model_id).to(self.device)
        self.model.eval()
        for param in self.model.parameters():
            param.requires_grad = False

    @staticmethod
    def _normalize_waveform(waveform: np.ndarray) -> np.ndarray:
        """Zero-mean, unit-variance normalization per clip."""
        mean = float(np.mean(waveform))
        std = float(np.std(waveform))
        return ((waveform - mean) / (std + 1e-6)).astype(np.float32)

    @torch.no_grad()
    def extract(self, waveform: np.ndarray) -> torch.Tensor:
        """Extract frozen frame-level embeddings of shape (1, T', 768) on CPU."""
        if waveform.ndim > 1:
            waveform = np.mean(waveform, axis=1)

        if len(waveform) < 400:
            waveform = np.pad(waveform, (0, 400 - len(waveform)))

        # Slice clips >15s into windows to protect 4 GB VRAM and concatenate frames
        chunks: list[np.ndarray] = []
        if len(waveform) > MAX_ENCODER_SAMPLES:
            for start in range(0, len(waveform), MAX_ENCODER_SAMPLES):
                seg = waveform[start : start + MAX_ENCODER_SAMPLES]
                if len(seg) >= 400:
                    chunks.append(seg)
        else:
            chunks.append(waveform)

        hidden_parts: list[torch.Tensor] = []
        for seg in chunks:
            norm_seg = self._normalize_waveform(seg)
            input_tensor = (
                torch.from_numpy(norm_seg).unsqueeze(0).to(self.device)
            )
            outputs = self.model(input_values=input_tensor)
            hidden_parts.append(outputs.last_hidden_state.detach().cpu())

        return torch.cat(hidden_parts, dim=1)  # (1, T', 768)


def get_feature_extractor(model_id: str | None = None) -> DialectFeatureExtractor:
    """Return a cached singleton DialectFeatureExtractor."""
    resolved_id = model_id or settings.LID_ENCODER_MODEL_ID
    if resolved_id not in _EXTRACTOR_CACHE:
        _EXTRACTOR_CACHE[resolved_id] = DialectFeatureExtractor(resolved_id)
    return _EXTRACTOR_CACHE[resolved_id]


def extract_embedding(
    audio_path: str | Path,
    model_id: str | None = None,
) -> torch.Tensor:
    """Load a 16 kHz WAV file and return frozen encoder features (T', 768)."""
    waveform, _ = sf.read(str(audio_path), dtype="float32")
    extractor = get_feature_extractor(model_id)
    features = extractor.extract(waveform)  # (1, T', 768)
    return features.squeeze(0)  # (T', 768)


def save_model_checkpoint(
    model: DialectLIDClassifier,
    checkpoint_path: str | Path,
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Save DialectLIDClassifier weights and metadata to disk."""
    dest = Path(checkpoint_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_state_dict": model.state_dict(),
        "dialect_order": DIALECT_ORDER,
        "encoder_model_id": settings.LID_ENCODER_MODEL_ID,
        "metadata": metadata or {},
    }
    torch.save(payload, str(dest))
    _CLASSIFIER_CACHE.clear()
    return dest


def _get_classifier(
    checkpoint_path: Path | None = None,
) -> tuple[DialectLIDClassifier, bool]:
    """Load DialectLIDClassifier from checkpoint if present; else untrained model."""
    ckpt = checkpoint_path or settings.LID_CHECKPOINT_PATH
    cache_key = str(ckpt)
    ckpt_exists = ckpt.exists()

    if cache_key in _CLASSIFIER_CACHE:
        cached_model, cached_trained = _CLASSIFIER_CACHE[cache_key]
        if cached_trained == ckpt_exists:
            return cached_model, cached_trained

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = DialectLIDClassifier().to(device)
    is_trained = False

    if ckpt_exists:
        checkpoint = torch.load(str(ckpt), map_location=device, weights_only=True)
        state_dict = (
            checkpoint["model_state_dict"]
            if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint
            else checkpoint
        )
        model.load_state_dict(state_dict)
        is_trained = True

    model.eval()
    _CLASSIFIER_CACHE[cache_key] = (model, is_trained)
    return model, is_trained


def run(
    stage1_output: dict[str, Any],
    checkpoint_path: Path | None = None,
) -> dict[str, Any]:
    """Run Stage 2 deep acoustic dialect identification on Stage 1 conditioned audio.

    Returns:
        Dictionary with route_id, display_name, confidence, probabilities,
        encoder_model, is_trained, and low_confidence_fallback.
    """
    conditioned_path = stage1_output["conditioned_audio_path"]
    extractor = get_feature_extractor()
    waveform, _ = sf.read(str(conditioned_path), dtype="float32")
    features = extractor.extract(waveform)  # (1, T', 768)

    classifier, is_trained = _get_classifier(checkpoint_path)
    device = next(classifier.parameters()).device

    with torch.no_grad():
        logits = classifier(features.to(device))
        probs = torch.softmax(logits, dim=-1).squeeze(0).cpu().tolist()

    prob_dict = {
        dialect: round(float(p), 4) for dialect, p in zip(DIALECT_ORDER, probs)
    }
    best_idx = int(np.argmax(probs))
    route_id = DIALECT_ORDER[best_idx]
    confidence = round(float(probs[best_idx]), 4)

    return {
        "route_id": route_id,
        "display_name": DIALECT_LABELS[route_id],
        "confidence": confidence,
        "probabilities": prob_dict,
        "encoder_model": extractor.model_id,
        "is_trained": is_trained,
        "low_confidence_fallback": confidence < settings.LID_CONFIDENCE_THRESHOLD,
    }
