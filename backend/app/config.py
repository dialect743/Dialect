"""Environment settings and directory paths."""

import os
import threading
from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict

# Root of the Dialect project (d:\Dialect)
BASE_DIR = Path(__file__).resolve().parent.parent.parent
BACKEND_DIR = BASE_DIR / "backend"

CONFIG_LOCK = threading.Lock()


class Settings(BaseSettings):
    """Application configuration loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    APP_NAME: str = "Malayalam Dialect-Based Speech Processing System"
    USE_CELERY: bool = False
    REDIS_URL: str = "redis://localhost:6379/0"
    CELERY_BROKER_URL: str | None = None
    CELERY_RESULT_BACKEND: str | None = None
    DATABASE_URL: str = f"sqlite:///{(BACKEND_DIR / 'dialect_system.db').as_posix()}"
    CORS_ORIGINS: list[str] = ["http://localhost:5173", "http://127.0.0.1:5173"]

    # Directory paths
    UPLOAD_DIR: Path = BASE_DIR / "storage" / "uploads"
    CONDITIONED_DIR: Path = BASE_DIR / "storage" / "conditioned"
    SYNTHESIZED_DIR: Path = BASE_DIR / "storage" / "synthesized"
    OUTPUTS_DIR: Path = BASE_DIR / "storage" / "outputs"
    MODEL_REPO_DIR: Path = BASE_DIR / "model_repository"
    DATASET_DIR: Path = BASE_DIR / "dataset"

    # Stage 1: Audio conditioning & VAD
    VAD_THRESHOLD: float = 0.55
    OVERLAP_MS: int = 200

    # Stage 2: Deep Acoustic Dialect ID
    LID_ENCODER_MODEL_ID: str = "microsoft/wavlm-base-plus"
    LID_CHECKPOINT_PATH: Path = BASE_DIR / "model_repository" / "lid_bilstm" / "best_model.pt"
    LID_CONFIDENCE_THRESHOLD: float = 0.50

    # Stage 3: Dialect-Routed LoRA ASR
    ASR_MODE: str = "real"  # real | mock
    ASR_BACKBONE_MODEL_ID: str = "sajilck/whisper-small-malayalam-v2"
    LORA_ADAPTERS_DIR: Path = Path(
        os.getenv(
            "LORA_ADAPTERS_DIR",
            str(BASE_DIR / "model_repository" / "lora_adapters"),
        )
    )
    LORA_ADAPTERS_SMALL_DIR: Path = BASE_DIR / "model_repository" / "lora_adapters_small_v2"
    LORA_ADAPTERS_TURBO_DIR: Path = BASE_DIR / "model_repository" / "lora_adapters_turbo"
    ASR_DEVICE: str = "auto"

    # Stage 4: Context-Aware Dialect Normalization
    NORM_MODE: str = "real"  # real | mock
    NORM_BASE_MODEL_ID: str = "ai4bharat/IndicBARTSS"
    NORM_SFT_DIR: Path = BASE_DIR / "model_repository" / "normalizer_sft"
    NORM_DPO_DIR: Path = BASE_DIR / "model_repository" / "normalizer_dpo"
    NORM_DEVICE: str = "auto"

    # Stage 5: Malayalam VITS TTS
    TTS_MODE: str = "real"  # real | mock
    TTS_ENGINE: str = "mms_vits"  # mms_vits | indic_tts_local | mock
    TTS_MODEL_ID: str = "facebook/mms-tts-mal"
    TTS_LOCAL_DIR: Path = BASE_DIR / "model_repository" / "tts"
    TTS_DEVICE: str = "auto"

    # Queue, Storage & VRAM settings
    LOW_VRAM_MODE: bool = True
    MAX_JOB_HISTORY: int = 50
    STORAGE_RETENTION_DAYS: int = 7

    # Audio constraints
    ALLOWED_EXTENSIONS: tuple[str, ...] = (".wav", ".mp3", ".webm")

    def model_post_init(self, __context) -> None:
        if not self.CELERY_BROKER_URL:
            self.CELERY_BROKER_URL = self.REDIS_URL
        if not self.CELERY_RESULT_BACKEND:
            self.CELERY_RESULT_BACKEND = self.REDIS_URL
        env_lora = os.getenv("LORA_ADAPTERS_DIR")
        if env_lora:
            self.LORA_ADAPTERS_DIR = Path(env_lora)


settings = Settings()

# Ensure runtime storage directories exist
settings.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
settings.CONDITIONED_DIR.mkdir(parents=True, exist_ok=True)
settings.SYNTHESIZED_DIR.mkdir(parents=True, exist_ok=True)
settings.OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
settings.TTS_LOCAL_DIR.mkdir(parents=True, exist_ok=True)
