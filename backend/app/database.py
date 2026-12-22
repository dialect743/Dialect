"""SQLAlchemy engine, SQLite session setup, and idempotent schema migration."""

from collections.abc import Generator
from sqlalchemy import create_engine, text
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from app.config import settings

connect_args = (
    {"check_same_thread": False}
    if settings.DATABASE_URL.startswith("sqlite")
    else {}
)

engine = create_engine(
    settings.DATABASE_URL,
    connect_args=connect_args,
    future=True,
)

SessionLocal = sessionmaker(
    autocommit=False,
    autoflush=False,
    bind=engine,
    future=True,
)


class Base(DeclarativeBase):
    """Declarative base for ORM models."""


def ensure_sqlite_migrations() -> None:
    """Idempotently add Phase 2-4 columns to existing SQLite tables."""
    if not settings.DATABASE_URL.startswith("sqlite"):
        return

    required_cols = {
        "lid_confidence": "FLOAT",
        "lid_probabilities": "TEXT",
        "lid_is_trained": "BOOLEAN",
        "audio_stats": "TEXT",
        "asr_model_used": "VARCHAR(255)",
        "lora_adapter_used": "VARCHAR(255)",
        "adapter_is_trained": "BOOLEAN",
        "lora_fallback_used": "BOOLEAN",
        "normalizer_model_used": "VARCHAR(255)",
        "normalizer_stage": "VARCHAR(32)",
        "normalizer_is_trained": "BOOLEAN",
        "stage_timings": "TEXT",
        "tts_model_used": "VARCHAR(255)",
        "tts_engine_used": "VARCHAR(64)",
        "tts_audio_path": "VARCHAR(512)",
        "tts_sample_rate": "INTEGER",
        "tts_duration_sec": "FLOAT",
        "tts_fallback_used": "BOOLEAN",
        "queue_mode": "VARCHAR(32)",
        "celery_task_id": "VARCHAR(128)",
        "progress_pct": "INTEGER DEFAULT 0",
        "current_stage_label": "VARCHAR(255)",
    }

    with engine.begin() as conn:
        rows = conn.execute(text("PRAGMA table_info(processing_jobs)")).fetchall()
        existing = {row[1] for row in rows}
        for col_name, col_type in required_cols.items():
            if col_name not in existing:
                conn.execute(
                    text(f"ALTER TABLE processing_jobs ADD COLUMN {col_name} {col_type}")
                )


def get_db() -> Generator[Session, None, None]:
    """Yield a database session and ensure closure."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
