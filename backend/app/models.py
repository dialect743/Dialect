"""Database ORM models for processing jobs and DPO feedback pairs."""

import uuid
from datetime import datetime, timezone
from sqlalchemy import Boolean, DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database import Base


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


class ProcessingJob(Base):
    """Tracks an uploaded audio file through the 5-stage pipeline."""

    __tablename__ = "processing_jobs"

    id: Mapped[str] = mapped_column(
        String(36),
        primary_key=True,
        default=lambda: str(uuid.uuid4()),
    )
    filename: Mapped[str] = mapped_column(String(255), nullable=False)
    audio_path: Mapped[str] = mapped_column(String(512), nullable=False)
    status: Mapped[str] = mapped_column(
        String(32),
        nullable=False,
        default="queued",
    )  # queued | processing | completed | failed
    detected_dialect: Mapped[str | None] = mapped_column(String(100), nullable=True)
    verbatim_text: Mapped[str | None] = mapped_column(Text, nullable=True)
    standard_text: Mapped[str | None] = mapped_column(Text, nullable=True)
    synthesized_audio_url: Mapped[str | None] = mapped_column(String(512), nullable=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    lid_confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    lid_probabilities: Mapped[str | None] = mapped_column(Text, nullable=True)
    lid_is_trained: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    audio_stats: Mapped[str | None] = mapped_column(Text, nullable=True)
    asr_model_used: Mapped[str | None] = mapped_column(String(255), nullable=True)
    lora_adapter_used: Mapped[str | None] = mapped_column(String(255), nullable=True)
    adapter_is_trained: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    lora_fallback_used: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    normalizer_model_used: Mapped[str | None] = mapped_column(String(255), nullable=True)
    normalizer_stage: Mapped[str | None] = mapped_column(String(32), nullable=True)
    normalizer_is_trained: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    stage_timings: Mapped[str | None] = mapped_column(Text, nullable=True)
    tts_model_used: Mapped[str | None] = mapped_column(String(255), nullable=True)
    tts_engine_used: Mapped[str | None] = mapped_column(String(64), nullable=True)
    tts_audio_path: Mapped[str | None] = mapped_column(String(512), nullable=True)
    tts_sample_rate: Mapped[int | None] = mapped_column(Integer, nullable=True)
    tts_duration_sec: Mapped[float | None] = mapped_column(Float, nullable=True)
    tts_fallback_used: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    queue_mode: Mapped[str | None] = mapped_column(String(32), nullable=True)
    celery_task_id: Mapped[str | None] = mapped_column(String(128), nullable=True)
    progress_pct: Mapped[int | None] = mapped_column(Integer, nullable=True, default=0)
    current_stage_label: Mapped[str | None] = mapped_column(String(255), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=_utc_now,
        nullable=False,
    )

    feedback_pairs: Mapped[list["FeedbackPair"]] = relationship(
        back_populates="job",
        cascade="all, delete-orphan",
    )


class FeedbackPair(Base):
    """Stores (x, y_w, y_l) preference pairs for offline DPO training."""

    __tablename__ = "feedback_pairs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    job_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("processing_jobs.id", ondelete="CASCADE"),
        nullable=False,
    )
    verbatim_input: Mapped[str] = mapped_column(Text, nullable=False)
    chosen_standard: Mapped[str] = mapped_column(Text, nullable=False)
    rejected_standard: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=_utc_now,
        nullable=False,
    )

    job: Mapped["ProcessingJob"] = relationship(back_populates="feedback_pairs")
