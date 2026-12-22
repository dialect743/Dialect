"""Async end-to-end 5-stage pipeline orchestration task."""

import json
import threading
import time
from typing import Any

import torch

from app.celery_app import celery_app
from app.config import settings
from app.database import SessionLocal
from app.models import ProcessingJob
from app.pipeline import stage1_audio, stage2_lid, stage3_asr, stage4_normalize, stage5_tts

GPU_PIPELINE_LOCK = threading.Lock()


def _maybe_clear_cuda_cache() -> None:
    if settings.LOW_VRAM_MODE and torch.cuda.is_available():
        torch.cuda.empty_cache()


def _update_progress(
    db: Any,
    job: ProcessingJob,
    pct: int,
    label: str,
    status: str = "processing",
) -> None:
    job.status = status
    job.progress_pct = pct
    job.current_stage_label = label
    db.commit()


def execute_pipeline_job(
    job_id: str,
    queue_mode: str = "local",
) -> dict[str, str | None]:
    """Execute the 5-stage Malayalam dialect pipeline for a given job ID."""
    with GPU_PIPELINE_LOCK:
        db = SessionLocal()
        try:
            job = db.query(ProcessingJob).filter(ProcessingJob.id == job_id).first()
            if job is None:
                return {"status": "failed", "error": f"Job {job_id} not found"}

            job.queue_mode = queue_mode
            total_t0 = time.perf_counter()

            # Stage 1: Real Audio Conditioning (Silero VAD v5 + 200ms Hann SOS)
            _update_progress(
                db, job, 15, "Stage 1: Audio Conditioning (Silero VAD)"
            )
            t1 = time.perf_counter()
            stage1_output = stage1_audio.run(job.audio_path, job.id)
            stage1_ms = round((time.perf_counter() - t1) * 1000.0, 2)

            # Stage 2: Deep Acoustic Dialect ID (WavLM + BiLSTM)
            _update_progress(
                db, job, 35, "Stage 2: Dialect ID (WavLM + BiLSTM)"
            )
            t2 = time.perf_counter()
            stage2_output = stage2_lid.run(stage1_output)
            stage2_ms = round((time.perf_counter() - t2) * 1000.0, 2)
            _maybe_clear_cuda_cache()

            # Stage 3: Dialect-Routed LoRA ASR
            _update_progress(
                db, job, 60, "Stage 3: Dialect-Routed LoRA ASR"
            )
            t3 = time.perf_counter()
            stage3_output = stage3_asr.run(stage1_output, stage2_output)
            stage3_ms = round((time.perf_counter() - t3) * 1000.0, 2)
            _maybe_clear_cuda_cache()

            # Stage 4: Context-Aware Dialect Normalization (IndicBART-SS)
            _update_progress(
                db, job, 80, "Stage 4: IndicBART-SS Normalization"
            )
            t4 = time.perf_counter()
            stage4_output = stage4_normalize.run(
                verbatim_text=stage3_output["verbatim_text"],
                route_id=stage2_output["route_id"],
            )
            stage4_ms = round((time.perf_counter() - t4) * 1000.0, 2)
            _maybe_clear_cuda_cache()

            # Stage 5: Standard Malayalam VITS TTS
            _update_progress(
                db, job, 92, "Stage 5: VITS Malayalam TTS"
            )
            t5 = time.perf_counter()
            stage5_output = stage5_tts.run(
                standard_text=stage4_output["standard_text"],
                job_id=job.id,
                route_id=stage2_output["route_id"],
            )
            stage5_ms = round((time.perf_counter() - t5) * 1000.0, 2)
            _maybe_clear_cuda_cache()

            total_ms = round((time.perf_counter() - total_t0) * 1000.0, 2)
            stage_timings = {
                "stage1_ms": stage1_ms,
                "stage2_ms": stage2_ms,
                "stage3_ms": stage3_ms,
                "stage4_ms": stage4_ms,
                "stage5_ms": stage5_ms,
                "total_ms": total_ms,
            }

            job.detected_dialect = stage2_output["display_name"]
            job.verbatim_text = stage3_output["verbatim_text"]
            job.standard_text = stage4_output["standard_text"]
            job.synthesized_audio_url = f"/api/audio/{job.id}/tts"
            job.lid_confidence = stage2_output["confidence"]
            job.lid_probabilities = json.dumps(stage2_output["probabilities"])
            job.lid_is_trained = stage2_output["is_trained"]
            job.audio_stats = json.dumps(stage1_output)
            job.asr_model_used = stage3_output["asr_model_used"]
            job.lora_adapter_used = stage3_output["lora_adapter_used"]
            job.adapter_is_trained = stage3_output["adapter_is_trained"]
            job.lora_fallback_used = stage3_output["lora_fallback_used"]
            job.normalizer_model_used = stage4_output["normalizer_model_used"]
            job.normalizer_stage = stage4_output["normalizer_stage"]
            job.normalizer_is_trained = stage4_output["normalizer_is_trained"]
            job.tts_model_used = stage5_output["tts_model_used"]
            job.tts_engine_used = stage5_output["tts_engine_used"]
            job.tts_audio_path = stage5_output["tts_audio_path"]
            job.tts_sample_rate = stage5_output["tts_sample_rate"]
            job.tts_duration_sec = stage5_output["tts_duration_sec"]
            job.tts_fallback_used = stage5_output["tts_fallback_used"]
            job.stage_timings = json.dumps(stage_timings)
            job.progress_pct = 100
            job.current_stage_label = "Completed"
            job.status = "completed"
            job.error_message = None
            db.commit()

            return {
                "job_id": job.id,
                "status": job.status,
                "detected_dialect": job.detected_dialect,
            }
        except Exception as exc:
            db.rollback()
            job = db.query(ProcessingJob).filter(ProcessingJob.id == job_id).first()
            if job is not None:
                job.status = "failed"
                job.current_stage_label = "Failed"
                job.error_message = str(exc)
                db.commit()
            return {"job_id": job_id, "status": "failed", "error": str(exc)}
        finally:
            db.close()


def run_pipeline_for_job(job_id: str) -> dict[str, str | None]:
    """Backward-compatible alias for execute_pipeline_job."""
    return execute_pipeline_job(job_id, queue_mode="local")


@celery_app.task(bind=True, name="dialect.process_audio")
def process_audio_task(self, job_id: str) -> dict[str, str | None]:
    """Celery task wrapper for asynchronous Redis-backed execution."""
    return execute_pipeline_job(job_id, queue_mode="celery")
