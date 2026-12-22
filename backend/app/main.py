"""FastAPI gateway, CORS configuration, and Phase 1-4 API routes."""

import csv
import json
import re
import shutil
import subprocess
import tempfile
import threading
import unicodedata
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import soundfile as sf
import torch
import os
from fastapi import BackgroundTasks, Depends, FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from sqlalchemy import text
from sqlalchemy.orm import Session

from app.config import BASE_DIR, CONFIG_LOCK, settings
from app.database import Base, engine, ensure_sqlite_migrations, get_db
from app.models import FeedbackPair, ProcessingJob
from app.pipeline import stage1_audio, stage3_asr, stage4_normalize
from app.tasks import GPU_PIPELINE_LOCK, execute_pipeline_job, process_audio_task

DATASET_CSV_LOCK = threading.Lock()
ALLOWED_DIALECTS = {"malabar", "thrissur", "travancore"}


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Initialize SQLite tables, migrations, and storage directories on startup."""
    Base.metadata.create_all(bind=engine)
    ensure_sqlite_migrations()
    settings.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    settings.CONDITIONED_DIR.mkdir(parents=True, exist_ok=True)
    settings.SYNTHESIZED_DIR.mkdir(parents=True, exist_ok=True)
    settings.OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    yield


app = FastAPI(
    title=settings.APP_NAME,
    version="0.4.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class FeedbackRequest(BaseModel):
    """Payload for saving human preference pairs for offline DPO training."""

    job_id: str = Field(..., min_length=1)
    verbatim_input: str = Field(..., min_length=1)
    chosen_standard: str = Field(..., min_length=1)
    rejected_standard: str = Field(..., min_length=1)


class AsrSwitchRequest(BaseModel):
    """Payload for switching active Whisper backbone and LoRA adapters folder."""

    backbone: str = Field(..., min_length=1)
    adapters_dir: str | None = None


def _sanitize_filename(filename: str) -> str:
    """Keep only safe filename characters while preserving the extension."""
    name = Path(filename).name
    return re.sub(r"[^A-Za-z0-9._-]", "_", name) or "recording.wav"


def _get_gpu_info() -> dict[str, Any]:
    cuda_available = torch.cuda.is_available()
    info: dict[str, Any] = {
        "cuda_available": cuda_available,
        "device_name": torch.cuda.get_device_name(0) if cuda_available else "CPU",
        "free_vram_mb": None,
        "total_vram_mb": None,
    }
    if cuda_available:
        try:
            free_b, total_b = torch.cuda.mem_get_info()
            info["free_vram_mb"] = round(free_b / (1024 * 1024), 1)
            info["total_vram_mb"] = round(total_b / (1024 * 1024), 1)
        except Exception:
            pass
    return info


def _inspect_adapter_folder(folder: Path, expected_backbone: str | None = None) -> dict[str, Any]:
    dialects = ("malabar", "thrissur", "travancore")
    adapters: dict[str, Any] = {}
    for d in dialects:
        st_path = folder / f"lora_{d}.safetensors"
        js_path = folder / f"lora_{d}.json"
        entry: dict[str, Any] = {
            "exists": st_path.exists(),
            "sidecar_exists": js_path.exists(),
            "base_model_id": None,
            "matches_active": None,
        }
        if js_path.exists():
            try:
                meta = json.loads(js_path.read_text(encoding="utf-8"))
                entry["base_model_id"] = meta.get("base_model_id")
                if expected_backbone:
                    entry["matches_active"] = entry["base_model_id"] == expected_backbone
            except Exception:
                pass
        adapters[d] = entry
    return {
        "path": str(folder),
        "exists": folder.exists(),
        "adapters": adapters,
    }


def _build_system_info() -> dict[str, Any]:
    active_backbone = settings.ASR_BACKBONE_MODEL_ID
    active_adapters_dir = Path(settings.LORA_ADAPTERS_DIR)
    norm_path, norm_stage, norm_trained = stage4_normalize.resolve_normalizer_checkpoint()

    return {
        "asr_backbone_model_id": active_backbone,
        "lora_adapters_dir": str(active_adapters_dir),
        "adapter_folders": {
            "default": _inspect_adapter_folder(
                settings.MODEL_REPO_DIR / "lora_adapters", active_backbone
            ),
            "small_v2": _inspect_adapter_folder(
                settings.LORA_ADAPTERS_SMALL_DIR, active_backbone
            ),
            "turbo": _inspect_adapter_folder(
                settings.LORA_ADAPTERS_TURBO_DIR, active_backbone
            ),
        },
        "lid_checkpoint_exists": settings.LID_CHECKPOINT_PATH.exists(),
        "normalizer_sft_exists": (settings.NORM_SFT_DIR / "config.json").exists(),
        "normalizer_dpo_exists": (settings.NORM_DPO_DIR / "config.json").exists(),
        "active_normalizer_stage": norm_stage,
        "active_normalizer_model": norm_path,
        "normalizer_is_trained": norm_trained,
        "tts_engine": settings.TTS_ENGINE,
        "tts_model_id": settings.TTS_MODEL_ID,
        "tts_mode": settings.TTS_MODE,
        "low_vram_mode": settings.LOW_VRAM_MODE,
        "use_celery": settings.USE_CELERY,
        "gpu": _get_gpu_info(),
    }


def _serialize_job_status(job: ProcessingJob) -> dict[str, Any]:
    lid_probs = json.loads(job.lid_probabilities) if job.lid_probabilities else None
    audio_stats = json.loads(job.audio_stats) if job.audio_stats else None
    stage_timings = json.loads(job.stage_timings) if job.stage_timings else None

    tts_url = (
        f"/api/audio/{job.id}/tts"
        if job.tts_audio_path or job.synthesized_audio_url
        else None
    )

    return {
        "job_id": job.id,
        "filename": job.filename,
        "status": job.status,
        "progress_pct": job.progress_pct if job.progress_pct is not None else 0,
        "current_stage_label": job.current_stage_label,
        "queue_mode": job.queue_mode or "local",
        "celery_task_id": job.celery_task_id,
        "detected_dialect": job.detected_dialect,
        "verbatim_text": job.verbatim_text,
        "standard_text": job.standard_text,
        "synthesized_audio_url": job.synthesized_audio_url or tts_url,
        "input_audio_url": f"/api/audio/{job.id}/input",
        "conditioned_audio_url": f"/api/audio/{job.id}/conditioned",
        "tts_audio_url": tts_url,
        "error_message": job.error_message,
        "lid_confidence": job.lid_confidence,
        "lid_probabilities": lid_probs,
        "lid_is_trained": job.lid_is_trained,
        "audio_stats": audio_stats,
        "asr_model_used": job.asr_model_used,
        "lora_adapter_used": job.lora_adapter_used,
        "adapter_is_trained": job.adapter_is_trained,
        "lora_fallback_used": job.lora_fallback_used,
        "normalizer_model_used": job.normalizer_model_used,
        "normalizer_stage": job.normalizer_stage,
        "normalizer_is_trained": job.normalizer_is_trained,
        "tts_model_used": job.tts_model_used,
        "tts_engine_used": job.tts_engine_used,
        "tts_sample_rate": job.tts_sample_rate,
        "tts_duration_sec": job.tts_duration_sec,
        "tts_fallback_used": job.tts_fallback_used,
        "stage_timings": stage_timings,
        "created_at": job.created_at.isoformat() if job.created_at else None,
    }


@app.get("/api/health")
def health_check(db: Session = Depends(get_db)) -> dict[str, Any]:
    """Comprehensive system health & telemetry endpoint."""
    db_ok = False
    try:
        db.execute(text("SELECT 1"))
        db_ok = True
    except Exception:
        db_ok = False

    redis_ok: bool | None = None
    if settings.USE_CELERY:
        try:
            import redis

            redis.Redis.from_url(settings.REDIS_URL, socket_connect_timeout=1.5).ping()
            redis_ok = True
        except Exception:
            redis_ok = False

    return {
        "status": "ok" if db_ok else "degraded",
        "sqlite_ok": db_ok,
        "ffmpeg_installed": shutil.which("ffmpeg") is not None,
        "queue_mode": "celery" if settings.USE_CELERY else "local",
        "redis_ok": redis_ok,
        "gpu": _get_gpu_info(),
    }


@app.get("/api/system/info")
def system_info() -> dict[str, Any]:
    """Return active pipeline configuration, adapter inventory, and GPU info."""
    return _build_system_info()


@app.post("/api/system/asr-switch")
def switch_asr_backbone(payload: AsrSwitchRequest) -> dict[str, Any]:
    """Switch active Whisper backbone & LoRA adapter folder in local mode."""
    if settings.USE_CELERY:
        raise HTTPException(
            status_code=409,
            detail="Model switching is disabled while USE_CELERY=true. Restart the Celery worker or run in local mode.",
        )

    allowed_backbones = {
        "sajilck/whisper-small-malayalam-v2",
        "openai/whisper-large-v3-turbo",
        settings.ASR_BACKBONE_MODEL_ID,
    }
    if payload.backbone not in allowed_backbones:
        raise HTTPException(
            status_code=400,
            detail=f"Backbone '{payload.backbone}' is not in the allowlist: {sorted(allowed_backbones)}",
        )

    repo_root = settings.MODEL_REPO_DIR.resolve()
    if payload.adapters_dir:
        candidate = Path(payload.adapters_dir)
        if not candidate.is_absolute():
            candidate = BASE_DIR / candidate
        resolved_adapters = candidate.resolve()
        try:
            resolved_adapters.relative_to(repo_root)
        except ValueError as exc:
            raise HTTPException(
                status_code=400,
                detail="adapters_dir must reside inside model_repository/.",
            ) from exc
    else:
        if "turbo" in payload.backbone.lower() and settings.LORA_ADAPTERS_TURBO_DIR.exists():
            resolved_adapters = settings.LORA_ADAPTERS_TURBO_DIR
        elif "small" in payload.backbone.lower() and settings.LORA_ADAPTERS_SMALL_DIR.exists():
            resolved_adapters = settings.LORA_ADAPTERS_SMALL_DIR
        else:
            resolved_adapters = settings.MODEL_REPO_DIR / "lora_adapters"

    with GPU_PIPELINE_LOCK:
        stage3_asr.unload_asr_model()
        with CONFIG_LOCK:
            settings.ASR_BACKBONE_MODEL_ID = payload.backbone
            settings.LORA_ADAPTERS_DIR = resolved_adapters

    return {
        "status": "switched",
        "system": _build_system_info(),
    }


@app.post("/api/process")
async def process_audio(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    """Accept an audio upload, create a DB job, and trigger the 5-stage pipeline."""
    if not file.filename:
        raise HTTPException(status_code=400, detail="Audio filename is required.")

    ext = Path(file.filename).suffix.lower()
    if ext not in settings.ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported audio format '{ext}'. Allowed: {', '.join(settings.ALLOWED_EXTENSIONS)}",
        )

    if settings.USE_CELERY:
        try:
            import redis

            redis.Redis.from_url(settings.REDIS_URL, socket_connect_timeout=1.5).ping()
        except Exception as exc:
            raise HTTPException(
                status_code=503,
                detail=f"Redis is unreachable at {settings.REDIS_URL}. Start Redis or set USE_CELERY=false. ({exc})",
            ) from exc

    job_id = str(uuid.uuid4())
    safe_name = _sanitize_filename(file.filename)
    dest_path = settings.UPLOAD_DIR / f"{job_id}_{safe_name}"

    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded audio file is empty.")

    dest_path.write_bytes(content)

    queue_mode = "celery" if settings.USE_CELERY else "local"
    job = ProcessingJob(
        id=job_id,
        filename=safe_name,
        audio_path=str(dest_path),
        status="queued",
        queue_mode=queue_mode,
        progress_pct=0,
        current_stage_label="Queued",
    )
    db.add(job)
    db.commit()
    db.refresh(job)

    if settings.USE_CELERY:
        task = process_audio_task.delay(job.id)
        job.celery_task_id = task.id
        db.commit()
    else:
        background_tasks.add_task(execute_pipeline_job, job.id, "local")

    return {
        "job_id": job.id,
        "status": job.status,
        "queue_mode": queue_mode,
        "celery_task_id": job.celery_task_id,
    }


@app.get("/api/status/{job_id}")
def get_job_status(job_id: str, db: Session = Depends(get_db)) -> dict[str, Any]:
    """Return current processing status and pipeline outputs for a job."""
    job = db.query(ProcessingJob).filter(ProcessingJob.id == job_id).first()
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")
    return _serialize_job_status(job)


@app.get("/api/jobs")
def list_recent_jobs(
    limit: int = Query(default=20, ge=1, le=100),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    """Return recent processing jobs ordered newest first."""
    capped = min(limit, settings.MAX_JOB_HISTORY)
    jobs = (
        db.query(ProcessingJob)
        .order_by(ProcessingJob.created_at.desc())
        .limit(capped)
        .all()
    )
    items = []
    for j in jobs:
        timings = json.loads(j.stage_timings) if j.stage_timings else {}
        items.append(
            {
                "job_id": j.id,
                "filename": j.filename,
                "created_at": j.created_at.isoformat() if j.created_at else None,
                "status": j.status,
                "queue_mode": j.queue_mode or "local",
                "detected_dialect": j.detected_dialect,
                "confidence": j.lid_confidence,
                "asr_model_used": j.asr_model_used,
                "lora_adapter_used": j.lora_adapter_used,
                "normalizer_stage": j.normalizer_stage,
                "tts_engine_used": j.tts_engine_used,
                "total_ms": timings.get("total_ms"),
                "verbatim_text": j.verbatim_text,
                "standard_text": j.standard_text,
            }
        )
    return {"jobs": items}


@app.get("/api/audio/{job_id}/{kind}")
def get_job_audio(
    job_id: str,
    kind: str,
    db: Session = Depends(get_db),
) -> FileResponse:
    """Serve input, conditioned, or TTS audio for a job with strict kind validation."""
    if kind not in {"input", "conditioned", "tts"}:
        raise HTTPException(
            status_code=400,
            detail="Invalid audio kind. Must be 'input', 'conditioned', or 'tts'.",
        )

    safe_job_id = Path(job_id).name
    if safe_job_id != job_id:
        raise HTTPException(status_code=400, detail="Invalid job_id.")

    job = db.query(ProcessingJob).filter(ProcessingJob.id == safe_job_id).first()
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found.")

    if kind == "input":
        target = Path(job.audio_path)
    elif kind == "conditioned":
        target = settings.CONDITIONED_DIR / f"{safe_job_id}.wav"
    else:
        target = (
            Path(job.tts_audio_path)
            if job.tts_audio_path
            else settings.OUTPUTS_DIR / f"{safe_job_id}_tts.wav"
        )

    if not target.exists():
        raise HTTPException(status_code=404, detail=f"{kind} audio file not found.")

    media = "audio/wav" if target.suffix.lower() == ".wav" else "application/octet-stream"
    return FileResponse(path=target, media_type=media, filename=target.name)


@app.get("/api/audio/{filename}")
def get_synthesized_audio(filename: str) -> FileResponse:
    """Legacy Phase 1-3 route serving synthesized .wav audio."""
    safe_name = Path(filename).name
    if safe_name != filename or not safe_name.lower().endswith(".wav"):
        raise HTTPException(status_code=400, detail="Invalid audio filename.")

    for directory in (settings.OUTPUTS_DIR, settings.SYNTHESIZED_DIR):
        candidate = directory / safe_name
        if candidate.exists():
            return FileResponse(path=candidate, media_type="audio/wav", filename=safe_name)

    raise HTTPException(status_code=404, detail="Synthesized audio file not found.")


@app.get("/api/eval-report")
def get_eval_reports() -> dict[str, Any]:
    """Read all storage/eval_report*.json files for benchmark comparison."""
    storage_dir = BASE_DIR / "storage"
    reports: dict[str, Any] = {}
    if storage_dir.exists():
        for path in sorted(storage_dir.glob("eval_report*.json")):
            try:
                reports[path.name] = json.loads(path.read_text(encoding="utf-8"))
            except Exception:
                continue
    return {"reports": reports}


@app.post("/api/feedback")
def submit_feedback(
    payload: FeedbackRequest,
    db: Session = Depends(get_db),
) -> dict[str, str | int]:
    """Store (x, y_w, y_l) preference pair in FeedbackPair for offline DPO training."""
    job = db.query(ProcessingJob).filter(ProcessingJob.id == payload.job_id).first()
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job '{payload.job_id}' not found.")

    pair = FeedbackPair(
        job_id=payload.job_id,
        verbatim_input=payload.verbatim_input,
        chosen_standard=payload.chosen_standard,
        rejected_standard=payload.rejected_standard,
    )
    db.add(pair)
    db.commit()
    db.refresh(pair)

    return {"status": "saved", "feedback_id": pair.id, "job_id": pair.job_id}


def _convert_upload_to_16k_wav(src_bytes: bytes, suffix: str, dst_wav: Path) -> None:
    dst_wav.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(src_bytes)
        tmp_src = Path(tmp.name)
    try:
        cmd = [
            "ffmpeg",
            "-y",
            "-i",
            str(tmp_src),
            "-ac",
            "1",
            "-ar",
            "16000",
            "-acodec",
            "pcm_s16le",
            "-f",
            "wav",
            str(dst_wav),
        ]
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
        if proc.returncode != 0 or not dst_wav.exists():
            raise HTTPException(status_code=400, detail="Audio conversion via ffmpeg failed.")
    finally:
        tmp_src.unlink(missing_ok=True)


@app.get("/api/dataset/stats")
def get_dataset_stats(db: Session = Depends(get_db)) -> dict[str, Any]:
    """Return per-dialect clip count, unique speakers, duration, and DPO FeedbackPair count."""
    meta_csv = settings.DATASET_DIR / "metadata.csv"
    feedback_count = db.query(FeedbackPair).count()

    stats: dict[str, dict[str, Any]] = {
        d: {"clips": 0, "speakers": set(), "total_sec": 0.0}
        for d in ("malabar", "thrissur", "travancore")
    }
    missing_standard = 0
    total_clips = 0

    if meta_csv.exists():
        with DATASET_CSV_LOCK:
            with open(meta_csv, "r", encoding="utf-8-sig", newline="") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    d = (row.get("dialect") or "").strip().lower()
                    spk = (row.get("speaker_id") or "").strip()
                    std = (row.get("standard_text") or "").strip()
                    raw_audio = (row.get("audio_path") or "").strip()
                    if not std:
                        missing_standard += 1
                    if d in stats:
                        stats[d]["clips"] += 1
                        total_clips += 1
                        if spk:
                            stats[d]["speakers"].add(spk)
                        ap = Path(raw_audio)
                        if not ap.is_absolute():
                            ap = BASE_DIR / ap
                        if ap.exists():
                            try:
                                info = sf.info(str(ap))
                                if info.samplerate > 0:
                                    stats[d]["total_sec"] += info.frames / float(info.samplerate)
                            except Exception:
                                pass

    per_dialect = {
        d: {
            "clips": v["clips"],
            "unique_speakers": len(v["speakers"]),
            "total_minutes": round(v["total_sec"] / 60.0, 2),
        }
        for d, v in stats.items()
    }
    return {
        "total_clips": total_clips,
        "missing_standard_count": missing_standard,
        "feedback_pair_count": feedback_count,
        "per_dialect": per_dialect,
    }


@app.post("/api/dataset/prelabel")
async def prelabel_dataset_clip(file: UploadFile = File(...)) -> dict[str, Any]:
    """Convert uploaded audio to temp 16k WAV and run base Whisper for a draft transcript."""
    if not file.filename:
        raise HTTPException(status_code=400, detail="Audio file is required.")
    suffix = Path(file.filename).suffix.lower() or ".wav"
    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded audio is empty.")

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp_wav = Path(tmp.name)

    try:
        _convert_upload_to_16k_wav(content, suffix, tmp_wav)
        info = sf.info(str(tmp_wav))
        duration_sec = round(info.frames / float(info.samplerate), 2) if info.samplerate else 0.0

        with GPU_PIPELINE_LOCK:
            s1 = stage1_audio.run(tmp_wav, f"prelabel_{uuid.uuid4().hex[:8]}")
            s3 = stage3_asr.run(
                s1, {"route_id": "malabar", "low_confidence_fallback": True}
            )
            cond_p = Path(s1["conditioned_audio_path"])
            cond_p.unlink(missing_ok=True)

        return {
            "draft_verbatim_text": s3.get("verbatim_text", ""),
            "duration_sec": duration_sec,
        }
    finally:
        tmp_wav.unlink(missing_ok=True)


@app.post("/api/dataset/record")
async def record_dataset_clip(
    file: UploadFile = File(...),
    dialect: str = Form(...),
    speaker_id: str = Form(...),
    verbatim_text: str = Form(...),
    standard_text: str = Form(""),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    """Save a labeled 16 kHz mono WAV into dataset/audio/ and append to dataset/metadata.csv."""
    clean_dialect = dialect.strip().lower()
    if clean_dialect not in ALLOWED_DIALECTS:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid dialect '{dialect}'. Must be one of {sorted(ALLOWED_DIALECTS)}.",
        )

    clean_speaker = re.sub(r"[^A-Za-z0-9_-]", "_", speaker_id.strip())
    if not clean_speaker:
        raise HTTPException(status_code=400, detail="speaker_id is required.")

    clean_verbatim = unicodedata.normalize("NFC", verbatim_text.strip())
    clean_standard = unicodedata.normalize("NFC", standard_text.strip())
    if not clean_verbatim:
        raise HTTPException(status_code=400, detail="verbatim_text is required.")

    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded audio is empty.")

    audio_dir = (settings.DATASET_DIR / "audio").resolve()
    audio_dir.mkdir(parents=True, exist_ok=True)
    filename = f"{clean_dialect}_{clean_speaker}_{uuid.uuid4().hex[:8]}.wav"
    dest_wav = (audio_dir / filename).resolve()
    if not dest_wav.is_relative_to(audio_dir):
        raise HTTPException(status_code=400, detail="Invalid destination audio path.")

    suffix = Path(file.filename or "clip.wav").suffix.lower() or ".wav"
    _convert_upload_to_16k_wav(content, suffix, dest_wav)

    rel_audio = f"dataset/audio/{filename}"
    meta_csv = settings.DATASET_DIR / "metadata.csv"

    with DATASET_CSV_LOCK:
        write_header = not meta_csv.exists() or meta_csv.stat().st_size == 0
        with open(meta_csv, "a", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=[
                    "audio_path",
                    "speaker_id",
                    "dialect",
                    "verbatim_text",
                    "standard_text",
                ],
            )
            if write_header:
                writer.writeheader()
            writer.writerow(
                {
                    "audio_path": rel_audio,
                    "speaker_id": clean_speaker,
                    "dialect": clean_dialect,
                    "verbatim_text": clean_verbatim,
                    "standard_text": clean_standard,
                }
            )

    return {
        "status": "saved",
        "clip": {
            "audio_path": rel_audio,
            "speaker_id": clean_speaker,
            "dialect": clean_dialect,
            "verbatim_text": clean_verbatim,
            "standard_text": clean_standard,
        },
        "stats": get_dataset_stats(db),
    }


# Optional same-origin static frontend serving (used in Hugging Face Spaces Docker)
_FRONTEND_DIST = BASE_DIR / "frontend" / "dist"
if os.getenv("SERVE_FRONTEND", "false").lower() == "true" and _FRONTEND_DIST.exists():
    app.mount("/", StaticFiles(directory=str(_FRONTEND_DIST), html=True), name="frontend")
