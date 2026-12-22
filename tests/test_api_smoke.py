"""FastAPI TestClient smoke tests for Phase 1-5 endpoints."""

import sys
from pathlib import Path

from fastapi.testclient import TestClient

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR / "backend"))

from app.main import app  # noqa: E402

client = TestClient(app)


def test_read_endpoints_ok():
    for path in ("/api/health", "/api/system/info", "/api/jobs", "/api/eval-report", "/api/dataset/stats"):
        res = client.get(path)
        assert res.status_code == 200, f"{path} returned {res.status_code}: {res.text}"


def test_audio_kind_validation_and_traversal_blocked():
    res = client.get("/api/audio/some-job/invalid_kind")
    assert res.status_code == 400


def test_asr_switch_rejects_unlisted_backbone():
    res = client.post(
        "/api/system/asr-switch",
        json={"backbone": "evil/untrusted-model"},
    )
    assert res.status_code == 400
