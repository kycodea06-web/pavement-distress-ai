"""JSON structured logging and persistent latency telemetry (Section 3.5)."""

from __future__ import annotations

import json
import logging
import sys
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from backend.core.storage import STORAGE_ROOT

_LOG_LOCK = threading.Lock()
TELEMETRY_LOG_PATH = STORAGE_ROOT / "logs" / "pipeline_telemetry.jsonl"


class JsonFormatter(logging.Formatter):
    """Format log records as single-line JSON payloads."""

    def format(self, record: logging.LogRecord) -> str:
        payload: Dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        extra_fields = getattr(record, "structured_fields", None)
        if isinstance(extra_fields, dict):
            payload.update(extra_fields)
        return json.dumps(payload, ensure_ascii=False, default=str)


def get_structured_logger(name: str = "pavement_distress_ai") -> logging.Logger:
    """Return a configured JSON structured logger."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(JsonFormatter())
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False
    return logger


def log_pipeline_job(
    logger: logging.Logger,
    *,
    job_id: str,
    session_id: str,
    total_frames: int = 0,
    valid_frames: int = 0,
    stage1_latency_ms: float = 0.0,
    ipm_latency_ms: float = 0.0,
    stage2_latency_ms: float = 0.0,
    db_gis_latency_ms: float = 0.0,
    total_latency_ms: float = 0.0,
    detections_count: int = 0,
    unique_distresses_count: int = 0,
    unknown_flagged_count: int = 0,
    model_versions: Optional[Dict[str, str]] = None,
    error_code: Optional[str] = None,
    distress_id: Optional[str] = None,
    log_file_path: Path = TELEMETRY_LOG_PATH,
) -> Dict[str, Any]:
    """Emit structured log entry containing all mandatory Section 3.5 telemetry fields."""
    fields: Dict[str, Any] = {
        "job_id": job_id,
        "session_id": session_id,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "total_frames": int(total_frames),
        "valid_frames": int(valid_frames),
        "stage1_latency_ms": round(float(stage1_latency_ms), 2),
        "ipm_latency_ms": round(float(ipm_latency_ms), 2),
        "stage2_latency_ms": round(float(stage2_latency_ms), 2),
        "db_gis_latency_ms": round(float(db_gis_latency_ms), 2),
        "total_latency_ms": round(float(total_latency_ms), 2),
        "detections_count": int(detections_count),
        "unique_distresses_count": int(unique_distresses_count),
        "unknown_flagged_count": int(unknown_flagged_count),
        "model_versions": model_versions or {},
        "error_code": error_code,
    }
    if distress_id is not None:
        fields["distress_id"] = distress_id

    level = logging.ERROR if error_code else logging.INFO
    msg = (
        f"Pipeline job {job_id} failed ({error_code})"
        if error_code
        else f"Pipeline job {job_id} completed"
    )
    logger.log(level, msg, extra={"structured_fields": fields})

    try:
        with _LOG_LOCK:
            log_file_path.parent.mkdir(parents=True, exist_ok=True)
            with open(log_file_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(fields, ensure_ascii=False, default=str) + "\n")
    except OSError:
        pass

    return fields


def read_pipeline_logs(
    limit: int = 100,
    log_file_path: Path = TELEMETRY_LOG_PATH,
) -> List[Dict[str, Any]]:
    """Read recent structured pipeline telemetry logs (newest first)."""
    if not log_file_path.is_file():
        return []
    entries: List[Dict[str, Any]] = []
    with _LOG_LOCK:
        with open(log_file_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    entries.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    entries.reverse()
    return entries[:limit]
