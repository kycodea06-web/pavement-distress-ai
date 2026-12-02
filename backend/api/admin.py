"""Admin API router: Rule Engine config, latency telemetry logs, AI models, and GIS segments."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml
from fastapi import APIRouter, Body, Depends, Query
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from backend.core.errors import ErrorCode, PavementAPIError
from backend.core.logging import read_pipeline_logs
from backend.models.database import RoadSegment, get_db

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RULES_CONFIG_PATH = PROJECT_ROOT / "configs" / "rules_config.yaml"
STAGE1_MODEL_DIR = PROJECT_ROOT / "backend" / "models" / "stage1_yolov8n"
STAGE2_MODEL_DIR = PROJECT_ROOT / "backend" / "models" / "stage2_segmentation"
STAGE1_THRESHOLDS_PATH = (
    PROJECT_ROOT / "experiments" / "exp01_yolov8n" / "eval_outputs" / "stage4_optimal_thresholds.json"
)
STAGE1_BENCHMARK_PATH = (
    PROJECT_ROOT / "experiments" / "exp01_yolov8n" / "onnx_benchmark_results.json"
)

router = APIRouter(prefix="/api/v1/admin", tags=["Admin"])


class RulesConfigUpdateRequest(BaseModel):
    """Payload to update configs/rules_config.yaml either by structured dict or raw YAML."""

    config: Optional[Dict[str, Any]] = Field(default=None)
    raw_yaml: Optional[str] = Field(default=None)


def _read_json_safe(path: Path) -> Optional[Dict[str, Any]]:
    if not path.is_file():
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


@router.get("/rules")
def get_rules_config() -> Dict[str, Any]:
    """Read current Rule Engine configuration from configs/rules_config.yaml."""
    if not RULES_CONFIG_PATH.is_file():
        raise PavementAPIError(
            ErrorCode.NOT_FOUND,
            f"Không tìm thấy tệp cấu hình {RULES_CONFIG_PATH}.",
        )
    raw_text = RULES_CONFIG_PATH.read_text(encoding="utf-8")
    parsed = yaml.safe_load(raw_text)
    return {"path": str(RULES_CONFIG_PATH), "config": parsed, "raw_yaml": raw_text}


@router.put("/rules")
def update_rules_config(payload: RulesConfigUpdateRequest = Body(...)) -> Dict[str, Any]:
    """Validate and persist updated Rule Engine thresholds to configs/rules_config.yaml."""
    if payload.raw_yaml is not None:
        try:
            parsed = yaml.safe_load(payload.raw_yaml)
        except yaml.YAMLError as exc:
            raise PavementAPIError(
                ErrorCode.VALIDATION_ERROR,
                f"YAML không hợp lệ: {exc}",
            ) from exc
    elif payload.config is not None:
        parsed = payload.config
    else:
        raise PavementAPIError(
            ErrorCode.VALIDATION_ERROR,
            "Cần cung cấp 'config' hoặc 'raw_yaml'.",
        )

    if not isinstance(parsed, dict) or "confidence_gates" not in parsed or "road_profiles" not in parsed:
        raise PavementAPIError(
            ErrorCode.VALIDATION_ERROR,
            "Cấu hình thiếu khóa bắt buộc 'confidence_gates' hoặc 'road_profiles'.",
        )

    dumped = yaml.safe_dump(parsed, allow_unicode=True, sort_keys=False)
    RULES_CONFIG_PATH.write_text(dumped, encoding="utf-8")
    return {
        "message": "Đã lưu cấu hình Rule Engine thành công.",
        "config": parsed,
        "raw_yaml": dumped,
    }


@router.get("/logs")
def get_latency_logs(limit: int = Query(default=100, ge=1, le=500)) -> Dict[str, Any]:
    """Return recent Section 3.5 structured JSON latency telemetry logs."""
    logs = read_pipeline_logs(limit=limit)
    return {"count": len(logs), "logs": logs}


@router.get("/models")
def get_active_models() -> Dict[str, Any]:
    """Return metadata, thresholds, and artifact status for Stage 1 & Stage 2 AI models."""
    s1_card = _read_json_safe(STAGE1_MODEL_DIR / "model_card.json") or {}
    s1_thresh = _read_json_safe(STAGE1_THRESHOLDS_PATH) or {}
    s1_bench = _read_json_safe(STAGE1_BENCHMARK_PATH) or {}
    s2_card = _read_json_safe(STAGE2_MODEL_DIR / "model_card.json") or {}

    s1_fp16 = STAGE1_MODEL_DIR / "best_stage1_yolov8n_fp16.onnx"
    s2_fp16 = STAGE2_MODEL_DIR / str(s2_card.get("model_name", "deeplabv3plus_resnet34_roi_fp16.onnx"))

    return {
        "models": [
            {
                "stage": "stage1",
                "model_name": s1_card.get("model_name", "stage1-edge-road-distress-yolov8n"),
                "version": s1_card.get("version", "1.0.0"),
                "backbone": s1_card.get("backbone"),
                "weights_file": s1_fp16.name,
                "weights_ready": s1_fp16.is_file(),
                "weights_size_mb": round(s1_fp16.stat().st_size / (1024 * 1024), 2)
                if s1_fp16.is_file()
                else None,
                "input_size": s1_card.get("input_size"),
                "thresholds": {
                    "tau_det": s1_thresh.get("tau_det"),
                    "iou_nms": s1_thresh.get("iou_nms"),
                },
                "metrics": s1_card.get("evaluation_summary_exp01"),
                "benchmark": s1_bench,
                "created_at": s1_card.get("created_at"),
            },
            {
                "stage": "stage2",
                "model_name": s2_card.get("model_name", "deeplabv3plus_resnet34_roi_fp16.onnx"),
                "version": s2_card.get("git_commit", "mvp-stage2-roi-v1.0"),
                "backbone": f"{s2_card.get('architecture', 'deeplabv3plus')} ({s2_card.get('backbone', 'resnet34')})",
                "weights_file": s2_fp16.name,
                "weights_ready": s2_fp16.is_file(),
                "weights_size_mb": round(s2_fp16.stat().st_size / (1024 * 1024), 2)
                if s2_fp16.is_file()
                else None,
                "input_size": s2_card.get("input_size"),
                "thresholds": s2_card.get("threshold_config"),
                "metrics": s2_card.get("evaluation_metrics_test"),
                "created_at": s2_card.get("created_at"),
            },
        ]
    }


@router.get("/segments")
def list_admin_segments(db: Session = Depends(get_db)) -> Dict[str, Any]:
    """List all GIS road_segments registered in PostgreSQL/PostGIS."""
    rows: List[RoadSegment] = (
        db.query(RoadSegment)
        .order_by(RoadSegment.route_code.asc(), RoadSegment.km_start.asc())
        .all()
    )
    return {
        "count": len(rows),
        "items": [
            {
                "segment_id": str(r.segment_id),
                "route_code": r.route_code,
                "km_start": r.km_start,
                "km_end": r.km_end,
                "managing_unit": r.managing_unit,
                "road_surface_type": r.road_surface_type.value
                if hasattr(r.road_surface_type, "value")
                else str(r.road_surface_type),
            }
            for r in rows
        ],
    }
