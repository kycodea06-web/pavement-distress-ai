"""Asynchronous Cascade Pipeline router: POST /api/v1/analyze/video & GET /api/v1/jobs/{job_id}."""

from __future__ import annotations

import shutil
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
from fastapi import APIRouter, BackgroundTasks, Depends, File, Form, HTTPException, UploadFile
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from backend.core.errors import ErrorCode, PavementAPIError
from backend.core.logging import get_structured_logger, log_pipeline_job
from backend.core.storage import IPM_DIR, MASK_DIR, ROI_DIR, UPLOAD_DIR, ensure_storage_dirs
from backend.models.database import (
    InspectionSession,
    RoadDistress,
    SegmentationMeasurement,
    SessionLocal,
    get_db,
)
from backend.schemas.jobs import (
    JobAnalyzeResponse,
    JobStatusEnum,
    JobStatusResponse,
    JobStepProgress,
)
from backend.services.decision_service import DecisionService
from backend.services.deduplication_service import DeduplicationService
from backend.services.detection_service import EdgeDetectionService
from backend.services.gis_service import GISMappingService
from backend.services.ingestion_service import (
    ALLOWED_GPS_EXTENSIONS,
    ALLOWED_VIDEO_EXTENSIONS,
    IngestionService,
)
from backend.services.ipm_service import IPMService
from backend.services.quantification_service import QuantificationService
from backend.services.segmentation_service import SegmentationService
from backend.services.sheets_export_service import GoogleSheetsExportService

router = APIRouter(prefix="/api/v1", tags=["Analysis & Jobs"])
logger = get_structured_logger("pavement_distress_ai.pipeline")

_JOB_LOCK = threading.Lock()
_JOBS: Dict[str, Dict[str, Any]] = {}

_detector_instance: Optional[EdgeDetectionService] = None
_segmenter_instance: Optional[SegmentationService] = None
_model_init_lock = threading.Lock()


def get_stage1_detector() -> EdgeDetectionService:
    """Thread-safe lazy singleton for Stage 1 YOLOv8n FP16 ONNX service."""
    global _detector_instance
    if _detector_instance is None:
        with _model_init_lock:
            if _detector_instance is None:
                _detector_instance = EdgeDetectionService(roi_storage_dir=ROI_DIR)
    return _detector_instance


def get_stage2_segmenter() -> SegmentationService:
    """Thread-safe lazy singleton for Stage 2 DeepLabV3+ FP16 ONNX service."""
    global _segmenter_instance
    if _segmenter_instance is None:
        with _model_init_lock:
            if _segmenter_instance is None:
                _segmenter_instance = SegmentationService(mask_storage_dir=MASK_DIR)
    return _segmenter_instance


def _default_steps() -> List[Dict[str, str]]:
    return [
        {"key": "extract_gps", "label": "Trích xuất khung hình & Đồng bộ tọa độ GPS", "status": "pending"},
        {"key": "quality_gate", "label": "Kiểm tra chất lượng ảnh (Quality Gate)", "status": "pending"},
        {"key": "stage1_detect", "label": "Stage 1 – YOLOv8n phát hiện nhanh & Cắt vùng ROI", "status": "pending"},
        {"key": "dedup_ipm", "label": "Lọc trùng không gian & Hiệu chỉnh phối cảnh phẳng (IPM)", "status": "pending"},
        {"key": "stage2_quantify", "label": "Stage 2 – Tách viền điểm ảnh (Mask) & Đo kích thước thực", "status": "pending"},
        {"key": "gis_rule_engine", "label": "Ánh xạ Cột Km & Đánh giá rủi ro PMS", "status": "pending"},
    ]


def _update_job(job_id: str, **updates: Any) -> None:
    with _JOB_LOCK:
        if job_id in _JOBS:
            _JOBS[job_id].update(updates)
            _JOBS[job_id]["updated_at"] = datetime.now(timezone.utc)


def _set_step_status(job_id: str, step_key: str, step_status: str) -> None:
    with _JOB_LOCK:
        job = _JOBS.get(job_id)
        if not job:
            return
        for step in job["steps"]:
            if step["key"] == step_key:
                step["status"] = step_status
                break
        job["updated_at"] = datetime.now(timezone.utc)


def _run_video_analysis_pipeline(
    *,
    job_id: str,
    session_id: str,
    video_path: Path,
    gps_path: Path,
    sample_fps: float,
    road_profile: str,
) -> None:
    """Execute full 2-stage Cascade pipeline in background with structured logging."""
    t_job_start = time.perf_counter()
    total_frames = 0
    valid_frames = 0
    detections_count = 0
    unique_distresses_count = 0
    unknown_flagged_count = 0
    stage1_latency_ms = 0.0
    ipm_latency_ms = 0.0
    stage2_latency_ms = 0.0
    db_gis_latency_ms = 0.0
    model_versions: Dict[str, str] = {}

    db = SessionLocal()
    try:
        ingestion = IngestionService()
        detector = get_stage1_detector()
        segmenter = get_stage2_segmenter()
        ipm_svc = IPMService(storage_dir=IPM_DIR, default_output_size=256)
        quantifier = QuantificationService()
        dedup_svc = DeduplicationService(spatial_radius_m=2.5)
        gis_svc = GISMappingService()
        decision_svc = DecisionService(road_profile=road_profile)

        model_versions = {
            "stage1": f"{detector.model_card['model_name']}:{detector.model_card['version']}",
            "stage2": segmenter.card["model_name"],
        }

        # Step 1 & 2: Video ingestion, GPS sync, Quality Gate
        _update_job(
            job_id,
            status=JobStatusEnum.EXTRACTING,
            progress_pct=10,
            current_step="Trích xuất khung hình & Đồng bộ tọa độ GPS",
            model_versions=model_versions,
        )
        _set_step_status(job_id, "extract_gps", "in_progress")
        ingested = ingestion.extract_and_sync_frames(
            video_path=video_path,
            gps_path=gps_path,
            sample_fps=sample_fps,
            fail_if_all_low_quality=True,
        )
        total_frames = int(ingested["total_frames"])
        valid_frames = int(ingested["valid_frames"])
        unknown_flagged_count += int(ingested["unknown_quality_frames"])
        _set_step_status(job_id, "extract_gps", "done")
        _set_step_status(job_id, "quality_gate", "done")

        # Step 3: Stage 1 Detection + Deduplication
        _update_job(
            job_id,
            status=JobStatusEnum.STAGE1_DETECTING,
            progress_pct=35,
            current_step="Stage 1 – YOLOv8n phát hiện nhanh & Lọc trùng không gian",
            total_frames=total_frames,
            valid_frames=valid_frames,
        )
        _set_step_status(job_id, "stage1_detect", "in_progress")
        _set_step_status(job_id, "dedup_ipm", "in_progress")

        unique_best_map: Dict[str, Dict[str, Any]] = {}
        laplacian_cache: Dict[str, float] = {}

        for frame_item in ingested["frames"]:
            if not frame_item["quality_pass"]:
                continue

            t_s1 = time.perf_counter()
            s1_res = detector.process_frame(
                img_bgr=frame_item["image_bgr"],
                frame_index=frame_item["frame_index"],
                session_id=session_id,
                gps=frame_item["gps"],
                tilt_angle=frame_item["tilt_angle"],
                bypass_quality_gate=True,
                save_roi=True,
            )
            stage1_latency_ms += (time.perf_counter() - t_s1) * 1000.0

            dets = s1_res.get("detections", [])
            if not dets:
                continue

            detections_count += len(dets)
            det_by_id = {str(d["detection_id"]): d for d in dets}

            t_db = time.perf_counter()
            dedup_results = dedup_svc.process_frame_detections(
                db=db,
                session_id=session_id,
                frame_index=frame_item["frame_index"],
                detections=dets,
                captured_at=frame_item["captured_at"],
                laplacian_cache=laplacian_cache,
            )
            db_gis_latency_ms += (time.perf_counter() - t_db) * 1000.0

            for res in dedup_results:
                d_id = res["distress_id"]
                best_det_id = res["best_detection_id"]
                if best_det_id in det_by_id:
                    best_det = det_by_id[best_det_id]
                    unique_best_map[d_id] = {
                        "detection": best_det,
                        "hit_count": res["track_hit_count"],
                        "hdop": frame_item["hdop"],
                        "gps": frame_item["gps"],
                    }
                elif d_id in unique_best_map:
                    unique_best_map[d_id]["hit_count"] = max(
                        unique_best_map[d_id]["hit_count"], res["track_hit_count"]
                    )

        _set_step_status(job_id, "stage1_detect", "done")
        unique_distresses_count = len(unique_best_map)

        # Step 4, 5, 6: GIS Mapping, IPM Rectification, Stage 2 Segmentation, Quantification, Rule Engine
        _update_job(
            job_id,
            status=JobStatusEnum.STAGE2_SEGMENTING,
            progress_pct=65,
            current_step="IPM, Stage 2 Segmentation & Đánh giá rủi ro PMS",
            detections_count=detections_count,
            unique_distresses_count=unique_distresses_count,
            unknown_flagged_count=unknown_flagged_count,
        )
        _set_step_status(job_id, "stage2_quantify", "in_progress")
        _set_step_status(job_id, "gis_rule_engine", "in_progress")

        ipm_cfg, base_px_to_mm = ipm_svc.get_session_calibration(db=db, session_id=session_id)

        for distress_id_str, info in unique_best_map.items():
            best_det = info["detection"]
            distress_uuid = uuid.UUID(distress_id_str)
            distress_row = (
                db.query(RoadDistress)
                .filter(RoadDistress.distress_id == distress_uuid)
                .first()
            )
            if distress_row is None:
                continue

            # GIS chainage snap
            t_gis = time.perf_counter()
            gis_hit = gis_svc.map_point_to_segment(
                db=db,
                latitude=distress_row.latitude,
                longitude=distress_row.longitude,
            )
            if gis_hit is not None:
                distress_row.segment_id = gis_hit["segment_id"]
                distress_row.chainage_km = gis_hit["chainage_km"]
                db.commit()
            db_gis_latency_ms += (time.perf_counter() - t_gis) * 1000.0

            roi_bgr = cv2.imread(str(best_det["roi_path"]), cv2.IMREAD_COLOR)
            if roi_bgr is None:
                continue

            # IPM Top-down rectification (256x256)
            t_ipm = time.perf_counter()
            ipm_res = ipm_svc.rectify_roi(
                roi_bgr=roi_bgr,
                ipm_config=ipm_cfg,
                output_size=256,
                roi_crop_xyxy=best_det.get("roi_crop_xyxy"),
                base_pixel_to_mm_scale=base_px_to_mm or 2.0,
                session_id=session_id,
                filename=f"ipm_{distress_id_str[:8]}_{best_det['frame_index']:06d}.png",
            )
            ipm_latency_ms += (time.perf_counter() - t_ipm) * 1000.0

            # Stage 2 Segmentation
            t_s2 = time.perf_counter()
            seg_res = segmenter.predict(
                ipm_roi_bgr=ipm_res["ipm_image"],
                save_mask=True,
                session_id=session_id,
                filename=f"mask_{distress_id_str[:8]}_{best_det['frame_index']:06d}.png",
            )
            eff_scale = float(ipm_res.get("effective_pixel_to_mm_scale") or base_px_to_mm or 2.0)
            quant_res = quantifier.quantify_geometry(
                binary_mask=seg_res["binary_mask"],
                pixel_to_mm_scale=eff_scale,
                damage_type=best_det["label"],
            )
            stage2_latency_ms += (time.perf_counter() - t_s2) * 1000.0

            t_db2 = time.perf_counter()
            measurement_row = SegmentationMeasurement(
                measurement_id=uuid.uuid4(),
                distress_id=distress_uuid,
                detection_id=uuid.UUID(str(best_det["detection_id"])),
                ipm_image_path=str(ipm_res["ipm_image_path"] or ""),
                mask_image_path=str(seg_res["mask_image_path"] or ""),
                mask_pixel_count=int(quant_res["mask_pixel_count"]),
                length_m=float(quant_res["length_m"]),
                width_mm=float(quant_res["width_mm"]),
                area_m2=float(quant_res["area_m2"]),
                stage2_confidence=float(seg_res["stage2_confidence"]),
                model_version=str(seg_res["model_version"]),
            )
            db.add(measurement_row)
            db.commit()
            db.refresh(measurement_row)

            assessment_row = decision_svc.assess_and_persist(
                db=db,
                distress_id=distress_uuid,
                measurement_id=measurement_row.measurement_id,
                damage_type=best_det["label"],
                length_m=quant_res["length_m"],
                width_mm=quant_res["width_mm"],
                area_m2=quant_res["area_m2"],
                stage1_confidence=float(best_det["stage1_confidence"]),
                stage2_confidence=float(seg_res["stage2_confidence"]),
                mask_pixel_count=int(quant_res["mask_pixel_count"]),
                gps_valid=True,
                image_quality_pass=True,
                gps_hdop=info["hdop"],
                confirming_frames=int(info["hit_count"]),
                road_profile=road_profile,
            )
            if assessment_row.risk_level.value == "UNKNOWN":
                unknown_flagged_count += 1
            db_gis_latency_ms += (time.perf_counter() - t_db2) * 1000.0

        # Close inspection session timestamp
        session_row = (
            db.query(InspectionSession)
            .filter(InspectionSession.session_id == uuid.UUID(session_id))
            .first()
        )
        if session_row is not None:
            session_row.ended_at = datetime.now(timezone.utc)
            db.commit()

        _set_step_status(job_id, "dedup_ipm", "done")
        _set_step_status(job_id, "stage2_quantify", "done")
        _set_step_status(job_id, "gis_rule_engine", "done")

        total_latency_ms = (time.perf_counter() - t_job_start) * 1000.0
        latencies = {
            "stage1_latency_ms": round(stage1_latency_ms, 2),
            "ipm_latency_ms": round(ipm_latency_ms, 2),
            "stage2_latency_ms": round(stage2_latency_ms, 2),
            "db_gis_latency_ms": round(db_gis_latency_ms, 2),
            "total_latency_ms": round(total_latency_ms, 2),
        }

        _update_job(
            job_id,
            status=JobStatusEnum.DONE,
            progress_pct=100,
            current_step="Hoàn tất phân tích tuyến đường",
            total_frames=total_frames,
            valid_frames=valid_frames,
            detections_count=detections_count,
            unique_distresses_count=unique_distresses_count,
            unknown_flagged_count=unknown_flagged_count,
            latencies_ms=latencies,
            model_versions=model_versions,
        )

        log_pipeline_job(
            logger,
            job_id=job_id,
            session_id=session_id,
            total_frames=total_frames,
            valid_frames=valid_frames,
            stage1_latency_ms=stage1_latency_ms,
            ipm_latency_ms=ipm_latency_ms,
            stage2_latency_ms=stage2_latency_ms,
            db_gis_latency_ms=db_gis_latency_ms,
            total_latency_ms=total_latency_ms,
            detections_count=detections_count,
            unique_distresses_count=unique_distresses_count,
            unknown_flagged_count=unknown_flagged_count,
            model_versions=model_versions,
            error_code=None,
        )

        try:
            GoogleSheetsExportService().export_session_results(
                db=db,
                job_id=job_id,
                session_id=session_id,
                road_profile=road_profile,
                total_frames=total_frames,
                valid_frames=valid_frames,
                detections_count=detections_count,
                unique_distresses_count=unique_distresses_count,
                unknown_flagged_count=unknown_flagged_count,
                total_latency_ms=total_latency_ms,
            )
        except Exception as exc:
            logger.warning(
                f"Google Sheets export failed for job {job_id}: {type(exc).__name__}: {exc}",
                extra={
                    "structured_fields": {
                        "job_id": job_id,
                        "session_id": session_id,
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                },
            )

    except PavementAPIError as exc:
        total_latency_ms = (time.perf_counter() - t_job_start) * 1000.0
        _update_job(
            job_id,
            status=JobStatusEnum.FAILED,
            error_code=exc.error_code.value,
            error_message=exc.message,
            current_step=f"Lỗi: {exc.error_code.value}",
        )
        log_pipeline_job(
            logger,
            job_id=job_id,
            session_id=session_id,
            total_frames=total_frames,
            valid_frames=valid_frames,
            total_latency_ms=total_latency_ms,
            model_versions=model_versions,
            error_code=exc.error_code.value,
        )
    except SQLAlchemyError:
        total_latency_ms = (time.perf_counter() - t_job_start) * 1000.0
        _update_job(
            job_id,
            status=JobStatusEnum.FAILED,
            error_code=ErrorCode.DATABASE_FAILURE.value,
            error_message="Lỗi truy vấn hoặc lưu trữ cơ sở dữ liệu PostgreSQL/PostGIS.",
            current_step="Lỗi cơ sở dữ liệu",
        )
        log_pipeline_job(
            logger,
            job_id=job_id,
            session_id=session_id,
            total_frames=total_frames,
            valid_frames=valid_frames,
            total_latency_ms=total_latency_ms,
            model_versions=model_versions,
            error_code=ErrorCode.DATABASE_FAILURE.value,
        )
    except ValueError as exc:
        err_msg = str(exc)
        err_code = (
            ErrorCode.IPM_CALIBRATION_MISSING.value
            if "IPM_CALIBRATION_MISSING" in err_msg
            else ErrorCode.MODEL_INFERENCE_FAILURE.value
        )
        total_latency_ms = (time.perf_counter() - t_job_start) * 1000.0
        _update_job(
            job_id,
            status=JobStatusEnum.FAILED,
            error_code=err_code,
            error_message=err_msg,
            current_step=f"Lỗi: {err_code}",
        )
        log_pipeline_job(
            logger,
            job_id=job_id,
            session_id=session_id,
            total_frames=total_frames,
            valid_frames=valid_frames,
            total_latency_ms=total_latency_ms,
            model_versions=model_versions,
            error_code=err_code,
        )
    except Exception:
        total_latency_ms = (time.perf_counter() - t_job_start) * 1000.0
        _update_job(
            job_id,
            status=JobStatusEnum.FAILED,
            error_code=ErrorCode.MODEL_INFERENCE_FAILURE.value,
            error_message="Lỗi suy luận hoặc xử lý pipeline trên máy chủ.",
            current_step="Lỗi xử lý pipeline",
        )
        log_pipeline_job(
            logger,
            job_id=job_id,
            session_id=session_id,
            total_frames=total_frames,
            valid_frames=valid_frames,
            total_latency_ms=total_latency_ms,
            model_versions=model_versions,
            error_code=ErrorCode.MODEL_INFERENCE_FAILURE.value,
        )
    finally:
        db.close()


@router.post("/analyze/video", response_model=JobAnalyzeResponse, status_code=202)
async def analyze_video(
    background_tasks: BackgroundTasks,
    video: UploadFile = File(...),
    gps_file: UploadFile = File(...),
    session_id: str = Form(...),
    sample_fps: float = Form(2.0),
    road_profile: str = Form("national_highway"),
    privacy_blur: bool = Form(False),
    db: Session = Depends(get_db),
) -> JobAnalyzeResponse:
    """
    Upload dashcam/smartphone video + GPS log and launch asynchronous Cascade Pipeline.
    """
    ensure_storage_dirs()

    try:
        session_uuid = uuid.UUID(session_id)
    except ValueError as exc:
        raise PavementAPIError(
            ErrorCode.VALIDATION_ERROR,
            "session_id không đúng định dạng UUID.",
        ) from exc

    session_row = (
        db.query(InspectionSession)
        .filter(InspectionSession.session_id == session_uuid)
        .first()
    )
    if session_row is None:
        raise PavementAPIError(
            ErrorCode.NOT_FOUND,
            f"Không tìm thấy phiên tuần đường {session_id}.",
        )
    if not session_row.ipm_matrix:
        raise PavementAPIError(
            ErrorCode.IPM_CALIBRATION_MISSING,
            f"Phiên {session_id} chưa cấu hình ma trận hiệu chuẩn phối cảnh IPM.",
        )

    v_ext = Path(video.filename or "").suffix.lower()
    g_ext = Path(gps_file.filename or "").suffix.lower()
    if v_ext not in ALLOWED_VIDEO_EXTENSIONS:
        raise PavementAPIError(
            ErrorCode.UNSUPPORTED_FORMAT,
            f"Định dạng video '{v_ext}' không được hỗ trợ (MP4/MOV/AVI/MKV).",
        )
    if g_ext not in ALLOWED_GPS_EXTENSIONS:
        raise PavementAPIError(
            ErrorCode.UNSUPPORTED_FORMAT,
            f"Định dạng GPS '{g_ext}' không được hỗ trợ (CSV/JSON/GPX).",
        )

    job_id = str(uuid.uuid4())
    job_upload_dir = UPLOAD_DIR / job_id
    job_upload_dir.mkdir(parents=True, exist_ok=True)
    saved_video_path = job_upload_dir / f"video{v_ext}"
    saved_gps_path = job_upload_dir / f"gps{g_ext}"

    with open(saved_video_path, "wb") as vf:
        shutil.copyfileobj(video.file, vf)
    with open(saved_gps_path, "wb") as gf:
        shutil.copyfileobj(gps_file.file, gf)

    # Validate file sizes and GPS readability upfront before queueing background work
    ingestion = IngestionService()
    ingestion.validate_files(saved_video_path, saved_gps_path)
    ingestion.parse_gps_log(saved_gps_path)

    now_ts = datetime.now(timezone.utc)
    with _JOB_LOCK:
        _JOBS[job_id] = {
            "job_id": job_id,
            "session_id": str(session_uuid),
            "status": JobStatusEnum.QUEUED,
            "progress_pct": 0,
            "current_step": "Đã tiếp nhận vào hàng đợi xử lý",
            "steps": _default_steps(),
            "total_frames": 0,
            "valid_frames": 0,
            "detections_count": 0,
            "unique_distresses_count": 0,
            "unknown_flagged_count": 0,
            "latencies_ms": {},
            "model_versions": {},
            "error_code": None,
            "error_message": None,
            "created_at": now_ts,
            "updated_at": now_ts,
        }

    background_tasks.add_task(
        _run_video_analysis_pipeline,
        job_id=job_id,
        session_id=str(session_uuid),
        video_path=saved_video_path,
        gps_path=saved_gps_path,
        sample_fps=sample_fps,
        road_profile=road_profile,
    )

    return JobAnalyzeResponse(
        job_id=job_id,
        session_id=str(session_uuid),
        status=JobStatusEnum.QUEUED,
        message="Đã đưa tác vụ phân tích video vào hàng đợi xử lý bất đồng bộ.",
    )


@router.get("/jobs/{job_id}", response_model=JobStatusResponse)
def get_job_status(job_id: str) -> JobStatusResponse:
    """Poll real-time progress and telemetry of a background video analysis job."""
    with _JOB_LOCK:
        job = _JOBS.get(job_id)
        if job is None:
            raise PavementAPIError(
                ErrorCode.NOT_FOUND,
                f"Không tìm thấy job {job_id}.",
            )
        snapshot = {
            **job,
            "steps": [JobStepProgress(**s) for s in job["steps"]],
        }
    return JobStatusResponse(**snapshot)


@router.post("/edge/detect")
async def detect_road_distress_frame(
    file: UploadFile = File(...),
    frame_index: int = Form(0),
    session_id: str = Form("session_01"),
    lat: float = Form(21.028511),
    lon: float = Form(105.804817),
    tilt_angle: float = Form(15.0),
    bypass_quality_gate: bool = Form(False),
) -> Dict[str, Any]:
    """Single-frame Stage 1 YOLOv8n FP16 ONNX endpoint for edge testing."""
    raw_bytes = await file.read()
    np_arr = np.frombuffer(raw_bytes, np.uint8)
    img_bgr = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    if img_bgr is None:
        raise PavementAPIError(
            ErrorCode.UNSUPPORTED_FORMAT,
            "Không thể giải mã tệp ảnh đầu vào.",
        )

    detector = get_stage1_detector()
    return detector.process_frame(
        img_bgr=img_bgr,
        frame_index=frame_index,
        session_id=session_id,
        gps={"lat": lat, "lon": lon},
        tilt_angle=tilt_angle,
        bypass_quality_gate=bypass_quality_gate,
        save_roi=True,
    )
