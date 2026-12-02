"""Shared ORM query and evidence serialization helpers for distress & GIS map APIs."""

from __future__ import annotations

from typing import Any, Dict, List, Optional
from uuid import UUID

from sqlalchemy.orm import Session

from backend.core.storage import to_static_url
from backend.models.database import (
    DamageTypeEnum,
    DistressStatusEnum,
    FrameDetection,
    RiskAssessment,
    RiskLevelEnum,
    RoadDistress,
    RoadSegment,
    SegmentationMeasurement,
)
from backend.schemas.distresses import (
    ConfidenceBreakdown,
    DistressDetailResponse,
    DistressListItem,
    FrameDetectionEvidence,
)


def _enum_str(val: Any) -> Optional[str]:
    if val is None:
        return None
    return val.value if hasattr(val, "value") else str(val)


def query_distress_records(
    db: Session,
    *,
    route_code: Optional[str] = None,
    damage_type: Optional[str] = None,
    risk_level: Optional[str] = None,
    status: Optional[str] = None,
    start_date: Optional[Any] = None,
    end_date: Optional[Any] = None,
) -> List[Dict[str, Any]]:
    """
    Query `road_distresses` joined with latest measurement, latest risk assessment,
    best ROI frame detection, and mapped road segment.
    """
    query = db.query(RoadDistress).outerjoin(
        RoadSegment, RoadDistress.segment_id == RoadSegment.segment_id
    )

    if route_code:
        query = query.filter(RoadSegment.route_code == route_code)
    if damage_type:
        query = query.filter(RoadDistress.damage_type == DamageTypeEnum(damage_type))
    if status:
        query = query.filter(RoadDistress.status == DistressStatusEnum(status))
    if start_date:
        query = query.filter(RoadDistress.first_detected_at >= start_date)
    if end_date:
        query = query.filter(RoadDistress.first_detected_at <= end_date)

    distresses = query.order_by(RoadDistress.first_detected_at.desc()).all()
    results: List[Dict[str, Any]] = []

    for d in distresses:
        latest_measurement = (
            db.query(SegmentationMeasurement)
            .filter(SegmentationMeasurement.distress_id == d.distress_id)
            .order_by(SegmentationMeasurement.measured_at.desc())
            .first()
        )
        latest_assessment = (
            db.query(RiskAssessment)
            .filter(RiskAssessment.distress_id == d.distress_id)
            .order_by(RiskAssessment.assessed_at.desc())
            .first()
        )
        current_risk = _enum_str(latest_assessment.risk_level) if latest_assessment else None
        if risk_level and current_risk != risk_level:
            continue

        rep_detection = None
        if latest_measurement and latest_measurement.detection_id:
            rep_detection = (
                db.query(FrameDetection)
                .filter(FrameDetection.detection_id == latest_measurement.detection_id)
                .first()
            )
        if rep_detection is None:
            rep_detection = (
                db.query(FrameDetection)
                .filter(FrameDetection.distress_id == d.distress_id)
                .order_by(FrameDetection.stage1_confidence.desc())
                .first()
            )

        seg = d.segment
        results.append(
            {
                "distress": d,
                "segment": seg,
                "measurement": latest_measurement,
                "assessment": latest_assessment,
                "rep_detection": rep_detection,
            }
        )

    return results


def bundle_to_list_item(bundle: Dict[str, Any]) -> DistressListItem:
    """Serialize an ORM bundle to DistressListItem."""
    d: RoadDistress = bundle["distress"]
    seg: Optional[RoadSegment] = bundle["segment"]
    m: Optional[SegmentationMeasurement] = bundle["measurement"]
    a: Optional[RiskAssessment] = bundle["assessment"]
    det: Optional[FrameDetection] = bundle["rep_detection"]

    return DistressListItem(
        distress_id=d.distress_id,
        damage_type=_enum_str(d.damage_type) or "",
        status=_enum_str(d.status) or "",
        latitude=float(d.latitude),
        longitude=float(d.longitude),
        route_code=seg.route_code if seg else None,
        chainage_km=d.chainage_km,
        managing_unit=seg.managing_unit if seg else None,
        road_surface_type=_enum_str(seg.road_surface_type) if seg else None,
        risk_level=_enum_str(a.risk_level) if a else None,
        recommended_action=_enum_str(a.recommended_action) if a else None,
        length_m=m.length_m if m else None,
        width_mm=m.width_mm if m else None,
        area_m2=m.area_m2 if m else None,
        roi_image_url=to_static_url(det.roi_image_path) if det else None,
        ipm_image_url=to_static_url(m.ipm_image_path) if m else None,
        mask_image_url=to_static_url(m.mask_image_path) if m else None,
        first_detected_at=d.first_detected_at,
        last_updated_at=d.last_updated_at,
    )


def build_distress_detail(
    db: Session,
    distress_id: UUID,
) -> Optional[DistressDetailResponse]:
    """Assemble full 4-block Evidence payload for GET /api/v1/distresses/{distress_id}."""
    d = db.query(RoadDistress).filter(RoadDistress.distress_id == distress_id).first()
    if d is None:
        return None

    seg = d.segment
    latest_measurement = (
        db.query(SegmentationMeasurement)
        .filter(SegmentationMeasurement.distress_id == d.distress_id)
        .order_by(SegmentationMeasurement.measured_at.desc())
        .first()
    )
    latest_assessment = (
        db.query(RiskAssessment)
        .filter(RiskAssessment.distress_id == d.distress_id)
        .order_by(RiskAssessment.assessed_at.desc())
        .first()
    )
    detections = (
        db.query(FrameDetection)
        .filter(FrameDetection.distress_id == d.distress_id)
        .order_by(FrameDetection.frame_index.asc())
        .all()
    )

    rep_detection = None
    if latest_measurement and latest_measurement.detection_id:
        rep_detection = next(
            (row for row in detections if row.detection_id == latest_measurement.detection_id),
            None,
        )
    if rep_detection is None and detections:
        rep_detection = max(detections, key=lambda r: float(r.stage1_confidence))

    det_conf = float(rep_detection.stage1_confidence) if rep_detection else None
    seg_conf = float(latest_measurement.stage2_confidence) if latest_measurement else None
    # Spatial confidence derived from GPS presence and confirming frame count
    n_frames = len(detections)
    spat_conf = (
        round(min(1.0, 0.55 + 0.45 * (min(n_frames, 3) / 3.0)), 4)
        if n_frames > 0
        else None
    )
    conf_vals = [v for v in (det_conf, seg_conf, spat_conf) if v is not None]
    dec_conf = round(min(conf_vals), 4) if conf_vals else None

    return DistressDetailResponse(
        distress_id=d.distress_id,
        damage_type=_enum_str(d.damage_type) or "",
        status=_enum_str(d.status) or "",
        latitude=float(d.latitude),
        longitude=float(d.longitude),
        route_code=seg.route_code if seg else None,
        chainage_km=d.chainage_km,
        managing_unit=seg.managing_unit if seg else None,
        road_surface_type=_enum_str(seg.road_surface_type) if seg else None,
        roi_image_url=to_static_url(rep_detection.roi_image_path) if rep_detection else None,
        ipm_image_url=to_static_url(latest_measurement.ipm_image_path)
        if latest_measurement
        else None,
        mask_image_url=to_static_url(latest_measurement.mask_image_path)
        if latest_measurement
        else None,
        mask_pixel_count=latest_measurement.mask_pixel_count if latest_measurement else None,
        length_m=latest_measurement.length_m if latest_measurement else None,
        width_mm=latest_measurement.width_mm if latest_measurement else None,
        area_m2=latest_measurement.area_m2 if latest_measurement else None,
        model_version=latest_measurement.model_version if latest_measurement else None,
        measured_at=latest_measurement.measured_at if latest_measurement else None,
        risk_level=_enum_str(latest_assessment.risk_level) if latest_assessment else None,
        recommended_action=_enum_str(latest_assessment.recommended_action)
        if latest_assessment
        else None,
        triggered_rule=latest_assessment.triggered_rule if latest_assessment else None,
        is_flagged_noise=latest_assessment.is_flagged_noise if latest_assessment else None,
        verified_by=latest_assessment.verified_by if latest_assessment else None,
        assessed_at=latest_assessment.assessed_at if latest_assessment else None,
        confidences=ConfidenceBreakdown(
            detection_confidence=det_conf,
            segmentation_confidence=seg_conf,
            spatial_confidence=spat_conf,
            decision_confidence=dec_conf,
        ),
        detections_count=n_frames,
        frame_detections=[
            FrameDetectionEvidence(
                detection_id=row.detection_id,
                frame_index=row.frame_index,
                stage1_label=_enum_str(row.stage1_label) or "",
                stage1_confidence=float(row.stage1_confidence),
                bbox_xywh=row.bbox_xywh,
                roi_image_url=to_static_url(row.roi_image_path),
                camera_tilt_angle=row.camera_tilt_angle,
                privacy_verified=bool(row.privacy_verified),
                captured_at=row.captured_at,
            )
            for row in detections
        ],
        first_detected_at=d.first_detected_at,
        last_updated_at=d.last_updated_at,
    )
