"""Distress inventory, evidence detail, and HITL verification router."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Optional
from uuid import UUID, uuid4

from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from backend.api.helpers import (
    build_distress_detail,
    bundle_to_list_item,
    query_distress_records,
)
from backend.core.errors import ErrorCode, PavementAPIError
from backend.models.database import (
    DistressStatusEnum,
    RecommendedActionEnum,
    RiskAssessment,
    RiskLevelEnum,
    RoadDistress,
    SegmentationMeasurement,
    get_db,
)
from backend.schemas.distresses import (
    DistressDetailResponse,
    DistressListResponse,
    DistressVerifyRequest,
    DistressVerifyResponse,
)

router = APIRouter(prefix="/api/v1/distresses", tags=["Distresses"])


@router.get("", response_model=DistressListResponse)
def list_distresses(
    route_code: Optional[str] = Query(default=None),
    damage_type: Optional[str] = Query(default=None),
    risk_level: Optional[str] = Query(default=None),
    status: Optional[str] = Query(default=None),
    start_date: Optional[datetime] = Query(default=None),
    end_date: Optional[datetime] = Query(default=None),
    limit: int = Query(default=100, ge=1, le=1000),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
) -> DistressListResponse:
    """List deduplicated road distresses with GIS, measurement, and PMS risk metadata."""
    try:
        bundles = query_distress_records(
            db,
            route_code=route_code,
            damage_type=damage_type,
            risk_level=risk_level,
            status=status,
            start_date=start_date,
            end_date=end_date,
        )
    except ValueError as exc:
        raise PavementAPIError(
            ErrorCode.VALIDATION_ERROR,
            f"Tham số lọc không hợp lệ: {exc}",
        ) from exc

    total = len(bundles)
    sliced = bundles[offset : offset + limit]
    return DistressListResponse(
        total=total,
        items=[bundle_to_list_item(b) for b in sliced],
    )


@router.get("/{distress_id}", response_model=DistressDetailResponse)
def get_distress_detail(
    distress_id: UUID,
    db: Session = Depends(get_db),
) -> DistressDetailResponse:
    """Retrieve complete 4-block Evidence object for a single distress entity."""
    detail = build_distress_detail(db, distress_id)
    if detail is None:
        raise PavementAPIError(
            ErrorCode.NOT_FOUND,
            f"Không tìm thấy hồ sơ hư hỏng {distress_id}.",
        )
    return detail


@router.post("/{distress_id}/verify", response_model=DistressVerifyResponse)
def verify_distress(
    distress_id: UUID,
    payload: DistressVerifyRequest,
    db: Session = Depends(get_db),
) -> DistressVerifyResponse:
    """Human-in-the-loop verification for patrol officers (Section 3.3 API 7)."""
    distress = (
        db.query(RoadDistress)
        .filter(RoadDistress.distress_id == distress_id)
        .first()
    )
    if distress is None:
        raise PavementAPIError(
            ErrorCode.NOT_FOUND,
            f"Không tìm thấy hồ sơ hư hỏng {distress_id}.",
        )

    latest_measurement = (
        db.query(SegmentationMeasurement)
        .filter(SegmentationMeasurement.distress_id == distress_id)
        .order_by(SegmentationMeasurement.measured_at.desc())
        .first()
    )
    latest_assessment = (
        db.query(RiskAssessment)
        .filter(RiskAssessment.distress_id == distress_id)
        .order_by(RiskAssessment.assessed_at.desc())
        .first()
    )

    now_ts = datetime.now(timezone.utc)
    note_suffix = f" ({payload.notes})" if payload.notes else ""

    if payload.action == "FALSE_POSITIVE":
        distress.status = DistressStatusEnum.MONITORING
        risk_lvl = RiskLevelEnum.UNKNOWN
        rec_action = RecommendedActionEnum.MANUAL_REVIEW
        is_noise = True
        rule_text = f"HITL_FALSE_POSITIVE{note_suffix}"
    elif payload.action == "MARK_REPAIRED":
        distress.status = DistressStatusEnum.REPAIRED
        risk_lvl = RiskLevelEnum(
            payload.risk_level_override
            or (latest_assessment.risk_level.value if latest_assessment else "LOW")
        )
        rec_action = RecommendedActionEnum.MONITOR
        is_noise = False
        rule_text = f"HITL_MARK_REPAIRED{note_suffix}"
    elif payload.action == "MARK_SCHEDULED":
        distress.status = DistressStatusEnum.SCHEDULED
        risk_lvl = RiskLevelEnum(
            payload.risk_level_override
            or (latest_assessment.risk_level.value if latest_assessment else "CONDITIONAL")
        )
        rec_action = RecommendedActionEnum.SCHEDULE_REPAIR
        is_noise = False
        rule_text = f"HITL_MARK_SCHEDULED{note_suffix}"
    else:  # CONFIRM_VALID
        if distress.status == DistressStatusEnum.NEW:
            distress.status = DistressStatusEnum.MONITORING
        fallback_risk = (
            latest_assessment.risk_level.value
            if latest_assessment and latest_assessment.risk_level != RiskLevelEnum.UNKNOWN
            else "CONDITIONAL"
        )
        risk_lvl = RiskLevelEnum(payload.risk_level_override or fallback_risk)
        if risk_lvl == RiskLevelEnum.HIGH:
            rec_action = RecommendedActionEnum.EMERGENCY_REPAIR
        elif risk_lvl == RiskLevelEnum.CONDITIONAL:
            rec_action = RecommendedActionEnum.SCHEDULE_REPAIR
        elif risk_lvl == RiskLevelEnum.LOW:
            rec_action = RecommendedActionEnum.MONITOR
        else:
            rec_action = RecommendedActionEnum.MANUAL_REVIEW
        is_noise = risk_lvl == RiskLevelEnum.UNKNOWN
        rule_text = f"HITL_CONFIRM_VALID{note_suffix}"

    distress.last_updated_at = now_ts

    assessment = RiskAssessment(
        assessment_id=uuid4(),
        distress_id=distress.distress_id,
        measurement_id=latest_measurement.measurement_id if latest_measurement else None,
        risk_level=risk_lvl,
        triggered_rule=rule_text,
        recommended_action=rec_action,
        is_flagged_noise=is_noise,
        verified_by=payload.verified_by,
        assessed_at=now_ts,
    )
    db.add(assessment)
    db.commit()
    db.refresh(distress)
    db.refresh(assessment)

    return DistressVerifyResponse(
        distress_id=distress.distress_id,
        status=distress.status.value,
        risk_level=assessment.risk_level.value,
        recommended_action=assessment.recommended_action.value,
        is_flagged_noise=assessment.is_flagged_noise,
        verified_by=assessment.verified_by,
        triggered_rule=assessment.triggered_rule,
        assessed_at=assessment.assessed_at,
    )
