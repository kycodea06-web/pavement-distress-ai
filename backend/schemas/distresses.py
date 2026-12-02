"""Pydantic schemas for road distress list, evidence detail, and HITL verification."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Literal, Optional
from uuid import UUID

from pydantic import BaseModel, Field


class ConfidenceBreakdown(BaseModel):
    """Multi-stage confidence scores (Section 2.6)."""

    detection_confidence: Optional[float] = None
    segmentation_confidence: Optional[float] = None
    spatial_confidence: Optional[float] = None
    decision_confidence: Optional[float] = None


class DistressListItem(BaseModel):
    """Summary row for GET /api/v1/distresses."""

    distress_id: UUID
    damage_type: str
    status: str
    latitude: float
    longitude: float
    route_code: Optional[str] = None
    chainage_km: Optional[float] = None
    managing_unit: Optional[str] = None
    road_surface_type: Optional[str] = None
    risk_level: Optional[str] = None
    recommended_action: Optional[str] = None
    length_m: Optional[float] = None
    width_mm: Optional[float] = None
    area_m2: Optional[float] = None
    roi_image_url: Optional[str] = None
    ipm_image_url: Optional[str] = None
    mask_image_url: Optional[str] = None
    first_detected_at: datetime
    last_updated_at: datetime


class DistressListResponse(BaseModel):
    """Paginated distress inventory response."""

    total: int
    items: List[DistressListItem]


class FrameDetectionEvidence(BaseModel):
    """Supporting Stage 1 frame detection evidence."""

    detection_id: UUID
    frame_index: int
    stage1_label: str
    stage1_confidence: float
    bbox_xywh: Any
    roi_image_url: Optional[str] = None
    camera_tilt_angle: Optional[float] = None
    privacy_verified: bool
    captured_at: datetime


class DistressDetailResponse(BaseModel):
    """Full 4-block Evidence object for GET /api/v1/distresses/{distress_id}."""

    distress_id: UUID
    damage_type: str
    status: str
    latitude: float
    longitude: float
    route_code: Optional[str] = None
    chainage_km: Optional[float] = None
    managing_unit: Optional[str] = None
    road_surface_type: Optional[str] = None

    # Block 1: Cascade 3-layer visual evidence URLs
    roi_image_url: Optional[str] = None
    ipm_image_url: Optional[str] = None
    mask_image_url: Optional[str] = None

    # Block 2: Quantitative Stage 2 geometry
    mask_pixel_count: Optional[int] = None
    length_m: Optional[float] = None
    width_mm: Optional[float] = None
    area_m2: Optional[float] = None
    model_version: Optional[str] = None
    measured_at: Optional[datetime] = None

    # Block 3: Rule Engine & Confidence Fusion
    risk_level: Optional[str] = None
    recommended_action: Optional[str] = None
    triggered_rule: Optional[str] = None
    is_flagged_noise: Optional[bool] = None
    verified_by: Optional[str] = None
    assessed_at: Optional[datetime] = None
    confidences: ConfidenceBreakdown = Field(default_factory=ConfidenceBreakdown)

    # Supporting detections
    detections_count: int = 0
    frame_detections: List[FrameDetectionEvidence] = Field(default_factory=list)
    first_detected_at: datetime
    last_updated_at: datetime


class DistressVerifyRequest(BaseModel):
    """Human-in-the-loop verification request for POST /api/v1/distresses/{distress_id}/verify."""

    action: Literal[
        "CONFIRM_VALID",
        "FALSE_POSITIVE",
        "MARK_REPAIRED",
        "MARK_SCHEDULED",
    ]
    verified_by: str = Field("PATROL_OFFICER", min_length=1, max_length=128)
    risk_level_override: Optional[Literal["LOW", "CONDITIONAL", "HIGH", "UNKNOWN"]] = None
    notes: Optional[str] = Field(default=None, max_length=500)


class DistressVerifyResponse(BaseModel):
    """Verification result returned by POST /api/v1/distresses/{distress_id}/verify."""

    distress_id: UUID
    status: str
    risk_level: str
    recommended_action: str
    is_flagged_noise: bool
    verified_by: str
    triggered_rule: str
    assessed_at: datetime
