"""Pydantic schemas for inspection_sessions API."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Optional, Union
from uuid import UUID

from pydantic import BaseModel, Field


class SessionCreateRequest(BaseModel):
    """Request body for POST /api/v1/sessions."""

    device_info: str = Field(..., min_length=1, description="Smartphone / Dashcam metadata")
    fps: int = Field(60, ge=1, le=240, description="Video capture frame rate")
    ipm_matrix: Optional[Union[Dict[str, Any], List[List[float]]]] = Field(
        default=None,
        description="Homography / camera calibration JSONB for IPM top-down warping",
    )
    pixel_to_mm_scale: Optional[float] = Field(
        default=2.0,
        gt=0.0,
        description="Base top-down pixel-to-mm scale factor",
    )
    started_at: Optional[datetime] = Field(default=None)


class SessionResponse(BaseModel):
    """Response model for inspection_sessions."""

    session_id: UUID
    device_info: str
    fps: int
    ipm_calibrated: bool
    ipm_matrix: Optional[Union[Dict[str, Any], List[List[float]]]] = None
    pixel_to_mm_scale: Optional[float] = None
    started_at: datetime
    ended_at: Optional[datetime] = None
