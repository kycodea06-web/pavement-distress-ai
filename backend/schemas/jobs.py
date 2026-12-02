"""Pydantic schemas for video analysis jobs and progress polling."""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Dict, List, Optional

from pydantic import BaseModel, Field


class JobStatusEnum(str, Enum):
    """Mandatory job progression states defined in Section 3.3."""

    QUEUED = "QUEUED"
    EXTRACTING = "EXTRACTING"
    STAGE1_DETECTING = "STAGE1_DETECTING"
    STAGE2_SEGMENTING = "STAGE2_SEGMENTING"
    DONE = "DONE"
    FAILED = "FAILED"


class JobStepProgress(BaseModel):
    """Individual step status for Screen 2 pipeline progress tracker."""

    key: str
    label: str
    status: str = "pending"


class JobAnalyzeResponse(BaseModel):
    """Immediate response returned by POST /api/v1/analyze/video."""

    job_id: str
    session_id: str
    status: JobStatusEnum = JobStatusEnum.QUEUED
    message: str


class JobStatusResponse(BaseModel):
    """Detailed job status returned by GET /api/v1/jobs/{job_id}."""

    job_id: str
    session_id: str
    status: JobStatusEnum
    progress_pct: int = Field(..., ge=0, le=100)
    current_step: str
    steps: List[JobStepProgress] = Field(default_factory=list)
    total_frames: int = 0
    valid_frames: int = 0
    detections_count: int = 0
    unique_distresses_count: int = 0
    unknown_flagged_count: int = 0
    latencies_ms: Dict[str, float] = Field(default_factory=dict)
    model_versions: Dict[str, str] = Field(default_factory=dict)
    error_code: Optional[str] = None
    error_message: Optional[str] = None
    created_at: datetime
    updated_at: datetime
