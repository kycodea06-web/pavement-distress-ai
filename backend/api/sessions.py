"""Session management router: POST /api/v1/sessions."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone

from fastapi import APIRouter, Depends, status
from sqlalchemy.orm import Session

from backend.core.errors import ErrorCode, PavementAPIError
from backend.models.database import InspectionSession, get_db
from backend.schemas.sessions import SessionCreateRequest, SessionResponse

router = APIRouter(prefix="/api/v1/sessions", tags=["Sessions"])


@router.post("", response_model=SessionResponse, status_code=status.HTTP_201_CREATED)
def create_session(
    payload: SessionCreateRequest,
    db: Session = Depends(get_db),
) -> SessionResponse:
    """Create a new field inspection session with optional IPM camera calibration."""
    session_obj = InspectionSession(
        session_id=uuid.uuid4(),
        device_info=payload.device_info,
        fps=payload.fps,
        ipm_matrix=payload.ipm_matrix,
        pixel_to_mm_scale=payload.pixel_to_mm_scale,
        started_at=payload.started_at or datetime.now(timezone.utc),
    )
    db.add(session_obj)
    db.commit()
    db.refresh(session_obj)

    return SessionResponse(
        session_id=session_obj.session_id,
        device_info=session_obj.device_info,
        fps=session_obj.fps,
        ipm_calibrated=session_obj.ipm_matrix is not None,
        ipm_matrix=session_obj.ipm_matrix,
        pixel_to_mm_scale=session_obj.pixel_to_mm_scale,
        started_at=session_obj.started_at,
        ended_at=session_obj.ended_at,
    )


@router.get("/{session_id}", response_model=SessionResponse)
def get_session(
    session_id: uuid.UUID,
    db: Session = Depends(get_db),
) -> SessionResponse:
    """Retrieve metadata and IPM calibration status of an inspection session."""
    session_obj = (
        db.query(InspectionSession)
        .filter(InspectionSession.session_id == session_id)
        .first()
    )
    if session_obj is None:
        raise PavementAPIError(
            ErrorCode.NOT_FOUND,
            f"Không tìm thấy phiên tuần đường {session_id}.",
        )

    return SessionResponse(
        session_id=session_obj.session_id,
        device_info=session_obj.device_info,
        fps=session_obj.fps,
        ipm_calibrated=session_obj.ipm_matrix is not None,
        ipm_matrix=session_obj.ipm_matrix,
        pixel_to_mm_scale=session_obj.pixel_to_mm_scale,
        started_at=session_obj.started_at,
        ended_at=session_obj.ended_at,
    )
