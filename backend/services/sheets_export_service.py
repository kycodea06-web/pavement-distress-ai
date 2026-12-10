"""Google Sheets export service via Google Apps Script Webhook (HTTP POST JSON)."""

from __future__ import annotations

import json
import os
import urllib.request
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

from sqlalchemy.orm import Session

from backend.core.logging import get_structured_logger
from backend.models.database import (
    FrameDetection,
    RiskAssessment,
    RoadDistress,
    RoadSegment,
    SegmentationMeasurement,
)

logger = get_structured_logger("pavement_distress_ai.sheets_export")

DEFAULT_WEBHOOK_TIMEOUT_SECONDS = 15.0

DISTRESSES_FIELDS: Tuple[str, ...] = (
    "analyzed_at_utc",
    "job_id",
    "session_id",
    "distress_id",
    "route_code",
    "chainage_km",
    "damage_type",
    "risk_level",
    "recommended_action",
    "length_m",
    "width_mm",
    "area_m2",
    "latitude",
    "longitude",
    "managing_unit",
    "status",
)

RUN_TELEMETRY_FIELDS: Tuple[str, ...] = (
    "timestamp_utc",
    "job_id",
    "session_id",
    "road_profile",
    "total_frames",
    "valid_frames",
    "detections_count",
    "unique_distresses_count",
    "unknown_flagged_count",
    "total_latency_ms",
)


def _enum_str(value: Any) -> str:
    """Convert enum or scalar attribute to string, defaulting None to empty string."""
    if value is None:
        return ""
    return value.value if hasattr(value, "value") else str(value)


def _parse_uuid(value: Any) -> Any:
    """Parse a UUID string into uuid.UUID when valid; otherwise return original value."""
    if isinstance(value, uuid.UUID):
        return value
    try:
        return uuid.UUID(str(value))
    except (ValueError, TypeError, AttributeError):
        return value


class GoogleSheetsExportService:
    """Export deduplicated session distresses and run telemetry to a Google Apps Script webhook."""

    def __init__(
        self,
        *,
        webhook_url: Optional[str] = None,
        timeout_seconds: float = DEFAULT_WEBHOOK_TIMEOUT_SECONDS,
    ) -> None:
        self.webhook_url = (
            webhook_url
            if webhook_url is not None
            else os.getenv("GOOGLE_APPS_SCRIPT_URL", "")
        ).strip()
        self.timeout_seconds = float(timeout_seconds)

    @property
    def is_configured(self) -> bool:
        """Return True when GOOGLE_APPS_SCRIPT_URL is non-empty."""
        return bool(self.webhook_url)

    def _fetch_session_distress_records(
        self,
        *,
        db: Session,
        job_id: str,
        session_id: str,
        analyzed_at_iso: str,
    ) -> List[Dict[str, Any]]:
        """Query unique RoadDistress entities for a session and format JSON dicts."""
        session_uuid = _parse_uuid(session_id)
        distress_id_rows = (
            db.query(FrameDetection.distress_id)
            .filter(
                FrameDetection.session_id == session_uuid,
                FrameDetection.distress_id.isnot(None),
            )
            .distinct()
            .all()
        )
        distress_ids = list(
            dict.fromkeys(row[0] for row in distress_id_rows if row[0] is not None)
        )
        if not distress_ids:
            return []

        distresses = (
            db.query(RoadDistress)
            .filter(RoadDistress.distress_id.in_(distress_ids))
            .order_by(RoadDistress.first_detected_at.asc())
            .all()
        )

        records: List[Dict[str, Any]] = []
        for distress in distresses:
            latest_measurement = (
                db.query(SegmentationMeasurement)
                .filter(SegmentationMeasurement.distress_id == distress.distress_id)
                .order_by(SegmentationMeasurement.measured_at.desc())
                .first()
            )
            latest_assessment = (
                db.query(RiskAssessment)
                .filter(RiskAssessment.distress_id == distress.distress_id)
                .order_by(RiskAssessment.assessed_at.desc())
                .first()
            )

            segment = distress.segment
            if segment is None and distress.segment_id is not None:
                segment = (
                    db.query(RoadSegment)
                    .filter(RoadSegment.segment_id == distress.segment_id)
                    .first()
                )

            records.append(
                {
                    "analyzed_at_utc": analyzed_at_iso,
                    "job_id": str(job_id),
                    "session_id": str(session_id),
                    "distress_id": str(distress.distress_id),
                    "route_code": (
                        segment.route_code
                        if segment and segment.route_code is not None
                        else ""
                    ),
                    "chainage_km": (
                        round(float(distress.chainage_km), 4)
                        if distress.chainage_km is not None
                        else ""
                    ),
                    "damage_type": _enum_str(distress.damage_type),
                    "risk_level": (
                        _enum_str(latest_assessment.risk_level)
                        if latest_assessment is not None
                        else ""
                    ),
                    "recommended_action": (
                        _enum_str(latest_assessment.recommended_action)
                        if latest_assessment is not None
                        else ""
                    ),
                    "length_m": (
                        round(float(latest_measurement.length_m), 4)
                        if latest_measurement is not None
                        and latest_measurement.length_m is not None
                        else ""
                    ),
                    "width_mm": (
                        round(float(latest_measurement.width_mm), 2)
                        if latest_measurement is not None
                        and latest_measurement.width_mm is not None
                        else ""
                    ),
                    "area_m2": (
                        round(float(latest_measurement.area_m2), 4)
                        if latest_measurement is not None
                        and latest_measurement.area_m2 is not None
                        else ""
                    ),
                    "latitude": float(distress.latitude),
                    "longitude": float(distress.longitude),
                    "managing_unit": (
                        segment.managing_unit
                        if segment and segment.managing_unit is not None
                        else ""
                    ),
                    "status": _enum_str(distress.status),
                }
            )

        return records

    def _post_payload(self, payload: Dict[str, Any]) -> Tuple[int, str]:
        """Send JSON POST request to Google Apps Script webhook (auto-follows redirects)."""
        body_bytes = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        request = urllib.request.Request(
            self.webhook_url,
            data=body_bytes,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        # urllib.request.urlopen installs HTTPRedirectHandler by default and follows
        # Google Apps Script's 302 redirect automatically after executing doPost(e).
        with urllib.request.urlopen(request, timeout=self.timeout_seconds) as response:
            status_code = int(getattr(response, "status", 200) or 200)
            response_text = response.read().decode("utf-8", errors="replace")
            if status_code >= 400:
                raise RuntimeError(
                    f"Google Apps Script webhook returned HTTP {status_code}: {response_text[:200]}"
                )
            return status_code, response_text

    def export_session_results(
        self,
        *,
        db: Session,
        job_id: str,
        session_id: str,
        road_profile: str = "",
        total_frames: int = 0,
        valid_frames: int = 0,
        detections_count: int = 0,
        unique_distresses_count: int = 0,
        unknown_flagged_count: int = 0,
        total_latency_ms: float = 0.0,
        stats: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Export session distresses and run telemetry to Google Apps Script if configured."""
        if not self.is_configured:
            logger.info(
                "Google Sheets export skipped: GOOGLE_APPS_SCRIPT_URL is not configured.",
                extra={"structured_fields": {"job_id": job_id, "session_id": session_id}},
            )
            return {
                "exported": False,
                "reason": "not_configured",
                "distresses_exported": 0,
                "telemetry_exported": False,
            }

        stats_map = stats or {}
        analyzed_at_iso = datetime.now(timezone.utc).isoformat()
        distress_records = self._fetch_session_distress_records(
            db=db,
            job_id=job_id,
            session_id=session_id,
            analyzed_at_iso=analyzed_at_iso,
        )
        telemetry_record: Dict[str, Any] = {
            "timestamp_utc": analyzed_at_iso,
            "job_id": str(job_id),
            "session_id": str(session_id),
            "road_profile": str(stats_map.get("road_profile", road_profile)),
            "total_frames": int(stats_map.get("total_frames", total_frames)),
            "valid_frames": int(stats_map.get("valid_frames", valid_frames)),
            "detections_count": int(stats_map.get("detections_count", detections_count)),
            "unique_distresses_count": int(
                stats_map.get("unique_distresses_count", unique_distresses_count)
            ),
            "unknown_flagged_count": int(
                stats_map.get("unknown_flagged_count", unknown_flagged_count)
            ),
            "total_latency_ms": round(
                float(stats_map.get("total_latency_ms", total_latency_ms)), 2
            ),
        }

        payload: Dict[str, Any] = {
            "distresses": distress_records,
            "telemetry": telemetry_record,
        }
        status_code, _ = self._post_payload(payload)

        return {
            "exported": True,
            "status_code": status_code,
            "distresses_exported": len(distress_records),
            "telemetry_exported": True,
        }
