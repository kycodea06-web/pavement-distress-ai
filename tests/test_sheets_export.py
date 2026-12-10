"""Unit tests for GoogleSheetsExportService (Apps Script Webhook) and pipeline resilience."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
import urllib.error
import uuid
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from backend.api import analyze as analyze_module
from backend.models.database import (
    DamageTypeEnum,
    DistressStatusEnum,
    FrameDetection,
    RecommendedActionEnum,
    RiskAssessment,
    RiskLevelEnum,
    RoadDistress,
    SegmentationMeasurement,
)
from backend.schemas.jobs import JobStatusEnum
from backend.services.sheets_export_service import (
    DISTRESSES_FIELDS,
    RUN_TELEMETRY_FIELDS,
    GoogleSheetsExportService,
)


def _make_query_router(
    *,
    distress_id_rows,
    distresses,
    measurements_by_id,
    assessments_by_id,
):
    """Build a mock SQLAlchemy Session.query side_effect matching ORM models."""
    measurements_iter = iter(measurements_by_id)
    assessments_iter = iter(assessments_by_id)

    def _query_side_effect(*entities):
        query_mock = MagicMock()
        query_mock.filter.return_value = query_mock
        query_mock.distinct.return_value = query_mock
        query_mock.order_by.return_value = query_mock

        target = entities[0]
        if target is FrameDetection.distress_id:
            query_mock.all.return_value = distress_id_rows
        elif target is RoadDistress:
            query_mock.all.return_value = distresses
        elif target is SegmentationMeasurement:
            query_mock.first.side_effect = lambda: next(measurements_iter, None)
        elif target is RiskAssessment:
            query_mock.first.side_effect = lambda: next(assessments_iter, None)
        else:
            query_mock.all.return_value = []
            query_mock.first.return_value = None
        return query_mock

    return _query_side_effect


def _make_urlopen_response(status: int = 200, body: bytes = b'{"ok": true}') -> MagicMock:
    """Create a mock context-managed HTTP response for urllib.request.urlopen."""
    resp = MagicMock()
    resp.status = status
    resp.read.return_value = body
    cm = MagicMock()
    cm.__enter__.return_value = resp
    cm.__exit__.return_value = False
    return cm


class TestGoogleSheetsExportService(unittest.TestCase):
    """Verify Google Apps Script webhook config checks, JSON payload, and resilience."""

    def test_skip_safely_when_webhook_url_not_configured(self) -> None:
        mock_db = MagicMock()
        with (
            patch.dict(os.environ, {}, clear=True),
            patch("urllib.request.urlopen") as mock_urlopen,
        ):
            svc = GoogleSheetsExportService()
            self.assertFalse(svc.is_configured)
            result = svc.export_session_results(
                db=mock_db,
                job_id="job-001",
                session_id=str(uuid.uuid4()),
                road_profile="national_highway",
                total_frames=10,
                valid_frames=8,
            )
        self.assertEqual(
            result,
            {
                "exported": False,
                "reason": "not_configured",
                "distresses_exported": 0,
                "telemetry_exported": False,
            },
        )
        mock_db.query.assert_not_called()
        mock_urlopen.assert_not_called()

        with patch.dict(os.environ, {"GOOGLE_APPS_SCRIPT_URL": "   "}, clear=True):
            blank_svc = GoogleSheetsExportService()
            self.assertFalse(blank_svc.is_configured)

    def test_export_posts_json_payload_with_distresses_and_telemetry(self) -> None:
        session_id = str(uuid.uuid4())
        job_id = "job-webhook-123"
        distress_1_id = uuid.uuid4()
        distress_2_id = uuid.uuid4()

        distress_1 = SimpleNamespace(
            distress_id=distress_1_id,
            segment_id=uuid.uuid4(),
            segment=SimpleNamespace(route_code="QL32", managing_unit="Khu QLDB I"),
            chainage_km=12.3456,
            damage_type=DamageTypeEnum.D40,
            latitude=21.028511,
            longitude=105.804817,
            status=DistressStatusEnum.NEW,
        )
        distress_2 = SimpleNamespace(
            distress_id=distress_2_id,
            segment_id=None,
            segment=None,
            chainage_km=None,
            damage_type=DamageTypeEnum.D00,
            latitude=21.029000,
            longitude=105.805100,
            status=DistressStatusEnum.MONITORING,
        )

        measurement_1 = SimpleNamespace(length_m=0.85, width_mm=420.5, area_m2=0.3574)
        assessment_1 = SimpleNamespace(
            risk_level=RiskLevelEnum.HIGH,
            recommended_action=RecommendedActionEnum.EMERGENCY_REPAIR,
        )

        mock_db = MagicMock()
        mock_db.query.side_effect = _make_query_router(
            distress_id_rows=[(distress_1_id,), (distress_2_id,), (distress_1_id,)],
            distresses=[distress_1, distress_2],
            measurements_by_id=[measurement_1, None],
            assessments_by_id=[assessment_1, None],
        )

        webhook_url = "https://script.google.com/macros/s/AKfycbx-test/exec"
        mock_response_cm = _make_urlopen_response(status=200, body=b'{"status":"ok"}')

        with (
            patch.dict(os.environ, {"GOOGLE_APPS_SCRIPT_URL": webhook_url}, clear=True),
            patch("urllib.request.urlopen", return_value=mock_response_cm) as mock_urlopen,
        ):
            svc = GoogleSheetsExportService()
            self.assertTrue(svc.is_configured)
            result = svc.export_session_results(
                db=mock_db,
                job_id=job_id,
                session_id=session_id,
                road_profile="expressway",
                total_frames=120,
                valid_frames=110,
                detections_count=15,
                unique_distresses_count=2,
                unknown_flagged_count=1,
                total_latency_ms=1534.567,
            )

        self.assertEqual(
            result,
            {
                "exported": True,
                "status_code": 200,
                "distresses_exported": 2,
                "telemetry_exported": True,
            },
        )
        mock_urlopen.assert_called_once()
        req = mock_urlopen.call_args.args[0]
        self.assertEqual(req.full_url, webhook_url)
        self.assertEqual(req.get_method(), "POST")
        self.assertEqual(req.get_header("Content-type"), "application/json")
        self.assertEqual(mock_urlopen.call_args.kwargs.get("timeout"), 15.0)

        payload = json.loads(req.data.decode("utf-8"))
        self.assertEqual(set(payload.keys()), {"distresses", "telemetry"})
        self.assertEqual(len(payload["distresses"]), 2)

        d1, d2 = payload["distresses"]
        self.assertEqual(tuple(d1.keys()), DISTRESSES_FIELDS)
        self.assertEqual(tuple(d2.keys()), DISTRESSES_FIELDS)
        self.assertEqual(d1["analyzed_at_utc"], d2["analyzed_at_utc"])
        self.assertEqual(
            d1,
            {
                "analyzed_at_utc": d1["analyzed_at_utc"],
                "job_id": job_id,
                "session_id": session_id,
                "distress_id": str(distress_1_id),
                "route_code": "QL32",
                "chainage_km": 12.3456,
                "damage_type": "D40",
                "risk_level": "HIGH",
                "recommended_action": "EMERGENCY_REPAIR",
                "length_m": 0.85,
                "width_mm": 420.5,
                "area_m2": 0.3574,
                "latitude": 21.028511,
                "longitude": 105.804817,
                "managing_unit": "Khu QLDB I",
                "status": "NEW",
            },
        )
        self.assertEqual(
            d2,
            {
                "analyzed_at_utc": d2["analyzed_at_utc"],
                "job_id": job_id,
                "session_id": session_id,
                "distress_id": str(distress_2_id),
                "route_code": "",
                "chainage_km": "",
                "damage_type": "D00",
                "risk_level": "",
                "recommended_action": "",
                "length_m": "",
                "width_mm": "",
                "area_m2": "",
                "latitude": 21.029,
                "longitude": 105.8051,
                "managing_unit": "",
                "status": "MONITORING",
            },
        )

        telemetry = payload["telemetry"]
        self.assertEqual(tuple(telemetry.keys()), RUN_TELEMETRY_FIELDS)
        self.assertEqual(
            telemetry,
            {
                "timestamp_utc": d1["analyzed_at_utc"],
                "job_id": job_id,
                "session_id": session_id,
                "road_profile": "expressway",
                "total_frames": 120,
                "valid_frames": 110,
                "detections_count": 15,
                "unique_distresses_count": 2,
                "unknown_flagged_count": 1,
                "total_latency_ms": 1534.57,
            },
        )

    def test_export_with_stats_dict_and_zero_distresses(self) -> None:
        session_id = str(uuid.uuid4())
        mock_db = MagicMock()
        mock_db.query.side_effect = _make_query_router(
            distress_id_rows=[],
            distresses=[],
            measurements_by_id=[],
            assessments_by_id=[],
        )

        webhook_url = "https://script.google.com/macros/s/AKfycbx-empty/exec"
        mock_response_cm = _make_urlopen_response(status=200)

        with (
            patch.dict(os.environ, {"GOOGLE_APPS_SCRIPT_URL": webhook_url}, clear=True),
            patch("urllib.request.urlopen", return_value=mock_response_cm) as mock_urlopen,
        ):
            svc = GoogleSheetsExportService()
            result = svc.export_session_results(
                db=mock_db,
                job_id="job-empty",
                session_id=session_id,
                stats={
                    "road_profile": "national_highway",
                    "total_frames": 20,
                    "valid_frames": 20,
                    "detections_count": 0,
                    "unique_distresses_count": 0,
                    "unknown_flagged_count": 0,
                    "total_latency_ms": 321.0,
                },
            )

        self.assertEqual(result["distresses_exported"], 0)
        self.assertTrue(result["telemetry_exported"])
        req = mock_urlopen.call_args.args[0]
        payload = json.loads(req.data.decode("utf-8"))
        self.assertEqual(payload["distresses"], [])
        self.assertEqual(payload["telemetry"]["total_frames"], 20)
        self.assertEqual(payload["telemetry"]["road_profile"], "national_highway")

    def test_pipeline_remains_done_if_webhook_export_fails(self) -> None:
        job_id = "job-resilient-1"
        session_id = str(uuid.uuid4())

        with analyze_module._JOB_LOCK:
            analyze_module._JOBS[job_id] = {
                "job_id": job_id,
                "session_id": session_id,
                "status": JobStatusEnum.QUEUED,
                "progress_pct": 0,
                "current_step": "queued",
                "steps": analyze_module._default_steps(),
                "total_frames": 0,
                "valid_frames": 0,
                "detections_count": 0,
                "unique_distresses_count": 0,
                "unknown_flagged_count": 0,
                "latencies_ms": {},
                "model_versions": {},
                "error_code": None,
                "error_message": None,
            }

        mock_db = MagicMock()
        mock_db.query.return_value.filter.return_value.first.return_value = None
        mock_db.query.return_value.filter.return_value.distinct.return_value.all.return_value = []

        mock_ingestion = MagicMock()
        mock_ingestion.extract_and_sync_frames.return_value = {
            "total_frames": 4,
            "valid_frames": 4,
            "unknown_quality_frames": 0,
            "frames": [],
        }
        mock_detector = MagicMock()
        mock_detector.model_card = {"model_name": "yolov8n", "version": "1.0"}
        mock_segmenter = MagicMock()
        mock_segmenter.card = {"model_name": "deeplabv3plus"}
        mock_ipm = MagicMock()
        mock_ipm.get_session_calibration.return_value = ({}, 2.0)

        with tempfile.TemporaryDirectory() as tmpdir:
            video_path = Path(tmpdir) / "video.mp4"
            gps_path = Path(tmpdir) / "gps.csv"
            with (
                patch.dict(
                    os.environ,
                    {"GOOGLE_APPS_SCRIPT_URL": "https://script.google.com/macros/s/test/exec"},
                    clear=True,
                ),
                patch.object(analyze_module, "SessionLocal", return_value=mock_db),
                patch.object(analyze_module, "IngestionService", return_value=mock_ingestion),
                patch.object(analyze_module, "get_stage1_detector", return_value=mock_detector),
                patch.object(analyze_module, "get_stage2_segmenter", return_value=mock_segmenter),
                patch.object(analyze_module, "IPMService", return_value=mock_ipm),
                patch.object(analyze_module, "QuantificationService"),
                patch.object(analyze_module, "DeduplicationService"),
                patch.object(analyze_module, "GISMappingService"),
                patch.object(analyze_module, "DecisionService"),
                patch.object(analyze_module, "log_pipeline_job"),
                patch(
                    "urllib.request.urlopen",
                    side_effect=urllib.error.URLError("Simulated network error"),
                ) as mock_urlopen,
                patch.object(analyze_module.logger, "warning") as mock_warn,
            ):
                analyze_module._run_video_analysis_pipeline(
                    job_id=job_id,
                    session_id=session_id,
                    video_path=video_path,
                    gps_path=gps_path,
                    sample_fps=2.0,
                    road_profile="national_highway",
                )

        with analyze_module._JOB_LOCK:
            job_state = analyze_module._JOBS.pop(job_id)

        self.assertEqual(job_state["status"], JobStatusEnum.DONE)
        self.assertIsNone(job_state["error_code"])
        mock_urlopen.assert_called_once()
        mock_warn.assert_called_once()
        mock_db.close.assert_called_once()


if __name__ == "__main__":
    unittest.main()
