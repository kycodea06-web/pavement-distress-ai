"""Unit tests for IngestionService, GISMappingService, errors, logging, and static URLs."""

from __future__ import annotations

import io
import json
import logging
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from backend.core.errors import ErrorCode, PavementAPIError
from backend.core.logging import JsonFormatter, log_pipeline_job
from backend.core.storage import STORAGE_ROOT, to_static_url
from backend.services.gis_service import GISMappingService
from backend.services.ingestion_service import IngestionService
from scripts.seed_gis import QL32_SAMPLE_SEGMENTS


class TestCoreLoggingErrorsStorage(unittest.TestCase):
    """Verify Section 3.4 standardized errors, Section 3.5 JSON logging, and static URLs."""

    def test_standardized_error_payload(self) -> None:
        err = PavementAPIError(ErrorCode.IPM_CALIBRATION_MISSING, "Missing IPM matrix")
        self.assertEqual(err.status_code, 422)
        payload = err.to_dict()
        self.assertEqual(payload["error_code"], "IPM_CALIBRATION_MISSING")
        self.assertEqual(payload["message"], "Missing IPM matrix")

    def test_json_structured_logging_fields(self) -> None:
        buf = io.StringIO()
        logger = logging.getLogger("test_json_logger")
        logger.handlers.clear()
        handler = logging.StreamHandler(buf)
        handler.setFormatter(JsonFormatter())
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False

        log_pipeline_job(
            logger,
            job_id="job-123",
            session_id="sess-456",
            total_frames=20,
            valid_frames=18,
            stage1_latency_ms=42.5,
            ipm_latency_ms=11.2,
            stage2_latency_ms=95.4,
            db_gis_latency_ms=18.0,
            total_latency_ms=167.1,
            detections_count=6,
            unique_distresses_count=2,
            unknown_flagged_count=1,
            model_versions={"stage1": "yolov8n-fp16", "stage2": "deeplabv3plus-fp16"},
            error_code=None,
        )
        parsed = json.loads(buf.getvalue().strip())
        for key in (
            "job_id",
            "session_id",
            "timestamp",
            "total_frames",
            "valid_frames",
            "stage1_latency_ms",
            "ipm_latency_ms",
            "stage2_latency_ms",
            "db_gis_latency_ms",
            "total_latency_ms",
            "detections_count",
            "unique_distresses_count",
            "unknown_flagged_count",
            "model_versions",
            "error_code",
        ):
            self.assertIn(key, parsed)

    def test_to_static_url_mapping(self) -> None:
        p = STORAGE_ROOT / "masks" / "sess_01" / "mask_01.png"
        self.assertEqual(to_static_url(p), "/static/masks/sess_01/mask_01.png")
        self.assertIsNone(to_static_url(None))


class TestIngestionService(unittest.TestCase):
    """Verify video extraction, GPS interpolation, and Laplacian/brightness Quality Gate."""

    @staticmethod
    def _write_sample_video(path: Path, n_frames: int = 10, fps: float = 10.0, sharp: bool = True) -> None:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(path), fourcc, fps, (320, 240))
        if not writer.isOpened():
            raise RuntimeError(f"Cannot open VideoWriter for {path}")
        try:
            for idx in range(n_frames):
                frame = np.full((240, 320, 3), 120, dtype=np.uint8)
                if sharp:
                    for x in range(20, 300, 20):
                        cv2.line(frame, (x, 20), (x, 220), (255, 255, 255), 2)
                    cv2.putText(
                        frame,
                        f"F{idx}",
                        (40, 120),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1.2,
                        (10, 10, 10),
                        3,
                    )
                writer.write(frame)
        finally:
            writer.release()

    def test_extract_sync_csv_and_json_gps(self) -> None:
        svc = IngestionService(min_laplacian_var=40.0)
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            vid = tmp / "sample.mp4"
            gps_csv = tmp / "gps.csv"
            self._write_sample_video(vid, n_frames=10, fps=10.0, sharp=True)

            gps_csv.write_text(
                "timestamp_sec,lat,lon,hdop,tilt_angle\n"
                "0.0,21.0442,105.7640,1.1,15.0\n"
                "1.0,21.0508,105.7405,1.3,16.0\n",
                encoding="utf-8",
            )
            res = svc.extract_and_sync_frames(vid, gps_csv, sample_fps=5.0)
            self.assertEqual(res["total_frames"], 5)
            self.assertEqual(res["valid_frames"], 5)
            self.assertAlmostEqual(res["frames"][0]["gps"]["lat"], 21.0442, places=4)
            # Frame at t=0.4s interpolates linearly 40% toward 21.0508
            self.assertAlmostEqual(res["frames"][2]["gps"]["lat"], 21.04684, places=4)

            gps_json = tmp / "gps.json"
            gps_json.write_text(
                json.dumps(
                    [
                        {"timestamp": 0.0, "latitude": 21.0442, "longitude": 105.7640},
                        {"timestamp": 1.0, "latitude": 21.0508, "longitude": 105.7405},
                    ]
                ),
                encoding="utf-8",
            )
            res_json = svc.extract_and_sync_frames(vid, gps_json, sample_fps=2.0)
            self.assertGreaterEqual(res_json["valid_frames"], 1)

    def test_low_quality_and_invalid_formats_raise_standard_errors(self) -> None:
        svc = IngestionService(min_laplacian_var=60.0)
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            blurry_vid = tmp / "blur.mp4"
            gps_csv = tmp / "gps.csv"
            self._write_sample_video(blurry_vid, n_frames=4, fps=4.0, sharp=False)
            gps_csv.write_text("timestamp_sec,lat,lon\n0.0,21.05,105.74\n", encoding="utf-8")

            with self.assertRaises(PavementAPIError) as ctx:
                svc.extract_and_sync_frames(blurry_vid, gps_csv, sample_fps=4.0)
            self.assertEqual(ctx.exception.error_code, ErrorCode.LOW_IMAGE_QUALITY)

            bad_vid = tmp / "bad.txt"
            bad_vid.write_text("not a video", encoding="utf-8")
            with self.assertRaises(PavementAPIError) as ctx2:
                svc.validate_files(bad_vid, gps_csv)
            self.assertEqual(ctx2.exception.error_code, ErrorCode.UNSUPPORTED_FORMAT)


class TestGISMappingServiceOffline(unittest.TestCase):
    """Verify QL32 Hanoi polyline chainage calculation."""

    def test_ql32_chainage_and_managing_unit(self) -> None:
        gis = GISMappingService(max_snap_distance_m=500.0)
        # Point near Nhổn on QL32 Segment 1 (Km 10 - Km 18)
        hit1 = gis.map_point_offline(21.0508, 105.7405, QL32_SAMPLE_SEGMENTS)
        self.assertIsNotNone(hit1)
        self.assertEqual(hit1["route_code"], "QL32")
        self.assertGreater(hit1["chainage_km"], 11.5)
        self.assertLess(hit1["chainage_km"], 14.5)
        self.assertIn("Khu vực I", hit1["managing_unit"])

        # Point on concrete section in Sơn Tây (Km 42 - Km 45)
        hit4 = gis.map_point_offline(21.1445, 105.4850, QL32_SAMPLE_SEGMENTS)
        self.assertIsNotNone(hit4)
        self.assertEqual(hit4["road_surface_type"], "CONCRETE")
        self.assertGreater(hit4["chainage_km"], 42.5)
        self.assertLess(hit4["chainage_km"], 44.5)

        # Point far outside QL32 (> 500m) returns None
        far = gis.map_point_offline(10.7769, 106.7009, QL32_SAMPLE_SEGMENTS)
        self.assertIsNone(far)


if __name__ == "__main__":
    unittest.main()
