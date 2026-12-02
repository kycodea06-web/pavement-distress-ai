"""Unit tests for core services (Quantification, IPM, Deduplication, Decision Rule Engine)."""

from __future__ import annotations

import unittest
from pathlib import Path

import cv2
import numpy as np

from backend.services.decision_service import DecisionService
from backend.services.deduplication_service import DeduplicationService, haversine_distance_m
from backend.services.ipm_service import IPMService
from backend.services.quantification_service import QuantificationService

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class TestQuantificationService(unittest.TestCase):
    """Verify Zhang-Suen skeletonization + Euclidean Distance Transform metrics."""

    def setUp(self) -> None:
        self.svc = QuantificationService()

    def test_empty_mask_returns_zeros(self) -> None:
        mask = np.zeros((256, 256), dtype=np.uint8)
        res = self.svc.quantify_geometry(mask, pixel_to_mm_scale=2.0)
        self.assertEqual(res["mask_pixel_count"], 0)
        self.assertEqual(res["length_m"], 0.0)
        self.assertEqual(res["width_mm"], 0.0)
        self.assertEqual(res["area_m2"], 0.0)

    def test_straight_horizontal_crack_metrics(self) -> None:
        # 100 px long x 10 px wide crack at 2.0 mm/pixel -> length ~0.18-0.20 m, width ~20.0 mm, area = 0.004 m2
        mask = np.zeros((256, 256), dtype=np.uint8)
        mask[120:130, 50:150] = 1
        res = self.svc.quantify_geometry(mask, pixel_to_mm_scale=2.0, damage_type="D10")
        self.assertEqual(res["mask_pixel_count"], 1000)
        self.assertAlmostEqual(res["area_m2"], 1000 * (0.002 ** 2), places=6)
        self.assertGreater(res["length_m"], 0.15)
        self.assertLess(res["length_m"], 0.22)
        self.assertGreaterEqual(res["width_mm"], 18.0)
        self.assertLessEqual(res["width_mm"], 22.0)

    def test_diagonal_crack_length_and_pothole_area(self) -> None:
        mask = np.zeros((256, 256), dtype=np.uint8)
        cv2.line(mask, (40, 40), (140, 140), 1, thickness=6)
        res = self.svc.quantify_geometry(mask, pixel_to_mm_scale=2.0, damage_type="D00")
        expected_diag_m = (100.0 * np.sqrt(2.0) * 2.0) / 1000.0
        self.assertAlmostEqual(res["length_m"], expected_diag_m, delta=0.05)

        pothole = np.zeros((256, 256), dtype=np.uint8)
        cv2.circle(pothole, (128, 128), 40, 1, -1)
        res_p = self.svc.quantify_geometry(pothole, pixel_to_mm_scale=5.0, damage_type="D40")
        expected_area = np.sum(pothole > 0) * (0.005 ** 2)
        self.assertAlmostEqual(res_p["area_m2"], expected_area, places=6)

    def test_invalid_scale_raises(self) -> None:
        mask = np.zeros((64, 64), dtype=np.uint8)
        with self.assertRaises(ValueError):
            self.svc.quantify_geometry(mask, pixel_to_mm_scale=0.0)


class TestIPMService(unittest.TestCase):
    """Verify Homography parsing, ROI coordinate offset, and 256x256 / 512x512 warping."""

    def setUp(self) -> None:
        self.svc = IPMService()

    def test_ipm_rectification_256_and_512_with_crop_offset(self) -> None:
        roi = np.full((120, 160, 3), 128, dtype=np.uint8)
        cv2.rectangle(roi, (40, 30), (120, 90), (255, 255, 255), -1)

        ipm_cfg = {
            "src_points": [[100, 400], [540, 400], [600, 620], [40, 620]],
            "dst_points": [[100, 100], [500, 100], [500, 500], [100, 500]],
        }
        out_256 = self.svc.rectify_roi(
            roi,
            ipm_cfg,
            output_size=256,
            roi_crop_xyxy=[200, 450, 360, 570],
            base_pixel_to_mm_scale=2.0,
        )
        self.assertEqual(out_256["ipm_image"].shape, (256, 256, 3))
        self.assertGreater(np.count_nonzero(out_256["ipm_image"]), 0)
        self.assertIsNotNone(out_256["effective_pixel_to_mm_scale"])

        out_512 = self.svc.rectify_roi(
            roi,
            ipm_cfg,
            output_size=512,
            roi_crop_xyxy=[200, 450, 360, 570],
            base_pixel_to_mm_scale=2.0,
        )
        self.assertEqual(out_512["ipm_image"].shape, (512, 512, 3))

    def test_intrinsics_homography_and_invalid_size(self) -> None:
        roi = np.full((100, 100, 3), 200, dtype=np.uint8)
        ipm_cfg = {
            "K": [[800.0, 0.0, 320.0], [0.0, 800.0, 240.0], [0.0, 0.0, 1.0]],
            "tilt_angle_deg": 20.0,
            "camera_height_m": 1.4,
            "pixels_per_meter": 150.0,
        }
        out = self.svc.rectify_roi(
            roi, ipm_cfg, output_size=256, roi_crop_xyxy=[250, 320, 350, 420]
        )
        self.assertEqual(out["ipm_image"].shape, (256, 256, 3))

        with self.assertRaises(ValueError):
            self.svc.rectify_roi(roi, np.eye(3), output_size=128)


class TestDeduplicationOffline(unittest.TestCase):
    """Verify ByteTrack two-stage association, 2.5m clustering, and Laplacian ROI selection."""

    def test_bytetrack_and_laplacian_selection_with_low_conf_recovery(self) -> None:
        dedup = DeduplicationService(spatial_radius_m=2.5)
        batches = [
            (
                1,
                [
                    {
                        "detection_id": "d1",
                        "label": "D40",
                        "bbox": [100, 200, 80, 60],
                        "stage1_confidence": 0.80,
                        "laplacian_score": 85.0,
                        "gps": {"lat": 21.028511, "lon": 105.804817},
                    }
                ],
            ),
            (
                2,
                [
                    # Low-confidence blurred frame recovered via ByteTrack Stage B
                    {
                        "detection_id": "d2",
                        "label": "D40",
                        "bbox": [104, 203, 80, 60],
                        "stage1_confidence": 0.31,
                        "laplacian_score": 45.0,
                        "gps": {"lat": 21.028515, "lon": 105.804819},
                    }
                ],
            ),
            (
                3,
                [
                    # Sharpest frame
                    {
                        "detection_id": "d3",
                        "label": "D40",
                        "bbox": [108, 206, 80, 60],
                        "stage1_confidence": 0.89,
                        "laplacian_score": 215.4,
                        "gps": {"lat": 21.028520, "lon": 105.804821},
                    },
                    # Different class at same coordinate must stay a separate distress
                    {
                        "detection_id": "d4",
                        "label": "D00",
                        "bbox": [240, 180, 40, 120],
                        "stage1_confidence": 0.72,
                        "laplacian_score": 140.0,
                        "gps": {"lat": 21.028520, "lon": 105.804821},
                    },
                ],
            ),
        ]
        clusters = dedup.deduplicate_sequence_offline(batches)
        self.assertEqual(len(clusters), 2)
        d40_cluster = next(c for c in clusters if c["damage_type"] == "D40")
        self.assertEqual(d40_cluster["confirming_frames"], 3)
        self.assertEqual(d40_cluster["best_detection"]["detection_id"], "d3")
        self.assertEqual(d40_cluster["best_frame_index"], 3)

    def test_distant_distress_exceeding_2_5m_not_merged(self) -> None:
        lat1, lon1 = 21.028511, 105.804817
        # ~5.5 meters north
        lat2, lon2 = 21.028561, 105.804817
        self.assertGreater(haversine_distance_m(lat1, lon1, lat2, lon2), 2.5)

        dedup = DeduplicationService(spatial_radius_m=2.5)
        clusters = dedup.deduplicate_sequence_offline(
            [
                (
                    1,
                    [
                        {
                            "detection_id": "a1",
                            "label": "D40",
                            "bbox": [100, 200, 80, 60],
                            "stage1_confidence": 0.85,
                            "laplacian_score": 100.0,
                            "gps": {"lat": lat1, "lon": lon1},
                        }
                    ],
                ),
                (
                    50,
                    [
                        {
                            "detection_id": "a2",
                            "label": "D40",
                            "bbox": [100, 200, 80, 60],
                            "stage1_confidence": 0.85,
                            "laplacian_score": 120.0,
                            "gps": {"lat": lat2, "lon": lon2},
                        }
                    ],
                ),
            ]
        )
        self.assertEqual(len(clusters), 2)


class TestDecisionService(unittest.TestCase):
    """Verify Deterministic Rule Engine + Min-weighted Confidence Fusion."""

    def setUp(self) -> None:
        self.svc = DecisionService(config_path=PROJECT_ROOT / "configs" / "rules_config.yaml")

    def test_high_pothole_and_crack_rules(self) -> None:
        res_d40 = self.svc.evaluate_distress(
            damage_type="D40",
            area_m2=0.25,
            stage1_confidence=0.88,
            stage2_confidence=0.82,
            mask_pixel_count=450,
            confirming_frames=3,
        )
        self.assertEqual(res_d40["risk_level"], "HIGH")
        self.assertEqual(res_d40["recommended_action"], "EMERGENCY_REPAIR")
        self.assertEqual(res_d40["confidences"]["decision_confidence"], 0.82)

        res_d00 = self.svc.evaluate_distress(
            damage_type="D00",
            width_mm=16.5,
            length_m=1.2,
            stage1_confidence=0.77,
            stage2_confidence=0.79,
            mask_pixel_count=200,
            confirming_frames=2,
        )
        self.assertEqual(res_d00["risk_level"], "HIGH")
        self.assertEqual(res_d00["recommended_action"], "EMERGENCY_REPAIR")

    def test_conditional_low_and_expressway_profile(self) -> None:
        cond = self.svc.evaluate_distress(
            damage_type="D00",
            length_m=2.4,
            width_mm=4.0,
            area_m2=0.01,
            stage1_confidence=0.75,
            stage2_confidence=0.70,
            mask_pixel_count=120,
            confirming_frames=2,
        )
        self.assertEqual(cond["risk_level"], "CONDITIONAL")
        self.assertEqual(cond["recommended_action"], "SCHEDULE_REPAIR")

        low = self.svc.evaluate_distress(
            damage_type="D10",
            length_m=0.8,
            width_mm=3.2,
            area_m2=0.003,
            stage1_confidence=0.75,
            stage2_confidence=0.70,
            mask_pixel_count=60,
            confirming_frames=2,
        )
        self.assertEqual(low["risk_level"], "LOW")
        self.assertEqual(low["recommended_action"], "MONITOR")

        # On expressway, D40 >= 0.12 m2 escalates to HIGH (vs 0.20 on national_highway)
        exp_res = self.svc.evaluate_distress(
            damage_type="D40",
            area_m2=0.14,
            stage1_confidence=0.85,
            stage2_confidence=0.85,
            mask_pixel_count=300,
            confirming_frames=3,
            road_profile="expressway",
        )
        self.assertEqual(exp_res["risk_level"], "HIGH")

    def test_unknown_gates_and_min_weighted_fusion(self) -> None:
        res_no_gps = self.svc.evaluate_distress(
            damage_type="D40",
            area_m2=0.50,
            stage1_confidence=0.95,
            stage2_confidence=0.90,
            mask_pixel_count=500,
            gps_valid=False,
        )
        self.assertEqual(res_no_gps["risk_level"], "UNKNOWN")
        self.assertEqual(res_no_gps["recommended_action"], "MANUAL_REVIEW")
        self.assertTrue(res_no_gps["is_flagged_noise"])
        self.assertEqual(res_no_gps["confidences"]["decision_confidence"], 0.0)

        res_low_seg = self.svc.evaluate_distress(
            damage_type="D20",
            area_m2=1.20,
            stage1_confidence=0.85,
            stage2_confidence=0.22,
            mask_pixel_count=100,
            confirming_frames=3,
        )
        self.assertEqual(res_low_seg["risk_level"], "UNKNOWN")
        self.assertEqual(res_low_seg["confidences"]["decision_confidence"], 0.22)

        res_bad_hdop = self.svc.evaluate_distress(
            damage_type="D40",
            area_m2=0.30,
            stage1_confidence=0.88,
            stage2_confidence=0.82,
            mask_pixel_count=300,
            gps_valid=True,
            gps_hdop=12.0,
            confirming_frames=1,
        )
        self.assertEqual(res_bad_hdop["risk_level"], "UNKNOWN")


if __name__ == "__main__":
    unittest.main()
