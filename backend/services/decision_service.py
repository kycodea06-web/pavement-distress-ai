"""Deterministic Rule Engine & Min-Weighted Confidence Fusion Service (Sections 2.5 & 2.6)."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, Optional, Union

import yaml

if TYPE_CHECKING:
    from sqlalchemy.orm import Session
    from backend.models.database import RiskAssessment

DEFAULT_PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RULES_CONFIG_PATH = DEFAULT_PROJECT_ROOT / "configs" / "rules_config.yaml"


class DecisionService:
    """
    Deterministic Rule Engine + Min-Weighted Confidence Fusion (Sections 2.5, 2.6, 3.2).

    Produces auditable PMS decisions across 4 risk levels:
        - LOW -> MONITOR
        - CONDITIONAL -> SCHEDULE_REPAIR
        - HIGH -> EMERGENCY_REPAIR
        - UNKNOWN -> MANUAL_REVIEW (is_flagged_noise = True)
    """

    def __init__(
        self,
        config_path: str | Path = DEFAULT_RULES_CONFIG_PATH,
        road_profile: Optional[str] = None,
    ) -> None:
        self.config_path = Path(config_path)
        if not self.config_path.is_file():
            raise FileNotFoundError(
                f"RULES_CONFIG_MISSING: Không tìm thấy file cấu hình tại {self.config_path}"
            )

        with open(self.config_path, "r", encoding="utf-8") as f:
            self.config: Dict[str, Any] = yaml.safe_load(f)

        self.road_profile = road_profile or self.config.get(
            "default_road_profile", "national_highway"
        )
        profiles = self.config.get("road_profiles", {})
        if self.road_profile not in profiles:
            raise ValueError(
                f"INVALID_ROAD_PROFILE: '{self.road_profile}' không có trong {list(profiles.keys())}"
            )

        self.gates = self.config["confidence_gates"]
        self.fusion_cfg = self.config.get("confidence_fusion", {})
        self.thresholds = profiles[self.road_profile]

    def compute_spatial_confidence(
        self,
        gps_valid: bool,
        gps_hdop: Optional[float] = None,
        confirming_frames: int = 1,
    ) -> float:
        """
        Compute spatial localization confidence from GPS validity, HDOP, and
        multi-frame confirmation count (Section 2.6).
        """
        if not gps_valid:
            return 0.0

        optimal_hdop = float(self.fusion_cfg.get("optimal_hdop", 1.5))
        max_hdop = float(self.fusion_cfg.get("max_hdop", 5.0))
        full_frames = max(
            1, int(self.fusion_cfg.get("min_confirming_frames_full_confidence", 3))
        )

        if gps_hdop is None:
            hdop_score = 0.90
        elif gps_hdop <= optimal_hdop:
            hdop_score = 1.0
        elif gps_hdop <= max_hdop:
            # Linear decay from 1.0 at optimal_hdop to 0.50 at max_hdop
            span = max(max_hdop - optimal_hdop, 1e-6)
            hdop_score = 1.0 - 0.50 * ((gps_hdop - optimal_hdop) / span)
        else:
            # Poor GPS accuracy beyond max_hdop -> degrades below safety floor
            hdop_score = max(0.05, 0.35 * (max_hdop / gps_hdop))

        frames_clamped = max(1, confirming_frames)
        if frames_clamped >= full_frames:
            frame_score = 1.0
        else:
            # 1 frame -> ~0.70, 2 frames -> ~0.85, >=3 frames -> 1.00
            frame_score = 0.55 + 0.45 * (frames_clamped / float(full_frames))

        return round(float(min(1.0, hdop_score * frame_score)), 4)

    def fuse_confidences(
        self,
        detection_confidence: float,
        segmentation_confidence: float,
        gps_valid: bool = True,
        gps_hdop: Optional[float] = None,
        confirming_frames: int = 1,
        spatial_confidence_override: Optional[float] = None,
    ) -> Dict[str, float]:
        """
        Min-weighted confidence fusion across Stage 1, Stage 2, and Spatial localization.
        """
        det_c = max(0.0, min(1.0, float(detection_confidence)))
        seg_c = max(0.0, min(1.0, float(segmentation_confidence)))
        spat_c = (
            max(0.0, min(1.0, float(spatial_confidence_override)))
            if spatial_confidence_override is not None
            else self.compute_spatial_confidence(
                gps_valid=gps_valid,
                gps_hdop=gps_hdop,
                confirming_frames=confirming_frames,
            )
        )
        decision_c = min(det_c, seg_c, spat_c)
        return {
            "detection_confidence": round(det_c, 4),
            "segmentation_confidence": round(seg_c, 4),
            "spatial_confidence": round(spat_c, 4),
            "decision_confidence": round(decision_c, 4),
        }

    def evaluate_distress(
        self,
        damage_type: str,
        length_m: float = 0.0,
        width_mm: float = 0.0,
        area_m2: float = 0.0,
        stage1_confidence: float = 1.0,
        stage2_confidence: float = 1.0,
        mask_pixel_count: int = 0,
        gps_valid: bool = True,
        image_quality_pass: bool = True,
        gps_hdop: Optional[float] = None,
        confirming_frames: int = 1,
        spatial_confidence_override: Optional[float] = None,
        road_profile: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Evaluate a quantified distress via Confidence Fusion + Deterministic Rule Engine.
        """
        profile_name = road_profile or self.road_profile
        if profile_name not in self.config["road_profiles"]:
            raise ValueError(f"INVALID_ROAD_PROFILE: '{profile_name}' không hợp lệ.")
        profile_cfg = self.config["road_profiles"][profile_name]

        confidences = self.fuse_confidences(
            detection_confidence=stage1_confidence,
            segmentation_confidence=stage2_confidence,
            gps_valid=gps_valid,
            gps_hdop=gps_hdop,
            confirming_frames=confirming_frames,
            spatial_confidence_override=spatial_confidence_override,
        )

        tau_det_low = float(self.gates["tau_det_low"])
        tau_det_high = float(self.gates["tau_det_high"])
        tau_seg = float(self.gates["tau_seg"])
        min_valid_pixels = int(self.gates["min_valid_pixels"])
        min_spatial_conf = float(self.gates["min_spatial_confidence"])
        min_decision_conf = float(self.gates["min_decision_confidence"])

        # Group 1: UNKNOWN (Quality / GPS / Confidence Gate failures)
        unknown_reason: Optional[str] = None
        if not gps_valid:
            unknown_reason = "gps_valid == FALSE"
        elif not image_quality_pass:
            unknown_reason = "image_quality_pass == FALSE"
        elif mask_pixel_count < min_valid_pixels:
            unknown_reason = f"mask_pixel_count ({mask_pixel_count}) < MIN_VALID_PIXELS ({min_valid_pixels})"
        elif stage1_confidence < tau_det_high and stage2_confidence < tau_seg:
            unknown_reason = (
                f"stage1_confidence ({stage1_confidence:.3f}) < {tau_det_high} "
                f"AND stage2_confidence ({stage2_confidence:.3f}) < {tau_seg}"
            )
        elif stage1_confidence < tau_det_low:
            unknown_reason = f"detection_confidence ({stage1_confidence:.3f}) < tau_det ({tau_det_low})"
        elif stage2_confidence < tau_seg:
            unknown_reason = f"segmentation_confidence ({stage2_confidence:.3f}) < tau_seg ({tau_seg})"
        elif confidences["spatial_confidence"] < min_spatial_conf:
            unknown_reason = (
                f"spatial_confidence ({confidences['spatial_confidence']:.3f}) "
                f"< min_spatial_confidence ({min_spatial_conf})"
            )
        elif confidences["decision_confidence"] < min_decision_conf:
            unknown_reason = (
                f"decision_confidence ({confidences['decision_confidence']:.3f}) "
                f"< min_decision_confidence ({min_decision_conf})"
            )

        if unknown_reason is not None:
            return {
                "risk_level": "UNKNOWN",
                "recommended_action": "MANUAL_REVIEW",
                "is_flagged_noise": True,
                "triggered_rule": unknown_reason,
                "road_profile": profile_name,
                "confidences": confidences,
            }

        high_cfg = profile_cfg["high"]
        cond_cfg = profile_cfg["conditional"]
        dmg = str(damage_type).upper().strip()

        high_d40_area = float(high_cfg["d40_area_m2_min"])
        high_d20_area = float(high_cfg["d20_area_m2_min"])
        high_crack_w = float(high_cfg["crack_width_mm_min"])

        cond_d20_area = float(cond_cfg["d20_area_m2_min"])
        cond_crack_w = float(cond_cfg["crack_width_mm_min"])
        cond_crack_l = float(cond_cfg["crack_length_m_min"])

        # Group 2: HIGH (Immediate safety / structural risk -> EMERGENCY_REPAIR)
        if dmg == "D40" and area_m2 >= high_d40_area:
            return {
                "risk_level": "HIGH",
                "recommended_action": "EMERGENCY_REPAIR",
                "is_flagged_noise": False,
                "triggered_rule": f"D40 AND area_m2 ({area_m2:.4f}) >= {high_d40_area}",
                "road_profile": profile_name,
                "confidences": confidences,
            }
        if dmg == "D20" and area_m2 >= high_d20_area:
            return {
                "risk_level": "HIGH",
                "recommended_action": "EMERGENCY_REPAIR",
                "is_flagged_noise": False,
                "triggered_rule": f"D20 AND area_m2 ({area_m2:.4f}) >= {high_d20_area}",
                "road_profile": profile_name,
                "confidences": confidences,
            }
        if dmg in ("D00", "D10") and width_mm >= high_crack_w:
            return {
                "risk_level": "HIGH",
                "recommended_action": "EMERGENCY_REPAIR",
                "is_flagged_noise": False,
                "triggered_rule": f"{dmg} AND width_mm ({width_mm:.2f}) >= {high_crack_w}",
                "road_profile": profile_name,
                "confidences": confidences,
            }

        # Group 3: CONDITIONAL (Moderate severity -> SCHEDULE_REPAIR)
        if dmg == "D40" and area_m2 < high_d40_area:
            return {
                "risk_level": "CONDITIONAL",
                "recommended_action": "SCHEDULE_REPAIR",
                "is_flagged_noise": False,
                "triggered_rule": f"D40 AND area_m2 ({area_m2:.4f}) < {high_d40_area}",
                "road_profile": profile_name,
                "confidences": confidences,
            }
        if dmg == "D20" and cond_d20_area <= area_m2 < high_d20_area:
            return {
                "risk_level": "CONDITIONAL",
                "recommended_action": "SCHEDULE_REPAIR",
                "is_flagged_noise": False,
                "triggered_rule": (
                    f"D20 AND {cond_d20_area} <= area_m2 ({area_m2:.4f}) < {high_d20_area}"
                ),
                "road_profile": profile_name,
                "confidences": confidences,
            }
        if dmg in ("D00", "D10") and (
            cond_crack_w <= width_mm < high_crack_w or length_m >= cond_crack_l
        ):
            return {
                "risk_level": "CONDITIONAL",
                "recommended_action": "SCHEDULE_REPAIR",
                "is_flagged_noise": False,
                "triggered_rule": (
                    f"{dmg} AND ({cond_crack_w} <= width_mm ({width_mm:.2f}) < {high_crack_w} "
                    f"OR length_m ({length_m:.3f}) >= {cond_crack_l})"
                ),
                "road_profile": profile_name,
                "confidences": confidences,
            }

        # Group 4: LOW (Minor surface crack/distress -> MONITOR)
        if dmg in ("D00", "D10") and width_mm < cond_crack_w and length_m < cond_crack_l:
            return {
                "risk_level": "LOW",
                "recommended_action": "MONITOR",
                "is_flagged_noise": False,
                "triggered_rule": (
                    f"{dmg} AND width_mm ({width_mm:.2f}) < {cond_crack_w} "
                    f"AND length_m ({length_m:.3f}) < {cond_crack_l}"
                ),
                "road_profile": profile_name,
                "confidences": confidences,
            }
        if dmg == "D20" and area_m2 < cond_d20_area:
            return {
                "risk_level": "LOW",
                "recommended_action": "MONITOR",
                "is_flagged_noise": False,
                "triggered_rule": f"D20 AND area_m2 ({area_m2:.4f}) < {cond_d20_area}",
                "road_profile": profile_name,
                "confidences": confidences,
            }

        return {
            "risk_level": "UNKNOWN",
            "recommended_action": "MANUAL_REVIEW",
            "is_flagged_noise": True,
            "triggered_rule": f"UNSUPPORTED_OR_INVALID_INPUT (damage_type={dmg})",
            "road_profile": profile_name,
            "confidences": confidences,
        }

    def assess_and_persist(
        self,
        db: "Session",
        distress_id: Union[str, uuid.UUID],
        measurement_id: Optional[Union[str, uuid.UUID]],
        damage_type: str,
        length_m: float = 0.0,
        width_mm: float = 0.0,
        area_m2: float = 0.0,
        stage1_confidence: float = 1.0,
        stage2_confidence: float = 1.0,
        mask_pixel_count: int = 0,
        gps_valid: bool = True,
        image_quality_pass: bool = True,
        gps_hdop: Optional[float] = None,
        confirming_frames: int = 1,
        verified_by: str = "SYSTEM_RULE_ENGINE",
        road_profile: Optional[str] = None,
    ) -> "RiskAssessment":
        """Evaluate risk and persist a `risk_assessments` row in PostgreSQL."""
        from backend.models.database import (
            RecommendedActionEnum,
            RiskAssessment,
            RiskLevelEnum,
        )
        decision = self.evaluate_distress(
            damage_type=damage_type,
            length_m=length_m,
            width_mm=width_mm,
            area_m2=area_m2,
            stage1_confidence=stage1_confidence,
            stage2_confidence=stage2_confidence,
            mask_pixel_count=mask_pixel_count,
            gps_valid=gps_valid,
            image_quality_pass=image_quality_pass,
            gps_hdop=gps_hdop,
            confirming_frames=confirming_frames,
            road_profile=road_profile,
        )

        parsed_distress_id = (
            uuid.UUID(str(distress_id))
            if not isinstance(distress_id, uuid.UUID)
            else distress_id
        )
        parsed_measurement_id = (
            uuid.UUID(str(measurement_id))
            if measurement_id is not None and not isinstance(measurement_id, uuid.UUID)
            else measurement_id
        )

        record = RiskAssessment(
            assessment_id=uuid.uuid4(),
            distress_id=parsed_distress_id,
            measurement_id=parsed_measurement_id,
            risk_level=RiskLevelEnum(decision["risk_level"]),
            triggered_rule=decision["triggered_rule"],
            recommended_action=RecommendedActionEnum(decision["recommended_action"]),
            is_flagged_noise=bool(decision["is_flagged_noise"]),
            verified_by=verified_by,
            assessed_at=datetime.now(timezone.utc),
        )
        db.add(record)
        db.commit()
        db.refresh(record)
        return record
