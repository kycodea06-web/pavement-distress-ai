"""Stage 2 Cloud Semantic Segmentation Service (DeepLabV3+ ResNet34 ONNX FP16)."""

from __future__ import annotations

import json
import time
import uuid
from pathlib import Path
from typing import Any, Dict, Optional

import cv2
import numpy as np
import onnxruntime as ort

from backend.services.quantification_service import QuantificationService

DEFAULT_PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_STAGE2_MODEL_DIR = DEFAULT_PROJECT_ROOT / "backend" / "models" / "stage2_segmentation"
DEFAULT_MASK_STORAGE_DIR = DEFAULT_PROJECT_ROOT / "storage" / "masks"


class SegmentationService:
    """
    Stage 2 Cloud Semantic Segmentation Service using real ONNXRuntime inference.

    Pipeline (Sections 2.2 & 3.2):
        Rectified IPM ROI (256x256 / 512x512) -> Resize & ImageNet Norm
        -> DeepLabV3+ ResNet34 ONNX -> Sigmoid Probability Map
        -> Threshold (tau_seg) + Morphological Post-processing + Small-Component Noise Filter
        -> Binary Mask & Confidence
    """

    def __init__(
        self,
        model_dir: str | Path = DEFAULT_STAGE2_MODEL_DIR,
        mask_storage_dir: str | Path = DEFAULT_MASK_STORAGE_DIR,
        weights_filename: Optional[str] = None,
    ) -> None:
        self.model_dir = Path(model_dir)
        self.mask_storage_dir = Path(mask_storage_dir)
        self.mask_storage_dir.mkdir(parents=True, exist_ok=True)

        card_path = self.model_dir / "model_card.json"
        if not card_path.is_file():
            raise FileNotFoundError(
                f"MODEL_CARD_MISSING: Không tìm thấy model_card.json tại {card_path}"
            )

        with open(card_path, "r", encoding="utf-8") as f:
            self.card: Dict[str, Any] = json.load(f)

        model_file = weights_filename or self.card["model_name"]
        onnx_path = self.model_dir / model_file
        if not onnx_path.is_file():
            raise FileNotFoundError(
                f"MODEL_WEIGHTS_MISSING: Không tìm thấy trọng số Stage 2 ONNX tại {onnx_path}"
            )

        self.weights_path = onnx_path
        available_providers = ort.get_available_providers()
        providers = (
            ["CUDAExecutionProvider", "CPUExecutionProvider"]
            if "CUDAExecutionProvider" in available_providers
            else ["CPUExecutionProvider"]
        )
        self.session = ort.InferenceSession(str(onnx_path), providers=providers)

        input_meta = self.session.get_inputs()[0]
        output_meta = self.session.get_outputs()[0]
        self.input_name: str = input_meta.name
        self.output_name: str = output_meta.name
        self.input_dtype = np.float16 if "float16" in input_meta.type else np.float32

        self.img_h, self.img_w = int(self.card["input_size"][0]), int(self.card["input_size"][1])
        self.mean = np.asarray(self.card["normalization"]["mean"], dtype=np.float32)
        self.std = np.asarray(self.card["normalization"]["std"], dtype=np.float32)

        th_cfg = self.card["threshold_config"]
        self.tau_seg = float(th_cfg["tau_seg"])
        self.close_ksize = int(th_cfg.get("morph_close_ksize", 3))
        self.open_ksize = int(th_cfg.get("morph_open_ksize", 0))
        self.min_valid_pixels = int(th_cfg.get("min_valid_pixels", 10))

        self._quantifier = QuantificationService()

    def preprocess(self, ipm_roi_bgr: np.ndarray) -> np.ndarray:
        """Convert BGR ROI to normalized NCHW tensor matching ONNX input specification."""
        if ipm_roi_bgr is None or ipm_roi_bgr.size == 0:
            raise ValueError("INVALID_ROI: Ảnh ROI đầu vào cho Stage 2 rỗng.")
        rgb = cv2.cvtColor(ipm_roi_bgr, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (self.img_w, self.img_h), interpolation=cv2.INTER_LINEAR)
        norm = (resized.astype(np.float32) / 255.0 - self.mean) / self.std
        chw = np.transpose(norm, (2, 0, 1))
        return np.expand_dims(chw, axis=0).astype(self.input_dtype)

    def postprocess(self, prob_map: np.ndarray) -> np.ndarray:
        """Threshold probability map, apply morphology, and remove small noise speckles."""
        mask_u8 = (prob_map >= self.tau_seg).astype(np.uint8)

        if self.open_ksize > 1:
            open_kernel = cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE, (self.open_ksize, self.open_ksize)
            )
            mask_u8 = cv2.morphologyEx(mask_u8, cv2.MORPH_OPEN, open_kernel)

        if self.close_ksize > 1:
            close_kernel = cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE, (self.close_ksize, self.close_ksize)
            )
            mask_u8 = cv2.morphologyEx(mask_u8, cv2.MORPH_CLOSE, close_kernel)

        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask_u8, connectivity=8)
        cleaned = np.zeros_like(mask_u8)
        for lbl in range(1, num_labels):
            if int(stats[lbl, cv2.CC_STAT_AREA]) >= self.min_valid_pixels:
                cleaned[labels == lbl] = 1
        return cleaned

    def predict(
        self,
        ipm_roi_bgr: np.ndarray,
        save_mask: bool = False,
        session_id: Optional[str] = None,
        filename: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Run DeepLabV3+ FP16 ONNX inference and return binary mask + confidence."""
        t_start = time.perf_counter()
        inp = self.preprocess(ipm_roi_bgr)
        raw_logits = self.session.run([self.output_name], {self.input_name: inp})[0]
        logits_fp32 = np.clip(raw_logits.astype(np.float32), -60.0, 60.0)
        prob_map = (1.0 / (1.0 + np.exp(-logits_fp32))).squeeze()

        binary_mask = self.postprocess(prob_map)
        fg_probs = prob_map[binary_mask > 0]
        mask_pixel_count = int(np.sum(binary_mask > 0))
        stage2_conf = float(np.mean(fg_probs)) if len(fg_probs) > 0 else 0.0
        is_valid_mask = (
            mask_pixel_count >= self.min_valid_pixels and stage2_conf >= self.tau_seg
        )

        mask_image_path: Optional[str] = None
        if save_mask:
            sub_dir = self.mask_storage_dir / (str(session_id) if session_id else "default")
            sub_dir.mkdir(parents=True, exist_ok=True)
            fname = filename or f"mask_{uuid.uuid4().hex[:12]}.png"
            out_path = sub_dir / fname
            cv2.imwrite(str(out_path), (binary_mask * 255).astype(np.uint8))
            mask_image_path = str(out_path)

        return {
            "binary_mask": binary_mask,
            "probability_map": prob_map,
            "mask_pixel_count": mask_pixel_count,
            "stage2_confidence": round(stage2_conf, 4),
            "is_valid_mask": bool(is_valid_mask),
            "mask_image_path": mask_image_path,
            "model_version": self.card["model_name"],
            "latency_ms": round((time.perf_counter() - t_start) * 1000.0, 2),
        }

    def predict_and_quantify(
        self,
        ipm_roi_bgr: np.ndarray,
        pixel_to_mm_scale: float,
        damage_type: Optional[str] = None,
        save_mask: bool = False,
        session_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Convenience wrapper running segmentation followed by geometric quantification."""
        seg_res = self.predict(
            ipm_roi_bgr=ipm_roi_bgr,
            save_mask=save_mask,
            session_id=session_id,
        )
        metrics = self._quantifier.quantify_geometry(
            binary_mask=seg_res["binary_mask"],
            pixel_to_mm_scale=pixel_to_mm_scale,
            damage_type=damage_type,
        )
        return {
            "binary_mask": seg_res["binary_mask"],
            "stage2_confidence": seg_res["stage2_confidence"],
            "is_valid_mask": seg_res["is_valid_mask"],
            "mask_image_path": seg_res["mask_image_path"],
            "model_version": seg_res["model_version"],
            "latency_ms": seg_res["latency_ms"],
            **metrics,
        }


Stage2CloudPipeline = SegmentationService
