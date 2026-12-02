"""Stage 1 Edge Object Detection Service (YOLOv8n ONNXRuntime FP16)."""

from __future__ import annotations

import json
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import onnxruntime as ort

DEFAULT_PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_DIR = DEFAULT_PROJECT_ROOT / "backend" / "models" / "stage1_yolov8n"
DEFAULT_WEIGHTS_NAME = "best_stage1_yolov8n_fp16.onnx"
DEFAULT_THRESHOLDS_PATH = (
    DEFAULT_PROJECT_ROOT
    / "experiments"
    / "exp01_yolov8n"
    / "eval_outputs"
    / "stage4_optimal_thresholds.json"
)
DEFAULT_ROI_STORAGE_DIR = DEFAULT_PROJECT_ROOT / "storage" / "cropped_rois"


class EdgeDetectionService:
    """
    Stage 1 Edge Detection Service using real ONNXRuntime inference.

    Pipeline (Sections 1.8 & 2.1):
        Frame -> Quality Gate -> Horizon Mask -> Letterbox 640x640
        -> YOLOv8n FP16 ONNX -> NMS -> Crop ROI (+15% padding) -> JSON
    """

    def __init__(
        self,
        model_dir: str | Path = DEFAULT_MODEL_DIR,
        roi_storage_dir: str | Path = DEFAULT_ROI_STORAGE_DIR,
        thresholds_path: Optional[str | Path] = DEFAULT_THRESHOLDS_PATH,
        weights_filename: str = DEFAULT_WEIGHTS_NAME,
        use_horizon_mask: bool = True,
    ) -> None:
        self.model_dir = Path(model_dir)
        self.roi_storage_dir = Path(roi_storage_dir)
        self.roi_storage_dir.mkdir(parents=True, exist_ok=True)
        self.use_horizon_mask = use_horizon_mask

        model_card_path = self.model_dir / "model_card.json"
        if not model_card_path.is_file():
            raise FileNotFoundError(
                f"MODEL_CARD_MISSING: Không tìm thấy model_card.json tại {model_card_path}"
            )

        with open(model_card_path, "r", encoding="utf-8") as f:
            self.model_card: Dict[str, Any] = json.load(f)

        self.class_map: Dict[int, str] = {
            int(k): v for k, v in self.model_card["class_mapping"].items()
        }
        self.pad_ratio = float(self.model_card["threshold_config"]["roi_padding_ratio"])

        preproc = self.model_card["preprocessing"]
        self.input_h, self.input_w = int(self.model_card["input_size"][0]), int(
            self.model_card["input_size"][1]
        )
        pad_rgb = preproc.get("pad_color_rgb", [114, 114, 114])
        self.pad_color_bgr = (int(pad_rgb[2]), int(pad_rgb[1]), int(pad_rgb[0]))
        self.min_blur_var = float(preproc["quality_gate"]["min_laplacian_variance"])
        self.bright_bounds = [float(x) for x in preproc["quality_gate"]["brightness_range"]]
        self.horizon_ratio = float(preproc["horizon_mask_top_ratio"])

        # Load tuned Stage 1 decision thresholds from experiments/exp01_yolov8n
        self.thresholds_source = "model_card.json"
        self.conf_thres = float(self.model_card["threshold_config"]["conf_threshold_tau_det"])
        self.iou_thres = float(self.model_card["threshold_config"]["nms_iou_threshold"])
        if thresholds_path is not None:
            t_path = Path(thresholds_path)
            if t_path.is_file():
                with open(t_path, "r", encoding="utf-8") as f:
                    opt_thresholds = json.load(f)
                self.conf_thres = float(opt_thresholds.get("tau_det", self.conf_thres))
                self.iou_thres = float(opt_thresholds.get("iou_nms", self.iou_thres))
                self.thresholds_source = str(t_path)

        onnx_path = self.model_dir / weights_filename
        if not onnx_path.is_file():
            fallback_name = self.model_card.get("artifacts", {}).get("onnx_weights")
            if fallback_name and (self.model_dir / fallback_name).is_file():
                onnx_path = self.model_dir / fallback_name
            else:
                raise FileNotFoundError(
                    f"MODEL_WEIGHTS_MISSING: Không tìm thấy trọng số ONNX tại {onnx_path}"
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
        self.input_name: str = input_meta.name
        self.input_dtype = np.float16 if "float16" in input_meta.type else np.float32

    @staticmethod
    def compute_laplacian_variance(img_bgr: np.ndarray) -> float:
        """Compute Laplacian variance sharpness score for an image or ROI crop."""
        if img_bgr.size == 0:
            return 0.0
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        return float(cv2.Laplacian(gray, cv2.CV_64F).var())

    def check_quality_gate(self, img_bgr: np.ndarray) -> Tuple[bool, str, float, float]:
        """Module M1 Quality Gate: reject motion-blurred or over/under-exposed frames."""
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        mean_brightness = float(gray.mean())

        if blur_score < self.min_blur_var:
            return False, "MOTION_BLUR_DETECTED", blur_score, mean_brightness
        if not (self.bright_bounds[0] <= mean_brightness <= self.bright_bounds[1]):
            return False, "ABNORMAL_ILLUMINATION", blur_score, mean_brightness
        return True, "PASS", blur_score, mean_brightness

    def letterbox(
        self,
        img_bgr: np.ndarray,
        new_shape: Optional[Tuple[int, int]] = None,
    ) -> Tuple[np.ndarray, float, Tuple[float, float]]:
        """Module M2 Letterbox Resize preserving aspect ratio with border padding."""
        if new_shape is None:
            new_shape = (self.input_h, self.input_w)
        h, w = img_bgr.shape[:2]
        r = min(new_shape[0] / h, new_shape[1] / w)
        new_unpad = (int(round(w * r)), int(round(h * r)))
        dw = (new_shape[1] - new_unpad[0]) / 2.0
        dh = (new_shape[0] - new_unpad[1]) / 2.0

        resized = cv2.resize(img_bgr, new_unpad, interpolation=cv2.INTER_LINEAR)
        top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
        left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
        padded = cv2.copyMakeBorder(
            resized,
            top,
            bottom,
            left,
            right,
            cv2.BORDER_CONSTANT,
            value=self.pad_color_bgr,
        )
        return padded, r, (dw, dh)

    def crop_roi_with_padding(
        self,
        orig_bgr: np.ndarray,
        box_xywh: List[int],
        session_id: str,
        frame_index: int,
        det_idx: int,
        save_roi: bool = True,
    ) -> Tuple[np.ndarray, List[int], Optional[str]]:
        """Crop ROI expanded by pad_ratio (+15%) to preserve crack tips and pothole edges."""
        orig_h, orig_w = orig_bgr.shape[:2]
        x, y, w, h = box_xywh
        pad_x = int(round(w * self.pad_ratio))
        pad_y = int(round(h * self.pad_ratio))

        x1 = max(0, x - pad_x)
        y1 = max(0, y - pad_y)
        x2 = min(orig_w, x + w + pad_x)
        y2 = min(orig_h, y + h + pad_y)

        roi_crop = orig_bgr[y1:y2, x1:x2]
        roi_path: Optional[str] = None
        if save_roi:
            session_dir = self.roi_storage_dir / session_id
            session_dir.mkdir(parents=True, exist_ok=True)
            roi_file = session_dir / f"frame_{frame_index:06d}_{det_idx:02d}.jpg"
            cv2.imwrite(str(roi_file), roi_crop, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
            roi_path = str(roi_file)

        return roi_crop, [x1, y1, x2, y2], roi_path

    def process_frame(
        self,
        img_bgr: np.ndarray,
        frame_index: int = 0,
        session_id: str = "session_01",
        gps: Optional[Dict[str, float]] = None,
        tilt_angle: float = 15.0,
        bypass_quality_gate: bool = False,
        save_roi: bool = True,
    ) -> Dict[str, Any]:
        """Run Quality Gate, YOLOv8n FP16 ONNX detection, NMS, and ROI cropping."""
        if img_bgr is None or img_bgr.size == 0:
            raise ValueError("INVALID_FRAME: Ảnh đầu vào rỗng hoặc không hợp lệ.")

        t_start = time.perf_counter()
        orig_h, orig_w = img_bgr.shape[:2]

        # 1. Quality Gate
        q_pass, q_reason, blur_val, bright_val = self.check_quality_gate(img_bgr)
        if not q_pass and not bypass_quality_gate:
            return {
                "status": "UNKNOWN",
                "flag_reason": q_reason,
                "frame_index": frame_index,
                "quality_metrics": {
                    "laplacian_var": round(blur_val, 2),
                    "brightness": round(bright_val, 2),
                },
                "detections_count": 0,
                "detections": [],
                "latency_ms": round((time.perf_counter() - t_start) * 1000.0, 2),
            }

        # 2. Apply top horizon mask (validated via Eigen-CAM audit)
        infer_img = img_bgr.copy()
        horizon_y = int(orig_h * self.horizon_ratio) if self.use_horizon_mask else 0
        if self.use_horizon_mask and horizon_y > 0:
            infer_img[:horizon_y, :] = self.pad_color_bgr

        # 3. Letterbox 640x640 & cast to ONNX input dtype (float16 for fp16 model)
        padded, ratio, (dw, dh) = self.letterbox(infer_img, (self.input_h, self.input_w))
        blob = padded[:, :, ::-1].transpose(2, 0, 1).astype(np.float32) / 255.0
        blob = np.expand_dims(blob, axis=0).astype(self.input_dtype)

        # 4. Real ONNXRuntime inference -> (1, 4 + num_classes, 8400)
        raw_out = self.session.run(None, {self.input_name: blob})[0]
        preds = np.squeeze(raw_out.astype(np.float32), axis=0).T

        scores_matrix = preds[:, 4:]
        class_ids_all = np.argmax(scores_matrix, axis=1)
        confidences_all = scores_matrix[np.arange(preds.shape[0]), class_ids_all]
        valid_mask = confidences_all >= self.conf_thres

        boxes_xywh: List[List[int]] = []
        confidences: List[float] = []
        class_ids: List[int] = []

        if np.any(valid_mask):
            filtered_preds = preds[valid_mask]
            filtered_confs = confidences_all[valid_mask]
            filtered_cids = class_ids_all[valid_mask]

            for row, conf, cid in zip(filtered_preds, filtered_confs, filtered_cids):
                cx, cy, bw, bh = float(row[0]), float(row[1]), float(row[2]), float(row[3])
                x1 = int(round(((cx - bw / 2.0) - dw) / ratio))
                y1 = int(round(((cy - bh / 2.0) - dh) / ratio))
                w_orig = int(round(bw / ratio))
                h_orig = int(round(bh / ratio))

                x1 = max(0, min(orig_w - 1, x1))
                y1 = max(0, min(orig_h - 1, y1))
                w_orig = max(1, min(orig_w - x1, w_orig))
                h_orig = max(1, min(orig_h - y1, h_orig))

                boxes_xywh.append([x1, y1, w_orig, h_orig])
                confidences.append(float(conf))
                class_ids.append(int(cid))

        # 5. Non-Maximum Suppression & ROI Crop (+15% padding)
        detections: List[Dict[str, Any]] = []
        if boxes_xywh:
            indices = cv2.dnn.NMSBoxes(
                boxes_xywh, confidences, self.conf_thres, self.iou_thres
            )
            if len(indices) > 0:
                for det_idx, idx in enumerate(np.asarray(indices).flatten()):
                    bbox = boxes_xywh[idx]
                    cid = class_ids[idx]
                    label = self.class_map.get(cid, f"CLASS_{cid}")
                    conf = round(confidences[idx], 4)

                    roi_crop, roi_crop_xyxy, roi_path = self.crop_roi_with_padding(
                        orig_bgr=img_bgr,
                        box_xywh=bbox,
                        session_id=session_id,
                        frame_index=frame_index,
                        det_idx=det_idx,
                        save_roi=save_roi,
                    )
                    roi_laplacian = self.compute_laplacian_variance(roi_crop)

                    detections.append(
                        {
                            "detection_id": str(uuid.uuid4()),
                            "frame_index": frame_index,
                            "label": label,
                            "bbox": bbox,
                            "roi_crop_xyxy": roi_crop_xyxy,
                            "stage1_confidence": conf,
                            "laplacian_score": round(roi_laplacian, 2),
                            "roi_path": roi_path,
                            "camera_tilt_angle": tilt_angle,
                            "gps": gps or {"lat": None, "lon": None},
                        }
                    )

        total_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
        return {
            "status": "DAMAGE_DETECTED" if detections else "CLEAN_ROAD",
            "model_version": f"{self.model_card['model_name']}:{self.model_card['version']}",
            "weights_file": self.weights_path.name,
            "thresholds_source": self.thresholds_source,
            "thresholds": {"tau_det": self.conf_thres, "iou_nms": self.iou_thres},
            "quality_metrics": {
                "passed": q_pass,
                "reason": q_reason,
                "laplacian_var": round(blur_val, 2),
                "brightness": round(bright_val, 2),
            },
            "frame_index": frame_index,
            "detections_count": len(detections),
            "detections": detections,
            "latency_ms": total_ms,
        }


DetectionService = EdgeDetectionService
