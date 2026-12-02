"""Cloud Preprocessing Service: Inverse Perspective Mapping (IPM) Top-down Rectification."""

from __future__ import annotations

import math
import uuid
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, Optional, Sequence, Tuple, Union

import cv2
import numpy as np

if TYPE_CHECKING:
    from sqlalchemy.orm import Session

DEFAULT_PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_IPM_STORAGE_DIR = DEFAULT_PROJECT_ROOT / "storage" / "ipm_images"
ALLOWED_OUTPUT_SIZES = (256, 512)


class IPMService:
    """
    Inverse Perspective Mapping service (Sections 1.8 Module M3 & 3.2).

    Reads camera Homography / intrinsics calibration from `inspection_sessions.ipm_matrix`
    and warps oblique-view ROI crops into metric top-down planes (256x256 or 512x512).
    """

    def __init__(
        self,
        storage_dir: str | Path = DEFAULT_IPM_STORAGE_DIR,
        default_output_size: int = 256,
    ) -> None:
        if default_output_size not in ALLOWED_OUTPUT_SIZES:
            raise ValueError(
                f"INVALID_OUTPUT_SIZE: output_size phải thuộc {ALLOWED_OUTPUT_SIZES}, nhận {default_output_size}"
            )
        self.storage_dir = Path(storage_dir)
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        self.default_output_size = default_output_size

    @staticmethod
    def get_session_calibration(
        db: "Session",
        session_id: Union[str, uuid.UUID],
    ) -> Tuple[Dict[str, Any], Optional[float]]:
        """Load `ipm_matrix` and `pixel_to_mm_scale` from PostgreSQL `inspection_sessions`."""
        from backend.models.database import InspectionSession

        parsed_id = uuid.UUID(str(session_id)) if not isinstance(session_id, uuid.UUID) else session_id
        session_row = (
            db.query(InspectionSession)
            .filter(InspectionSession.session_id == parsed_id)
            .first()
        )
        if session_row is None:
            raise ValueError(
                f"IPM_CALIBRATION_MISSING: Không tìm thấy inspection_session {session_id}."
            )
        if not session_row.ipm_matrix:
            raise ValueError(
                f"IPM_CALIBRATION_MISSING: Phiên {session_id} chưa cấu hình ma trận ipm_matrix."
            )

        ipm_cfg = session_row.ipm_matrix
        if isinstance(ipm_cfg, list):
            ipm_cfg = {"homography_matrix": ipm_cfg}

        scale = (
            float(session_row.pixel_to_mm_scale)
            if session_row.pixel_to_mm_scale is not None
            else ipm_cfg.get("pixel_to_mm_scale")
        )
        return ipm_cfg, (float(scale) if scale is not None else None)

    @staticmethod
    def _rotation_matrix_x(angle_deg: float) -> np.ndarray:
        rad = math.radians(angle_deg)
        c, s = math.cos(rad), math.sin(rad)
        return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)

    @classmethod
    def resolve_homography_matrix(
        cls,
        ipm_config: Union[Dict[str, Any], Sequence[Sequence[float]], np.ndarray],
    ) -> np.ndarray:
        """
        Resolve a 3x3 Homography matrix mapping oblique image (u, v, 1) -> top-down plane.

        Supported `inspection_sessions.ipm_matrix` schemas:
        1. Direct 3x3 list/array or dict key `"homography_matrix"` / `"H"`.
        2. Point correspondences `"src_points"` & `"dst_points"` (Nx2).
        3. Camera intrinsics `"K"`, `"tilt_angle_deg"`, `"camera_height_m"`.
        """
        if isinstance(ipm_config, np.ndarray):
            H = ipm_config.astype(np.float64)
            if H.shape != (3, 3):
                raise ValueError(f"INVALID_HOMOGRAPHY: Kỳ vọng ma trận 3x3, nhận {H.shape}.")
            return H

        if isinstance(ipm_config, (list, tuple)):
            H = np.asarray(ipm_config, dtype=np.float64)
            if H.shape != (3, 3):
                raise ValueError(f"INVALID_HOMOGRAPHY: Kỳ vọng ma trận 3x3, nhận {H.shape}.")
            return H

        if not isinstance(ipm_config, dict):
            raise ValueError("IPM_CALIBRATION_MISSING: Định dạng ipm_matrix không hợp lệ.")

        for key in ("homography_matrix", "H", "matrix"):
            if key in ipm_config and ipm_config[key] is not None:
                H = np.asarray(ipm_config[key], dtype=np.float64)
                if H.shape != (3, 3):
                    raise ValueError(f"INVALID_HOMOGRAPHY: '{key}' phải có kích thước 3x3.")
                return H

        if "src_points" in ipm_config and "dst_points" in ipm_config:
            src = np.asarray(ipm_config["src_points"], dtype=np.float32)
            dst = np.asarray(ipm_config["dst_points"], dtype=np.float32)
            if len(src) < 4 or len(src) != len(dst):
                raise ValueError(
                    "INVALID_HOMOGRAPHY: Cần ít nhất 4 cặp điểm src_points/dst_points."
                )
            if len(src) == 4:
                return cv2.getPerspectiveTransform(src, dst).astype(np.float64)
            H, _ = cv2.findHomography(src, dst, method=cv2.RANSAC)
            if H is None:
                raise ValueError("INVALID_HOMOGRAPHY: Không ước lượng được ma trận Homography.")
            return H.astype(np.float64)

        if "K" in ipm_config and "tilt_angle_deg" in ipm_config:
            K = np.asarray(ipm_config["K"], dtype=np.float64)
            if K.shape != (3, 3):
                raise ValueError("INVALID_HOMOGRAPHY: Ma trận nội tại K phải có kích thước 3x3.")
            tilt_deg = float(ipm_config["tilt_angle_deg"])
            cam_h_m = float(ipm_config.get("camera_height_m", 1.4))
            px_per_meter = float(ipm_config.get("pixels_per_meter", 200.0))

            # Camera optical axis pitched downward by `tilt_deg` relative to horizontal road plane (Z_world = 0)
            R_cam_to_world = cls._rotation_matrix_x(-(90.0 - tilt_deg))
            # Image-to-ground homography H_img2ground = inv(K * [r1, r2, t])
            r1 = R_cam_to_world[:, 0]
            r2 = R_cam_to_world[:, 1]
            t = np.array([0.0, 0.0, cam_h_m], dtype=np.float64)
            H_ground_to_img = K @ np.column_stack((r1, r2, t))
            H_img_to_ground = np.linalg.inv(H_ground_to_img)
            scale_mat = np.diag([px_per_meter, px_per_meter, 1.0])
            return scale_mat @ H_img_to_ground

        raise ValueError(
            "IPM_CALIBRATION_MISSING: ipm_matrix thiếu 'homography_matrix', 'src_points'/'dst_points', hoặc 'K'/'tilt_angle_deg'."
        )

    @staticmethod
    def _fit_roi_homography_to_canvas(
        H_full: np.ndarray,
        roi_w: int,
        roi_h: int,
        target_size: int,
        roi_offset_xy: Tuple[int, int] = (0, 0),
        preserve_aspect: bool = True,
    ) -> Tuple[np.ndarray, float]:
        """
        Shift full-frame Homography into the ROI local frame and fit warped corners onto
        (target_size, target_size) uniformly so horizontal/vertical mm-per-pixel scale stays isotropic.
        """
        ox, oy = roi_offset_xy
        T_roi_to_full = np.array(
            [[1.0, 0.0, float(ox)], [0.0, 1.0, float(oy)], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        H_roi = H_full @ T_roi_to_full

        corners = np.array(
            [[[0.0, 0.0]], [[float(roi_w), 0.0]], [[float(roi_w), float(roi_h)]], [[0.0, float(roi_h)]]],
            dtype=np.float64,
        )
        # Validate projective denominator w > 0 to guard against points above horizon
        corners_h = np.hstack([corners.reshape(4, 2), np.ones((4, 1), dtype=np.float64)])
        proj = (H_roi @ corners_h.T).T
        if np.any(proj[:, 2] <= 1e-6):
            raise ValueError(
                "IPM_SINGULARITY: Vùng ROI cắt ngang đường chân trời (w <= 0) nên không thể duỗi phẳng."
            )

        warped_corners = proj[:, :2] / proj[:, 2:3]
        min_x, min_y = np.min(warped_corners, axis=0)
        max_x, max_y = np.max(warped_corners, axis=0)
        span_x = max(float(max_x - min_x), 1e-6)
        span_y = max(float(max_y - min_y), 1e-6)

        if preserve_aspect:
            scale = float(target_size) / max(span_x, span_y)
            scaled_w = span_x * scale
            scaled_h = span_y * scale
            pad_x = (target_size - scaled_w) / 2.0
            pad_y = (target_size - scaled_h) / 2.0
            A_fit = np.array(
                [
                    [scale, 0.0, pad_x - min_x * scale],
                    [0.0, scale, pad_y - min_y * scale],
                    [0.0, 0.0, 1.0],
                ],
                dtype=np.float64,
            )
            effective_scale_factor = scale
        else:
            sx = float(target_size) / span_x
            sy = float(target_size) / span_y
            A_fit = np.array(
                [
                    [sx, 0.0, -min_x * sx],
                    [0.0, sy, -min_y * sy],
                    [0.0, 0.0, 1.0],
                ],
                dtype=np.float64,
            )
            effective_scale_factor = 0.5 * (sx + sy)

        H_canvas = A_fit @ H_roi
        return H_canvas, effective_scale_factor

    def rectify_roi(
        self,
        roi_bgr: np.ndarray,
        ipm_config: Union[Dict[str, Any], Sequence[Sequence[float]], np.ndarray],
        output_size: Optional[int] = None,
        roi_crop_xyxy: Optional[Sequence[int]] = None,
        base_pixel_to_mm_scale: Optional[float] = None,
        preserve_aspect: bool = True,
        save_path: Optional[str | Path] = None,
        session_id: Optional[str] = None,
        filename: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Warp an oblique ROI crop to a top-down square plane (256x256 or 512x512).

        Returns dict containing `ipm_image` (np.ndarray), `ipm_image_path` (optional),
        `effective_pixel_to_mm_scale`, `homography_applied`, and `output_size`.
        """
        if roi_bgr is None or roi_bgr.size == 0:
            raise ValueError("INVALID_ROI: Ảnh ROI đầu vào rỗng.")

        target_size = output_size if output_size is not None else self.default_output_size
        if target_size not in ALLOWED_OUTPUT_SIZES:
            raise ValueError(
                f"INVALID_OUTPUT_SIZE: Kích thước đầu ra phải là 256 hoặc 512, nhận {target_size}."
            )

        H_full = self.resolve_homography_matrix(ipm_config)
        roi_h, roi_w = roi_bgr.shape[:2]
        roi_offset = (
            (int(roi_crop_xyxy[0]), int(roi_crop_xyxy[1]))
            if roi_crop_xyxy is not None and len(roi_crop_xyxy) >= 2
            else (0, 0)
        )

        H_canvas, fit_scale = self._fit_roi_homography_to_canvas(
            H_full=H_full,
            roi_w=roi_w,
            roi_h=roi_h,
            target_size=target_size,
            roi_offset_xy=roi_offset,
            preserve_aspect=preserve_aspect,
        )

        warped_bgr = cv2.warpPerspective(
            roi_bgr,
            H_canvas,
            (target_size, target_size),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0),
        )

        effective_px_to_mm = (
            float(base_pixel_to_mm_scale) / fit_scale
            if base_pixel_to_mm_scale is not None and fit_scale > 0
            else None
        )

        resolved_path: Optional[str] = None
        if save_path is not None:
            out_file = Path(save_path)
            out_file.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(out_file), warped_bgr)
            resolved_path = str(out_file)
        elif session_id is not None:
            out_dir = self.storage_dir / str(session_id)
            out_dir.mkdir(parents=True, exist_ok=True)
            fname = filename or f"ipm_{uuid.uuid4().hex[:12]}.png"
            out_file = out_dir / fname
            cv2.imwrite(str(out_file), warped_bgr)
            resolved_path = str(out_file)

        return {
            "ipm_image": warped_bgr,
            "ipm_image_path": resolved_path,
            "output_size": [target_size, target_size],
            "fit_scale_factor": round(float(fit_scale), 6),
            "effective_pixel_to_mm_scale": (
                round(effective_px_to_mm, 6) if effective_px_to_mm is not None else None
            ),
            "homography_applied": H_canvas.tolist(),
        }

    def rectify_roi_from_session(
        self,
        db: "Session",
        session_id: Union[str, uuid.UUID],
        roi_bgr: np.ndarray,
        output_size: Optional[int] = None,
        roi_crop_xyxy: Optional[Sequence[int]] = None,
        preserve_aspect: bool = True,
        save_image: bool = True,
        filename: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Fetch Homography calibration from `inspection_sessions` and rectify the ROI."""
        ipm_cfg, base_scale = self.get_session_calibration(db=db, session_id=session_id)
        return self.rectify_roi(
            roi_bgr=roi_bgr,
            ipm_config=ipm_cfg,
            output_size=output_size,
            roi_crop_xyxy=roi_crop_xyxy,
            base_pixel_to_mm_scale=base_scale,
            preserve_aspect=preserve_aspect,
            session_id=str(session_id) if save_image else None,
            filename=filename,
        )
