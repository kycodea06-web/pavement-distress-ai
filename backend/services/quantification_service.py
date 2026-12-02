"""Geometric Quantification Service: Zhang-Suen Skeletonization & Distance Transform."""

from __future__ import annotations

from typing import Any, Dict, Optional

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt

try:
    from skimage.morphology import skeletonize as _skimage_skeletonize
except ImportError:
    _skimage_skeletonize = None


def _zhang_suen_thinning_numpy(binary_mask: np.ndarray) -> np.ndarray:
    """
    Pure-NumPy Zhang-Suen (1984) morphological thinning fallback when scikit-image is absent.
    Produces an 8-connected 1-pixel-wide topological skeleton.
    """
    img = (binary_mask > 0).astype(np.uint8)
    padded = np.pad(img, pad_width=1, mode="constant", constant_values=0)

    changed = True
    while changed:
        changed = False
        for step in (0, 1):
            p2 = padded[:-2, 1:-1]
            p3 = padded[:-2, 2:]
            p4 = padded[1:-1, 2:]
            p5 = padded[2:, 2:]
            p6 = padded[2:, 1:-1]
            p7 = padded[2:, :-2]
            p8 = padded[1:-1, :-2]
            p9 = padded[:-2, :-2]
            center = padded[1:-1, 1:-1]

            neighbors_sum = p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9
            transitions = (
                ((p2 == 0) & (p3 == 1)).astype(np.uint8)
                + ((p3 == 0) & (p4 == 1)).astype(np.uint8)
                + ((p4 == 0) & (p5 == 1)).astype(np.uint8)
                + ((p5 == 0) & (p6 == 1)).astype(np.uint8)
                + ((p6 == 0) & (p7 == 1)).astype(np.uint8)
                + ((p7 == 0) & (p8 == 1)).astype(np.uint8)
                + ((p8 == 0) & (p9 == 1)).astype(np.uint8)
                + ((p9 == 0) & (p2 == 1)).astype(np.uint8)
            )

            cond_a = (center == 1)
            cond_b = (neighbors_sum >= 2) & (neighbors_sum <= 6)
            cond_c = (transitions == 1)

            if step == 0:
                cond_d = (p2 * p4 * p6) == 0
                cond_e = (p4 * p6 * p8) == 0
            else:
                cond_d = (p2 * p4 * p8) == 0
                cond_e = (p2 * p6 * p8) == 0

            to_delete = cond_a & cond_b & cond_c & cond_d & cond_e
            if np.any(to_delete):
                padded[1:-1, 1:-1][to_delete] = 0
                changed = True

    return padded[1:-1, 1:-1].astype(bool)


class QuantificationService:
    """
    Metric geometric quantification from rectified top-down binary masks (Sections 2.2 & 3.2).

    Computes:
        - length_m: Zhang-Suen skeleton arc length * pixel_to_mm_scale / 1000
        - width_mm: 2 * Euclidean Distance Transform along skeleton * pixel_to_mm_scale
        - area_m2: Foreground pixel count (and convex hull area for D20) * (scale / 1000)^2
    """

    @staticmethod
    def skeletonize_zhang_suen(mask_bool: np.ndarray) -> np.ndarray:
        """Compute 1-pixel topological skeleton using Zhang-Suen thinning."""
        if not np.any(mask_bool):
            return np.zeros_like(mask_bool, dtype=np.uint8)

        if _skimage_skeletonize is not None:
            return _skimage_skeletonize(mask_bool, method="zhang").astype(np.uint8)
        return _zhang_suen_thinning_numpy(mask_bool).astype(np.uint8)

    @staticmethod
    def compute_skeleton_length_px(skel: np.ndarray) -> float:
        """
        Compute Euclidean arc length (pixels) of an 8-connected skeleton without
        double-counting diagonal shortcuts across orthogonal 2x2 L-corners.
        """
        total_pixels = int(np.sum(skel))
        if total_pixels == 0:
            return 0.0
        if total_pixels == 1:
            return 1.0

        s = (skel > 0).astype(np.uint8)
        horiz = int(np.sum(s[:, :-1] & s[:, 1:]))
        vert = int(np.sum(s[:-1, :] & s[1:, :]))

        # Only count diagonal links that are not already bridged by an orthogonal neighbor
        diag_dr = int(np.sum((s[:-1, :-1] & s[1:, 1:]) & ~(s[:-1, 1:] | s[1:, :-1])))
        diag_dl = int(np.sum((s[:-1, 1:] & s[1:, :-1]) & ~(s[:-1, :-1] | s[1:, 1:])))

        length_px = float(horiz + vert) + float(np.sqrt(2.0)) * float(diag_dr + diag_dl)
        return length_px if length_px > 0.0 else float(total_pixels)

    def quantify_geometry(
        self,
        binary_mask: np.ndarray,
        pixel_to_mm_scale: float,
        damage_type: Optional[str] = None,
        use_convex_hull_for_d20: bool = False,
    ) -> Dict[str, Any]:
        """
        Convert a binary segmentation mask into physical dimensions (m, mm, m^2).

        Args:
            binary_mask: 2D mask array (>0 indicates distress foreground).
            pixel_to_mm_scale: Millimeters per pixel in the rectified top-down image.
            damage_type: Optional distress code ('D00', 'D10', 'D20', 'D40').
            use_convex_hull_for_d20: If True and damage_type == 'D20', sets `area_m2`
                to the convex hull footprint area instead of raw mask pixel area.
        """
        if binary_mask is None or binary_mask.ndim != 2:
            raise ValueError("INVALID_MASK: binary_mask phải là mảng 2D.")
        if pixel_to_mm_scale <= 0.0:
            raise ValueError(
                f"INVALID_SCALE: pixel_to_mm_scale phải > 0, nhận {pixel_to_mm_scale}."
            )

        mask_bool = binary_mask > 0
        pixel_count = int(np.sum(mask_bool))
        if pixel_count == 0:
            return {
                "mask_pixel_count": 0,
                "length_m": 0.0,
                "width_mm": 0.0,
                "max_width_mm": 0.0,
                "area_m2": 0.0,
                "mask_area_m2": 0.0,
                "convex_hull_area_m2": 0.0,
                "skeleton_pixel_count": 0,
            }

        scale_m_per_px = float(pixel_to_mm_scale) / 1000.0
        px_area_m2 = scale_m_per_px ** 2
        mask_area_m2 = float(pixel_count) * px_area_m2

        # Convex hull area (useful for D20 alligator crack polygon footprint per Section 2.2)
        ys, xs = np.nonzero(mask_bool)
        pts = np.column_stack((xs, ys)).astype(np.int32)
        hull = cv2.convexHull(pts)
        hull_area_px = float(cv2.contourArea(hull)) if len(pts) >= 3 else float(pixel_count)
        convex_hull_area_m2 = max(hull_area_px, float(pixel_count)) * px_area_m2

        # Zhang-Suen skeletonization for crack/distress length
        skel = self.skeletonize_zhang_suen(mask_bool)
        length_px = self.compute_skeleton_length_px(skel)
        length_m = length_px * scale_m_per_px

        # Euclidean Distance Transform for crack width (2 * radius along skeleton)
        dist_map = distance_transform_edt(mask_bool)
        skel_radii = dist_map[skel > 0]
        if len(skel_radii) > 0:
            mean_width_mm = float(2.0 * np.mean(skel_radii) * pixel_to_mm_scale)
            max_width_mm = float(2.0 * np.max(skel_radii) * pixel_to_mm_scale)
        else:
            mean_width_mm = 0.0
            max_width_mm = 0.0

        effective_area_m2 = (
            convex_hull_area_m2
            if (use_convex_hull_for_d20 and damage_type == "D20")
            else mask_area_m2
        )

        return {
            "mask_pixel_count": pixel_count,
            "length_m": round(length_m, 4),
            "width_mm": round(mean_width_mm, 2),
            "max_width_mm": round(max_width_mm, 2),
            "area_m2": round(effective_area_m2, 6),
            "mask_area_m2": round(mask_area_m2, 6),
            "convex_hull_area_m2": round(convex_hull_area_m2, 6),
            "skeleton_pixel_count": int(np.sum(skel)),
        }
