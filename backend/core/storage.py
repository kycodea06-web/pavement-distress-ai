"""Storage path resolution and static URL mapping for ROI, IPM, and Mask media."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

PROJECT_ROOT = Path(__file__).resolve().parents[2]
STORAGE_ROOT = Path(os.getenv("STORAGE_ROOT", str(PROJECT_ROOT / "storage"))).resolve()

ROI_DIR = Path(os.getenv("ROI_STORAGE_DIR", str(STORAGE_ROOT / "cropped_rois"))).resolve()
IPM_DIR = Path(os.getenv("IPM_STORAGE_DIR", str(STORAGE_ROOT / "ipm_images"))).resolve()
MASK_DIR = Path(os.getenv("MASK_STORAGE_DIR", str(STORAGE_ROOT / "masks"))).resolve()
UPLOAD_DIR = Path(os.getenv("UPLOAD_STORAGE_DIR", str(STORAGE_ROOT / "uploads"))).resolve()


def ensure_storage_dirs() -> None:
    """Create all static media storage directories if missing."""
    for folder in (STORAGE_ROOT, ROI_DIR, IPM_DIR, MASK_DIR, UPLOAD_DIR):
        folder.mkdir(parents=True, exist_ok=True)


def to_static_url(file_path: Optional[str | Path]) -> Optional[str]:
    """Convert an on-disk storage path into a frontend-accessible `/static/...` URL."""
    if not file_path:
        return None
    raw_str = str(file_path)
    if raw_str.startswith("/static/"):
        return raw_str
    try:
        resolved = Path(raw_str).resolve()
        rel = resolved.relative_to(STORAGE_ROOT)
        return "/static/" + rel.as_posix()
    except ValueError:
        normalized = raw_str.replace("\\", "/")
        for marker in ("cropped_rois/", "ipm_images/", "masks/", "uploads/"):
            idx = normalized.find(marker)
            if idx != -1:
                return "/static/" + normalized[idx:]
        return normalized
