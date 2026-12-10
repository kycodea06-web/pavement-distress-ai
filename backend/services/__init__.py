"""Core AI and decision service exports for Pavement Distress AI (lazy-loaded)."""

from __future__ import annotations

from importlib import import_module
from typing import Any

_EXPORT_MAP = {
    "DecisionService": ("backend.services.decision_service", "DecisionService"),
    "ByteTrackTracker": ("backend.services.deduplication_service", "ByteTrackTracker"),
    "DeduplicationService": ("backend.services.deduplication_service", "DeduplicationService"),
    "TrackState": ("backend.services.deduplication_service", "TrackState"),
    "DetectionService": ("backend.services.detection_service", "DetectionService"),
    "EdgeDetectionService": ("backend.services.detection_service", "EdgeDetectionService"),
    "GISMappingService": ("backend.services.gis_service", "GISMappingService"),
    "GISService": ("backend.services.gis_service", "GISService"),
    "IngestionService": ("backend.services.ingestion_service", "IngestionService"),
    "IPMService": ("backend.services.ipm_service", "IPMService"),
    "QuantificationService": ("backend.services.quantification_service", "QuantificationService"),
    "SegmentationService": ("backend.services.segmentation_service", "SegmentationService"),
    "Stage2CloudPipeline": ("backend.services.segmentation_service", "Stage2CloudPipeline"),
    "GoogleSheetsExportService": ("backend.services.sheets_export_service", "GoogleSheetsExportService"),
}

__all__ = list(_EXPORT_MAP.keys())


def __getattr__(name: str) -> Any:
    if name in _EXPORT_MAP:
        mod_path, attr_name = _EXPORT_MAP[name]
        mod = import_module(mod_path)
        return getattr(mod, attr_name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
