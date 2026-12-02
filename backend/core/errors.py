"""Standardized API error codes and exception classes (Section 3.4)."""

from __future__ import annotations

from enum import Enum
from typing import Any, Dict, Optional


class ErrorCode(str, Enum):
    """Standardized error codes defined in Section 3.4 of SPEC.md."""

    FILE_TOO_LARGE = "FILE_TOO_LARGE"
    UNSUPPORTED_FORMAT = "UNSUPPORTED_FORMAT"
    MISSING_OR_INVALID_GPS = "MISSING_OR_INVALID_GPS"
    IPM_CALIBRATION_MISSING = "IPM_CALIBRATION_MISSING"
    LOW_IMAGE_QUALITY = "LOW_IMAGE_QUALITY"
    MODEL_INFERENCE_FAILURE = "MODEL_INFERENCE_FAILURE"
    DATABASE_FAILURE = "DATABASE_FAILURE"
    TIMEOUT = "TIMEOUT"
    NOT_FOUND = "NOT_FOUND"
    VALIDATION_ERROR = "VALIDATION_ERROR"


ERROR_HTTP_STATUS: Dict[ErrorCode, int] = {
    ErrorCode.FILE_TOO_LARGE: 413,
    ErrorCode.UNSUPPORTED_FORMAT: 400,
    ErrorCode.MISSING_OR_INVALID_GPS: 422,
    ErrorCode.IPM_CALIBRATION_MISSING: 422,
    ErrorCode.LOW_IMAGE_QUALITY: 422,
    ErrorCode.MODEL_INFERENCE_FAILURE: 500,
    ErrorCode.DATABASE_FAILURE: 500,
    ErrorCode.TIMEOUT: 504,
    ErrorCode.NOT_FOUND: 404,
    ErrorCode.VALIDATION_ERROR: 422,
}


class PavementAPIError(Exception):
    """Domain exception carrying a standardized ErrorCode without exposing stack traces."""

    def __init__(
        self,
        error_code: ErrorCode | str,
        message: str,
        status_code: Optional[int] = None,
        details: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.error_code = (
            error_code if isinstance(error_code, ErrorCode) else ErrorCode(error_code)
        )
        self.message = message
        self.status_code = status_code or ERROR_HTTP_STATUS.get(self.error_code, 400)
        self.details = details or {}
        super().__init__(f"{self.error_code.value}: {self.message}")

    def to_dict(self) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "error_code": self.error_code.value,
            "message": self.message,
        }
        if self.details:
            payload["details"] = self.details
        return payload
