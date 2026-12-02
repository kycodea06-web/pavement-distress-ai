"""Module M1 Ingestion Service: Video frame extraction, GPS sync, and Quality Gate."""

from __future__ import annotations

import csv
import json
import subprocess
import tempfile
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from backend.core.errors import ErrorCode, PavementAPIError

ALLOWED_VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv"}
ALLOWED_GPS_EXTENSIONS = {".csv", ".json", ".gpx"}


class IngestionService:
    """
    Video/GPS ingestion and frame quality verification (Sections 1.8 Module M1 & 3.2).

    - Validates video & GPS log formats and size bounds.
    - Extracts sampled frames from MP4/MOV via OpenCV (with FFmpeg fallback).
    - Synchronizes frame timestamps with GPS coordinates (CSV/JSON/GPX) via linear interpolation.
    - Evaluates Laplacian variance (motion blur) and brightness (glare/darkness) Quality Gate.
    """

    def __init__(
        self,
        max_video_mb: float = 500.0,
        min_laplacian_var: float = 60.0,
        brightness_range: Tuple[float, float] = (25.0, 235.0),
    ) -> None:
        self.max_video_bytes = int(max_video_mb * 1024 * 1024)
        self.min_laplacian_var = float(min_laplacian_var)
        self.brightness_range = (float(brightness_range[0]), float(brightness_range[1]))

    def validate_files(self, video_path: str | Path, gps_path: str | Path) -> None:
        """Validate existence, file extension, and size limits before processing."""
        v_path = Path(video_path)
        g_path = Path(gps_path)

        if not v_path.is_file():
            raise PavementAPIError(
                ErrorCode.UNSUPPORTED_FORMAT,
                f"Không tìm thấy tệp video tại {v_path}.",
            )
        if v_path.suffix.lower() not in ALLOWED_VIDEO_EXTENSIONS:
            raise PavementAPIError(
                ErrorCode.UNSUPPORTED_FORMAT,
                f"Định dạng video '{v_path.suffix}' không được hỗ trợ (chỉ hỗ trợ MP4/MOV/AVI/MKV).",
            )
        if v_path.stat().st_size > self.max_video_bytes:
            raise PavementAPIError(
                ErrorCode.FILE_TOO_LARGE,
                f"Dung lượng video vượt quá giới hạn cho phép ({self.max_video_bytes // (1024 * 1024)} MB).",
            )

        if not g_path.is_file():
            raise PavementAPIError(
                ErrorCode.MISSING_OR_INVALID_GPS,
                f"Không tìm thấy tệp log GPS tại {g_path}.",
            )
        if g_path.suffix.lower() not in ALLOWED_GPS_EXTENSIONS:
            raise PavementAPIError(
                ErrorCode.UNSUPPORTED_FORMAT,
                f"Định dạng GPS '{g_path.suffix}' không được hỗ trợ (chỉ hỗ trợ CSV/JSON/GPX).",
            )

    @staticmethod
    def _parse_timestamp_value(raw_val: Any) -> float:
        """Parse numeric seconds or ISO-8601 timestamp into float seconds."""
        if raw_val is None or raw_val == "":
            raise ValueError("Missing timestamp")
        if isinstance(raw_val, (int, float)):
            return float(raw_val)
        s = str(raw_val).strip()
        try:
            return float(s)
        except ValueError:
            iso = s.replace("Z", "+00:00")
            return datetime.fromisoformat(iso).timestamp()

    @classmethod
    def parse_gps_log(cls, gps_path: str | Path) -> List[Dict[str, float]]:
        """
        Parse GPS trackpoints from CSV, JSON, or GPX into sorted relative-second records.
        """
        path = Path(gps_path)
        ext = path.suffix.lower()
        raw_points: List[Dict[str, float]] = []

        try:
            if ext == ".csv":
                with open(path, "r", encoding="utf-8-sig") as f:
                    reader = csv.DictReader(f)
                    for idx, row in enumerate(reader):
                        norm_row = {str(k).strip().lower(): v for k, v in row.items() if k}
                        lat_raw = norm_row.get("lat") or norm_row.get("latitude")
                        lon_raw = (
                            norm_row.get("lon")
                            or norm_row.get("lng")
                            or norm_row.get("longitude")
                        )
                        ts_raw = (
                            norm_row.get("timestamp_sec")
                            or norm_row.get("timestamp")
                            or norm_row.get("time_sec")
                            or norm_row.get("time")
                        )
                        if lat_raw is None or lon_raw is None:
                            continue
                        ts_val = (
                            cls._parse_timestamp_value(ts_raw)
                            if ts_raw is not None
                            else float(idx)
                        )
                        raw_points.append(
                            {
                                "t": ts_val,
                                "lat": float(lat_raw),
                                "lon": float(lon_raw),
                                "hdop": float(norm_row["hdop"]) if norm_row.get("hdop") else 1.2,
                                "tilt_angle": float(
                                    norm_row.get("tilt_angle")
                                    or norm_row.get("camera_tilt_angle")
                                    or 15.0
                                ),
                            }
                        )

            elif ext == ".json":
                with open(path, "r", encoding="utf-8") as f:
                    payload = json.load(f)
                if isinstance(payload, dict):
                    if "features" in payload:
                        items = []
                        for feat in payload["features"]:
                            coords = feat.get("geometry", {}).get("coordinates", [])
                            props = feat.get("properties", {})
                            if len(coords) >= 2:
                                items.append(
                                    {
                                        **props,
                                        "lon": coords[0],
                                        "lat": coords[1],
                                    }
                                )
                    else:
                        items = (
                            payload.get("points")
                            or payload.get("track")
                            or payload.get("gps")
                            or []
                        )
                elif isinstance(payload, list):
                    items = payload
                else:
                    items = []

                for idx, item in enumerate(items):
                    if not isinstance(item, dict):
                        continue
                    lat_raw = item.get("lat") if "lat" in item else item.get("latitude")
                    lon_raw = (
                        item.get("lon")
                        if "lon" in item
                        else item.get("lng", item.get("longitude"))
                    )
                    if lat_raw is None or lon_raw is None:
                        continue
                    ts_raw = (
                        item.get("timestamp_sec")
                        or item.get("timestamp")
                        or item.get("time_sec")
                        or item.get("time")
                    )
                    ts_val = (
                        cls._parse_timestamp_value(ts_raw)
                        if ts_raw is not None
                        else float(idx)
                    )
                    raw_points.append(
                        {
                            "t": ts_val,
                            "lat": float(lat_raw),
                            "lon": float(lon_raw),
                            "hdop": float(item.get("hdop", 1.2)),
                            "tilt_angle": float(
                                item.get("tilt_angle", item.get("camera_tilt_angle", 15.0))
                            ),
                        }
                    )

            elif ext == ".gpx":
                tree = ET.parse(path)
                root = tree.getroot()
                for idx, trkpt in enumerate(root.iter()):
                    if not trkpt.tag.endswith("trkpt"):
                        continue
                    lat_raw = trkpt.attrib.get("lat")
                    lon_raw = trkpt.attrib.get("lon")
                    if lat_raw is None or lon_raw is None:
                        continue
                    time_elem = next(
                        (child for child in trkpt if child.tag.endswith("time")), None
                    )
                    ts_val = (
                        cls._parse_timestamp_value(time_elem.text)
                        if time_elem is not None and time_elem.text
                        else float(idx)
                    )
                    raw_points.append(
                        {
                            "t": ts_val,
                            "lat": float(lat_raw),
                            "lon": float(lon_raw),
                            "hdop": 1.2,
                            "tilt_angle": 15.0,
                        }
                    )
            else:
                raise PavementAPIError(
                    ErrorCode.UNSUPPORTED_FORMAT,
                    f"Định dạng GPS '{ext}' không được hỗ trợ.",
                )
        except PavementAPIError:
            raise
        except Exception as exc:
            raise PavementAPIError(
                ErrorCode.MISSING_OR_INVALID_GPS,
                f"Không thể đọc dữ liệu tọa độ GPS: {exc}",
            ) from exc

        valid_points = [
            p
            for p in raw_points
            if -90.0 <= p["lat"] <= 90.0
            and -180.0 <= p["lon"] <= 180.0
            and not (abs(p["lat"]) < 1e-7 and abs(p["lon"]) < 1e-7)
        ]
        if not valid_points:
            raise PavementAPIError(
                ErrorCode.MISSING_OR_INVALID_GPS,
                "Tệp GPS không chứa tọa độ hợp lệ.",
            )

        valid_points.sort(key=lambda item: item["t"])
        # Normalize absolute epoch timestamps to relative seconds from start if needed
        if valid_points[0]["t"] > 1e9:
            t0 = valid_points[0]["t"]
            for p in valid_points:
                p["t"] = p["t"] - t0

        return valid_points

    @staticmethod
    def interpolate_gps_at_time(
        gps_points: List[Dict[str, float]],
        timestamp_sec: float,
    ) -> Dict[str, float]:
        """Linearly interpolate (lat, lon, hdop, tilt_angle) at `timestamp_sec`."""
        ts = np.asarray([p["t"] for p in gps_points], dtype=np.float64)
        lats = np.asarray([p["lat"] for p in gps_points], dtype=np.float64)
        lons = np.asarray([p["lon"] for p in gps_points], dtype=np.float64)
        hdops = np.asarray([p["hdop"] for p in gps_points], dtype=np.float64)
        tilts = np.asarray([p["tilt_angle"] for p in gps_points], dtype=np.float64)

        return {
            "lat": round(float(np.interp(timestamp_sec, ts, lats)), 7),
            "lon": round(float(np.interp(timestamp_sec, ts, lons)), 7),
            "hdop": round(float(np.interp(timestamp_sec, ts, hdops)), 2),
            "tilt_angle": round(float(np.interp(timestamp_sec, ts, tilts)), 2),
        }

    def check_quality_gate(self, img_bgr: np.ndarray) -> Tuple[bool, str, float, float]:
        """Evaluate Laplacian variance (blur) and mean gray brightness (glare/darkness)."""
        if img_bgr is None or img_bgr.size == 0:
            return False, "EMPTY_FRAME", 0.0, 0.0
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        mean_brightness = float(gray.mean())

        if blur_score < self.min_laplacian_var:
            return False, "MOTION_BLUR_DETECTED", blur_score, mean_brightness
        if not (self.brightness_range[0] <= mean_brightness <= self.brightness_range[1]):
            return False, "ABNORMAL_ILLUMINATION", blur_score, mean_brightness
        return True, "PASS", blur_score, mean_brightness

    @staticmethod
    def _extract_with_ffmpeg_fallback(
        video_path: Path,
        sample_fps: float,
    ) -> List[Tuple[int, float, np.ndarray]]:
        """Fallback frame extractor using FFmpeg subprocess if OpenCV VideoCapture fails."""
        frames: List[Tuple[int, float, np.ndarray]] = []
        with tempfile.TemporaryDirectory() as tmpdir:
            out_pattern = str(Path(tmpdir) / "frame_%06d.jpg")
            cmd = [
                "ffmpeg",
                "-y",
                "-i",
                str(video_path),
                "-vf",
                f"fps={sample_fps}",
                "-q:v",
                "2",
                out_pattern,
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
            if proc.returncode != 0:
                return []
            extracted_files = sorted(Path(tmpdir).glob("frame_*.jpg"))
            for idx, fpath in enumerate(extracted_files):
                img = cv2.imread(str(fpath), cv2.IMREAD_COLOR)
                if img is not None:
                    ts_sec = float(idx) / max(sample_fps, 1e-3)
                    frames.append((idx, ts_sec, img))
        return frames

    def extract_and_sync_frames(
        self,
        video_path: str | Path,
        gps_path: str | Path,
        sample_fps: Optional[float] = 2.0,
        max_frames: Optional[int] = None,
        session_start_time: Optional[datetime] = None,
        fail_if_all_low_quality: bool = True,
    ) -> Dict[str, Any]:
        """
        Extract sampled frames from video, interpolate GPS metadata by timestamp,
        and apply Quality Gate checks.
        """
        self.validate_files(video_path, gps_path)
        gps_points = self.parse_gps_log(gps_path)

        v_path = Path(video_path)
        start_dt = session_start_time or datetime.now(timezone.utc)
        raw_frames: List[Tuple[int, float, np.ndarray]] = []

        cap = cv2.VideoCapture(str(v_path))
        native_fps = 30.0
        if cap.isOpened():
            fps_val = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            if fps_val > 0.1:
                native_fps = fps_val
            step = (
                max(1, int(round(native_fps / sample_fps)))
                if sample_fps and sample_fps > 0
                else 1
            )
            frame_idx = 0
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                if frame_idx % step == 0:
                    ts_sec = float(frame_idx) / native_fps
                    raw_frames.append((frame_idx, ts_sec, frame))
                    if max_frames is not None and len(raw_frames) >= max_frames:
                        break
                frame_idx += 1
            cap.release()

        if not raw_frames:
            target_fps = float(sample_fps or 2.0)
            raw_frames = self._extract_with_ffmpeg_fallback(v_path, target_fps)
            if max_frames is not None:
                raw_frames = raw_frames[:max_frames]

        if not raw_frames:
            raise PavementAPIError(
                ErrorCode.UNSUPPORTED_FORMAT,
                "Không thể giải mã hoặc trích xuất khung hình từ tệp video.",
            )

        synced_frames: List[Dict[str, Any]] = []
        valid_count = 0
        for f_idx, ts_sec, img_bgr in raw_frames:
            q_pass, q_reason, blur_var, brightness = self.check_quality_gate(img_bgr)
            if q_pass:
                valid_count += 1
            interp = self.interpolate_gps_at_time(gps_points, ts_sec)
            synced_frames.append(
                {
                    "frame_index": int(f_idx),
                    "timestamp_sec": round(float(ts_sec), 3),
                    "captured_at": start_dt + timedelta(seconds=float(ts_sec)),
                    "gps": {"lat": interp["lat"], "lon": interp["lon"]},
                    "hdop": interp["hdop"],
                    "tilt_angle": interp["tilt_angle"],
                    "quality_pass": q_pass,
                    "quality_reason": q_reason,
                    "laplacian_var": round(blur_var, 2),
                    "brightness": round(brightness, 2),
                    "image_bgr": img_bgr,
                }
            )

        if fail_if_all_low_quality and valid_count == 0:
            raise PavementAPIError(
                ErrorCode.LOW_IMAGE_QUALITY,
                "Toàn bộ khung hình trích xuất bị mờ nhòe hoặc sai sáng, không đạt Quality Gate.",
                details={
                    "total_frames": len(synced_frames),
                    "valid_frames": 0,
                },
            )

        return {
            "native_fps": round(native_fps, 2),
            "total_frames": len(synced_frames),
            "valid_frames": valid_count,
            "unknown_quality_frames": len(synced_frames) - valid_count,
            "frames": synced_frames,
        }
