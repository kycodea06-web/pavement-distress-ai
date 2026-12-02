"""Spatial Deduplication & Tracking Service (ByteTrack + PostGIS ST_DWithin)."""

from __future__ import annotations

import math
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

if TYPE_CHECKING:
    from sqlalchemy.orm import Session
    from backend.models.database import FrameDetection, RoadDistress


def compute_bbox_iou(box_a: Sequence[float], box_b: Sequence[float]) -> float:
    """Compute Intersection-over-Union (IoU) between two [x, y, w, h] bounding boxes."""
    ax1, ay1, aw, ah = float(box_a[0]), float(box_a[1]), float(box_a[2]), float(box_a[3])
    bx1, by1, bw, bh = float(box_b[0]), float(box_b[1]), float(box_b[2]), float(box_b[3])
    ax2, ay2 = ax1 + max(0.0, aw), ay1 + max(0.0, ah)
    bx2, by2 = bx1 + max(0.0, bw), by1 + max(0.0, bh)

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)
    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h

    area_a = max(0.0, aw) * max(0.0, ah)
    area_b = max(0.0, bw) * max(0.0, bh)
    union = area_a + area_b - inter_area
    return float(inter_area / union) if union > 1e-9 else 0.0


def haversine_distance_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle WGS84 distance in meters between two (lat, lon) coordinates."""
    earth_radius_m = 6371000.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    d_phi = math.radians(lat2 - lat1)
    d_lam = math.radians(lon2 - lon1)
    a = (
        math.sin(d_phi / 2.0) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(d_lam / 2.0) ** 2
    )
    return 2.0 * earth_radius_m * math.atan2(math.sqrt(a), math.sqrt(max(0.0, 1.0 - a)))


def compute_laplacian_score(image_or_path: Union[np.ndarray, str, Path]) -> float:
    """Compute Laplacian variance sharpness score for an ROI crop or image file."""
    if isinstance(image_or_path, (str, Path)):
        p = Path(image_or_path)
        if not p.is_file():
            return 0.0
        img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if img is None or img.size == 0:
            return 0.0
        return float(cv2.Laplacian(img, cv2.CV_64F).var())

    if image_or_path is None or image_or_path.size == 0:
        return 0.0
    if image_or_path.ndim == 3:
        gray = cv2.cvtColor(image_or_path, cv2.COLOR_BGR2GRAY)
    else:
        gray = image_or_path
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


@dataclass
class TrackState:
    """State of a tracked pavement distress across consecutive video frames."""

    track_id: int
    damage_type: str
    bbox_xywh: List[float]
    last_frame_index: int
    confidence: float
    velocity_xy: Tuple[float, float] = (0.0, 0.0)
    hit_count: int = 1
    distress_id: Optional[uuid.UUID] = None
    best_detection_id: Optional[str] = None
    best_frame_index: int = 0
    best_laplacian_score: float = -1.0
    best_roi_image_path: Optional[str] = None
    detection_ids: List[str] = field(default_factory=list)

    def predict_bbox(self, target_frame_index: int) -> List[float]:
        """Predict bounding box at `target_frame_index` using constant-velocity motion."""
        dt = max(0, target_frame_index - self.last_frame_index)
        x, y, w, h = self.bbox_xywh
        vx, vy = self.velocity_xy
        return [x + vx * dt, y + vy * dt, w, h]

    def update(
        self,
        bbox_xywh: Sequence[float],
        frame_index: int,
        confidence: float,
        detection_id: str,
        laplacian_score: float,
        roi_image_path: Optional[str] = None,
    ) -> bool:
        """Update track state and return True if this detection has the sharpest ROI so far."""
        dt = max(1, frame_index - self.last_frame_index)
        old_cx = self.bbox_xywh[0] + self.bbox_xywh[2] / 2.0
        old_cy = self.bbox_xywh[1] + self.bbox_xywh[3] / 2.0
        new_cx = float(bbox_xywh[0]) + float(bbox_xywh[2]) / 2.0
        new_cy = float(bbox_xywh[1]) + float(bbox_xywh[3]) / 2.0

        inst_vx = (new_cx - old_cx) / dt
        inst_vy = (new_cy - old_cy) / dt
        alpha = 0.6
        self.velocity_xy = (
            alpha * inst_vx + (1.0 - alpha) * self.velocity_xy[0],
            alpha * inst_vy + (1.0 - alpha) * self.velocity_xy[1],
        )

        self.bbox_xywh = [float(v) for v in bbox_xywh]
        self.last_frame_index = frame_index
        self.confidence = float(confidence)
        self.hit_count += 1
        self.detection_ids.append(detection_id)

        if laplacian_score > self.best_laplacian_score:
            self.best_laplacian_score = laplacian_score
            self.best_detection_id = detection_id
            self.best_frame_index = frame_index
            self.best_roi_image_path = roi_image_path
            return True
        return False


class ByteTrackTracker:
    """
    Lightweight two-stage ByteTrack-style multi-frame tracker for pavement distresses.

    Stage A associates high-confidence detections (>= track_high_thresh) with active tracks.
    Stage B recovers unmatched active tracks using low-confidence detections (>= track_low_thresh).
    Only detections with identical `damage_type` are eligible to associate.
    """

    def __init__(
        self,
        track_high_thresh: float = 0.45,
        track_low_thresh: float = 0.25,
        iou_match_thresh: float = 0.30,
        max_frame_gap: int = 15,
    ) -> None:
        self.track_high_thresh = track_high_thresh
        self.track_low_thresh = track_low_thresh
        self.iou_match_thresh = iou_match_thresh
        self.max_frame_gap = max_frame_gap
        self._next_track_id = 1
        self.active_tracks: List[TrackState] = []

    def _associate(
        self,
        tracks: List[TrackState],
        detections: List[Dict[str, Any]],
        frame_index: int,
    ) -> Tuple[List[Tuple[int, int]], List[int], List[int]]:
        """Optimal bipartite IoU matching using Hungarian assignment (scipy)."""
        if not tracks or not detections:
            return [], list(range(len(tracks))), list(range(len(detections)))

        n_t, n_d = len(tracks), len(detections)
        cost_matrix = np.ones((n_t, n_d), dtype=np.float64)

        for ti, trk in enumerate(tracks):
            pred_box = trk.predict_bbox(frame_index)
            for di, det in enumerate(detections):
                if trk.damage_type != det["label"]:
                    continue
                iou = compute_bbox_iou(pred_box, det["bbox"])
                if iou >= self.iou_match_thresh:
                    cost_matrix[ti, di] = 1.0 - iou

        row_ind, col_ind = linear_sum_assignment(cost_matrix)
        matches: List[Tuple[int, int]] = []
        matched_t, matched_d = set(), set()

        for r, c in zip(row_ind, col_ind):
            if cost_matrix[r, c] <= (1.0 - self.iou_match_thresh):
                matches.append((int(r), int(c)))
                matched_t.add(int(r))
                matched_d.add(int(c))

        unmatched_tracks = [i for i in range(n_t) if i not in matched_t]
        unmatched_dets = [i for i in range(n_d) if i not in matched_d]
        return matches, unmatched_tracks, unmatched_dets

    def update(
        self,
        frame_index: int,
        detections: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """Associate current frame detections with tracks and return track assignments."""
        # Retire stale tracks outside temporal buffer
        self.active_tracks = [
            t
            for t in self.active_tracks
            if (frame_index - t.last_frame_index) <= self.max_frame_gap
        ]

        high_dets: List[Dict[str, Any]] = []
        low_dets: List[Dict[str, Any]] = []
        for det in detections:
            conf = float(det.get("stage1_confidence", 0.0))
            if conf >= self.track_high_thresh:
                high_dets.append(det)
            elif conf >= self.track_low_thresh:
                low_dets.append(det)

        assignments: List[Dict[str, Any]] = []

        # Stage A: High-confidence association
        matches_a, unmatched_trk_idx, unmatched_high_idx = self._associate(
            self.active_tracks, high_dets, frame_index
        )
        for ti, di in matches_a:
            trk = self.active_tracks[ti]
            det = high_dets[di]
            lap = float(det.get("laplacian_score", 0.0))
            det_id = str(det.get("detection_id", uuid.uuid4()))
            is_best = trk.update(
                bbox_xywh=det["bbox"],
                frame_index=frame_index,
                confidence=float(det["stage1_confidence"]),
                detection_id=det_id,
                laplacian_score=lap,
                roi_image_path=det.get("roi_path"),
            )
            assignments.append(
                {
                    "detection": det,
                    "track": trk,
                    "is_new_track": False,
                    "is_best_in_track": is_best,
                }
            )

        # Stage B: Recover occluded/blurred tracks with low-confidence detections
        remaining_tracks = [self.active_tracks[i] for i in unmatched_trk_idx]
        matches_b, _, _ = self._associate(remaining_tracks, low_dets, frame_index)
        for ti_sub, di in matches_b:
            trk = remaining_tracks[ti_sub]
            det = low_dets[di]
            lap = float(det.get("laplacian_score", 0.0))
            det_id = str(det.get("detection_id", uuid.uuid4()))
            is_best = trk.update(
                bbox_xywh=det["bbox"],
                frame_index=frame_index,
                confidence=float(det["stage1_confidence"]),
                detection_id=det_id,
                laplacian_score=lap,
                roi_image_path=det.get("roi_path"),
            )
            assignments.append(
                {
                    "detection": det,
                    "track": trk,
                    "is_new_track": False,
                    "is_best_in_track": is_best,
                }
            )

        # Spawn new tracks for unmatched high-confidence detections
        for di in unmatched_high_idx:
            det = high_dets[di]
            det_id = str(det.get("detection_id", uuid.uuid4()))
            lap = float(det.get("laplacian_score", 0.0))
            trk = TrackState(
                track_id=self._next_track_id,
                damage_type=det["label"],
                bbox_xywh=[float(v) for v in det["bbox"]],
                last_frame_index=frame_index,
                confidence=float(det["stage1_confidence"]),
                best_detection_id=det_id,
                best_frame_index=frame_index,
                best_laplacian_score=lap,
                best_roi_image_path=det.get("roi_path"),
                detection_ids=[det_id],
            )
            self._next_track_id += 1
            self.active_tracks.append(trk)
            assignments.append(
                {
                    "detection": det,
                    "track": trk,
                    "is_new_track": True,
                    "is_best_in_track": True,
                }
            )

        return assignments


class DeduplicationService:
    """
    Spatial Deduplication Service (Sections 2.3 & 3.2).

    Combines consecutive-frame ByteTrack IoU association with PostGIS ST_DWithin
    (radius = 2.5 m, matching damage_type) to merge multi-frame detections into
    a single physical `road_distresses` entity and retain the sharpest Laplacian ROI.
    """

    def __init__(
        self,
        spatial_radius_m: float = 2.5,
        track_high_thresh: float = 0.45,
        track_low_thresh: float = 0.25,
        iou_match_thresh: float = 0.30,
        max_frame_gap: int = 15,
    ) -> None:
        self.spatial_radius_m = float(spatial_radius_m)
        self.tracker = ByteTrackTracker(
            track_high_thresh=track_high_thresh,
            track_low_thresh=track_low_thresh,
            iou_match_thresh=iou_match_thresh,
            max_frame_gap=max_frame_gap,
        )

    def reset_tracker(self) -> None:
        """Reset multi-frame tracking state when starting a new inspection session."""
        self.tracker = ByteTrackTracker(
            track_high_thresh=self.tracker.track_high_thresh,
            track_low_thresh=self.tracker.track_low_thresh,
            iou_match_thresh=self.tracker.iou_match_thresh,
            max_frame_gap=self.tracker.max_frame_gap,
        )

    def find_nearby_distress(
        self,
        db: "Session",
        latitude: float,
        longitude: float,
        damage_type: str,
        radius_m: Optional[float] = None,
    ) -> Optional["RoadDistress"]:
        """
        Query PostGIS `road_distresses` using ST_DWithin on WGS84 Geography (meters)
        within `radius_m` (default 2.5m) for the same `damage_type`.
        """
        from geoalchemy2.types import Geography
        from sqlalchemy import cast, func
        from backend.models.database import DamageTypeEnum, DistressStatusEnum, RoadDistress

        search_radius = float(radius_m if radius_m is not None else self.spatial_radius_m)
        distress_geog = cast(RoadDistress.geom, Geography(geometry_type="POINT", srid=4326))
        target_geog = cast(
            func.ST_SetSRID(func.ST_MakePoint(longitude, latitude), 4326),
            Geography(geometry_type="POINT", srid=4326),
        )

        damage_enum = DamageTypeEnum(damage_type)
        return (
            db.query(RoadDistress)
            .filter(RoadDistress.damage_type == damage_enum)
            .filter(RoadDistress.status != DistressStatusEnum.REPAIRED)
            .filter(func.ST_DWithin(distress_geog, target_geog, search_radius))
            .order_by(func.ST_Distance(distress_geog, target_geog).asc())
            .first()
        )

    def select_best_roi_for_distress(
        self,
        db: "Session",
        distress_id: Union[str, uuid.UUID],
        laplacian_cache: Optional[Dict[str, float]] = None,
    ) -> Optional[Tuple["FrameDetection", float]]:
        """Return the FrameDetection linked to `distress_id` with highest Laplacian sharpness."""
        from backend.models.database import FrameDetection

        parsed_id = (
            uuid.UUID(str(distress_id))
            if not isinstance(distress_id, uuid.UUID)
            else distress_id
        )
        rows = (
            db.query(FrameDetection)
            .filter(FrameDetection.distress_id == parsed_id)
            .all()
        )
        if not rows:
            return None

        best_row: Optional[FrameDetection] = None
        best_score = -1.0
        for row in rows:
            det_key = str(row.detection_id)
            if laplacian_cache is not None and det_key in laplacian_cache:
                score = float(laplacian_cache[det_key])
            else:
                score = compute_laplacian_score(row.roi_image_path)
            if score > best_score or (
                score == best_score
                and best_row is not None
                and row.stage1_confidence > best_row.stage1_confidence
            ):
                best_score = score
                best_row = row

        return (best_row, best_score) if best_row is not None else None

    def process_frame_detections(
        self,
        db: "Session",
        session_id: Union[str, uuid.UUID],
        frame_index: int,
        detections: List[Dict[str, Any]],
        captured_at: Optional[datetime] = None,
        segment_id: Optional[Union[str, uuid.UUID]] = None,
        laplacian_cache: Optional[Dict[str, float]] = None,
    ) -> List[Dict[str, Any]]:
        """
        Deduplicate a frame's Stage 1 detections against ByteTrack + PostGIS ST_DWithin (2.5m),
        persist `frame_detections` / `road_distresses`, and flag the sharpest representative ROI.
        """
        from geoalchemy2.elements import WKTElement
        from backend.models.database import (
            DamageTypeEnum,
            DistressStatusEnum,
            FrameDetection,
            RoadDistress,
        )

        parsed_session_id = (
            uuid.UUID(str(session_id))
            if not isinstance(session_id, uuid.UUID)
            else session_id
        )
        parsed_segment_id = (
            uuid.UUID(str(segment_id))
            if segment_id is not None and not isinstance(segment_id, uuid.UUID)
            else segment_id
        )
        ts = captured_at or datetime.now(timezone.utc)
        cache = laplacian_cache if laplacian_cache is not None else {}

        # Ensure every detection has a Laplacian score before tracking
        for det in detections:
            if "laplacian_score" not in det and det.get("roi_path"):
                det["laplacian_score"] = compute_laplacian_score(det["roi_path"])
            det.setdefault("laplacian_score", 0.0)
            det.setdefault("detection_id", str(uuid.uuid4()))
            cache[str(det["detection_id"])] = float(det["laplacian_score"])

        track_assignments = self.tracker.update(frame_index=frame_index, detections=detections)
        results: List[Dict[str, Any]] = []

        for item in track_assignments:
            det = item["detection"]
            trk: TrackState = item["track"]
            gps = det.get("gps") or {}
            lat = gps.get("lat")
            lon = gps.get("lon")
            if lat is None or lon is None:
                raise ValueError(
                    "MISSING_OR_INVALID_GPS: Thiếu tọa độ GPS (lat/lon) để lọc trùng không gian."
                )

            lat_f, lon_f = float(lat), float(lon)
            damage_type = det["label"]

            distress_row: Optional[RoadDistress] = None
            is_new_distress = False

            if trk.distress_id is not None:
                distress_row = (
                    db.query(RoadDistress)
                    .filter(RoadDistress.distress_id == trk.distress_id)
                    .first()
                )

            if distress_row is None:
                distress_row = self.find_nearby_distress(
                    db=db,
                    latitude=lat_f,
                    longitude=lon_f,
                    damage_type=damage_type,
                    radius_m=self.spatial_radius_m,
                )

            if distress_row is None:
                is_new_distress = True
                distress_row = RoadDistress(
                    distress_id=uuid.uuid4(),
                    segment_id=parsed_segment_id,
                    damage_type=DamageTypeEnum(damage_type),
                    latitude=lat_f,
                    longitude=lon_f,
                    geom=WKTElement(f"POINT({lon_f} {lat_f})", srid=4326),
                    status=DistressStatusEnum.NEW,
                    first_detected_at=ts,
                    last_updated_at=ts,
                )
                db.add(distress_row)
                db.flush()
            else:
                distress_row.last_updated_at = ts

            trk.distress_id = distress_row.distress_id
            det_uuid = uuid.UUID(str(det["detection_id"]))

            frame_det_row = FrameDetection(
                detection_id=det_uuid,
                session_id=parsed_session_id,
                distress_id=distress_row.distress_id,
                frame_index=frame_index,
                captured_at=ts,
                bbox_xywh=det["bbox"],
                stage1_label=DamageTypeEnum(damage_type),
                stage1_confidence=float(det["stage1_confidence"]),
                camera_tilt_angle=(
                    float(det["camera_tilt_angle"])
                    if det.get("camera_tilt_angle") is not None
                    else None
                ),
                roi_image_path=str(det.get("roi_path") or ""),
                privacy_verified=bool(det.get("privacy_verified", False)),
            )
            db.add(frame_det_row)
            db.flush()

            best_pair = self.select_best_roi_for_distress(
                db=db,
                distress_id=distress_row.distress_id,
                laplacian_cache=cache,
            )
            is_best_roi = (
                best_pair is not None and best_pair[0].detection_id == frame_det_row.detection_id
            )

            results.append(
                {
                    "detection_id": str(frame_det_row.detection_id),
                    "distress_id": str(distress_row.distress_id),
                    "track_id": trk.track_id,
                    "track_hit_count": trk.hit_count,
                    "is_new_distress": is_new_distress,
                    "is_best_roi": is_best_roi,
                    "laplacian_score": float(det["laplacian_score"]),
                    "best_detection_id": (
                        str(best_pair[0].detection_id) if best_pair else str(frame_det_row.detection_id)
                    ),
                    "best_laplacian_score": (
                        float(best_pair[1]) if best_pair else float(det["laplacian_score"])
                    ),
                }
            )

        db.commit()
        return results

    def deduplicate_sequence_offline(
        self,
        frame_batches: List[Tuple[int, List[Dict[str, Any]]]],
    ) -> List[Dict[str, Any]]:
        """
        In-memory deduplication combining ByteTrack + Haversine radius (2.5m)
        for offline experiments (EXP-06) and unit verification without live PostGIS.
        Returns one consolidated physical distress cluster per unique defect with
        the sharpest Laplacian ROI selected.
        """
        clusters: List[Dict[str, Any]] = []
        track_to_cluster: Dict[int, Dict[str, Any]] = {}

        for frame_index, detections in sorted(frame_batches, key=lambda x: x[0]):
            for det in detections:
                det.setdefault("detection_id", str(uuid.uuid4()))
                det.setdefault("laplacian_score", 0.0)

            assignments = self.tracker.update(frame_index=frame_index, detections=detections)
            for item in assignments:
                det = item["detection"]
                trk: TrackState = item["track"]
                gps = det.get("gps") or {}
                lat = gps.get("lat")
                lon = gps.get("lon")
                if lat is None or lon is None:
                    raise ValueError(
                        "MISSING_OR_INVALID_GPS: Thiếu tọa độ GPS (lat/lon) để lọc trùng."
                    )
                lat_f, lon_f = float(lat), float(lon)
                label = det["label"]
                lap = float(det["laplacian_score"])

                cluster = track_to_cluster.get(trk.track_id)
                if cluster is None:
                    best_dist = float("inf")
                    for cand in clusters:
                        if cand["damage_type"] != label:
                            continue
                        d_m = haversine_distance_m(
                            lat_f, lon_f, cand["latitude"], cand["longitude"]
                        )
                        if d_m <= self.spatial_radius_m and d_m < best_dist:
                            best_dist = d_m
                            cluster = cand

                if cluster is None:
                    cluster = {
                        "distress_id": str(uuid.uuid4()),
                        "damage_type": label,
                        "latitude": lat_f,
                        "longitude": lon_f,
                        "best_detection": det,
                        "best_frame_index": frame_index,
                        "best_laplacian_score": lap,
                        "detections": [det],
                        "track_ids": {trk.track_id},
                    }
                    clusters.append(cluster)
                else:
                    cluster["detections"].append(det)
                    cluster["track_ids"].add(trk.track_id)
                    if lap > cluster["best_laplacian_score"]:
                        cluster["best_laplacian_score"] = lap
                        cluster["best_detection"] = det
                        cluster["best_frame_index"] = frame_index

                track_to_cluster[trk.track_id] = cluster

        for c in clusters:
            c["confirming_frames"] = len(c["detections"])
            c["track_ids"] = sorted(c["track_ids"])
        return clusters
