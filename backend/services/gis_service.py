"""GIS Mapping Service: Snap GPS coordinates onto road_segments & compute Km chainage."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, Dict, Iterable, List, Optional, Tuple

from backend.services.deduplication_service import haversine_distance_m

if TYPE_CHECKING:
    from sqlalchemy.orm import Session


class GISMappingService:
    """
    Maps GPS (lat, lon) onto PostGIS `road_segments` to resolve route_code,
    chainage_km (Cột Km), and managing_unit (Sections 1.5, 3.2 & Question D).
    """

    def __init__(self, max_snap_distance_m: float = 500.0) -> None:
        self.max_snap_distance_m = float(max_snap_distance_m)

    def map_point_to_segment(
        self,
        db: "Session",
        latitude: float,
        longitude: float,
        max_snap_distance_m: Optional[float] = None,
    ) -> Optional[Dict[str, Any]]:
        """
        Query PostGIS `road_segments` using ST_DWithin + ST_LineLocatePoint to find the
        nearest road segment and interpolate exact chainage_km (Cột Km).
        """
        from geoalchemy2.types import Geography
        from sqlalchemy import cast, func
        from backend.models.database import RoadSegment

        snap_radius = float(
            max_snap_distance_m if max_snap_distance_m is not None else self.max_snap_distance_m
        )
        point_geom = func.ST_SetSRID(func.ST_MakePoint(float(longitude), float(latitude)), 4326)
        point_geog = cast(point_geom, Geography(geometry_type="POINT", srid=4326))
        seg_geog = cast(RoadSegment.geom, Geography(geometry_type="LINESTRING", srid=4326))

        dist_expr = func.ST_Distance(seg_geog, point_geog).label("distance_m")
        fraction_expr = func.ST_LineLocatePoint(RoadSegment.geom, point_geom).label("fraction")

        row = (
            db.query(RoadSegment, dist_expr, fraction_expr)
            .filter(func.ST_DWithin(seg_geog, point_geog, snap_radius))
            .order_by(dist_expr.asc())
            .first()
        )
        if row is None:
            return None

        segment, distance_m, fraction = row
        frac = max(0.0, min(1.0, float(fraction or 0.0)))
        chainage_km = float(segment.km_start) + frac * (
            float(segment.km_end) - float(segment.km_start)
        )

        return {
            "segment_id": segment.segment_id,
            "route_code": segment.route_code,
            "chainage_km": round(chainage_km, 4),
            "managing_unit": segment.managing_unit,
            "road_surface_type": (
                segment.road_surface_type.value
                if hasattr(segment.road_surface_type, "value")
                else str(segment.road_surface_type)
            ),
            "distance_to_route_m": round(float(distance_m or 0.0), 2),
        }

    @staticmethod
    def _project_point_to_polyline_fraction(
        lat: float,
        lon: float,
        coords_lon_lat: List[Tuple[float, float]],
    ) -> Tuple[float, float]:
        """
        Pure-Python polyline projection returning (fraction in [0, 1], min_distance_m)
        for offline GIS chainage unit testing without live PostGIS.
        """
        if len(coords_lon_lat) < 2:
            if not coords_lon_lat:
                return 0.0, float("inf")
            lon0, lat0 = coords_lon_lat[0]
            return 0.0, haversine_distance_m(lat, lon, lat0, lon0)

        cos_lat = math.cos(math.radians(lat))
        seg_lengths: List[float] = []
        for (lon1, lat1), (lon2, lat2) in zip(coords_lon_lat[:-1], coords_lon_lat[1:]):
            seg_lengths.append(haversine_distance_m(lat1, lon1, lat2, lon2))

        total_len = sum(seg_lengths)
        if total_len <= 1e-6:
            lon0, lat0 = coords_lon_lat[0]
            return 0.0, haversine_distance_m(lat, lon, lat0, lon0)

        best_dist = float("inf")
        best_cum_len = 0.0
        cum_len = 0.0

        for idx, ((lon1, lat1), (lon2, lat2)) in enumerate(
            zip(coords_lon_lat[:-1], coords_lon_lat[1:])
        ):
            # Local equirectangular tangent plane around point (lat, lon)
            dx = (lon2 - lon1) * cos_lat
            dy = lat2 - lat1
            denom = dx * dx + dy * dy
            if denom <= 1e-18:
                t = 0.0
            else:
                px = (lon - lon1) * cos_lat
                py = lat - lat1
                t = max(0.0, min(1.0, (px * dx + py * dy) / denom))

            proj_lon = lon1 + t * (lon2 - lon1)
            proj_lat = lat1 + t * (lat2 - lat1)
            d_m = haversine_distance_m(lat, lon, proj_lat, proj_lon)

            if d_m < best_dist:
                best_dist = d_m
                best_cum_len = cum_len + t * seg_lengths[idx]

            cum_len += seg_lengths[idx]

        return best_cum_len / total_len, best_dist

    def map_point_offline(
        self,
        latitude: float,
        longitude: float,
        segments: Iterable[Dict[str, Any]],
        max_snap_distance_m: Optional[float] = None,
    ) -> Optional[Dict[str, Any]]:
        """Offline polyline snapping and chainage_km interpolation for unit tests."""
        snap_radius = float(
            max_snap_distance_m if max_snap_distance_m is not None else self.max_snap_distance_m
        )
        best_result: Optional[Dict[str, Any]] = None
        best_dist = float("inf")

        for seg in segments:
            coords = [(float(c[0]), float(c[1])) for c in seg["coords_lon_lat"]]
            frac, dist_m = self._project_point_to_polyline_fraction(
                latitude, longitude, coords
            )
            if dist_m <= snap_radius and dist_m < best_dist:
                best_dist = dist_m
                km_start = float(seg["km_start"])
                km_end = float(seg["km_end"])
                chainage_km = km_start + frac * (km_end - km_start)
                best_result = {
                    "segment_id": seg.get("segment_id"),
                    "route_code": seg["route_code"],
                    "chainage_km": round(chainage_km, 4),
                    "managing_unit": seg.get("managing_unit"),
                    "road_surface_type": seg.get("road_surface_type", "ASPHALT"),
                    "distance_to_route_m": round(dist_m, 2),
                }
        return best_result


GISService = GISMappingService
