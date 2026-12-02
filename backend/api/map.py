"""GIS Map GeoJSON export router: GET /api/v1/map/geojson and /api/v1/map/segments."""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, Query
from sqlalchemy import func
from sqlalchemy.orm import Session

from backend.api.helpers import bundle_to_list_item, query_distress_records
from backend.core.errors import ErrorCode, PavementAPIError
from backend.models.database import RoadSegment, get_db

router = APIRouter(prefix="/api/v1/map", tags=["GIS Map"])


@router.get("/geojson")
def get_map_geojson(
    route_code: Optional[str] = Query(default=None),
    damage_type: Optional[str] = Query(default=None),
    risk_level: Optional[str] = Query(default=None),
    status: Optional[str] = Query(default=None),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Export physical distress locations and PMS attributes as RFC 7946 GeoJSON."""
    try:
        bundles = query_distress_records(
            db,
            route_code=route_code,
            damage_type=damage_type,
            risk_level=risk_level,
            status=status,
        )
    except ValueError as exc:
        raise PavementAPIError(
            ErrorCode.VALIDATION_ERROR,
            f"Tham số lọc GeoJSON không hợp lệ: {exc}",
        ) from exc

    features: List[Dict[str, Any]] = []
    for b in bundles:
        item = bundle_to_list_item(b)
        features.append(
            {
                "type": "Feature",
                "id": str(item.distress_id),
                "geometry": {
                    "type": "Point",
                    "coordinates": [item.longitude, item.latitude],
                },
                "properties": {
                    "distress_id": str(item.distress_id),
                    "damage_type": item.damage_type,
                    "status": item.status,
                    "route_code": item.route_code,
                    "chainage_km": item.chainage_km,
                    "managing_unit": item.managing_unit,
                    "road_surface_type": item.road_surface_type,
                    "risk_level": item.risk_level,
                    "recommended_action": item.recommended_action,
                    "length_m": item.length_m,
                    "width_mm": item.width_mm,
                    "area_m2": item.area_m2,
                    "roi_image_url": item.roi_image_url,
                    "ipm_image_url": item.ipm_image_url,
                    "mask_image_url": item.mask_image_url,
                    "first_detected_at": item.first_detected_at.isoformat(),
                    "last_updated_at": item.last_updated_at.isoformat(),
                },
            }
        )

    return {
        "type": "FeatureCollection",
        "count": len(features),
        "features": features,
    }


@router.get("/segments")
def get_road_segments_geojson(
    route_code: Optional[str] = Query(default=None),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Export GIS road_segments LineStrings as GeoJSON for Leaflet route overlay."""
    query = db.query(
        RoadSegment.segment_id,
        RoadSegment.route_code,
        RoadSegment.km_start,
        RoadSegment.km_end,
        RoadSegment.managing_unit,
        RoadSegment.road_surface_type,
        func.ST_AsGeoJSON(RoadSegment.geom).label("geom_json"),
    )
    if route_code:
        query = query.filter(RoadSegment.route_code == route_code)

    rows = query.order_by(RoadSegment.route_code.asc(), RoadSegment.km_start.asc()).all()
    features: List[Dict[str, Any]] = []
    total_length_km = 0.0

    for row in rows:
        geom_obj = json.loads(row.geom_json) if row.geom_json else None
        seg_len = max(0.0, float(row.km_end) - float(row.km_start))
        total_length_km += seg_len
        surface = (
            row.road_surface_type.value
            if hasattr(row.road_surface_type, "value")
            else str(row.road_surface_type)
        )
        features.append(
            {
                "type": "Feature",
                "id": str(row.segment_id),
                "geometry": geom_obj,
                "properties": {
                    "segment_id": str(row.segment_id),
                    "route_code": row.route_code,
                    "km_start": row.km_start,
                    "km_end": row.km_end,
                    "length_km": round(seg_len, 2),
                    "managing_unit": row.managing_unit,
                    "road_surface_type": surface,
                },
            }
        )

    return {
        "type": "FeatureCollection",
        "count": len(features),
        "total_length_km": round(total_length_km, 2),
        "features": features,
    }
