"""Seed sample GIS road segments for QL32 (Quốc lộ 32 - Hà Nội) into PostGIS."""

from __future__ import annotations

import argparse
import sys
import uuid
from pathlib import Path
from typing import Any, Dict, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

QL32_SAMPLE_SEGMENTS: List[Dict[str, Any]] = [
    {
        "route_code": "QL32",
        "km_start": 10.0,
        "km_end": 18.0,
        "managing_unit": "Hạt Quản lý Đường bộ Quốc lộ 32 – Khu vực I (Cầu Diễn – Hoài Đức)",
        "road_surface_type": "ASPHALT",
        "coords_lon_lat": [
            (105.7640, 21.0442),  # Cầu Diễn / Km10
            (105.7405, 21.0508),  # Nhổn
            (105.7215, 21.0568),  # Kim Chung
            (105.6980, 21.0645),  # Trạm Trôi / Km18
        ],
    },
    {
        "route_code": "QL32",
        "km_start": 18.0,
        "km_end": 28.0,
        "managing_unit": "Hạt Quản lý Đường bộ Quốc lộ 32 – Khu vực II (Đan Phượng – Phúc Thọ)",
        "road_surface_type": "ASPHALT",
        "coords_lon_lat": [
            (105.6980, 21.0645),  # Trạm Trôi / Km18
            (105.6675, 21.0812),  # Phùng - Đan Phượng
            (105.6350, 21.0965),  # Ngọc Tảo
            (105.5950, 21.1085),  # Phúc Thọ / Km28
        ],
    },
    {
        "route_code": "QL32",
        "km_start": 28.0,
        "km_end": 42.0,
        "managing_unit": "Hạt Quản lý Đường bộ Quốc lộ 32 – Khu vực III (Phúc Thọ – Sơn Tây)",
        "road_surface_type": "ASPHALT",
        "coords_lon_lat": [
            (105.5950, 21.1085),  # Phúc Thọ / Km28
            (105.5520, 21.1240),  # Đường Lâm
            (105.5050, 21.1390),  # Sơn Tây / Km42
        ],
    },
    {
        "route_code": "QL32",
        "km_start": 42.0,
        "km_end": 45.0,
        "managing_unit": "Đội Duy tu Hạ tầng Giao thông Thị xã Sơn Tây",
        "road_surface_type": "CONCRETE",
        "coords_lon_lat": [
            (105.5050, 21.1390),  # Sơn Tây / Km42
            (105.4850, 21.1445),  # Trung tâm TX Sơn Tây
            (105.4680, 21.1480),  # Km45
        ],
    },
]


def _to_linestring_wkt(coords_lon_lat: List[Tuple[float, float]]) -> str:
    pts = ", ".join(f"{lon:.6f} {lat:.6f}" for lon, lat in coords_lon_lat)
    return f"LINESTRING({pts})"


def seed_ql32_segments(reset: bool = False) -> Dict[str, int]:
    """Initialize database tables if needed and seed QL32 Hanoi road segments."""
    from geoalchemy2.elements import WKTElement

    from backend.models.database import (
        RoadSegment,
        RoadSurfaceTypeEnum,
        SessionLocal,
        init_db,
    )

    init_db()
    db = SessionLocal()
    inserted = 0
    skipped = 0

    try:
        if reset:
            db.query(RoadSegment).filter(RoadSegment.route_code == "QL32").delete(
                synchronize_session=False
            )
            db.commit()

        for seg in QL32_SAMPLE_SEGMENTS:
            existing = (
                db.query(RoadSegment)
                .filter(
                    RoadSegment.route_code == seg["route_code"],
                    RoadSegment.km_start == seg["km_start"],
                    RoadSegment.km_end == seg["km_end"],
                )
                .first()
            )
            if existing is not None:
                skipped += 1
                continue

            row = RoadSegment(
                segment_id=uuid.uuid4(),
                route_code=seg["route_code"],
                km_start=seg["km_start"],
                km_end=seg["km_end"],
                managing_unit=seg["managing_unit"],
                road_surface_type=RoadSurfaceTypeEnum(seg["road_surface_type"]),
                geom=WKTElement(_to_linestring_wkt(seg["coords_lon_lat"]), srid=4326),
            )
            db.add(row)
            inserted += 1

        db.commit()
    finally:
        db.close()

    return {"inserted": inserted, "skipped": skipped, "total_defined": len(QL32_SAMPLE_SEGMENTS)}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Seed sample QL32 (Hanoi) GIS road_segments into PostgreSQL/PostGIS."
    )
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Delete existing QL32 segments before inserting fresh seed rows.",
    )
    args = parser.parse_args()
    summary = seed_ql32_segments(reset=args.reset)
    print(
        f"QL32 GIS seed complete: inserted={summary['inserted']}, "
        f"skipped={summary['skipped']}, defined={summary['total_defined']}"
    )


if __name__ == "__main__":
    main()
