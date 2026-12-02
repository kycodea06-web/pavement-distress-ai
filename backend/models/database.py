"""SQLAlchemy + GeoAlchemy2 PostGIS models for Pavement Distress AI (Section 1.5)."""

from __future__ import annotations

import enum
import os
import uuid
from typing import Generator

from geoalchemy2 import Geometry
from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Double,
    Enum as SAEnum,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    create_engine,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.orm import DeclarativeBase, Session, relationship, sessionmaker


DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "postgresql+psycopg2://pavement_user:pavement_pass@localhost:5432/pavement_distress",
)

engine = create_engine(DATABASE_URL, pool_pre_ping=True, future=True)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine, future=True)


class Base(DeclarativeBase):
    """Base declarative class for all PostgreSQL/PostGIS ORM models."""


class RoadSurfaceTypeEnum(str, enum.Enum):
    """Pavement surface material types."""

    ASPHALT = "ASPHALT"
    CONCRETE = "CONCRETE"


class DamageTypeEnum(str, enum.Enum):
    """Standard 4-class pavement distress taxonomy (RDD2022)."""

    D00 = "D00"  # Longitudinal Crack
    D10 = "D10"  # Transverse Crack
    D20 = "D20"  # Alligator / Crocodile Crack
    D40 = "D40"  # Pothole


class DistressStatusEnum(str, enum.Enum):
    """Lifecycle states of a physical road distress in RAMS/PMS."""

    NEW = "NEW"
    MONITORING = "MONITORING"
    SCHEDULED = "SCHEDULED"
    REPAIRED = "REPAIRED"


class RiskLevelEnum(str, enum.Enum):
    """Deterministic risk assessment levels."""

    LOW = "LOW"
    CONDITIONAL = "CONDITIONAL"
    HIGH = "HIGH"
    UNKNOWN = "UNKNOWN"


class RecommendedActionEnum(str, enum.Enum):
    """Maintenance actions emitted by the Rule Engine."""

    MONITOR = "MONITOR"
    SCHEDULE_REPAIR = "SCHEDULE_REPAIR"
    EMERGENCY_REPAIR = "EMERGENCY_REPAIR"
    MANUAL_REVIEW = "MANUAL_REVIEW"


class SourceDatasetEnum(str, enum.Enum):
    """Benchmark and field evaluation data sources."""

    RDD2022 = "RDD2022"
    UAV_SEG_2025 = "UAV_SEG_2025"
    VN_FIELD_SAMPLE = "VN_FIELD_SAMPLE"


class NoiseConditionEnum(str, enum.Enum):
    """Environmental noise conditions for robustness testing."""

    CLEAN = "CLEAN"
    SHADOW = "SHADOW"
    WET_ROAD = "WET_ROAD"
    MANHOLE = "MANHOLE"
    MOTION_BLUR = "MOTION_BLUR"


def _pg_enum(enum_cls: type[enum.Enum], pg_name: str) -> SAEnum:
    """Create a named PostgreSQL ENUM bound to Base.metadata so shared enums emit once."""
    return SAEnum(
        enum_cls,
        name=pg_name,
        metadata=Base.metadata,
        values_callable=lambda members: [m.value for m in members],
    )


ROAD_SURFACE_TYPE_PG_ENUM = _pg_enum(RoadSurfaceTypeEnum, "road_surface_type_enum")
DAMAGE_TYPE_PG_ENUM = _pg_enum(DamageTypeEnum, "damage_type_enum")
DISTRESS_STATUS_PG_ENUM = _pg_enum(DistressStatusEnum, "distress_status_enum")
RISK_LEVEL_PG_ENUM = _pg_enum(RiskLevelEnum, "risk_level_enum")
RECOMMENDED_ACTION_PG_ENUM = _pg_enum(RecommendedActionEnum, "recommended_action_enum")
SOURCE_DATASET_PG_ENUM = _pg_enum(SourceDatasetEnum, "source_dataset_enum")
NOISE_CONDITION_PG_ENUM = _pg_enum(NoiseConditionEnum, "noise_condition_enum")


class RoadSegment(Base):
    """Table 1: road_segments — GIS road network inventory and RAMS managing units."""

    __tablename__ = "road_segments"

    segment_id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    route_code = Column(String(64), nullable=False, index=True)
    km_start = Column(Float, nullable=False)
    km_end = Column(Float, nullable=False)
    managing_unit = Column(Text, nullable=True)
    road_surface_type = Column(
        ROAD_SURFACE_TYPE_PG_ENUM,
        nullable=False,
        default=RoadSurfaceTypeEnum.ASPHALT,
    )
    geom = Column(
        Geometry(geometry_type="LINESTRING", srid=4326, spatial_index=True),
        nullable=False,
    )

    distresses = relationship("RoadDistress", back_populates="segment")


class InspectionSession(Base):
    """Table 2: inspection_sessions — Field capture runs and IPM camera calibration."""

    __tablename__ = "inspection_sessions"

    session_id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    device_info = Column(Text, nullable=False)
    fps = Column(Integer, nullable=False, default=60)
    ipm_matrix = Column(JSONB, nullable=True)
    pixel_to_mm_scale = Column(Float, nullable=True)
    started_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now())
    ended_at = Column(DateTime(timezone=True), nullable=True)

    frame_detections = relationship(
        "FrameDetection",
        back_populates="session",
        cascade="all, delete-orphan",
    )


class RoadDistress(Base):
    """Table 3: road_distresses — Deduplicated physical distress entities linked to PMS."""

    __tablename__ = "road_distresses"

    distress_id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    segment_id = Column(
        UUID(as_uuid=True),
        ForeignKey("road_segments.segment_id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    damage_type = Column(DAMAGE_TYPE_PG_ENUM, nullable=False, index=True)
    latitude = Column(Double, nullable=False)
    longitude = Column(Double, nullable=False)
    geom = Column(
        Geometry(geometry_type="POINT", srid=4326, spatial_index=True),
        nullable=False,
    )
    chainage_km = Column(Float, nullable=True)
    status = Column(
        DISTRESS_STATUS_PG_ENUM,
        nullable=False,
        default=DistressStatusEnum.NEW,
        index=True,
    )
    first_detected_at = Column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )
    last_updated_at = Column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
        onupdate=func.now(),
    )

    segment = relationship("RoadSegment", back_populates="distresses")
    frame_detections = relationship("FrameDetection", back_populates="distress")
    measurements = relationship(
        "SegmentationMeasurement",
        back_populates="distress",
        cascade="all, delete-orphan",
    )
    risk_assessments = relationship(
        "RiskAssessment",
        back_populates="distress",
        cascade="all, delete-orphan",
    )


class FrameDetection(Base):
    """Table 4: frame_detections — Raw Stage 1 edge detections before deduplication."""

    __tablename__ = "frame_detections"

    detection_id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    session_id = Column(
        UUID(as_uuid=True),
        ForeignKey("inspection_sessions.session_id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    distress_id = Column(
        UUID(as_uuid=True),
        ForeignKey("road_distresses.distress_id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    frame_index = Column(Integer, nullable=False)
    captured_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now())
    bbox_xywh = Column(JSONB, nullable=False)
    stage1_label = Column(DAMAGE_TYPE_PG_ENUM, nullable=False)
    stage1_confidence = Column(Float, nullable=False)
    camera_tilt_angle = Column(Float, nullable=True)
    roi_image_path = Column(Text, nullable=False)
    privacy_verified = Column(Boolean, nullable=False, default=False)

    session = relationship("InspectionSession", back_populates="frame_detections")
    distress = relationship("RoadDistress", back_populates="frame_detections")
    measurements = relationship("SegmentationMeasurement", back_populates="detection")


class SegmentationMeasurement(Base):
    """Table 5: segmentation_measurements — IPM top-down outputs, Stage 2 masks & geometry."""

    __tablename__ = "segmentation_measurements"

    measurement_id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    distress_id = Column(
        UUID(as_uuid=True),
        ForeignKey("road_distresses.distress_id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    detection_id = Column(
        UUID(as_uuid=True),
        ForeignKey("frame_detections.detection_id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    ipm_image_path = Column(Text, nullable=False)
    mask_image_path = Column(Text, nullable=False)
    mask_pixel_count = Column(Integer, nullable=False)
    length_m = Column(Float, nullable=False, default=0.0)
    width_mm = Column(Float, nullable=False, default=0.0)
    area_m2 = Column(Float, nullable=False, default=0.0)
    stage2_confidence = Column(Float, nullable=False)
    model_version = Column(String(128), nullable=False)
    measured_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now())

    distress = relationship("RoadDistress", back_populates="measurements")
    detection = relationship("FrameDetection", back_populates="measurements")
    risk_assessments = relationship("RiskAssessment", back_populates="measurement")


class RiskAssessment(Base):
    """Table 6: risk_assessments — Deterministic Rule Engine decisions and PMS evidence."""

    __tablename__ = "risk_assessments"

    assessment_id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    distress_id = Column(
        UUID(as_uuid=True),
        ForeignKey("road_distresses.distress_id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    measurement_id = Column(
        UUID(as_uuid=True),
        ForeignKey("segmentation_measurements.measurement_id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    risk_level = Column(RISK_LEVEL_PG_ENUM, nullable=False, index=True)
    triggered_rule = Column(Text, nullable=False)
    recommended_action = Column(RECOMMENDED_ACTION_PG_ENUM, nullable=False)
    is_flagged_noise = Column(Boolean, nullable=False, default=False)
    verified_by = Column(String(128), nullable=False, default="SYSTEM_RULE_ENGINE")
    assessed_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now())

    distress = relationship("RoadDistress", back_populates="risk_assessments")
    measurement = relationship("SegmentationMeasurement", back_populates="risk_assessments")


class TestQuery(Base):
    """Table 7: test_queries — Frozen benchmark & Vietnamese field robustness test samples."""

    __tablename__ = "test_queries"

    query_id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    source_dataset = Column(SOURCE_DATASET_PG_ENUM, nullable=False, index=True)
    noise_condition = Column(
        NOISE_CONDITION_PG_ENUM,
        nullable=False,
        default=NoiseConditionEnum.CLEAN,
    )
    image_path = Column(Text, nullable=False)
    gt_damage_type = Column(DAMAGE_TYPE_PG_ENUM, nullable=True)
    gt_mask_path = Column(Text, nullable=True)
    gt_dimension_json = Column(JSONB, nullable=True)


def get_db() -> Generator[Session, None, None]:
    """Yield a transactional SQLAlchemy session for FastAPI dependency injection."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def init_db() -> None:
    """Ensure PostGIS extension is enabled and create all database tables."""
    with engine.begin() as conn:
        conn.execute(text("CREATE EXTENSION IF NOT EXISTS postgis"))
    Base.metadata.create_all(bind=engine)
