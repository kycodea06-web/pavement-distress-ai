"""FastAPI application entry point for Pavement Distress AI System."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError

from backend.api import (
    admin_router,
    analyze_router,
    distresses_router,
    map_router,
    sessions_router,
)
from backend.api.analyze import get_stage1_detector
from backend.core.errors import ErrorCode, PavementAPIError
from backend.core.logging import get_structured_logger
from backend.core.storage import PROJECT_ROOT, STORAGE_ROOT, ensure_storage_dirs
from backend.models.database import engine, init_db

logger = get_structured_logger("pavement_distress_ai.api")
FRONTEND_DIR = PROJECT_ROOT / "frontend"


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Prepare static media directories and initialize PostgreSQL/PostGIS tables."""
    ensure_storage_dirs()
    try:
        init_db()
    except Exception as exc:
        logger.warning(f"Database initialization deferred: {type(exc).__name__}")
    yield


app = FastAPI(
    title="Pavement Distress AI System API",
    version="1.0.0",
    description=(
        "FastAPI gateway cho Cascade Pipeline 2 giai đoạn: "
        "Stage 1 YOLOv8n Edge Detection + IPM + Stage 2 DeepLabV3+ Segmentation & RAMS/PMS."
    ),
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

ensure_storage_dirs()
app.mount("/static", StaticFiles(directory=str(STORAGE_ROOT)), name="static")
if (FRONTEND_DIR / "js").is_dir():
    app.mount("/js", StaticFiles(directory=str(FRONTEND_DIR / "js")), name="frontend-js")

app.include_router(sessions_router)
app.include_router(analyze_router)
app.include_router(distresses_router)
app.include_router(map_router)
app.include_router(admin_router)


@app.exception_handler(PavementAPIError)
async def pavement_api_error_handler(_request: Request, exc: PavementAPIError):
    return JSONResponse(status_code=exc.status_code, content=exc.to_dict())


@app.exception_handler(RequestValidationError)
async def validation_error_handler(_request: Request, exc: RequestValidationError):
    return JSONResponse(
        status_code=422,
        content={
            "error_code": ErrorCode.VALIDATION_ERROR.value,
            "message": "Dữ liệu đầu vào không hợp lệ.",
            "details": {"errors": exc.errors()},
        },
    )


@app.exception_handler(SQLAlchemyError)
async def database_error_handler(_request: Request, _exc: SQLAlchemyError):
    return JSONResponse(
        status_code=500,
        content={
            "error_code": ErrorCode.DATABASE_FAILURE.value,
            "message": "Lỗi truy vấn cơ sở dữ liệu PostgreSQL/PostGIS.",
        },
    )


@app.exception_handler(Exception)
async def unhandled_error_handler(_request: Request, _exc: Exception):
    return JSONResponse(
        status_code=500,
        content={
            "error_code": ErrorCode.MODEL_INFERENCE_FAILURE.value,
            "message": "Lỗi hệ thống nội bộ khi xử lý yêu cầu.",
        },
    )


@app.get("/", include_in_schema=False)
def serve_dashboard():
    """Serve the Web GIS Dashboard when frontend/index.html is present."""
    index_file = FRONTEND_DIR / "index.html"
    if index_file.is_file():
        return FileResponse(str(index_file))
    return {"message": "Pavement Distress AI API is running. Visit /docs for Swagger UI."}


@app.get("/admin", include_in_schema=False)
def serve_admin():
    """Serve the /admin configuration and telemetry UI."""
    admin_file = FRONTEND_DIR / "admin.html"
    if admin_file.is_file():
        return FileResponse(str(admin_file))
    return JSONResponse(status_code=404, content={"error_code": "NOT_FOUND", "message": "Admin UI not found."})


@app.get("/health")
def health_check():
    """Verify API readiness, Stage 1 model metadata, and PostgreSQL/PostGIS connectivity."""
    db_status = "unknown"
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        db_status = "connected"
    except Exception as exc:
        db_status = f"unavailable: {type(exc).__name__}"

    try:
        det = get_stage1_detector()
        model_info = {
            "model": det.model_card["model_name"],
            "version": det.model_card["version"],
            "weights_file": det.weights_path.name,
            "thresholds": {"tau_det": det.conf_thres, "iou_nms": det.iou_thres},
        }
    except Exception as exc:
        model_info = {"error": f"unavailable: {type(exc).__name__}"}

    return {
        "status": "healthy",
        "database": db_status,
        "static_mount": "/static",
        "stage1_model": model_info,
    }
