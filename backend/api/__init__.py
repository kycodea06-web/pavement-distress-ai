"""FastAPI routers package exporting all core + admin API routers."""

from backend.api.admin import router as admin_router
from backend.api.analyze import router as analyze_router
from backend.api.distresses import router as distresses_router
from backend.api.map import router as map_router
from backend.api.sessions import router as sessions_router

__all__ = [
    "admin_router",
    "analyze_router",
    "distresses_router",
    "map_router",
    "sessions_router",
]
