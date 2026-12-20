"""Versioned public API (/api/v1)."""

from fastapi import APIRouter

from app.api.v1 import meta, query

router = APIRouter()
router.include_router(query.router)
router.include_router(meta.router)
