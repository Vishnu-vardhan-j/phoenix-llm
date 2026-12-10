"""Versioned API router."""

from __future__ import annotations

from fastapi import APIRouter

from backend.api.routes import llm, rag, system

api_router = APIRouter(prefix="/api/v1")
api_router.include_router(system.router)
api_router.include_router(llm.router)
api_router.include_router(rag.router)
