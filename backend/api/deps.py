"""Service dependency wiring (overridable in tests)."""

from __future__ import annotations

from fastapi import Depends

from backend.core.config import Settings, get_settings
from backend.services.llm_service import LLMService
from backend.services.rag_service import RAGService


def get_rag_service(settings: Settings = Depends(get_settings)) -> RAGService:
    return RAGService(settings)


def get_llm_service(
    settings: Settings = Depends(get_settings),
    rag: RAGService = Depends(get_rag_service),
) -> LLMService:
    return LLMService(settings, rag)
