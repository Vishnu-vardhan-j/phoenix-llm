"""Health, model registry and evaluation report endpoints."""

from __future__ import annotations

from typing import Annotated, Any

import yaml
from fastapi import APIRouter, Depends

from backend.api.deps import get_llm_service
from backend.core.config import Settings, get_settings
from backend.core.security import verify_internal_token
from backend.services.llm_service import LLMService

router = APIRouter(tags=["system"])
Auth = Annotated[str, Depends(verify_internal_token)]


@router.get("/health")
def health(settings: Settings = Depends(get_settings)) -> dict[str, Any]:
    return {
        "status": "ok",
        "environment": settings.environment,
        "model_type": "base+RAG (no fine-tuned weights)",
    }


@router.get("/models")
def list_models(
    _auth: Auth,
    settings: Settings = Depends(get_settings),
) -> dict[str, Any]:
    data = yaml.safe_load((settings.repo_root / settings.model_registry_path).read_text(encoding="utf-8"))
    return {"registry_version": data.get("registry_version"), "models": data.get("models", [])}


@router.get("/models/{model_id}/status")
def model_status(
    model_id: str,
    _auth: Auth,
    settings: Settings = Depends(get_settings),
) -> dict[str, Any]:
    data = yaml.safe_load((settings.repo_root / settings.model_registry_path).read_text(encoding="utf-8"))
    for model in data.get("models", []):
        if model.get("id") == model_id:
            return model
    return {"id": model_id, "status": "not_registered"}


@router.get("/evaluation/reports")
def evaluation_reports(
    _auth: Auth,
    settings: Settings = Depends(get_settings),
    _service: LLMService = Depends(get_llm_service),
) -> dict[str, Any]:
    directory = settings.repo_root / "evaluation" / "reports"
    files = sorted(path.name for path in directory.glob("*.json")) if directory.is_dir() else []
    return {
        "reports": files,
        "note": "No evaluation report has been generated; no accuracy claims are made.",
    }
