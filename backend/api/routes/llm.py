"""LLM capability endpoints."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends

from backend.api.deps import get_llm_service
from backend.core.security import verify_internal_token
from backend.schemas.llm import (
    ChatRequest,
    ReportExplanationRequest,
    StructuredExtractionRequest,
    SummarizeRequest,
)
from backend.services.llm_service import LLMService
from inference.response_envelope import LLMResponse

router = APIRouter(prefix="/llm", tags=["llm"])
Auth = Annotated[str, Depends(verify_internal_token)]


@router.post("/chat", response_model=LLMResponse)
def chat(
    request: ChatRequest,
    _auth: Auth,
    service: LLMService = Depends(get_llm_service),
) -> LLMResponse:
    return service.chat(request)


@router.post("/generate", response_model=LLMResponse)
def generate(
    request: ChatRequest,
    _auth: Auth,
    service: LLMService = Depends(get_llm_service),
) -> LLMResponse:
    request.use_rag = False
    return service.chat(request)


@router.post("/medical-qa", response_model=LLMResponse)
def medical_qa(
    request: ChatRequest,
    _auth: Auth,
    service: LLMService = Depends(get_llm_service),
) -> LLMResponse:
    request.task = "medical_qa"
    return service.chat(request)


@router.post("/summarize", response_model=LLMResponse)
def summarize(
    request: SummarizeRequest,
    _auth: Auth,
    service: LLMService = Depends(get_llm_service),
) -> LLMResponse:
    return service.summarize(request)


@router.post("/report-explanation", response_model=LLMResponse)
def report_explanation(
    request: ReportExplanationRequest,
    _auth: Auth,
    service: LLMService = Depends(get_llm_service),
) -> LLMResponse:
    return service.report_explanation(request)


@router.post("/structured-extraction", response_model=LLMResponse)
def structured_extraction(
    request: StructuredExtractionRequest,
    _auth: Auth,
    service: LLMService = Depends(get_llm_service),
) -> LLMResponse:
    return service.structured_extraction(request)
