"""Request/response DTOs for LLM endpoints."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

Task = Literal[
    "medical_qa",
    "report_explanation",
    "summarization",
    "structured_extraction",
    "conversation",
    "evidence_grounded_qa",
]


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=8000)
    task: Task = "medical_qa"
    language: Literal["en", "ta"] = "en"
    max_tokens: int = Field(default=512, ge=1, le=1024)
    use_rag: bool = True
    top_k: int = Field(default=6, ge=1, le=20)


class SummarizeRequest(BaseModel):
    document: str = Field(min_length=1, max_length=20000)
    language: Literal["en", "ta"] = "en"
    max_tokens: int = Field(default=512, ge=1, le=1024)


class LabValue(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    value: str = Field(min_length=1, max_length=200)
    unit: str | None = None
    reference_range: str | None = None


class ReportExplanationRequest(BaseModel):
    values: list[LabValue] = Field(min_length=1, max_length=100)
    language: Literal["en", "ta"] = "en"
    max_tokens: int = Field(default=512, ge=1, le=1024)


class StructuredExtractionRequest(BaseModel):
    text: str = Field(min_length=1, max_length=12000)
    schema_hint: str | None = Field(default=None, max_length=4000)
    language: Literal["en", "ta"] = "en"
    max_tokens: int = Field(default=512, ge=1, le=1024)
