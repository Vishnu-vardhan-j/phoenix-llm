"""Typed response envelope for every PHOENIX LLM answer."""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, Field


class Uncertainty(str, Enum):
    LOW = "low"
    MODERATE = "moderate"
    HIGH = "high"
    INSUFFICIENT_SOURCES = "insufficient_sources"


class SourceRef(BaseModel):
    id: str
    title: str
    url: str
    version: str
    last_verified: str


class EvidenceItem(BaseModel):
    claim: str
    source_id: str
    quote: str


class ModelInfo(BaseModel):
    id: str
    type: str = Field(description="base+RAG | sft | mock; never claim training that did not happen")
    version: str


class LLMResponse(BaseModel):
    answer: str
    evidence: list[EvidenceItem] = Field(default_factory=list)
    sources: list[SourceRef] = Field(default_factory=list)
    uncertainty: Uncertainty
    limitations: list[str] = Field(default_factory=list)
    recommended_follow_up: str
    model: ModelInfo
    safety_flags: list[str] = Field(default_factory=list)
    language: str = "en"

    def to_public_dict(self) -> dict:
        """Serialize without internal flags that should not reach clients."""
        return self.model_dump(mode="json", exclude={"safety_flags"})
