"""Request/response DTOs for RAG endpoints."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, HttpUrl


class RAGQueryRequest(BaseModel):
    question: str = Field(min_length=1, max_length=8000)
    top_k: int = Field(default=6, ge=1, le=20)
    language: Literal["en", "ta"] = "en"


class DocumentIngestRequest(BaseModel):
    doc_id: str = Field(min_length=1, max_length=200)
    title: str = Field(min_length=1, max_length=300)
    url: HttpUrl
    version: str = Field(min_length=1, max_length=100)
    source_type: str = Field(min_length=1, max_length=100)
    language: Literal["en", "ta"] = "en"
    last_verified: str = Field(min_length=8, max_length=40)
    content: str = Field(min_length=1, max_length=200000)


class RetrievedChunk(BaseModel):
    doc_id: str
    title: str
    url: str
    quote: str
    score: float
    version: str
    last_verified: str


class RAGQueryResponse(BaseModel):
    results: list[RetrievedChunk]
    note: str | None = None
