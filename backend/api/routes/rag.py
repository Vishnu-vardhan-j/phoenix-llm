"""Retrieval endpoints. Retrieval-only queries return evidence without generation."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends

from backend.api.deps import get_rag_service
from backend.core.security import verify_internal_token
from backend.schemas.rag import DocumentIngestRequest, RAGQueryRequest, RAGQueryResponse
from backend.services.rag_service import RAGService

router = APIRouter(prefix="/rag", tags=["rag"])
Auth = Annotated[str, Depends(verify_internal_token)]


@router.post("/query", response_model=RAGQueryResponse)
def query(
    request: RAGQueryRequest,
    _auth: Auth,
    service: RAGService = Depends(get_rag_service),
) -> RAGQueryResponse:
    results = service.retrieve(request.question, top_k=request.top_k, language=request.language)
    note = None
    if not results:
        note = "No verified documents are indexed. No answer was generated from this query."
    return RAGQueryResponse(results=results, note=note)


@router.post("/documents")
def add_document(
    request: DocumentIngestRequest,
    _auth: Auth,
    service: RAGService = Depends(get_rag_service),
) -> dict:
    count = service.ingest_document(request)
    return {"doc_id": request.doc_id, "chunks_indexed": count}
