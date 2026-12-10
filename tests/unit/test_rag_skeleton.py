from __future__ import annotations

import pytest

from inference.engine import MockEngine
from inference.prompts import build_messages
from inference.response_envelope import LLMResponse, ModelInfo, Uncertainty
from rag.chunking import chunk_text
from rag.document_registry import DocumentRegistry
from rag.retrieval import FAISSRetriever


def test_chunking_preserves_all_text() -> None:
    text = "First paragraph with details.\n\nSecond paragraph with more details.\n\nThird."
    chunks = chunk_text(text, target_chars=40, overlap_chars=10)
    assert chunks
    assert "First" in chunks[0].text
    assert "Third" in chunks[-1].text
    with pytest.raises(ValueError):
        chunk_text(text, target_chars=10, overlap_chars=10)


def test_document_registry_roundtrip(tmp_path) -> None:
    registry = DocumentRegistry(tmp_path / "docs.sqlite3")
    registry.add(
        doc_id="medlineplus-hemoglobin",
        title="Hemoglobin",
        url="https://medlineplus.gov/",
        version="v1",
        source_type="public_health",
        language="en",
        last_verified="2026-12-10",
        content="Hemoglobin carries oxygen.",
    )
    document = registry.get("medlineplus-hemoglobin")
    assert document is not None
    assert document["title"] == "Hemoglobin"
    assert document["last_verified"] == "2026-12-10"
    assert registry.get("missing") is None


def test_faiss_retriever_returns_scored_metadata() -> None:
    retriever = FAISSRetriever(dimension=3)
    retriever.add(
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        [
            {"doc_id": "a", "vector": [1.0, 0.0, 0.0]},
            {"doc_id": "b", "vector": [0.0, 1.0, 0.0]},
        ],
    )
    results = retriever.search([1.0, 0.0, 0.0], top_k=2)
    assert results[0]["doc_id"] == "a"
    assert results[0]["score"] == pytest.approx(1.0, abs=1e-5)


def test_response_envelope_requires_follow_up_and_model() -> None:
    response = LLMResponse(
        answer="Educational answer.",
        uncertainty=Uncertainty.MODERATE,
        limitations=["Limited context"],
        recommended_follow_up="Consult a qualified healthcare professional.",
        model=ModelInfo(id="qwen3.5-4b-q4", type="base+RAG", version="v0.1.0"),
    )
    public = response.to_public_dict()
    assert public["model"]["type"] == "base+RAG"
    assert "safety_flags" not in public


def test_prompt_contains_safety_rules_and_citation_instruction() -> None:
    messages = build_messages(
        "medical_qa", "What is hemoglobin?", [{"source_id": "S1", "quote": "It carries oxygen."}]
    )
    system = messages[0]["content"]
    assert "not a doctor" in system
    assert "never prescribe" in system.lower()
    assert "[S1]" in messages[1]["content"]


def test_mock_engine_is_explicitly_not_a_model() -> None:
    output = MockEngine().generate([{"role": "user", "content": "hello"}])
    assert "MOCK" in output and "NOT A REAL MODEL" in output
