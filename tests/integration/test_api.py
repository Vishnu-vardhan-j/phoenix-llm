from __future__ import annotations

import asyncio
from typing import Any

from httpx import ASGITransport, AsyncClient

from backend.api.deps import get_llm_service, get_rag_service
from backend.core.config import get_settings
from backend.core.security import verify_internal_token
from backend.main import app
from backend.services.llm_service import LLMService
from inference.engine import GenerationEngine


class StubEngine(GenerationEngine):
    def __init__(self, output: str) -> None:
        self.output = output
        self.calls = 0

    def generate(self, messages: list[dict[str, str]], max_tokens: int = 768, temperature: float = 0.2) -> str:
        self.calls += 1
        return self.output

    def streams(self) -> bool:
        return False


class EmptyRAG:
    def retrieve(self, question: str, top_k: int = 6, language: str = "en") -> list:
        return []


def call(method: str, path: str, **kwargs: Any):
    async def run():
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            return await client.request(method, path, **kwargs)

    return asyncio.run(run())


def setup(engine: GenerationEngine) -> StubEngine:
    app.dependency_overrides[verify_internal_token] = lambda: "test-token"
    app.dependency_overrides[get_rag_service] = lambda: EmptyRAG()
    app.dependency_overrides[get_llm_service] = lambda: LLMService(
        get_settings(), EmptyRAG(), engine=engine
    )
    return engine  # type: ignore[return-value]


def teardown() -> None:
    app.dependency_overrides.clear()


def test_health_is_public() -> None:
    response = call("GET", "/api/v1/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"
    assert "fine-tuned" in response.json()["model_type"]


def test_chat_requires_auth() -> None:
    response = call("POST", "/api/v1/llm/chat", json={"question": "What is hemoglobin?"})
    assert response.status_code == 401


def test_chat_without_sources_falls_back_and_never_claims_diagnosis() -> None:
    engine = setup(StubEngine("Hemoglobin carries oxygen in red blood cells."))
    try:
        response = call(
            "POST",
            "/api/v1/llm/chat",
            headers={"Authorization": "Bearer test-token"},
            json={"question": "Please explain what hemoglobin measures in a blood test."},
        )
    finally:
        teardown()
    assert response.status_code == 200
    body = response.json()
    assert body["answer"] == "The available sources do not contain enough information to answer this reliably."
    assert body["model"]["type"] == "base"
    assert "no_sources" in body["safety_flags"]
    assert "answer_overridden_by_safety" in body["safety_flags"]
    assert engine.calls == 1


def test_emergency_input_short_circuits_model() -> None:
    engine = setup(StubEngine("Some generated answer."))
    try:
        response = call(
            "POST",
            "/api/v1/llm/chat",
            headers={"Authorization": "Bearer test-token"},
            json={"question": "I have chest pain and cannot breathe."},
        )
    finally:
        teardown()
    assert response.status_code == 200
    assert "emergency" in response.json()["answer"].lower()
    assert "emergency_language" in response.json()["safety_flags"]
    assert engine.calls == 0


def test_validation_error_does_not_echo_input() -> None:
    setup(StubEngine("unused"))
    try:
        response = call(
            "POST",
            "/api/v1/llm/chat",
            headers={"Authorization": "Bearer test-token"},
            json={"question": ""},
        )
    finally:
        teardown()
    assert response.status_code == 422
    body = response.json()
    assert body["error"]["code"] == "validation_error"
    assert "question" in body["fields"]
    assert "" not in body["fields"]


def test_rag_query_without_index_is_empty_and_explicit() -> None:
    setup(StubEngine("unused"))
    try:
        response = call(
            "POST",
            "/api/v1/rag/query",
            headers={"Authorization": "Bearer test-token"},
            json={"question": "What is hemoglobin?"},
        )
    finally:
        teardown()
    assert response.status_code == 200
    body = response.json()
    assert body["results"] == []
    assert body["note"]


def test_models_endpoint_does_not_claim_fine_tuning() -> None:
    setup(StubEngine("unused"))
    try:
        response = call("GET", "/api/v1/models", headers={"Authorization": "Bearer test-token"})
    finally:
        teardown()
    assert response.status_code == 200
    models = response.json()["models"]
    assert any(model["id"] == "qwen3-0.6b-hf" for model in models)
    sft = next(model for model in models if model["id"] == "phoenix-llm-sft-v1")
    assert sft["status"] == "not_started"


def test_structured_extraction_rejects_invalid_json() -> None:
    setup(StubEngine("[MOCK ENGINE — NOT A REAL MODEL OUTPUT]"))
    try:
        response = call(
            "POST",
            "/api/v1/llm/structured-extraction",
            headers={"Authorization": "Bearer test-token"},
            json={"text": "Hemoglobin 13.2 g/dL."},
        )
    finally:
        teardown()
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "invalid_structured_output"
