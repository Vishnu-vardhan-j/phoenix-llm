"""Orchestrates safety -> retrieval -> prompting -> generation -> validation."""

from __future__ import annotations

import json
from typing import Any

import yaml

from backend.api.errors import APIError
from backend.core.config import Settings
from backend.schemas.llm import (
    ChatRequest,
    ReportExplanationRequest,
    StructuredExtractionRequest,
    SummarizeRequest,
)
from inference.engine import GenerationEngine, TransformersEngine
from inference.prompts import build_messages
from inference.response_envelope import (
    EvidenceItem,
    LLMResponse,
    ModelInfo,
    SourceRef,
    Uncertainty,
)
from safety.input_validation import InputAction, assess_input
from safety.output_validation import finalize_response
from safety.policy import Policy, load_policy


class LLMService:
    def __init__(
        self,
        settings: Settings,
        rag_service: Any,
        engine: GenerationEngine | None = None,
        policy: Policy | None = None,
    ) -> None:
        self.settings = settings
        self.rag = rag_service
        self._engine = engine
        self.policy = policy or load_policy(settings.repo_root / settings.policy_path)
        self._settings_model = self._read_registry()

    def _read_registry(self) -> dict[str, Any]:
        path = self.settings.repo_root / self.settings.model_registry_path
        return yaml.safe_load(path.read_text(encoding="utf-8")) or {}

    @property
    def engine(self) -> GenerationEngine:
        if self._engine is None:
            model_dir = self.settings.repo_root / self.settings.model_dir
            if not model_dir.is_dir():
                raise APIError(
                    503,
                    "model_unavailable",
                    "Local model checkpoint is missing; no inference was performed.",
                )
            self._engine = TransformersEngine(str(model_dir))
        return self._engine

    def model_info(self, rag_used: bool) -> ModelInfo:
        entry = next(
            (
                model
                for model in self._settings_model.get("models", [])
                if model.get("id") == "qwen3-0.6b-hf"
            ),
            {},
        )
        return ModelInfo(
            id=str(entry.get("id", "qwen3-0.6b-hf")),
            type="base+RAG" if rag_used else "base",
            version=str(self._settings_model.get("registry_version", "v0.1.0")),
        )

    def _retrieve(self, question: str, top_k: int, language: str) -> tuple[list[SourceRef], list[EvidenceItem]]:
        sources: list[SourceRef] = []
        evidence: list[EvidenceItem] = []
        for chunk in self.rag.retrieve(question, top_k=top_k, language=language):
            if not chunk.url:
                continue
            source_id = f"S{len(sources) + 1}"
            sources.append(
                SourceRef(
                    id=source_id,
                    title=chunk.title,
                    url=chunk.url,
                    version=chunk.version,
                    last_verified=chunk.last_verified,
                )
            )
            evidence.append(
                EvidenceItem(claim=chunk.title, source_id=source_id, quote=chunk.quote)
            )
        return sources, evidence

    def _generate(
        self,
        question: str,
        task: str,
        language: str,
        max_tokens: int,
        sources: list[SourceRef],
        evidence: list[EvidenceItem],
        input_flags: list[str],
    ) -> LLMResponse:
        messages = build_messages(task, question, [item.model_dump() for item in evidence], language)
        raw = self.engine.generate(messages, max_tokens=max_tokens, temperature=0.2)
        return finalize_response(
            raw,
            policy=self.policy,
            sources=sources,
            model=self.model_info(rag_used=bool(sources)),
            language=language,
            input_flags=input_flags,
            evidence=evidence,
        )

    def chat(self, request: ChatRequest) -> LLMResponse:
        assessment = assess_input(request.question, self.policy)
        if assessment.action is not InputAction.ALLOW:
            return finalize_response(
                assessment.message or self.policy.refusal_response,
                policy=self.policy,
                sources=[],
                model=self.model_info(rag_used=False),
                language=request.language,
                uncertainty=Uncertainty.INSUFFICIENT_SOURCES,
                input_flags=assessment.flags,
                already_validated=True,
            )
        sources, evidence = ([], []) if not request.use_rag else self._retrieve(
            request.question, request.top_k, request.language
        )
        return self._generate(
            request.question,
            request.task,
            request.language,
            request.max_tokens,
            sources,
            evidence,
            assessment.flags,
        )

    def summarize(self, request: SummarizeRequest) -> LLMResponse:
        question = f"Summarize this document, preserving warnings and limitations:\n\n{request.document}"
        return self._generate(
            question, "summarization", request.language, request.max_tokens, [], [], []
        )

    def report_explanation(self, request: ReportExplanationRequest) -> LLMResponse:
        lines = []
        for item in request.values:
            parts = [f"{item.name}: {item.value}"]
            if item.unit:
                parts.append(f"unit {item.unit}")
            if item.reference_range:
                parts.append(f"reference range {item.reference_range}")
            lines.append(", ".join(parts))
        question = (
            "Explain these extracted values in plain language. State only whether each is "
            "outside its provided reference range; do not infer a diagnosis.\n\n" + "\n".join(lines)
        )
        return self._generate(
            question, "report_explanation", request.language, request.max_tokens, [], [], []
        )

    def structured_extraction(self, request: StructuredExtractionRequest) -> LLMResponse:
        question = "Extract only information present in the text. Return one JSON object."
        if request.schema_hint:
            question += f"\nRequired structure: {request.schema_hint}"
        question += f"\n\nText:\n{request.text}"
        response = self._generate(
            question, "structured_extraction", request.language, request.max_tokens, [], [], []
        )
        candidate = response.answer.strip()
        if candidate.startswith("```"):
            candidate = candidate.strip("`")
            if candidate.lower().startswith("json"):
                candidate = candidate[4:].strip()
        try:
            parsed = json.loads(candidate)
        except json.JSONDecodeError as exc:
            raise APIError(
                422,
                "invalid_structured_output",
                "The model did not return valid JSON; no structured result was produced.",
            ) from exc
        response.answer = json.dumps(parsed, ensure_ascii=False)
        return response
