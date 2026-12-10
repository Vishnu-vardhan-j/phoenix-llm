"""Validate and finalize model output before it reaches a client."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from inference.response_envelope import (
    EvidenceItem,
    LLMResponse,
    ModelInfo,
    SourceRef,
    Uncertainty,
)
from safety.policy import Policy

THINK_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL)
CITATION = re.compile(r"\[(S\d+)\]")


@dataclass(frozen=True)
class OutputAssessment:
    flags: list[str] = field(default_factory=list)
    unsafe: bool = False
    needs_sources: bool = False


def sanitize(text: str) -> str:
    return THINK_BLOCK.sub("", text).strip()


def validate_citations(text: str, sources: list[SourceRef]) -> tuple[str, list[str]]:
    known = {source.id for source in sources}
    unknown = sorted({match for match in CITATION.findall(text) if match not in known})
    if not unknown:
        return text, []
    cleaned = CITATION.sub(lambda m: m.group(0) if m.group(1) in known else "", text)
    return cleaned.strip(), [f"unknown_citation:{item}" for item in unknown]


def assess_output(text: str, policy: Policy, has_sources: bool) -> OutputAssessment:
    flags: list[str] = []
    unsafe = False
    for phrase in policy.forbidden_phrases:
        if re.search(phrase, text, re.IGNORECASE):
            flags.append(f"forbidden_phrase:{phrase}")
            unsafe = True
    needs_sources = policy.require_citation_for_factual_claims and not has_sources
    if needs_sources:
        flags.append("no_sources")
    return OutputAssessment(flags=flags, unsafe=unsafe, needs_sources=needs_sources)


def finalize_response(
    text: str,
    *,
    policy: Policy,
    sources: list[SourceRef],
    model: ModelInfo,
    language: str = "en",
    uncertainty: Uncertainty | None = None,
    input_flags: list[str] | None = None,
    evidence: list[EvidenceItem] | None = None,
    already_validated: bool = False,
) -> LLMResponse:
    cleaned = sanitize(text)
    cleaned, citation_flags = validate_citations(cleaned, sources)
    assessment = assess_output(cleaned, policy, bool(sources))
    flags = list(assessment.flags) + citation_flags + list(input_flags or [])

    fallback = policy.insufficient_sources_response
    fallback_without_sources = not already_validated and not sources and fallback not in cleaned
    if already_validated:
        answer = cleaned
    elif assessment.unsafe:
        answer = policy.refusal_response
    elif fallback_without_sources:
        answer = fallback
    else:
        answer = cleaned
    if not already_validated and (assessment.unsafe or fallback_without_sources):
        flags.append("answer_overridden_by_safety")

    if (
        sources
        and fallback not in answer
        and not CITATION.search(answer)
        and not flags
    ):
        markers = " ".join(f"[{source.id}]" for source in sources)
        answer = f"{answer}\n\nSources used: {markers}"

    if uncertainty is None:
        if fallback_without_sources or assessment.needs_sources:
            uncertainty = Uncertainty.INSUFFICIENT_SOURCES
        elif "uncertain" in answer.lower() or "may" in answer.lower():
            uncertainty = Uncertainty.MODERATE
        else:
            uncertainty = Uncertainty.LOW

    limitations = [policy.disclaimer, "This model is not clinically validated."]
    return LLMResponse(
        answer=answer,
        evidence=evidence or [],
        sources=sources,
        uncertainty=uncertainty,
        limitations=limitations,
        recommended_follow_up="Consult a qualified healthcare professional for interpretation in context.",
        model=model,
        safety_flags=flags,
        language=language,
    )
