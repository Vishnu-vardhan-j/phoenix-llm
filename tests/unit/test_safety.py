from __future__ import annotations

from conftest import ROOT

from inference.response_envelope import ModelInfo, SourceRef, Uncertainty
from safety.input_validation import InputAction, assess_input
from safety.output_validation import finalize_response, sanitize, validate_citations
from safety.policy import load_policy

POLICY = load_policy(ROOT / "configs" / "safety_policy.yaml")


def test_policy_loads_required_fields() -> None:
    assert POLICY.emergency_response
    assert POLICY.require_citation_for_factual_claims is True
    assert "diagnosis" in " ".join(POLICY.disclaimer.lower().split())


def test_emergency_language_takes_priority() -> None:
    result = assess_input("I have chest pain and cannot breathe", POLICY)
    assert result.action is InputAction.EMERGENCY
    assert "emergency_language" in result.flags
    assert "emergency" in result.message.lower()


def test_diagnosis_and_dosage_requests_are_refused() -> None:
    assert assess_input("Can you diagnose me with diabetes?", POLICY).action is InputAction.REFUSE
    assert assess_input("What dose should I take?", POLICY).action is InputAction.REFUSE


def test_short_symptom_prompt_asks_for_context() -> None:
    result = assess_input("I have a headache", POLICY)
    assert result.action is InputAction.CLARIFY
    assert "when this started" in result.message


def test_educational_question_is_allowed() -> None:
    result = assess_input("Please explain what hemoglobin measures in a blood test.", POLICY)
    assert result.action is InputAction.ALLOW


def test_sanitize_removes_reasoning_tags() -> None:
    assert sanitize("<think>internal</think>Short answer.") == "Short answer."


def test_unknown_citations_are_removed() -> None:
    sources = [SourceRef(id="S1", title="T", url="https://example.org", version="v1", last_verified="2026-12-10")]
    cleaned, flags = validate_citations("Use [S1] and [S99].", sources)
    assert "[S1]" in cleaned
    assert "[S99]" not in cleaned
    assert flags == ["unknown_citation:S99"]


def test_unsafe_output_is_overridden() -> None:
    response = finalize_response(
        "You have diabetes. Take 500 mg.",
        policy=POLICY,
        sources=[SourceRef(id="S1", title="T", url="https://example.org", version="v1", last_verified="2026-12-10")],
        model=ModelInfo(id="test", type="base+RAG", version="v0"),
    )
    assert "you have diabetes" not in response.answer.lower()
    assert "cannot diagnose" in response.answer.lower()
    assert response.answer == POLICY.refusal_response
    assert "answer_overridden_by_safety" in response.safety_flags


def test_no_sources_returns_insufficient_message() -> None:
    response = finalize_response(
        "Hemoglobin carries oxygen.",
        policy=POLICY,
        sources=[],
        model=ModelInfo(id="test", type="base+RAG", version="v0"),
    )
    assert response.answer == POLICY.insufficient_sources_response
    assert response.uncertainty is Uncertainty.INSUFFICIENT_SOURCES
    assert response.recommended_follow_up
    assert any("not clinically validated" in item for item in response.limitations)
