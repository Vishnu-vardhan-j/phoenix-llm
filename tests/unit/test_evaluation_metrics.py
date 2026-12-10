from __future__ import annotations

from evaluation.benchmarks.medqa import deterministic_sample
from evaluation.metrics.qa import answer_contained, exact_match, normalize
from evaluation.metrics.retrieval import (
    answer_in_context,
    unresolved_citation_count,
    valid_citation_count,
)
from inference.response_envelope import (
    EvidenceItem,
    LLMResponse,
    ModelInfo,
    SourceRef,
    Uncertainty,
)


def _response(answer: str, quote: str) -> LLMResponse:
    return LLMResponse(
        answer=answer,
        evidence=[EvidenceItem(claim="title", source_id="S1", quote=quote)],
        sources=[SourceRef(id="S1", title="t", url="https://example.org", version="v1", last_verified="2026-12-10")],
        uncertainty=Uncertainty.MODERATE,
        recommended_follow_up="Consult a professional.",
        model=ModelInfo(id="test", type="base+RAG", version="v0"),
    )


def test_normalize_and_exact_match() -> None:
    assert normalize("  HbA1c, 7.2% ") == "hba1c 7 2"
    assert exact_match("Nitrofurantoin.", "nitrofurantoin")
    assert not exact_match("Maybe nitrofurantoin.", "nitrofurantoin")


def test_answer_containment_is_word_bounded() -> None:
    assert answer_contained("The answer is Nitrofurantoin today.", "Nitrofurantoin")
    assert not answer_contained("This is notnitrofurantoin.", "Nitrofurantoin")


def test_retrieval_metrics() -> None:
    response = _response("Answer [S1] and [S9].", "Study reports nitrofurantoin.")
    assert answer_in_context(response, "nitrofurantoin")
    assert valid_citation_count(response) == 1
    assert unresolved_citation_count(response) == 1


def test_deterministic_sample() -> None:
    records = [{"id": str(i)} for i in range(20)]
    first = deterministic_sample(records, 5)
    second = deterministic_sample(list(reversed(records)), 5)
    assert first == second
    assert len(first) == 5
