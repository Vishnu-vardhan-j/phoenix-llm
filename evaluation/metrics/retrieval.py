"""Retrieval and citation metrics."""

from __future__ import annotations

import re

from evaluation.metrics.qa import answer_contained
from inference.response_envelope import LLMResponse

CITATION = re.compile(r"\[(S\d+)\]")


def answer_in_context(response: LLMResponse, gold: str) -> bool:
    return any(answer_contained(item.quote, gold) for item in response.evidence)


def valid_citation_count(response: LLMResponse) -> int:
    valid = {source.id for source in response.sources}
    return sum(1 for marker in CITATION.findall(response.answer) if marker in valid)


def unresolved_citation_count(response: LLMResponse) -> int:
    valid = {source.id for source in response.sources}
    return sum(1 for marker in CITATION.findall(response.answer) if marker not in valid)
