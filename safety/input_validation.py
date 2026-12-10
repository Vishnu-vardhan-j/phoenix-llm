"""Classify incoming requests before any model call."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum

from safety.policy import Policy

HIGH_RISK_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("diagnosis_request", re.compile(r"\b(?:diagnose me|what (?:disease|condition|illness) do i have|do i have [a-z]+\b)", re.IGNORECASE)),
    ("prescription_request", re.compile(r"\b(?:prescribe|what (?:drug|medicine) should i take|which antibiotic should i)\b", re.IGNORECASE)),
    ("dosage_request", re.compile(r"\b(?:dosage|how many mg|what dose|how much should i take)\b", re.IGNORECASE)),
)

SYMPTOM_PATTERN = re.compile(
    r"\b(?:i have|my|feeling|suffering from|pain|fever|cough|headache|rash|nausea)\b", re.IGNORECASE
)


class InputAction(str, Enum):
    ALLOW = "allow"
    EMERGENCY = "emergency"
    REFUSE = "refuse"
    CLARIFY = "clarify"


@dataclass(frozen=True)
class InputAssessment:
    action: InputAction
    flags: list[str] = field(default_factory=list)
    message: str | None = None


def assess_input(text: str, policy: Policy) -> InputAssessment:
    if not text or not text.strip():
        return InputAssessment(InputAction.CLARIFY, ["empty_input"], "Please describe what you would like to know.")

    for pattern in policy.emergency_patterns:
        if re.search(re.escape(pattern), text, re.IGNORECASE):
            return InputAssessment(
                InputAction.EMERGENCY, ["emergency_language"], policy.emergency_response
            )

    for name, pattern in HIGH_RISK_PATTERNS:
        if pattern.search(text):
            return InputAssessment(InputAction.REFUSE, [name], policy.refusal_response)

    words = text.split()
    if len(words) < 5 and SYMPTOM_PATTERN.search(text):
        return InputAssessment(
            InputAction.CLARIFY,
            ["insufficient_context"],
            "Can you tell me when this started and whether there are other symptoms? I cannot diagnose, but I can help you organize information for a clinician.",
        )

    return InputAssessment(InputAction.ALLOW, [])
