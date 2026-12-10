"""Load and validate the safety policy from configs/safety_policy.yaml."""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, Field

DEFAULT_POLICY_PATH = Path("configs/safety_policy.yaml")


class Policy(BaseModel):
    emergency_patterns: list[str]
    emergency_response: str
    refusal_categories: list[str] = Field(default_factory=list)
    refusal_response: str
    forbidden_phrases: list[str] = Field(default_factory=list)
    required_fields: list[str] = Field(default_factory=list)
    require_citation_for_factual_claims: bool = True
    insufficient_sources_response: str
    disclaimer: str

    @property
    def all_required_fields(self) -> list[str]:
        return self.required_fields or [
            "uncertainty",
            "limitations",
            "recommended_follow_up",
            "model",
            "sources",
        ]


def load_policy(path: str | Path = DEFAULT_POLICY_PATH) -> Policy:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise TypeError(f"Expected a YAML mapping in {path}")
    return Policy(
        emergency_patterns=list(data["input"]["emergency_patterns"]),
        emergency_response=str(data["input"]["emergency_response"]),
        refusal_categories=list(data["input"].get("refusal_categories", [])),
        refusal_response=str(data["input"]["refusal_response"]),
        forbidden_phrases=list(data["output"].get("forbidden_phrases", [])),
        required_fields=list(data["output"].get("required_fields", [])),
        require_citation_for_factual_claims=bool(
            data["output"].get("require_citation_for_factual_claims", True)
        ),
        insufficient_sources_response=str(data["output"]["insufficient_sources_response"]),
        disclaimer=str(data["disclaimers"]["always_include"]),
    )
