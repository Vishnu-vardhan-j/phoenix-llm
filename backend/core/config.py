"""Environment-driven settings. No secrets are stored in this repository."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from pydantic import BaseModel, Field


class Settings(BaseModel):
    repo_root: Path = Field(default_factory=lambda: Path(__file__).resolve().parents[2])
    environment: str = Field(default_factory=lambda: os.getenv("ENVIRONMENT", "dev"))
    internal_token: str = Field(
        default_factory=lambda: os.getenv(
            "PHOENIX_LLM_INTERNAL_TOKEN", "replace-me-via-secret-manager"
        )
    )
    policy_path: Path = Path("configs/safety_policy.yaml")
    model_registry_path: Path = Path("model/registry.yaml")
    model_dir: Path = Field(
        default_factory=lambda: Path(
            os.getenv("PHOENIX_LLM_MODEL_DIR", "model/base_model/qwen3-0.6b-hf")
        )
    )
    rag_index_path: Path = Path("model/index/faiss.index")
    rag_metadata_path: Path = Path("model/index/documents.json")
    rag_db_path: Path = Path("model/index/documents.sqlite3")
    embedding_model: str = "intfloat/multilingual-e5-small"
    max_question_chars: int = 8000


@lru_cache
def get_settings() -> Settings:
    return Settings()
