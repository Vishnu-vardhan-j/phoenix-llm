"""Swappable generation engine interface.

Nothing imports model code directly: the rest of the system depends only on
GenerationEngine. MockEngine is for tests only and is explicitly labeled.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterator
from pathlib import Path
from typing import Any


class GenerationEngine(ABC):
    @abstractmethod
    def generate(
        self,
        messages: list[dict[str, str]],
        max_tokens: int = 768,
        temperature: float = 0.2,
    ) -> str:
        """Return a complete generated response."""

    @abstractmethod
    def streams(self) -> bool:
        """Whether this engine supports token streaming."""


class MockEngine(GenerationEngine):
    """TEST ONLY. Returns a fixed, clearly-marked string; not an AI model."""

    def generate(
        self,
        messages: list[dict[str, str]],
        max_tokens: int = 768,
        temperature: float = 0.2,
    ) -> str:
        return "[MOCK ENGINE — NOT A REAL MODEL OUTPUT] No inference was performed."

    def streams(self) -> bool:
        return False


class LlamaCppEngine(GenerationEngine):
    """Local CPU engine backed by a GGUF file. Imports llama_cpp lazily."""

    def __init__(
        self,
        model_path: str | Path,
        n_ctx: int = 4096,
        n_threads: int = 10,
        verbose: bool = False,
    ) -> None:
        self.model_path = Path(model_path)
        if not self.model_path.is_file():
            raise FileNotFoundError(f"GGUF model file not found: {self.model_path}")
        from llama_cpp import Llama

        self._model = Llama(
            model_path=str(self.model_path),
            n_ctx=n_ctx,
            n_threads=n_threads,
            verbose=verbose,
        )

    def generate(
        self,
        messages: list[dict[str, str]],
        max_tokens: int = 768,
        temperature: float = 0.2,
    ) -> str:
        result: dict[str, Any] = self._model.create_chat_completion(
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
        )
        return str(result["choices"][0]["message"]["content"]).strip()

    def stream(
        self,
        messages: list[dict[str, str]],
        max_tokens: int = 768,
        temperature: float = 0.2,
    ) -> Iterator[str]:
        stream = self._model.create_chat_completion(
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
            stream=True,
        )
        for chunk in stream:
            delta = chunk["choices"][0].get("delta", {}).get("content")
            if delta:
                yield str(delta)

    def streams(self) -> bool:
        return True
