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

    def token_count(self, text: str) -> int:
        return len(self._model.tokenize(text.encode("utf-8")))

    def streams(self) -> bool:
        return True


class TransformersEngine(GenerationEngine):
    """Pure PyTorch CPU engine for environments without a compatible llama.cpp binary.

    Uses a text-only causal LM checkpoint (e.g. Qwen/Qwen3-0.6B). All imports
    are lazy so the rest of the package can be used without ML dependencies.
    """

    def __init__(
        self,
        model_id_or_path: str | Path,
        torch_dtype: str = "float32",
        device: str = "cpu",
        trust_remote_code: bool = False,
    ) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.device = device
        self._torch = torch
        self._tokenizer = AutoTokenizer.from_pretrained(
            str(model_id_or_path), trust_remote_code=trust_remote_code
        )
        self._model = AutoModelForCausalLM.from_pretrained(
            str(model_id_or_path),
            dtype=getattr(torch, torch_dtype),
            trust_remote_code=trust_remote_code,
        )
        self._model.to(device)
        self._model.eval()
        if self._tokenizer.pad_token is None:
            self._tokenizer.pad_token = self._tokenizer.eos_token

    def _render(self, messages: list[dict[str, str]]) -> str:
        try:
            return self._tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            return self._tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )

    def generate(
        self,
        messages: list[dict[str, str]],
        max_tokens: int = 768,
        temperature: float = 0.2,
    ) -> str:
        inputs = self._tokenizer(self._render(messages), return_tensors="pt").to(self.device)
        with self._torch.no_grad():
            output = self._model.generate(
                **inputs,
                max_new_tokens=max_tokens,
                do_sample=temperature > 0,
                temperature=temperature if temperature > 0 else 1.0,
                top_p=0.9,
                pad_token_id=self._tokenizer.pad_token_id,
            )
        generated = output[0][inputs["input_ids"].shape[-1] :]
        return str(self._tokenizer.decode(generated, skip_special_tokens=True)).strip()

    def token_count(self, text: str) -> int:
        return len(self._tokenizer.encode(text, add_special_tokens=False))

    def streams(self) -> bool:
        return False
