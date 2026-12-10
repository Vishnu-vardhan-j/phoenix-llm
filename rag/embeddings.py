"""Multilingual embedding wrapper. sentence-transformers is imported lazily."""

from __future__ import annotations

from pathlib import Path

DEFAULT_MODEL = "intfloat/multilingual-e5-small"


class E5Embedder:
    """E5 models require 'query: ' / 'passage: ' prefixes at inference time."""

    def __init__(self, model_id: str = DEFAULT_MODEL, cache_dir: str | Path | None = None) -> None:
        from sentence_transformers import SentenceTransformer

        self.model_id = model_id
        self._model = SentenceTransformer(model_id, cache_folder=str(cache_dir) if cache_dir else None)

    def embed_query(self, text: str) -> list[float]:
        vector = self._model.encode(f"query: {text}", normalize_embeddings=True)
        return [float(value) for value in vector]

    def embed_passages(self, texts: list[str]) -> list[list[float]]:
        vectors = self._model.encode(
            [f"passage: {text}" for text in texts], normalize_embeddings=True
        )
        return [[float(value) for value in vector] for vector in vectors]

    @property
    def dimension(self) -> int:
        return int(self._model.get_sentence_embedding_dimension())
