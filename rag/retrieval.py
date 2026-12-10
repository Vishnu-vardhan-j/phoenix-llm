"""CPU FAISS index with JSON metadata. faiss is imported lazily."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


class FAISSRetriever:
    def __init__(self, dimension: int) -> None:
        import faiss

        self.dimension = dimension
        self._index = faiss.IndexFlatIP(dimension)  # normalized vectors -> inner product
        self.metadata: list[dict[str, Any]] = []

    def add(self, vectors: list[list[float]], metadata: list[dict[str, Any]]) -> None:
        if len(vectors) != len(metadata):
            raise ValueError("vectors and metadata must have the same length")
        import numpy as np

        array = np.asarray(vectors, dtype="float32")
        if array.shape[1] != self.dimension:
            raise ValueError(f"expected dimension {self.dimension}, got {array.shape[1]}")
        self._index.add(array)
        self.metadata.extend(metadata)

    def search(self, query_vector: list[float], top_k: int = 6) -> list[dict[str, Any]]:
        import numpy as np

        scores, indices = self._index.search(
            np.asarray([query_vector], dtype="float32"), top_k
        )
        results: list[dict[str, Any]] = []
        for score, index in zip(scores[0], indices[0]):
            if index < 0:
                continue
            item = dict(self.metadata[int(index)])
            item["score"] = float(score)
            results.append(item)
        return results

    def save(self, index_path: str | Path, metadata_path: str | Path) -> None:
        import faiss

        Path(index_path).parent.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self._index, str(index_path))
        Path(metadata_path).write_text(
            json.dumps(self.metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )

    @classmethod
    def load(cls, index_path: str | Path, metadata_path: str | Path) -> FAISSRetriever:
        import faiss

        metadata = json.loads(Path(metadata_path).read_text(encoding="utf-8"))
        instance = cls(dimension=len(metadata[0]["vector"]))
        instance._index = faiss.read_index(str(index_path))
        instance.metadata = metadata
        return instance
