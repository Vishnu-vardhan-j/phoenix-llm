"""Retrieval service. FAISS + embeddings are loaded lazily and fail closed."""

from __future__ import annotations

from backend.api.errors import APIError
from backend.core.config import Settings
from backend.schemas.rag import DocumentIngestRequest, RetrievedChunk
from rag.chunking import chunk_text
from rag.document_registry import DocumentRegistry
from rag.embeddings import E5Embedder
from rag.retrieval import FAISSRetriever


class RAGService:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._embedder: E5Embedder | None = None
        self._retriever: FAISSRetriever | None = None
        self._registry: DocumentRegistry | None = None
        self._loaded = False
        self._error: str | None = None

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        try:
            self._embedder = E5Embedder(
                self.settings.embedding_model,
                cache_dir=self.settings.repo_root / ".cache" / "huggingface",
            )
            self._registry = DocumentRegistry(self.settings.rag_db_path)
            if self.settings.rag_index_path.is_file() and self.settings.rag_metadata_path.is_file():
                self._retriever = FAISSRetriever.load(
                    self.settings.rag_index_path, self.settings.rag_metadata_path
                )
        except (ImportError, OSError, ValueError, RuntimeError) as exc:  # fail closed, never crash
            self._error = str(exc)[:200]
        self._loaded = True

    @property
    def available(self) -> bool:
        self._ensure_loaded()
        return self._retriever is not None and self._embedder is not None

    def retrieve(self, question: str, top_k: int = 6, language: str = "en") -> list[RetrievedChunk]:
        self._ensure_loaded()
        if not self.available or self._embedder is None or self._retriever is None:
            return []
        vector = self._embedder.embed_query(question)
        results = self._retriever.search(vector, top_k=top_k)
        chunks: list[RetrievedChunk] = []
        for item in results:
            chunks.append(
                RetrievedChunk(
                    doc_id=str(item.get("doc_id", "unknown")),
                    title=str(item.get("title", "Source")),
                    url=str(item.get("url", "")),
                    quote=str(item.get("text", "")),
                    score=float(item.get("score", 0.0)),
                    version=str(item.get("version", "unknown")),
                    last_verified=str(item.get("last_verified", "unknown")),
                )
            )
        return chunks

    def ingest_document(self, request: DocumentIngestRequest) -> int:
        self._ensure_loaded()
        if self._embedder is None or self._registry is None:
            raise APIError(
                503,
                "rag_unavailable",
                "Embedding model or document registry is unavailable: " + (self._error or "unknown"),
            )
        chunks = chunk_text(request.content)
        vectors = self._embedder.embed_passages([chunk.text for chunk in chunks])
        metadata = [
            {
                "doc_id": request.doc_id,
                "title": request.title,
                "url": str(request.url),
                "version": request.version,
                "last_verified": request.last_verified,
                "language": request.language,
                "text": chunk.text,
                "vector": vector,
            }
            for chunk, vector in zip(chunks, vectors)
        ]
        if self._retriever is None:
            self._retriever = FAISSRetriever(dimension=len(vectors[0]))
        self._retriever.add(vectors, metadata)
        self._registry.add(
            doc_id=request.doc_id,
            title=request.title,
            url=str(request.url),
            version=request.version,
            source_type=request.source_type,
            language=request.language,
            last_verified=request.last_verified,
            content=request.content,
        )
        self.settings.rag_index_path.parent.mkdir(parents=True, exist_ok=True)
        self._retriever.save(self.settings.rag_index_path, self.settings.rag_metadata_path)
        return len(chunks)
