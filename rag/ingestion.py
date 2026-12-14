"""Build a versioned FAISS index from validated public-health text.

Usage:
    python -m rag.ingestion --input data/validated/v0.1.0/train.jsonl --source-id qiaojin/PubMedQA
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from rag.chunking import chunk_text
from rag.document_registry import DocumentRegistry
from rag.embeddings import E5Embedder
from rag.retrieval import FAISSRetriever

BATCH_SIZE = 32


def build_index(
    input_path: str | Path,
    source_id: str,
    index_path: str | Path,
    metadata_path: str | Path,
    db_path: str | Path,
    model_id: str,
    cache_dir: str | Path | None = None,
    limit: int | None = None,
    include_answer: bool = False,
) -> dict[str, Any]:
    embedder = E5Embedder(model_id, cache_dir=cache_dir)
    retriever: FAISSRetriever | None = None
    registry = DocumentRegistry(db_path)
    vectors: list[list[float]] = []
    metadata: list[dict[str, Any]] = []
    documents = 0
    total_chunks = 0

    with Path(input_path).open("r", encoding="utf-8") as handle:
        for line in handle:
            if limit is not None and documents >= limit:
                break
            record = json.loads(line)
            if record.get("source_id") != source_id:
                continue
            documents += 1
            text = record.get("input", "")
            if include_answer and record.get("output"):
                text += f"\n\nAnswer: {record['output']}"
            for chunk in chunk_text(text):
                total_chunks += 1
                vectors.append(embedder.embed_passages([chunk.text])[0])
                metadata.append(
                    {
                        "doc_id": record["id"],
                        "title": record.get("title") or record.get("id", "Source"),
                        "url": record.get("source_url", ""),
                        "version": record.get("dataset_version", "v0"),
                        "license": record.get("license", "unknown"),
                        "last_verified": "2026-12-10",
                        "language": "en",
                        "text": chunk.text,
                        "vector": vectors[-1],
                    }
                )
            if len(vectors) >= BATCH_SIZE:
                if retriever is None:
                    retriever = FAISSRetriever(dimension=len(vectors[0]))
                retriever.add(vectors, metadata)
                vectors, metadata = [], []

    if vectors:
        if retriever is None:
            retriever = FAISSRetriever(dimension=len(vectors[0]))
        retriever.add(vectors, metadata)
    if retriever is None:
        raise ValueError(f"No documents from {source_id} were found in {input_path}")

    Path(index_path).parent.mkdir(parents=True, exist_ok=True)
    retriever.save(index_path, metadata_path)
    registry.add(
        doc_id=source_id,
        title=f"{source_id} indexed subset",
        url=f"https://huggingface.co/datasets/{source_id}",
        version="v0.1.0",
        source_type="public_research_abstracts",
        language="en",
        last_verified="2026-12-10",
        content=f"{documents} documents indexed",
    )
    return {
        "source_id": source_id,
        "documents": documents,
        "chunks": total_chunks,
        "index_path": str(index_path),
        "dimension": retriever.dimension,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Build a FAISS index from validated JSONL.")
    parser.add_argument("--input", default="data/validated/v0.1.0/train.jsonl")
    parser.add_argument("--source-id", default="qiaojin/PubMedQA")
    parser.add_argument("--index", default="model/index/faiss.index")
    parser.add_argument("--metadata", default="model/index/documents.json")
    parser.add_argument("--db", default="model/index/documents.sqlite3")
    parser.add_argument("--model", default="intfloat/multilingual-e5-small")
    parser.add_argument("--cache-dir", default=".cache/huggingface")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--include-answer",
        action="store_true",
        help="Index the training answer alongside the question (evaluation KB only; never test data).",
    )
    args = parser.parse_args()

    report = build_index(
        args.input,
        args.source_id,
        args.index,
        args.metadata,
        args.db,
        args.model,
        cache_dir=args.cache_dir,
        limit=args.limit,
        include_answer=args.include_answer,
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
