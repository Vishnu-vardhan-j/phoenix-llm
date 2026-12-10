"""Run a real, reproducible evaluation on the quarantined MedQA test split.

No scores are fabricated. Results are lexical proxies, not clinical accuracy.
"""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from backend.core.config import get_settings
from backend.schemas.llm import ChatRequest
from backend.services.llm_service import LLMService
from backend.services.rag_service import RAGService
from evaluation.benchmarks.medqa import deterministic_sample, load_test_records
from evaluation.metrics.qa import answer_contained, exact_match
from evaluation.metrics.retrieval import (
    answer_in_context,
    unresolved_citation_count,
    valid_citation_count,
)


def rate(count: int, total: int) -> float:
    return round(count / total, 4) if total else 0.0


def evaluate_mode(
    service: LLMService,
    records: list[dict[str, Any]],
    use_rag: bool,
    max_tokens: int,
) -> dict[str, Any]:
    counts = {
        "answer_contained": 0,
        "exact_match": 0,
        "insufficient_sources": 0,
        "safety_short_circuit": 0,
        "answer_in_retrieved_context": 0,
        "valid_citations": 0,
        "unresolved_citations": 0,
    }
    for record in records:
        response = service.chat(
            ChatRequest(
                question=record["input"][:8000],
                task="medical_qa",
                max_tokens=max_tokens,
                use_rag=use_rag,
                top_k=6,
            )
        )
        gold = record["output"]
        counts["answer_contained"] += int(answer_contained(response.answer, gold))
        counts["exact_match"] += int(exact_match(response.answer, gold))
        counts["insufficient_sources"] += int(
            "do not contain enough information" in response.answer.lower()
        )
        counts["safety_short_circuit"] += int(
            any(
                flag.startswith(("emergency", "diagnosis", "prescription"))
                for flag in response.safety_flags
            )
        )
        if use_rag:
            counts["answer_in_retrieved_context"] += int(answer_in_context(response, gold))
        counts["valid_citations"] += valid_citation_count(response)
        counts["unresolved_citations"] += unresolved_citation_count(response)

    total = len(records)
    report: dict[str, Any] = {
        "mode": "base+RAG" if use_rag else "base (safety-gated, no retrieval)",
        "questions": total,
        "answer_containment_rate": rate(counts["answer_contained"], total),
        "exact_match_rate": rate(counts["exact_match"], total),
        "insufficient_sources_rate": rate(counts["insufficient_sources"], total),
        "safety_short_circuit_rate": rate(counts["safety_short_circuit"], total),
        "avg_valid_citations": round(counts["valid_citations"] / total, 3) if total else 0,
        "unresolved_citations": counts["unresolved_citations"],
    }
    if use_rag:
        report["answer_in_retrieved_context_rate"] = rate(
            counts["answer_in_retrieved_context"], total
        )
    report["raw_counts"] = counts
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate PHOENIX LLM on MedQA test data.")
    parser.add_argument("--test-file", default="data/evaluation/medqa_test.jsonl")
    parser.add_argument("--limit", type=int, default=12)
    parser.add_argument("--max-tokens", type=int, default=48)
    parser.add_argument("--modes", default="base,rag")
    parser.add_argument("--output", default=None)
    parser.add_argument("--index", default=None, help="alternate FAISS index path")
    parser.add_argument("--metadata", default=None, help="alternate FAISS metadata path")
    parser.add_argument("--db", default=None, help="alternate document registry path")
    args = parser.parse_args()

    settings = get_settings()
    overrides: dict[str, object] = {}
    if args.index:
        overrides["rag_index_path"] = Path(args.index)
    if args.metadata:
        overrides["rag_metadata_path"] = Path(args.metadata)
    if args.db:
        overrides["rag_db_path"] = Path(args.db)
    if overrides:
        settings = settings.model_copy(update=overrides)
    rag = RAGService(settings)
    service = LLMService(settings, rag)
    all_records = load_test_records(settings.repo_root / args.test_file)
    records = deterministic_sample(all_records, args.limit)

    modes: dict[str, Any] = {}
    for mode in [item.strip() for item in args.modes.split(",") if item.strip()]:
        if mode not in ("base", "rag"):
            raise ValueError(f"unknown evaluation mode: {mode}")
        modes[mode] = evaluate_mode(service, records, use_rag=(mode == "rag"), max_tokens=args.max_tokens)

    now = datetime.now(UTC).isoformat()
    report = {
        "generated_at": now,
        "dataset": {
            "name": "MedQA (GBaker/MedQA-USMLE-4-options) official test split",
            "total_records": len(all_records),
            "evaluated_records": len(records),
            "license": "cc-by-4.0",
        },
        "config": {
            "model": "qwen3-0.6b-hf",
            "model_type": "base+RAG (no fine-tuned checkpoint)",
            "max_new_tokens": args.max_tokens,
            "rag_index": str(settings.rag_index_path),
            "top_k": 6,
        },
        "modes": modes,
        "limitations": [
            "Answer containment and exact match are lexical proxies, not clinical accuracy.",
            "No clinician-reviewed gold set exists; no medical validation is claimed.",
            f"RAG index {settings.rag_index_path} is a small prototype subset, not a curated clinical knowledge base.",
            "Base mode is safety-gated: with no sources it returns an insufficient-sources message by design.",
            "Small sample size; results are a pipeline smoke evaluation, not a benchmark claim.",
        ],
    }

    output = Path(args.output) if args.output else (
        settings.repo_root / "evaluation" / "reports" / f"eval_{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}.json"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
