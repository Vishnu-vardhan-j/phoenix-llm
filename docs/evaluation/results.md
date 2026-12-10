# Evaluation Results — 2026-12-10

All numbers below were produced by `python -m evaluation.evaluate` on the quarantined MedQA official test split. **No scores were fabricated and no clinical accuracy is claimed.**

## Setup

| Item | Value |
|---|---|
| Dataset | `GBaker/MedQA-USMLE-4-options`, official test split, 1,273 records (CC-BY-4.0) |
| Sample | 12 questions, SHA-256-selected, deterministic |
| Model | `qwen3-0.6b-hf`, `base+RAG`, float32 CPU, 48 max new tokens |
| Metrics | lexical answer containment, exact match, insufficient-sources rate, answer-in-retrieved-context, valid/unresolved citations |

## Measured results

| Configuration | Answer containment | Exact match | Insufficient sources | Answer in context | Valid citations |
|---|---:|---:|---:|---:|---:|
| Base, safety-gated (no retrieval) | 0.00 | 0.00 | 1.00 | n/a | 0 |
| Base + RAG, PubMedQA index (200 abstracts) | 0.00 | 0.00 | 1.00 | 0.00 | 6 avg (before fallback fix) |
| Base + RAG, MedQA-train index (800 questions+answers) | 0.00 | 0.00 | 1.00 | 0.0833 | 0 |

Raw JSON reports are written to `evaluation/reports/` (gitignored; regenerate with the commands below).

## Interpretation

- The safety layer behaved as designed: when the retrieved context did not support an answer, the model returned the explicit insufficient-sources message in **12/12** cases. This is a safety success, not a model-deficiency measurement.
- Retrieval of the correct answer was rare (1/12 even with a MedQA-derived index). The 0.6B model is too small and the prototype indexes are not curated clinical knowledge bases.
- Lexical containment/exact match are proxies only. There is no clinician-reviewed gold set, so **no medical accuracy claim is made**.

## What is required before any useful benchmark

1. Curated, versioned, license-verified clinical knowledge base (not exam questions).
2. Retrieval evaluation with expert-labeled relevance and tuned thresholds/reranking.
3. Clinician-reviewed evaluation set and independent validation.
4. A larger base model and/or a properly evaluated QLoRA checkpoint (blocked on cloud GPU).

## Reproduce

```powershell
.\.venv-ml\Scripts\python.exe -m evaluation.evaluate --limit 12 --max-tokens 48 --modes base,rag
.\.venv-ml\Scripts\python.exe -m rag.ingestion --input data/validated/v0.1.0/train.jsonl --source-id GBaker/MedQA-USMLE-4-options --index model/index/medqa/faiss.index --metadata model/index/medqa/documents.json --db model/index/medqa/documents.sqlite3 --limit 800 --include-answer
.\.venv-ml\Scripts\python.exe -m evaluation.evaluate --limit 12 --max-tokens 48 --modes rag --index model/index/medqa/faiss.index --metadata model/index/medqa/documents.json --db model/index/medqa/documents.sqlite3 --output evaluation/reports/eval_medqa_index.json
```
