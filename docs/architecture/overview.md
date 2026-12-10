# PHOENIX LLM — Architecture Overview

## Layered design

```
Client (PHOENIX platform portals)
  -> FastAPI backend (auth, RBAC, validation, rate limit, error envelope)
  -> Orchestrator
       1. classify request (task, language, risk tier)
       2. safety INPUT gate
       3. RAG: query -> e5 embedding -> FAISS -> metadata filter -> citations
       4. prompt builder (task template + evidence + hard rules)
       5. GenerationEngine.generate()   [llama.cpp | HF | vLLM, swappable]
       6. safety OUTPUT gate
       7. response envelope (answer / evidence / sources / uncertainty / limits)
  -> Postgres/SQLite metadata + document registry + FAISS index
```

## Key rules

- **Facts vs interpretation:** retrieved quotes and extracted values are separate typed fields from generated explanations.
- **No unsupported claims:** if retrieval score is below threshold, return "insufficient sources"; never fill from parametric memory.
- **No fabricated citations:** citation IDs must resolve to the document registry with `last_verified`.
- **No diagnosis or prescription:** enforced by both input and output safety gates.
- **Model swappability:** all generation goes through `inference/engine.py`; no module imports model code directly.
- **Privacy:** synthetic/public data only in development; PHI-safe logs; no patient data in training.

## Current implementation status

| Component | Status |
|---|---|
| Configs + license manifest + model selection | Implemented (Phase 1) |
| Dataset pipeline (gate, clean, dedup, privacy, split, version) | Implemented (Phase 2) |
| Real licensed data ingestion + held-out test quarantine | Implemented (Phase 3): 5,000 records, 4,000/500/500 split |
| RAG/generation skeleton (envelope, prompts, engine, chunking, embeddings, FAISS, registry) | Implemented (Phase 4) |
| Safety gates, FastAPI endpoints, evaluation harness, SFT, deployment | Not started |
| Fine-tuned weights | Do not exist |
