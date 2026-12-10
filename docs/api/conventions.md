# PHOENIX LLM API — Conventions

Base URL: `http://127.0.0.1:8000/api/v1`

## Authentication

All endpoints except `/health` require `Authorization: Bearer <token>`. The token is read from `PHOENIX_LLM_INTERNAL_TOKEN` (environment only; see `.env.example`). This is a service-to-service shared secret for the prototype; production must validate the PHOENIX platform JWT and RBAC claims.

## Error format

```json
{"error": {"code": "validation_error", "message": "Request validation failed"}, "fields": ["question"]}
```

Validation errors never echo submitted values, which may contain patient information. Unhandled errors return a generic `internal_error`; details go to PHI-safe logs only.

## Endpoints

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | Liveness (public) |
| POST | `/llm/chat` | Safety → RAG → generation → validation |
| POST | `/llm/generate` | Same, with retrieval disabled |
| POST | `/llm/medical-qa` | Educational medical Q&A |
| POST | `/llm/summarize` | Summarize supplied document text |
| POST | `/llm/report-explanation` | Explain extracted lab values against given ranges |
| POST | `/llm/structured-extraction` | JSON-only extraction; invalid JSON returns 422 |
| POST | `/rag/query` | Retrieval only; no generation |
| POST | `/rag/documents` | Index a verified document (requires embedder) |
| GET | `/models` | Model registry (no fine-tuned weights claimed) |
| GET | `/models/{id}/status` | Registry entry for one model |
| GET | `/evaluation/reports` | Available evaluation reports (empty until generated) |

## Response envelope

Every generation response contains `answer`, `evidence[]`, `sources[]`, `uncertainty`, `limitations[]`, `recommended_follow_up`, `model`, `safety_flags[]`, and `language`. Source markers `[S1]` are removed if they do not resolve to an indexed document. If no sources are retrieved, the answer is replaced with the explicit insufficient-sources message. Emergency or high-risk input short-circuits generation entirely.

## Known limitations

- Retrieval scores from `multilingual-e5-small` are **not calibrated**; the 200-document PubMedQA index is a prototype subset, not a curated clinical knowledge base. Retrieval quality must be evaluated before any clinical use.
- Tamil is accepted by the API but no Tamil knowledge base or evaluation set exists yet.
- The served model is `base+RAG`; there is no fine-tuned PHOENIX LLM checkpoint.
