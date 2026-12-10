# Integration with the PHOENIX healthcare platform

PHOENIX LLM is a separate service. The platform must not import model code directly.

## Call path

```
PHOENIX platform (FastAPI modular monolith)
  backend/app/integrations/ai_adapters/phoenix_llm_adapter.py
    -> HTTP: POST /api/v1/llm/chat | /medical-qa | /report-explanation | ...
    -> Authorization: Bearer <service token>
  phoenix-llm service
    -> safety -> RAG -> generation -> validation
    -> typed LLMResponse envelope
```

## Contract

- Request DTOs are in `backend/schemas/llm.py`; the response is `inference/response_envelope.py::LLMResponse`.
- The adapter must display `answer`, `evidence[]`, `sources[]`, `uncertainty`, `limitations[]`, and `recommended_follow_up` separately. Extracted facts must never be visually merged with generated interpretations.
- Unknown `[Snn]` citations are removed by the service; the adapter must not add its own citations.
- If `uncertainty == "insufficient_sources"`, the UI must show the missing-data warning, not a diagnosis-style card.

## Identity and privacy

- The service currently uses a shared internal token. In production it must validate platform JWT + RBAC claims and enforce patient/doctor scope.
- Never send patient identifiers to this service during development. Use synthetic records only.
- The service logs no prompt or answer bodies; errors are generic.

## Capability mapping

| Platform module | PHOENIX LLM endpoint |
|---|---|
| Medical knowledge assistant | `/llm/medical-qa`, `/rag/query` |
| Report explanation | `/llm/report-explanation` |
| Document summarization | `/llm/summarize` |
| Clinical knowledge retrieval | `/rag/query` + `/llm/chat` |
| Voice symptom analyzer | `/llm/chat` with `task=conversation` |
| Explainable responses | every generation endpoint returns the full envelope |

## Not integrated yet

No working adapter file exists in the platform repository. This document specifies the interface; implementation belongs to the platform project.
