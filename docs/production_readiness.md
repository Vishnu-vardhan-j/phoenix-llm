# Production-readiness review

Date: 2026-12-10. Status: **not production ready**.

| Area | Status | Gap |
|---|---|---|
| Functional service | Partial | Safety, RAG, API and evaluation work on CPU with a 0.6B base model |
| Clinical validation | ❌ | No clinician-reviewed gold set; no accuracy claim permitted |
| Knowledge base | ❌ | Two small prototype indexes; not curated, not versioned for clinical use |
| Model | ❌ | No fine-tuned checkpoint; `phoenix-llm-sft-v1` status `not_started` |
| Multilingual | ⚠️ | Tamil ingestion path exists for human-reviewed translations; no data, no evaluation |
| Authentication | ⚠️ | Shared internal token, not platform JWT/RBAC |
| HTTPS / TLS | ❌ | None; local HTTP only |
| Rate limiting | ❌ | None |
| Monitoring / alerting | ❌ | None |
| Secrets | ⚠️ | Env-only token; no secret manager |
| Logging | ✅ | PHI-safe generic errors; no prompt/answer bodies logged |
| Docker | ⚠️ | Scaffolding written, not executed (Docker absent locally) |
| Backups | ❌ | Indexes are rebuildable; no backup policy |
| Dependency security | ⚠️ | `diskcache` transitive CVE documented; local cache must stay trusted |
| Retrieval evaluation | ⚠️ | Uncalibrated scores; no relevance labels or reranker |
| Tests | ✅ | 52 automated tests, Ruff clean at time of writing |

## Gates before any real deployment

1. Clinician-reviewed evaluation set and independent validation report.
2. Curated, licensed, versioned clinical knowledge base with last-verified dates.
3. Cloud GPU decision and, if pursued, a completed and evaluated QLoRA run.
4. Platform JWT/RBAC integration, HTTPS, rate limiting, secrets manager.
5. Monitoring, alerting, backup and incident response runbook.
6. Docker build and smoke test on a host that actually has Docker.
