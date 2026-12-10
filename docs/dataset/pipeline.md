# Dataset Pipeline

## Stages

`raw/` -> license gate -> cleaning -> dedup -> privacy screen -> validation -> group split -> DVC-style version -> `validated/`

Every stage is deterministic given the config and seed. Outputs are JSONL plus a `manifest.json` containing counts, hashes, config version, and split assignment.

## Source gating

`data/LICENSE_MANIFEST.yaml` is authoritative. A record is accepted only when:
- its `source_id` exists in the manifest,
- `allowed_for_training` is true,
- its license is in `allowed_licenses`,
- its task is in that source's `allowed_tasks`.

Unknown licenses (e.g. `bigbio/med_qa` at time of writing) are excluded by construction.

## Contamination control

Records are grouped by `source_document_id` (fallback `source_id`) **before** splitting. All records from one source document land in the same split. A post-write assertion verifies no content hash and no group appears in two splits.

## Privacy screen

Masks emails, Indian phone numbers, Aadhaar-like 12-digit numbers, ABHA-like patterns, and explicit MRN/Patient-ID labels. Masked values are replaced with `[REDACTED_*]` flags. This is a safety net, not a guarantee; human review is still required before any real-world use. All Phase 1–2 fixtures are synthetic and explicitly labeled `synthetic: true`.

## Provenance fields on every validated record

`id, task, instruction, input, output, source_id, source_url, license, synthetic, reviewed_by, source_document_id, split, content_sha256, dataset_version, privacy_flags

## Real-data ingestion (Phase 3)

`training/fetch_public_data.py` downloads **only** sources with `allowed_for_training: true` in the license manifest:

| Key | Dataset | License | Pilot limit |
|---|---|---|---|
| `medmcqa` | `openlifescienceai/medmcqa` | apache-2.0 | 20,000 |
| `medqa` | `GBaker/MedQA-USMLE-4-options` | cc-by-4.0 | 8,000 |
| `pubmedqa` | `qiaojin/PubMedQA` (`pqa_labeled`) | mit | 2,000 |

Only the **train** split is written to `data/raw/`. Official **test** splits are written to `data/evaluation/` and never enter the training pipeline. Sampling is deterministic (SHA256 of record id). A report at `data/raw/INGESTION_REPORT.json` records source IDs, licenses, counts and file hashes.

These are public examination/research datasets, not patient records. They are educational in nature and are not a source of clinical guidance.`
