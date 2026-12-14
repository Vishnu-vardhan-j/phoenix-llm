# PHOENIX LLM

**PHOENIX Healthcare Intelligence Language Model** — the language intelligence layer of the PHOENIX healthcare platform.

> **Safety notice:** This is clinical *decision support*, not a doctor. The system never claims a definitive diagnosis and never independently prescribes medication. All outputs carry sources, uncertainty, limitations, and a recommendation to consult a qualified professional. No clinical validation is claimed.

## Current status (Phase 0–9 preparation)

- ✅ Hardware assessment and honest capability report (`docs/model_selection.md`)
- ✅ Base model selection with verified license record
- ✅ License manifest and sourcing policy (`data/LICENSE_MANIFEST.yaml`)
- ✅ Deterministic dataset pipeline: license gate, dedup, privacy screen, group splits, versioning
- ✅ Real public-data ingestion: 5,000 records from MedMCQA / MedQA / PubMedQA into a 4,000 / 500 / 500 split
- ✅ Phase 4 skeleton: typed response envelope, prompt templates, swappable generation engine, chunking, embeddings, FAISS retriever, document registry
- ✅ Real CPU inference smoke test passed (3.89 output tok/s, 0.6B fp32; insufficient-sources fallback correctly triggered)
- ✅ Safety input/output gates (emergency, refusal, citation and fallback paths tested)
- ✅ FastAPI service: 14 versioned endpoints, bearer auth, PHI-safe errors, typed envelope
- ✅ Working FAISS RAG index from 200 real PubMedQA abstracts (train split only)
- ✅ End-to-end smoke test: retrieval → CPU generation → cited answer with PubMed links
- ✅ 40 automated tests passing; Ruff clean
- ✅ Evaluation framework with real MedQA test measurements (`docs/evaluation/results.md`)
- ✅ Human-reviewed Tamil ingestion path (no Tamil data exists; status experimental)
- ✅ Docker/compose scaffolding, platform integration contract, production-readiness review — untested locally (Docker absent)
- ✅ QLoRA pilot prepared (real training/merge code + Colab notebook), **not executed** — see `docs/training/qlora_pilot.md`
- ✅ 52 automated tests passing; Ruff clean
- ⬜ Curated clinical knowledge base, expert-reviewed gold set, Tamil evaluation, actual SFT run, verified deployment

**There is no trained PHOENIX LLM model yet.** The served configuration will be `base model + RAG + safety` until an actual QLoRA run completes and passes evaluation.

## Hardware reality

This workstation is CPU-only (i5-13500, 16 GB RAM, ~8 GB free, no GPU). Local fine-tuning is not feasible. Quantized 0.6B–4B inference and CPU RAG are. SFT requires a cloud GPU.

## Commands (explained)

```powershell
# From the repository root. Python 3.14 is already installed; 'py' selects it.
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt -r requirements-dev.txt

# Run the test suite (must be green before any next phase)
.\.venv\Scripts\python.exe -m pytest -q

# Build a validated dataset from raw JSONL files
.\.venv\Scripts\python.exe -m training.prepare_dataset --config configs/training_config.yaml --raw data/raw --out data/validated

# Phase 3: fetch real, license-verified public datasets (uses .venv-ml)
.\.venv-ml\Scripts\python.exe -m training.fetch_public_data --max-per-source 2000
.\.venv-ml\Scripts\python.exe -m training.prepare_dataset --config configs/training_config.yaml --raw data/raw --out data/validated

# Phase 4+: build the RAG index from the train split only
.\.venv-ml\Scripts\python.exe -m rag.ingestion --limit 200

# Phase 6: run the API (set PHOENIX_LLM_INTERNAL_TOKEN in .env first)
.\.venv-ml\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000

# Full ML test suite (includes API integration tests)
.\.venv-ml\Scripts\python.exe -m pytest -q

# Real evaluation on 12 quarantined MedQA test questions
.\.venv-ml\Scripts\python.exe -m evaluation.evaluate --limit 12 --max-tokens 48 --modes base,rag

# Optional: convert human-reviewed Tamil translations (no data exists by default)
.\.venv-ml\Scripts\python.exe -m training.prepare_tamil --input datasets/tam_translated/reviewed.jsonl

# Deployment scaffolding (requires Docker on the target host)
docker compose -f deployment/docker-compose.yml up --build

# QLoRA pilot: validate plan without a GPU, then run on a CUDA host/Colab
.\.venv-ml\Scripts\python.exe -m training.finetune --dry-run
# CUDA only: python -m training.finetune --max-records 2000
```

`--max-per-source` produces a deterministic subset for the pilot; the default is
20,000 for MedMCQA, 8,000 for MedQA and 2,000 for PubMedQA. Official test splits
are written to `data/evaluation/` and are never passed to the training pipeline.
`data/raw/INGESTION_REPORT.json` records source IDs, licenses, row counts and SHA256 hashes.

Git for Windows is installed portably under `%LOCALAPPDATA%\Temp\opencode\mingit64\cmd` (SHA-256 verified). The pinned Python 3.12 ML environment is `.venv-ml`; see `requirements-cpu.txt`. API conventions are documented in `docs/api/conventions.md`.

## Folder structure

`configs/` · `data/` · `datasets/` · `model/` · `training/` · `rag/` · `inference/` · `safety/` · `backend/` · `evaluation/` · `tests/` · `deployment/` · `docs/`

Empty directories keep `.gitkeep` files. Weights, raw data, and `.env` are gitignored.

## Validation before moving to Phase 3

1. `pytest -q` passes.
2. Pipeline excludes unknown-license sources.
3. Dedup removes exact duplicates.
4. Privacy screen masks test identifiers.
5. No source document or content hash appears in two splits.
6. Every validated record has full provenance.

## Publishing to GitHub

The repository is ready to publish. No model weights, datasets, indexes, caches or virtual environments are tracked; Git LFS is not required. Secrets come only from environment variables (see `.env.example`).

```powershell
git remote add origin https://github.com/<owner>/<repo>.git
git branch -M main
git push -u origin main
```

Before pushing, confirm the audit:

```powershell
git status --short                 # must be empty
git ls-files | Select-String 'safetensors|\.gguf|\.venv|\.cache|model/index/'   # must be empty
```

GitHub Actions (`.github/workflows/ci.yml`) runs Ruff and the test suite on push and pull request. Add repository secrets only if deployment is enabled; do not commit tokens.

Licensing: project code is Apache-2.0 (`LICENSE`, `NOTICE`). Third-party model, dataset and library licenses are recorded in `THIRD_PARTY_NOTICES.md`.
