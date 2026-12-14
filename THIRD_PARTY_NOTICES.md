# Third-party notices

License information was verified from the upstream model/dataset APIs and PyPI metadata on 2026-12-10. Re-check before commercial use. This repository does **not** redistribute model weights or datasets.

## Models

| Component | Source | License |
|---|---|---|
| Qwen3-0.6B (local CI runtime) | `Qwen/Qwen3-0.6B` | Apache-2.0 |
| Qwen3.5-0.8B (verified GGUF, incompatible with dev CPU) | `ggml-org/Qwen3.5-0.8B-GGUF` | Apache-2.0 |
| Qwen3.5-4B (candidate, not downloaded) | `ggml-org/Qwen3.5-4B-GGUF` | Apache-2.0 |
| multilingual-e5-small (RAG embeddings) | `intfloat/multilingual-e5-small` | MIT |

## Datasets

| Component | Source | License |
|---|---|---|
| MedMCQA | `openlifescienceai/medmcqa` | Apache-2.0 |
| MedQA (USMLE 4 options) | `GBaker/MedQA-USMLE-4-options` | CC-BY-4.0 |
| PubMedQA | `qiaojin/PubMedQA` | MIT |

Excluded pending license verification: `bigbio/med_qa` (unknown), MedlinePlus, WHO publications, PubMed articles without explicit CC/OA licenses.

## Libraries

PyTorch, Transformers, Datasets, PEFT, TRL, Accelerate, sentence-transformers, FAISS (CPU), llama-cpp-python, FastAPI, Uvicorn, Pydantic, PyYAML, httpx, pytest, pytest-cov and Ruff are used under their respective open-source licenses. `bitsandbytes` is required only for CUDA QLoRA and is not installed on the CPU workstation.

`diskcache` 5.6.3 (transitive dependency of llama-cpp-python) is Apache-2.0 but has a documented pickle-based cache vulnerability (CVE-2025-69872 / GHSA-w8v5-vhqr-4h9v; no fixed release listed). The cache directory is local and must never be writable by untrusted users. See `docs/security/dependency_notes.md`.

## Verification records

SHA-256 values for downloaded artifacts are recorded in `docs/security/dependency_notes.md` and `model/registry.yaml`.
