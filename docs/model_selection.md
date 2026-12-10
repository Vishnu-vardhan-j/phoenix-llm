# PHOENIX LLM — Base Model Selection Record

Date: 2026-12-10. License values were read from the live Hugging Face model/dataset API on this date and must be re-checked before download or commercial use.

## Hardware constraint (measured, not assumed)

| Item | Value |
|---|---|
| CPU | Intel i5-13500, 14 cores / 20 threads |
| RAM | 16 GB total, ~8.16 GB free |
| GPU | None (Microsoft Basic Display Adapter; no `nvidia-smi`) |
| Disk | 74 GB free (C:), 150 GB (D:), 158 GB (E:) |
| Python | 3.14.10 via `py`; pip 26.2.2 |
| Git / winget / Docker | Not installed |

Consequence: local QLoRA/full fine-tuning is impossible. Local quantized inference (0.6B–4B) and CPU RAG are feasible. SFT requires a rented GPU (16 GB minimum, 24 GB recommended).

## Candidate comparison

| Model | Params | License | GPU/RAM fit here | Decision |
|---|---|---|---|---|
| Qwen/Qwen3.5-4B | ~4B | apache-2.0 | Q4 ≈ 2.5–3 GB RAM; ~5–12 tok/s (estimate) | **Selected primary** |
| Qwen/Qwen3.5-2B | ~2B | apache-2.0 | Q4 ≈ 1.5 GB | Fallback / low-memory |
| Qwen/Qwen3.5-0.8B | ~0.8B | apache-2.0 | Q4 ≈ 0.5 GB | CI smoke tests |
| Qwen/Qwen3-4B-Instruct-2507 | 4.02B (API `safetensors.total`) | apache-2.0 | Fits | Text-only alternative |
| Qwen/Qwen3.8-27B | 27B | apache-2.0 | Q4 ≈ 15 GB — exceeds free RAM | Cloud only |
| google/gemma-4-E2B-it | 5.12B total (E2B effective) | apache-2.0 per HF tag | Q4 ≈ 2.8 GB | Verify card before commercial use |
| microsoft/Phi-4-mini-instruct | ~3.8B | mit | Fits | Comparison; Tamil not in language list |
| mistralai/Mistral-7B-Instruct-v0.3 | 7B | apache-2.0 | Q4 fits but ~2–4 tok/s | Reference only |
| BioMistral/BioMistral-7B | 7B | apache-2.0 | CPU-slow | Domain reference only |
| epfl-llm/meditron-7b | 7B | llama2 (gated) | — | Excluded pending legal review |
| meta-llama/Llama-3.2-3B-Instruct | 3B | llama3.2 (custom, gated) | Fits technically | Excluded: custom commercial terms |

## Decision

1. **Primary:** `Qwen/Qwen3.5-4B` — Apache-2.0, current (Feb 2026), multilingual, mature tooling, fits ~8 GB free RAM at Q4.
2. **CI:** `Qwen/Qwen3.5-0.8B`.
3. **Embeddings:** `intfloat/multilingual-e5-small` (MIT; explicitly tagged `ta` Tamil and `en`).
4. **No model weights downloaded yet.** `model/registry.yaml` marks all entries `local_weights_present: false`.
5. **Do not call the system "fine-tuned" until** `phoenix-llm-sft-v1` exists with a real training record and passing evaluation.

## Terminology policy

- Pretraining: **not performed**.
- Continued pretraining: **not performed**.
- SFT/QLoRA: **not started**; cloud GPU only.
- RAG + prompt/behavior engineering: implemented locally from Phase 4.
