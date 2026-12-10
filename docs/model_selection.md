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
2. **CI (original):** `Qwen/Qwen3.5-0.8B` GGUF — downloaded and SHA-256 verified, but the prebuilt `llama-cpp-python` wheel triggers an illegal-instruction error on this i5-13500 and there is no compiler to rebuild it. Status: verified artifact, incompatible on this CPU.
3. **CI (actual runtime):** `Qwen/Qwen3-0.6B` text-only checkpoint (Apache-2.0), run through `TransformersEngine` on CPU. 1.43 GB safetensors, SHA-256 `f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b`.
4. **Primary serving:** `Qwen/Qwen3.5-4B` GGUF (3.03 GB Q4_K_M) — **not downloaded yet**, pending a compatible runtime and your approval.
5. **Embeddings:** `intfloat/multilingual-e5-small` (MIT; explicitly tagged `ta` Tamil and `en`).
6. **Do not call the system "fine-tuned" until** `phoenix-llm-sft-v1` exists with a real training record and passing evaluation.

## Measured inference (not estimates)

Command: `python -m evaluation.inference_bench --engine transformers --model model/base_model/qwen3-0.6b-hf --max-tokens 64`

| Metric | Measured value |
|---|---|
| Prompt tokens | 169 |
| Output tokens | 13 |
| Elapsed | 3.345 s |
| Output tokens/s | **3.89** (second run: 4.00 with 32 max tokens) |
| Device | CPU, float32 |
| Output | "The available sources do not contain enough information to answer this reliably." |

The output is the designed insufficient-sources fallback (no evidence passed), not a failure. This is a single-run local measurement, not a clinical or comparative benchmark.

## Terminology policy

- Pretraining: **not performed**.
- Continued pretraining: **not performed**.
- SFT/QLoRA: **not started**; cloud GPU only.
- RAG + prompt/behavior engineering: implemented locally from Phase 4.
