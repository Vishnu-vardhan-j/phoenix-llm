# QLoRA Pilot — prepared, not executed

Date: 2026-12-10. This document describes a runnable plan. **No training has been performed in this project.**

## Why a pilot

- This workstation has no GPU; QLoRA's 4-bit path (`bitsandbytes`) requires CUDA.
- A T4 (16 GB) or better is sufficient for a 0.6B QLoRA pilot. The 4B serving model would need a larger GPU.
- The pilot is a capability check, not a clinical model.

## What is ready

| File | Purpose |
|---|---|
| `configs/training_config.yaml` → `sft:` | Dataset version, LoRA hyperparameters, output path |
| `training/finetune.py` | Real SFT with `SFTTrainer`, 4-bit NF4 quantization, lazy CUDA imports, `run_report.json` |
| `training/merge_adapter.py` | Merges only after checking `run_report.json` status `completed` |
| `notebooks/qlora_pilot.ipynb` | Colab-ready sequence (clone → install → GPU check → dry run → train → merge → evaluate) |
| `requirements-train.txt` | CUDA-only dependency set (includes bitsandbytes) |
| `tests/unit/test_finetune_config.py` | Validates config, dry run and the anti-fake merge guard |

## Commands (explain before running)

```bash
# 1. On a CUDA host / Colab, after cloning the repository:
pip install -r requirements-train.txt

# 2. Verify everything without training (runs on CPU):
python -m training.finetune --dry-run

# 3. Real training (CUDA required; writes adapter + run_report.json):
python -m training.finetune --max-records 2000

# 4. Merge only when the report says status=completed:
python -m training.merge_adapter

# 5. Evaluate the merged checkpoint against the recorded baseline:
PHOENIX_LLM_MODEL_DIR=model/fine_tuned/qwen3-0.6b-qlora-pilot \
python -m evaluation.evaluate --limit 12 --max-tokens 48 --modes rag
```

## Memory estimate (to be verified by the run report)

For 4-bit QLoRA on 0.6B: ~0.4 GB base weights + ~1–2 GB LoRA optimizer/activations + overhead ≈ 4–6 GB VRAM. T4 (16 GB) is comfortable. Actual usage is recorded in `run_report.json` via `torch.cuda.max_memory_allocated()`.

## Claiming rules

1. `model/registry.yaml` entry `qwen3-0.6b-qlora-pilot` stays `planned_not_executed` until a real `run_report.json` exists.
2. `phoenix-llm-sft-v1` stays `not_started` until the pilot passes evaluation and is reviewed.
3. Even a completed run is **not** clinically validated. The evaluation report must be reviewed before any model status changes.
4. No patient data is used; training data is public, license-verified exam/research text only.
