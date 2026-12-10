"""Merge a completed QLoRA adapter into a standalone checkpoint.

Refuses to proceed unless the adapter directory contains a real run_report.json
with status 'completed'. No merge is performed locally.
"""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml


def load_config(path: str | Path) -> dict[str, Any]:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def check_run_report(adapter_dir: str | Path) -> dict[str, Any]:
    path = Path(adapter_dir) / "run_report.json"
    if not path.is_file():
        raise FileNotFoundError(
            f"No run_report.json in {adapter_dir}; No training has been verified. Refusing to merge."
        )
    report = json.loads(path.read_text(encoding="utf-8"))
    if report.get("status") != "completed":
        raise ValueError("Training report is not 'completed'; refusing to claim a fine-tuned model.")
    return report


def merge(
    base_model_id: str,
    adapter_dir: str | Path,
    output_dir: str | Path,
    dtype: str = "float16",
) -> dict[str, Any]:
    run_report = check_run_report(adapter_dir)

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    base = AutoModelForCausalLM.from_pretrained(
        base_model_id, dtype=getattr(torch, dtype), device_map="cpu"
    )
    tokenizer = AutoTokenizer.from_pretrained(base_model_id)
    adapted = PeftModel.from_pretrained(base, str(adapter_dir))
    merged = adapted.merge_and_unload()
    merged.save_pretrained(str(destination))
    tokenizer.save_pretrained(str(destination))

    result = {
        "status": "merged",
        "merged_at": datetime.now(UTC).isoformat(),
        "base_model_id": base_model_id,
        "adapter_dir": str(adapter_dir),
        "output_dir": str(destination),
        "training_records": run_report.get("records"),
        "note": "Evaluate this checkpoint before changing any model registry status.",
    }
    (destination / "merge_report.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description="Merge a verified QLoRA adapter.")
    parser.add_argument("--config", default="configs/training_config.yaml")
    parser.add_argument("--adapter-dir", default=None)
    parser.add_argument("--output-dir", default="model/fine_tuned/qwen3-0.6b-qlora-pilot")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    config = load_config(repo_root / args.config)["sft"]
    adapter_dir = args.adapter_dir or config["output_dir"]
    result = merge(
        config["base_model_id"],
        repo_root / adapter_dir,
        repo_root / args.output_dir,
        config.get("compute_dtype", "float16"),
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
