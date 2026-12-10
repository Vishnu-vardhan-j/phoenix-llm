"""QLoRA supervised fine-tuning. CUDA/PEFT imports are lazy.

This module is prepared, not executed locally. A real run must produce
model/checkpoints/.../run_report.json before any "fine-tuned" claim is made.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

REQUIRED_SFT_KEYS = (
    "base_model_id",
    "dataset_version",
    "train_file",
    "max_seq_len",
    "lora_r",
    "lora_alpha",
    "learning_rate",
    "epochs",
    "output_dir",
)


def load_config(path: str | Path) -> dict[str, Any]:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict) or "sft" not in data:
        raise ValueError("training config must define an 'sft' section")
    return data


def _to_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _to_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def validate_sft_config(config: dict[str, Any]) -> list[str]:
    sft = config["sft"]
    errors: list[str] = []
    for key in REQUIRED_SFT_KEYS:
        if sft.get(key) is None:
            errors.append(f"missing:{key}")
    if sft.get("method") != "qlora":
        errors.append("method_must_be_qlora")
    if not 0 < _to_int(sft.get("lora_r")) <= 256:
        errors.append("invalid_lora_r")
    if _to_float(sft.get("learning_rate")) <= 0:
        errors.append("invalid_learning_rate")
    if _to_int(sft.get("epochs")) <= 0:
        errors.append("invalid_epochs")
    return errors


def file_sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_records(path: str | Path, seed: int, limit: int | None = None) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            if record.get("instruction") and record.get("output"):
                records.append(record)
    ordered = sorted(
        records,
        key=lambda item: hashlib.sha256(f"{seed}:{item.get('id','')}".encode()).hexdigest(),
    )
    return ordered[:limit] if limit else ordered


def format_examples(records: list[dict[str, Any]], tokenizer: Any) -> list[str]:
    texts: list[str] = []
    for record in records:
        user = record["instruction"]
        if record.get("input"):
            user += "\n\n" + record["input"]
        messages = [
            {"role": "user", "content": user},
            {"role": "assistant", "content": record["output"]},
        ]
        try:
            texts.append(
                tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=False,
                    enable_thinking=False,
                )
            )
        except TypeError:
            texts.append(
                tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=False
                )
            )
    return texts


def dry_run(config: dict[str, Any], repo_root: Path) -> dict[str, Any]:
    errors = validate_sft_config(config)
    sft = config["sft"]
    train_path = repo_root / sft["train_file"]
    if not train_path.is_file():
        errors.append("train_file_missing")
    records = load_records(train_path, int(config.get("seed", 42))) if train_path.is_file() else []
    return {
        "status": "dry_run",
        "errors": errors,
        "planned": {key: sft.get(key) for key in REQUIRED_SFT_KEYS},
        "records_available": len(records),
        "dataset_sha256": file_sha256(train_path) if train_path.is_file() else None,
        "note": "No GPU was used and no weights were trained. Run on CUDA to create a checkpoint.",
    }


def train(config: dict[str, Any], repo_root: Path, max_records: int | None = None) -> dict[str, Any]:
    errors = validate_sft_config(config)
    if errors:
        raise ValueError("invalid training config: " + ", ".join(errors))

    import torch
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from trl import SFTConfig, SFTTrainer

    from datasets import Dataset

    if not torch.cuda.is_available():
        raise RuntimeError("QLoRA requires a CUDA GPU. No training was performed.")

    sft = config["sft"]
    dtype = getattr(torch, sft["compute_dtype"])
    train_path = repo_root / sft["train_file"]
    tokenizer = AutoTokenizer.from_pretrained(sft["base_model_id"])
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    records = load_records(train_path, int(config.get("seed", 42)), limit=max_records)
    texts = format_examples(records, tokenizer)
    dataset = Dataset.from_dict({"text": texts})

    quantization = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type=sft["quant_type"],
        bnb_4bit_compute_dtype=dtype,
        bnb_4bit_use_double_quant=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        sft["base_model_id"],
        quantization_config=quantization,
        device_map={"": 0},
        dtype=dtype,
    )
    model.config.use_cache = False

    lora = LoraConfig(
        r=int(sft["lora_r"]),
        lora_alpha=int(sft["lora_alpha"]),
        lora_dropout=float(sft.get("lora_dropout", 0.05)),
        target_modules=list(sft["target_modules"]),
        task_type="CAUSAL_LM",
        bias="none",
    )
    output_dir = repo_root / sft["output_dir"]
    training_args = SFTConfig(
        output_dir=str(output_dir),
        max_length=int(sft["max_seq_len"]),
        num_train_epochs=float(sft["epochs"]),
        per_device_train_batch_size=int(sft["per_device_batch_size"]),
        gradient_accumulation_steps=int(sft["gradient_accumulation_steps"]),
        learning_rate=float(sft["learning_rate"]),
        optim=str(sft["optimizer"]),
        bf16=(sft["compute_dtype"] == "bfloat16"),
        fp16=(sft["compute_dtype"] == "float16"),
        logging_steps=10,
        save_strategy="epoch",
        seed=int(config.get("seed", 42)),
        report_to="none",
        packing=False,
    )
    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        peft_config=lora,
        processing_class=tokenizer,
    )
    started = datetime.now(UTC)
    result = trainer.train()
    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))

    report = {
        "status": "completed",
        "started_at": started.isoformat(),
        "finished_at": datetime.now(UTC).isoformat(),
        "base_model_id": sft["base_model_id"],
        "dataset_version": sft["dataset_version"],
        "dataset_sha256": file_sha256(train_path),
        "records": len(records),
        "training_loss": float(result.training_loss) if hasattr(result, "training_loss") else None,
        "max_gpu_memory_bytes": torch.cuda.max_memory_allocated(),
        "checkpoint_dir": str(output_dir),
        "note": "QLoRA adapter only. Merge and evaluate before any fine-tuned claim.",
    }
    report_path = output_dir / "run_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="QLoRA SFT pilot for PHOENIX LLM.")
    parser.add_argument("--config", default="configs/training_config.yaml")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--max-records", type=int, default=None)
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    config = load_config(repo_root / args.config)
    report = dry_run(config, repo_root) if args.dry_run else train(config, repo_root, args.max_records)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
