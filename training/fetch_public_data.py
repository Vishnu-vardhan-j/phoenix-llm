"""Fetch license-verified public medical datasets into PHOENIX raw JSONL.

Only sources that appear in data/LICENSE_MANIFEST.yaml with
allowed_for_training=true may be ingested. Official test splits are written to
data/evaluation/ and are NEVER passed to the training dataset pipeline.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

from datasets import load_dataset

SOURCE_SPECS: dict[str, dict[str, Any]] = {
    "medmcqa": {
        "hf_id": "openlifescienceai/medmcqa",
        "config": "default",
        "split": "train",
        "eval_split": "test",
        "source_id": "openlifescienceai/medmcqa",
        "task": "medical_qa",
        "limit": 20000,
    },
    "medqa": {
        "hf_id": "GBaker/MedQA-USMLE-4-options",
        "config": "default",
        "split": "train",
        "eval_split": "test",
        "source_id": "GBaker/MedQA-USMLE-4-options",
        "task": "medical_qa",
        "limit": 8000,
    },
    "pubmedqa": {
        "hf_id": "qiaojin/PubMedQA",
        "config": "pqa_labeled",
        "split": "train",
        "eval_split": "test",
        "source_id": "qiaojin/PubMedQA",
        "task": "evidence_grounded_qa",
        "limit": 2000,
    },
}

LETTERS = ("A", "B", "C", "D")


def stable_id(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:20]


def as_record(source_key: str, spec: dict[str, Any], row: dict[str, Any], index: int) -> dict[str, Any]:
    source_id = spec["source_id"]
    task = spec["task"]

    if source_key == "medmcqa":
        options = [row.get("opa"), row.get("opb"), row.get("opc"), row.get("opd")]
        choice = row.get("cop")
        if choice is None or not 0 <= int(choice) < len(options):
            raise ValueError("invalid MedMCQA answer index")
        item_id = stable_id(str(row.get("id") or index))
        question = str(row.get("question") or "").strip()
        options_text = "\n".join(
            f"{LETTERS[i]}. {value}" for i, value in enumerate(options) if value is not None
        )
        explanation = str(row.get("exp") or "").strip()[:2000]
        answer = f"Correct option: {LETTERS[int(choice)]}. {options[int(choice)]}"
        if explanation:
            answer += f"\nExplanation: {explanation}"
        return {
            "id": f"medmcqa-{item_id}",
            "task": task,
            "instruction": "Answer this medical examination question using the options provided.",
            "input": f"Question: {question}\n{options_text}",
            "output": answer,
            "source_id": source_id,
            "source_url": "https://huggingface.co/datasets/openlifescienceai/medmcqa",
            "source_document_id": f"medmcqa:q:{item_id}",
            "synthetic": False,
            "reviewed_by": None,
        }

    if source_key == "medqa":
        answer = str(row.get("answer") or "").strip()
        question = str(row.get("question") or "").strip()
        options = row.get("options") or {}
        options_text = "\n".join(
            f"{letter}. {options[letter]}" for letter in LETTERS if options.get(letter)
        )
        item_id = stable_id(question)
        return {
            "id": f"medqa-{item_id}",
            "task": task,
            "instruction": "Answer this medical examination question using the options provided.",
            "input": f"Question: {question}\n{options_text}",
            "output": answer,
            "source_id": source_id,
            "source_url": "https://huggingface.co/datasets/GBaker/MedQA-USMLE-4-options",
            "source_document_id": f"medqa:q:{item_id}",
            "synthetic": False,
            "reviewed_by": None,
        }

    if source_key == "pubmedqa":
        context = row.get("context") or {}
        contexts = context.get("contexts") or []
        question = str(row.get("question") or "").strip()
        long_answer = str(row.get("long_answer") or "").strip()
        decision = str(row.get("final_decision") or "").strip()
        pubid = str(row.get("pubid") or index)
        return {
            "id": f"pubmedqa-{pubid}",
            "task": task,
            "instruction": "Based only on the abstract, answer the research question with yes, no, or maybe and quote the supporting conclusion.",
            "input": f"Question: {question}\n\nAbstract:\n" + "\n\n".join(str(c) for c in contexts),
            "output": f"{long_answer}\n\nFinal decision: {decision}",
            "source_id": source_id,
            "source_url": f"https://pubmed.ncbi.nlm.nih.gov/{pubid}/",
            "title": question[:300],
            "source_document_id": f"pubmedqa:{pubid}",
            "synthetic": False,
            "reviewed_by": None,
        }

    raise KeyError(f"unknown source key: {source_key}")


def deterministic_sample(records: list[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
    if limit <= 0 or len(records) <= limit:
        return records
    ordered = sorted(records, key=lambda record: stable_id(str(record["id"])))
    return ordered[:limit]


def write_jsonl(records: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_verified_sources(manifest_path: Path) -> dict[str, Any]:
    import yaml

    manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    return {
        source["id"]: source
        for source in manifest["sources"]
        if source.get("allowed_for_training") is True
        and source.get("license") in manifest["allowed_licenses"]
    }


def ingest(
    source_key: str,
    spec: dict[str, Any],
    verified: dict[str, Any],
    cache_dir: Path,
    raw_dir: Path,
    eval_dir: Path,
    max_per_source: int | None,
) -> dict[str, Any]:
    if spec["source_id"] not in verified:
        raise ValueError(f"source {spec['source_id']} is not license-verified; refusing to ingest")

    dataset = load_dataset(
        spec["hf_id"], spec["config"], split=spec["split"], cache_dir=str(cache_dir)
    )
    rows = [dict(row) for row in dataset]
    records: list[dict[str, Any]] = []
    for index, row in enumerate(rows):
        try:
            records.append(as_record(source_key, spec, row, index))
        except (ValueError, KeyError, TypeError):
            continue

    limit = max_per_source if max_per_source is not None else int(spec["limit"])
    records = deterministic_sample(records, limit)
    train_path = raw_dir / f"{source_key}.jsonl"
    write_jsonl(records, train_path)

    eval_path: Path | None = None
    eval_error: str | None = None
    try:
        test_rows = load_dataset(
            spec["hf_id"], spec["config"], split=spec["eval_split"], cache_dir=str(cache_dir)
        )
        test_records = []
        for index, row in enumerate(test_rows):
            try:
                test_records.append(as_record(source_key, spec, dict(row), index))
            except (ValueError, KeyError, TypeError):
                continue
        eval_path = eval_dir / f"{source_key}_test.jsonl"
        write_jsonl(test_records, eval_path)
    except (ValueError, OSError, RuntimeError) as exc:
        # An evaluation split may not exist; that must never fail training ingest.
        eval_error = str(exc)[:200]
        test_records = []

    return {
        "source_key": source_key,
        "hf_id": spec["hf_id"],
        "license": verified[spec["source_id"]]["license"],
        "hf_rows": len(rows),
        "accepted_records": len(records),
        "train_file": str(train_path),
        "train_sha256": file_sha256(train_path),
        "eval_file": str(eval_path) if eval_path else None,
        "eval_records": len(test_records),
        "eval_note": eval_error
        or (
            "official test split has no usable answer key (e.g. cop=-1); not used for evaluation"
            if eval_path and not test_records
            else None
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Ingest license-verified public medical datasets.")
    parser.add_argument("--manifest", default="data/LICENSE_MANIFEST.yaml")
    parser.add_argument("--raw-dir", default="data/raw")
    parser.add_argument("--eval-dir", default="data/evaluation")
    parser.add_argument("--cache-dir", default=".cache/huggingface")
    parser.add_argument("--max-per-source", type=int, default=None)
    parser.add_argument(
        "--sources", default=",".join(SOURCE_SPECS), help="comma-separated source keys"
    )
    args = parser.parse_args()

    verified = load_verified_sources(Path(args.manifest))
    reports = []
    for key in [item.strip() for item in args.sources.split(",") if item.strip()]:
        if key not in SOURCE_SPECS:
            raise ValueError(f"unknown source key: {key}")
        reports.append(
            ingest(
                key,
                SOURCE_SPECS[key],
                verified,
                Path(args.cache_dir),
                Path(args.raw_dir),
                Path(args.eval_dir),
                args.max_per_source,
            )
        )

    report = {
        "generated_at": datetime.now(UTC).isoformat(),
        "note": "All records are public/exam data, not patient records. Test splits are quarantined.",
        "sources": reports,
    }
    report_path = Path(args.raw_dir) / "INGESTION_REPORT.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
