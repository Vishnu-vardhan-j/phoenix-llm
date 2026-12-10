"""Convert human-reviewed Tamil translations into PHOENIX raw JSONL.

This script does NOT generate translations. It only accepts records that a
named human reviewer has checked. If no reviewed input exists, it writes no
data and says so explicitly. Tamil remains experimental until evaluated.
"""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

REQUIRED = (
    "id",
    "english_instruction",
    "tamil_instruction",
    "english_output",
    "tamil_output",
    "source_document_id",
    "license",
    "reviewed_by",
    "reviewed_at",
)


def load_records(path: str | Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSON at {path}:{line_number}: {exc}") from exc
            if not isinstance(record, dict):
                raise TypeError(f"expected object at {path}:{line_number}")
            records.append(record)
    return records


def convert(
    records: list[dict[str, Any]],
    manifest: dict[str, Any],
    source_id: str = "phoenix_tamil_translated",
) -> tuple[list[dict[str, Any]], list[str]]:
    allowed = set(manifest["allowed_licenses"])
    sources = {
        source["id"]: source
        for source in manifest["sources"]
        if source.get("allowed_for_training") is True
    }
    converted: list[dict[str, Any]] = []
    rejected: list[str] = []

    for record in records:
        missing = [field for field in REQUIRED if not record.get(field)]
        if missing:
            rejected.append(f"{record.get('id', '<no id>')}:missing:{','.join(missing)}")
            continue
        if record["license"] not in allowed:
            rejected.append(f"{record['id']}:license_not_allowed")
            continue
        if source_id not in sources:
            rejected.append(f"{record['id']}:source_not_verified")
            continue
        task = record.get("task", "medical_qa")
        if task not in sources[source_id].get("allowed_tasks", []):
            rejected.append(f"{record['id']}:task_not_allowed")
            continue

        converted.append(
            {
                "id": record["id"],
                "task": task,
                "instruction": record["tamil_instruction"],
                "input": "",
                "output": record["tamil_output"],
                "source_id": source_id,
                "source_url": record.get("source_url") or sources[source_id].get("url"),
                "source_document_id": record["source_document_id"],
                "language": "ta",
                "translation": True,
                "english_instruction": record["english_instruction"],
                "english_output": record["english_output"],
                "synthetic": False,
                "reviewed_by": record["reviewed_by"],
                "reviewed_at": record["reviewed_at"],
                "english_source_license": record["license"],
            }
        )
    return converted, rejected


def main() -> int:
    parser = argparse.ArgumentParser(description="Convert reviewed Tamil translations to raw JSONL.")
    parser.add_argument("--input", default="datasets/tam_translated/reviewed.jsonl")
    parser.add_argument("--manifest", default="data/LICENSE_MANIFEST.yaml")
    parser.add_argument("--output", default="data/raw/tamil_translated.jsonl")
    args = parser.parse_args()

    if not Path(args.input).is_file():
        print("No reviewed Tamil translations found. No data written. Tamil remains experimental.")
        return 0

    manifest = yaml.safe_load(Path(args.manifest).read_text(encoding="utf-8"))
    converted, rejected = convert(load_records(args.input), manifest)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="\n") as handle:
        for record in converted:
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
    print(
        json.dumps(
            {
                "generated_at": datetime.now(UTC).isoformat(),
                "accepted": len(converted),
                "rejected": rejected,
                "output": str(output),
                "note": "Tamil quality is experimental until a validated evaluation set exists.",
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
