"""Load the quarantined MedQA official test split for evaluation only."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


def load_test_records(path: str | Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            if record.get("input") and record.get("output"):
                records.append(record)
    return records


def deterministic_sample(records: list[dict[str, Any]], limit: int | None) -> list[dict[str, Any]]:
    if limit is None or len(records) <= limit:
        return records
    ordered = sorted(
        records,
        key=lambda record: hashlib.sha256(str(record.get("id", "")).encode("utf-8")).hexdigest(),
    )
    return ordered[:limit]
