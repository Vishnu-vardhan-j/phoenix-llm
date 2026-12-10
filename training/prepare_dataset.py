"""Deterministic, provenance-preserving dataset preparation for PHOENIX LLM.

Pipeline: raw JSONL -> license gate -> normalize -> dedup -> privacy screen
-> validate -> group split -> versioned validated JSONL + manifest.

No medical data is fabricated here. All sample inputs used in tests are
synthetic fixtures and are labeled as such.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import unicodedata
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import yaml

REQUIRED_FIELDS = ("id", "task", "instruction", "output", "source_id")
TEXT_FIELDS = ("instruction", "input", "output")

# Ordered: longer / more specific identifiers first so they are replaced
# before shorter numeric patterns can partially match them.
PRIVACY_PATTERNS: tuple[tuple[str, re.Pattern[str], str], ...] = (
    ("EMAIL", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"), "[REDACTED_EMAIL]"),
    ("ABHA", re.compile(r"\b\d{2}[-\s]?\d{4}[-\s]?\d{4}[-\s]?\d{4}\b"), "[REDACTED_ABHA]"),
    ("AADHAAR", re.compile(r"\b\d{4}[-\s]?\d{4}[-\s]?\d{4}\b"), "[REDACTED_AADHAAR]"),
    ("PHONE_IN", re.compile(r"(?:\+?91[-\s]?)?[6-9]\d{9}\b"), "[REDACTED_PHONE]"),
    ("MRN", re.compile(r"\b(?:MRN|MR\.?\s*No|Patient\s*ID)\s*[:#]?\s*[A-Z0-9-]{4,}\b", re.IGNORECASE), "[REDACTED_MRN]"),
)


def load_yaml(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise TypeError(f"Expected a YAML mapping in {path}")
    return data


def load_manifest(path: str | Path) -> dict[str, Any]:
    manifest = load_yaml(path)
    if "sources" not in manifest or "allowed_licenses" not in manifest:
        raise ValueError("License manifest must define 'sources' and 'allowed_licenses'")
    return manifest


def active_sources(manifest: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Sources that passed license verification and are allowed for training."""
    allowed = set(manifest["allowed_licenses"])
    return {
        source["id"]: source
        for source in manifest["sources"]
        if source.get("allowed_for_training") is True and source.get("license") in allowed
    }


def load_raw(raw_dir: str | Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for path in sorted(Path(raw_dir).glob("*.jsonl")):
        with path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"{path}:{line_number}: invalid JSON: {exc}") from exc
                if not isinstance(record, dict):
                    raise TypeError(f"{path}:{line_number}: expected a JSON object")
                record["_source_file"] = path.name
                record["_line"] = line_number
                records.append(record)
    return records


def normalize_text(value: Any) -> str:
    if value is None:
        return ""
    if not isinstance(value, str):
        value = str(value)
    value = unicodedata.normalize("NFKC", value)
    value = value.replace("\r\n", "\n").replace("\r", "\n")
    value = "\n".join(line.rstrip() for line in value.split("\n")).strip()
    return re.sub(r"\n{3,}", "\n\n", value)


def content_hash(record: dict[str, Any]) -> str:
    payload = json.dumps(
        [normalize_text(record.get(field)) for field in TEXT_FIELDS],
        ensure_ascii=False,
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def privacy_screen(record: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """Mask identifiers in text fields; return cleaned record and flags."""
    cleaned = dict(record)
    flags: list[str] = []
    for field in TEXT_FIELDS:
        value = normalize_text(cleaned.get(field))
        for name, pattern, replacement in PRIVACY_PATTERNS:
            value, count = pattern.subn(replacement, value)
            if count:
                flags.append(f"{field}:{name}")
        cleaned[field] = value
    cleaned["privacy_flags"] = sorted(set(flags))
    return cleaned, flags


def validate_record(
    record: dict[str, Any],
    config: dict[str, Any],
    sources: dict[str, dict[str, Any]],
) -> list[str]:
    errors: list[str] = []
    for field in REQUIRED_FIELDS:
        if not record.get(field):
            errors.append(f"missing:{field}")

    source_id = record.get("source_id")
    if source_id is not None and source_id not in sources:
        errors.append("source_not_verified")

    task = record.get("task")
    allowed_tasks = set(config.get("allowed_tasks", []))
    if task not in allowed_tasks:
        errors.append("task_not_allowed")

    source = sources.get(source_id, {})
    if task and task not in source.get("allowed_tasks", []):
        errors.append("task_not_allowed_for_source")

    if source.get("license") == "synthetic-internal" and record.get("synthetic") is not True:
        errors.append("synthetic_source_requires_synthetic_flag")

    limits = config.get("limits", {})
    for field, limit_key in (
        ("instruction", "max_instruction_chars"),
        ("input", "max_input_chars"),
        ("output", "max_output_chars"),
    ):
        maximum = limits.get(limit_key)
        if maximum is not None and len(normalize_text(record.get(field))) > int(maximum):
            errors.append(f"too_long:{field}")
    return errors


def allocate_group_counts(total: int, splits: dict[str, Any]) -> dict[str, int]:
    """Largest-remainder allocation that keeps a held-out split when possible."""
    names = ("train", "validation", "test")
    targets = [total * float(splits[name]) for name in names]
    counts = [int(target) for target in targets]
    remaining = total - sum(counts)
    order = sorted(range(3), key=lambda index: (-(targets[index] - counts[index]), index))
    for index in order[:remaining]:
        counts[index] += 1

    if total >= len(names):
        for index in range(len(names)):
            if counts[index] == 0:
                donor = max(range(len(names)), key=lambda other: counts[other])
                counts[donor] -= 1
                counts[index] += 1
    return dict(zip(names, counts))


def assign_splits(records: list[dict[str, Any]], config: dict[str, Any]) -> None:
    """Assign whole source-document groups to splits, deterministically."""
    if not records:
        return
    groups: dict[str, list[dict[str, Any]]] = {}
    group_field = config.get("group_field", "source_document_id")
    for record in records:
        key = record.get(group_field) or record.get("source_id") or "unknown"
        groups.setdefault(str(key), []).append(record)

    ordered = sorted(groups, key=lambda key: hashlib.sha256(key.encode("utf-8")).hexdigest())
    counts = allocate_group_counts(len(ordered), config["splits"])
    cursor = 0
    for split in ("train", "validation", "test"):
        for key in ordered[cursor : cursor + counts[split]]:
            for record in groups[key]:
                record["split"] = split
        cursor += counts[split]


def check_leakage(dataset: dict[str, list[dict[str, Any]]]) -> None:
    """Raise if a record hash or group appears in more than one split."""
    hashes: dict[str, str] = {}
    groups: dict[str, str] = {}
    for split, records in dataset.items():
        for record in records:
            digest = record["content_sha256"]
            group = str(record.get("source_document_id") or record.get("source_id"))
            if digest in hashes and hashes[digest] != split:
                raise ValueError(f"Content hash leak across splits: {digest}")
            if group in groups and groups[group] != split:
                raise ValueError(f"Source group leak across splits: {group}")
            hashes[digest] = split
            groups[group] = split


def build_dataset(
    raw_dir: str | Path,
    config: dict[str, Any],
    manifest: dict[str, Any],
) -> dict[str, list[dict[str, Any]]]:
    sources = active_sources(manifest)
    seen_hashes: set[str] = set()
    kept: list[dict[str, Any]] = []

    for record in load_raw(raw_dir):
        if validate_record(record, config, sources):
            continue
        normalized = dict(record)
        for field in TEXT_FIELDS:
            normalized[field] = normalize_text(record.get(field))
        cleaned, _flags = privacy_screen(normalized)
        digest = content_hash(cleaned)
        if digest in seen_hashes:
            continue
        seen_hashes.add(digest)

        source = sources[record["source_id"]]
        cleaned.update(
            {
                "license": source["license"],
                "source_url": record.get("source_url") or source.get("url"),
                "content_sha256": digest,
                "dataset_version": config["version"],
            }
        )
        cleaned.pop("_source_file", None)
        cleaned.pop("_line", None)
        kept.append(cleaned)

    dataset = {"train": [], "validation": [], "test": []}
    assign_splits(kept, config)
    for record in kept:
        dataset[record["split"]].append(record)
    check_leakage(dataset)
    return dataset


def write_dataset(
    dataset: dict[str, list[dict[str, Any]]],
    out_dir: str | Path,
    version: str,
) -> dict[str, Any]:
    destination = Path(out_dir) / version
    destination.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {"version": version, "counts": {}, "split_sha256": {}}
    for split, records in dataset.items():
        path = destination / f"{split}.jsonl"
        with path.open("w", encoding="utf-8", newline="\n") as handle:
            for record in records:
                handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
        summary["counts"][split] = len(records)
        summary["split_sha256"][split] = hashlib.sha256(path.read_bytes()).hexdigest()
    (destination / "manifest.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def validate_config(config: dict[str, Any]) -> None:
    total = sum(float(config["splits"][name]) for name in ("train", "validation", "test"))
    if abs(total - 1.0) > 1e-6:
        raise ValueError(f"Split ratios must sum to 1.0, got {total}")


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Prepare a validated PHOENIX LLM dataset.")
    parser.add_argument("--config", default="configs/training_config.yaml")
    parser.add_argument("--manifest", default="data/LICENSE_MANIFEST.yaml")
    parser.add_argument("--raw", default=None, help="Overrides config raw_dir")
    parser.add_argument("--out", default=None, help="Overrides config output_dir")
    args = parser.parse_args(list(argv) if argv is not None else None)

    config = load_yaml(args.config)
    validate_config(config)
    manifest = load_manifest(args.manifest)
    dataset = build_dataset(args.raw or config["raw_dir"], config, manifest)
    summary = write_dataset(dataset, args.out or config["output_dir"], config["version"])
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
