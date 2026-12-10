from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from conftest import CONFIG_PATH, FIXTURES, MANIFEST_PATH, ROOT

from training.prepare_dataset import (
    active_sources,
    check_leakage,
    content_hash,
    privacy_screen,
    validate_config,
    write_dataset,
)


def test_manifest_gate_excludes_unverified_sources(manifest: dict) -> None:
    sources = active_sources(manifest)
    assert "openlifescienceai/medmcqa" in sources
    assert "qiaojin/PubMedQA" in sources
    assert "synthetic_phoenix" in sources
    assert "bigbio/med_qa" not in sources
    assert "epfl-llm/meditron-7b" not in sources
    assert "medlineplus" not in sources


def test_config_split_ratios(config: dict) -> None:
    validate_config(config)


def test_dedup_removes_identical_content(dataset: dict) -> None:
    all_records = [record for records in dataset.values() for record in records]
    hashes = [record["content_sha256"] for record in all_records]
    assert len(hashes) == len(set(hashes)), "duplicate content survived dedup"
    assert len(all_records) == 6, "expected 6 accepted records from 8 synthetic fixtures"


def test_unknown_license_record_was_dropped(dataset: dict) -> None:
    all_records = [record for records in dataset.values() for record in records]
    assert all(record["source_id"] != "bigbio/med_qa" for record in all_records)


def test_privacy_screen_masks_identifiers() -> None:
    record = {
        "instruction": "Mail to a@example.com; Aadhaar 1234 5678 9012; phone 9876543210; MRN: ABC12345",
        "input": "",
        "output": "No identifiers here.",
    }
    cleaned, flags = privacy_screen(record)
    serialized = json.dumps(cleaned)
    assert "a@example.com" not in serialized
    assert "1234 5678 9012" not in serialized
    assert "9876543210" not in serialized
    assert "ABC12345" not in serialized
    assert any("EMAIL" in flag for flag in flags)
    assert any("AADHAAR" in flag for flag in flags)


def test_group_split_has_no_contamination(dataset: dict) -> None:
    check_leakage(dataset)  # raises on any group or hash appearing twice
    groups = {}
    for split, records in dataset.items():
        for record in records:
            key = record.get("source_document_id") or record["source_id"]
            groups.setdefault(key, set()).add(split)
    assert all(len(splits) == 1 for splits in groups.values())


def test_all_splits_are_populated(dataset: dict) -> None:
    assert all(dataset[split] for split in ("train", "validation", "test"))


def test_every_validated_record_has_provenance(dataset: dict, config: dict) -> None:
    for split, records in dataset.items():
        for record in records:
            for field in ("id", "task", "instruction", "output", "source_id", "license", "source_url"):
                assert record.get(field), f"{record.get('id')} missing {field}"
            assert record["split"] == split
            assert record["dataset_version"] == config["version"]
            assert record["content_sha256"] == content_hash(record)


def test_record_level_source_url_is_preserved(dataset: dict) -> None:
    records = [record for group in dataset.values() for record in group]
    pubmed = next(record for record in records if record["source_id"] == "qiaojin/PubMedQA")
    assert pubmed["source_url"] == "https://pubmed.ncbi.nlm.nih.gov/21645374/"


def test_synthetic_fixtures_are_labeled_synthetic() -> None:
    path = FIXTURES / "sample_raw.jsonl"
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert records, "fixtures missing"
    assert all(record.get("synthetic") is True for record in records)


def test_cli_writes_versioned_manifest(tmp_path: Path) -> None:
    output = tmp_path / "validated"
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "training.prepare_dataset",
            "--config",
            str(CONFIG_PATH),
            "--manifest",
            str(MANIFEST_PATH),
            "--raw",
            str(FIXTURES),
            "--out",
            str(output),
        ],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    destination = output / "v0.1.0"
    assert (destination / "train.jsonl").exists()
    assert (destination / "validation.jsonl").exists()
    assert (destination / "test.jsonl").exists()
    summary = json.loads((destination / "manifest.json").read_text(encoding="utf-8"))
    assert sum(summary["counts"].values()) == 6


def test_write_dataset_is_deterministic(dataset: dict, tmp_path: Path) -> None:
    first = write_dataset(dataset, tmp_path / "a", "v0.1.0")
    second = write_dataset(dataset, tmp_path / "b", "v0.1.0")
    assert first["split_sha256"] == second["split_sha256"]
