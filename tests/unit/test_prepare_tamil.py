from __future__ import annotations

from conftest import ROOT

from training.prepare_tamil import convert, load_records


def test_only_reviewed_translations_are_converted() -> None:
    import yaml

    manifest = yaml.safe_load((ROOT / "data" / "LICENSE_MANIFEST.yaml").read_text(encoding="utf-8"))
    records = load_records(ROOT / "tests" / "fixtures" / "tamil_reviewed.jsonl")
    converted, rejected = convert(records, manifest)
    assert len(converted) == 1
    assert converted[0]["language"] == "ta"
    assert converted[0]["translation"] is True
    assert converted[0]["reviewed_by"] == "test-reviewer"
    assert any("missing:reviewed_by" in reason for reason in rejected)


def test_unknown_license_is_rejected() -> None:
    import yaml

    manifest = yaml.safe_load((ROOT / "data" / "LICENSE_MANIFEST.yaml").read_text(encoding="utf-8"))
    record = {
        "id": "ta-fx-003",
        "task": "medical_qa",
        "english_instruction": "a",
        "tamil_instruction": "அ",
        "english_output": "b",
        "tamil_output": "ஆ",
        "source_document_id": "doc",
        "license": "unknown",
        "reviewed_by": "reviewer",
        "reviewed_at": "2026-12-10",
    }
    converted, rejected = convert([record], manifest)
    assert converted == []
    assert any("license_not_allowed" in reason for reason in rejected)
