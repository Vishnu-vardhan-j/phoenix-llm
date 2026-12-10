from __future__ import annotations

import pytest

pytest.importorskip("datasets", reason="run this module in .venv-ml")

from conftest import ROOT

from training.fetch_public_data import (
    SOURCE_SPECS,
    as_record,
    deterministic_sample,
    load_verified_sources,
)


def test_medmcqa_record_conversion() -> None:
    row = {
        "id": "abc-123",
        "question": "Which vitamin comes only from animal sources?",
        "opa": "Vitamin C",
        "opb": "Vitamin B7",
        "opc": "Vitamin B12",
        "opd": "Vitamin D",
        "cop": 2,
        "exp": "Vitamin B12 is found in animal products.",
    }
    record = as_record("medmcqa", SOURCE_SPECS["medmcqa"], row, 0)
    assert record["source_id"] == "openlifescienceai/medmcqa"
    assert record["synthetic"] is False
    assert "Vitamin B12" in record["output"]
    assert record["source_document_id"].startswith("medmcqa:q:")


def test_medqa_record_conversion() -> None:
    row = {
        "question": "A pregnant patient has dysuria. What is the best treatment?",
        "answer": "Nitrofurantoin",
        "options": {"A": "Ampicillin", "B": "Ceftriaxone", "C": "Doxycycline", "D": "Nitrofurantoin"},
    }
    record = as_record("medqa", SOURCE_SPECS["medqa"], row, 0)
    assert record["output"] == "Nitrofurantoin"
    assert "Ceftriaxone" in record["input"]
    assert record["synthetic"] is False


def test_pubmedqa_record_conversion() -> None:
    row = {
        "pubid": 21645374,
        "question": "Do mitochondria play a role in remodelling lace plant leaves?",
        "context": {"contexts": ["Background sentence.", "Result sentence."]},
        "long_answer": "Mitochondria play a critical role.",
        "final_decision": "yes",
    }
    record = as_record("pubmedqa", SOURCE_SPECS["pubmedqa"], row, 0)
    assert record["task"] == "evidence_grounded_qa"
    assert "Final decision: yes" in record["output"]
    assert "Result sentence." in record["input"]


def test_deterministic_sample() -> None:
    records = [{"id": str(i)} for i in range(100)]
    first = deterministic_sample(records, 10)
    second = deterministic_sample(list(reversed(records)), 10)
    assert first == second
    assert len(first) == 10
    assert len(deterministic_sample(records, 0)) == 100


def test_manifest_verifies_the_three_public_sources() -> None:
    verified = load_verified_sources(ROOT / "data" / "LICENSE_MANIFEST.yaml")
    for spec in SOURCE_SPECS.values():
        assert spec["source_id"] in verified
    assert "bigbio/med_qa" not in verified


def test_ingest_refuses_unverified_source(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    from training import fetch_public_data

    def forbidden(*_args, **_kwargs):
        raise AssertionError("load_dataset must not be called for an unverified source")

    monkeypatch.setattr(fetch_public_data, "load_dataset", forbidden)
    with pytest.raises(ValueError, match="not license-verified"):
        fetch_public_data.ingest(
            "medqa",
            SOURCE_SPECS["medqa"],
            {},
            tmp_path,
            tmp_path / "raw",
            tmp_path / "eval",
            None,
        )
