from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml
from conftest import ROOT

from training.finetune import dry_run, load_config, validate_sft_config
from training.merge_adapter import check_run_report

CONFIG = ROOT / "configs" / "training_config.yaml"


def test_sft_config_is_valid_and_explicitly_not_started() -> None:
    config = load_config(CONFIG)
    assert validate_sft_config(config) == []
    assert config["sft"]["status"] == "not_started"
    assert config["sft"]["method"] == "qlora"
    assert config["sft"]["compute_dtype"] == "float16"  # T4 pilot


def test_invalid_config_returns_errors() -> None:
    config = load_config(CONFIG)
    broken = {"sft": dict(config["sft"])}
    broken["sft"]["lora_r"] = None
    broken["sft"]["epochs"] = 0
    errors = validate_sft_config(broken)
    assert "missing:lora_r" in errors
    assert "invalid_epochs" in errors


def test_dry_run_uses_no_gpu_and_reports_no_training() -> None:
    config = load_config(CONFIG)
    report = dry_run(config, ROOT)
    assert report["status"] == "dry_run"
    assert report["errors"] == []
    assert report["records_available"] > 0
    assert "No GPU was used" in report["note"]


def test_merge_refuses_without_a_completed_training_report(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="No training has been verified"):
        check_run_report(tmp_path)

    (tmp_path / "run_report.json").write_text(json.dumps({"status": "not_started"}), encoding="utf-8")
    with pytest.raises(ValueError, match="refusing to claim"):
        check_run_report(tmp_path)

    (tmp_path / "run_report.json").write_text(
        json.dumps({"status": "completed", "records": 10}), encoding="utf-8"
    )
    assert check_run_report(tmp_path)["status"] == "completed"


def test_training_config_yaml_is_parseable() -> None:
    data = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    assert data["version"] == "v0.1.0"
