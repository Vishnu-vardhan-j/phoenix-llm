from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from training.prepare_dataset import build_dataset, load_manifest, load_yaml

FIXTURES = ROOT / "tests" / "fixtures"
MANIFEST_PATH = ROOT / "data" / "LICENSE_MANIFEST.yaml"
CONFIG_PATH = ROOT / "configs" / "training_config.yaml"


@pytest.fixture
def config() -> dict:
    return load_yaml(CONFIG_PATH)


@pytest.fixture
def manifest() -> dict:
    return load_manifest(MANIFEST_PATH)


@pytest.fixture
def dataset(config: dict, manifest: dict) -> dict:
    return build_dataset(FIXTURES, config, manifest)
