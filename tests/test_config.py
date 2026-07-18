from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from samesame.config import load_config, validate_config

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_repo_base_config_is_valid():
    config = load_config(REPO_ROOT / "configs" / "base.yaml")
    assert config["seed"] == 42
    assert config["retrieval"]["top_k"] >= 1


def test_experiment_override_merges_recursively():
    config = load_config(
        REPO_ROOT / "configs" / "base.yaml",
        REPO_ROOT / "configs" / "experiment.yaml",
    )
    # overridden value applied...
    assert config["fusion"]["match_threshold"] == 0.70
    # ...while sibling keys from base survive
    assert "weights" in config["fusion"]
    assert config["experiment_id"] == "e3_fusion_strict"


def _valid_config() -> dict:
    with (REPO_ROOT / "configs" / "base.yaml").open() as f:
        return yaml.safe_load(f)


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda c: c.pop("fusion"), "missing required"),
        (lambda c: c["data"].update(test_size=1.5), "test_size"),
        (lambda c: c["retrieval"].update(top_k=0), "top_k"),
        (lambda c: c["fusion"]["weights"].update(image_cosine=0.9), "sum to"),
        (lambda c: c["fusion"].update(match_threshold=1.2), "match_threshold"),
    ],
)
def test_invalid_configs_rejected(mutate, message):
    config = _valid_config()
    mutate(config)
    with pytest.raises(ValueError, match=message):
        validate_config(config)
