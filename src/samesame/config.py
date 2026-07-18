"""YAML configuration loading with base + experiment override merging.

Configs stay declarative (configs/base.yaml, configs/experiment.yaml) and are
merged recursively, so an experiment file only states what it changes.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Union

import yaml

PathLike = Union[str, Path]

_REQUIRED_TOP_LEVEL = ("seed", "paths", "data", "retrieval", "fusion", "clustering")


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def load_config(base_path: PathLike, *override_paths: PathLike) -> dict[str, Any]:
    """Load base YAML config and apply zero or more override files in order."""
    with Path(base_path).open("r", encoding="utf-8") as f:
        config: dict[str, Any] = yaml.safe_load(f) or {}
    for path in override_paths:
        with Path(path).open("r", encoding="utf-8") as f:
            override = yaml.safe_load(f) or {}
        config = _deep_merge(config, override)
    validate_config(config)
    return config


def validate_config(config: dict[str, Any]) -> None:
    """Fail fast on structurally broken configs instead of deep in the pipeline."""
    missing = [key for key in _REQUIRED_TOP_LEVEL if key not in config]
    if missing:
        raise ValueError(f"Config missing required sections: {missing}")

    if not isinstance(config["seed"], int):
        raise ValueError("config.seed must be an integer")

    test_size = config["data"].get("test_size", 0.2)
    if not 0.0 < float(test_size) < 1.0:
        raise ValueError(f"data.test_size must be in (0, 1), got {test_size}")

    top_k = config["retrieval"].get("top_k", 50)
    if int(top_k) < 1:
        raise ValueError(f"retrieval.top_k must be >= 1, got {top_k}")

    weights = config["fusion"].get("weights", {})
    if weights:
        total = sum(float(v) for v in weights.values())
        if not 0.99 <= total <= 1.01:
            raise ValueError(f"fusion.weights must sum to ~1.0, got {total:.3f}")

    for key in ("match_threshold",):
        value = float(config["fusion"].get(key, 0.5))
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"fusion.{key} must be in [0, 1], got {value}")
