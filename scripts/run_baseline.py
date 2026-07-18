#!/usr/bin/env python3
"""Run the E0 text-only baseline end-to-end on real data and save metrics.

Usage:
    python scripts/run_baseline.py --config configs/base.yaml
    python scripts/run_baseline.py --config configs/base.yaml configs/experiment.yaml

Produces artifacts/metrics/baseline_<experiment_id>.json — the reference
number every embedding experiment must beat.
"""

from __future__ import annotations

import argparse
import copy
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from samesame.config import load_config  # noqa: E402
from samesame.data import group_split, load_listings  # noqa: E402
from samesame.pipeline import run_matching_pipeline  # noqa: E402
from samesame.utils import get_logger, save_json, set_global_seed  # noqa: E402

logger = get_logger("samesame.baseline")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", nargs="+", default=["configs/base.yaml"])
    parser.add_argument("--split", choices=["train", "test"], default="test",
                        help="which side of the group split to evaluate on")
    args = parser.parse_args()

    config = load_config(*[REPO_ROOT / c for c in args.config])
    set_global_seed(config["seed"])

    df = load_listings(
        REPO_ROOT / config["paths"]["listings_csv"],
        max_listings=config["data"].get("max_listings"),
        seed=config["seed"],
    )
    train_df, test_df = group_split(
        df, test_size=float(config["data"]["test_size"]), seed=config["seed"]
    )
    eval_df = test_df if args.split == "test" else train_df

    # E0 = text only: force tfidf-only fusion regardless of base weights
    baseline_config = copy.deepcopy(config)
    baseline_config["fusion"]["weights"] = {"tfidf_cosine": 1.0}

    result = run_matching_pipeline(eval_df, baseline_config)

    experiment_id = config.get("experiment_id", "base")
    out_path = REPO_ROOT / config["paths"]["artifact_dir"] / "metrics" / (
        f"baseline_{experiment_id}.json"
    )
    save_json(
        {
            "experiment_id": f"e0_text_baseline_{experiment_id}",
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "config_files": args.config,
            "split": args.split,
            "n_listings": len(eval_df),
            "metrics": result.metrics,
        },
        out_path,
    )
    logger.info("Metrics written to %s", out_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
