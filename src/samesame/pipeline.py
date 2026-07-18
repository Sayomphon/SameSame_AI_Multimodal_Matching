"""End-to-end orchestration used by notebooks, the demo app, and smoke tests.

Kept deliberately thin: each step delegates to one module, takes and returns
explicit artifacts (no hidden notebook state), and can run text-only when
image embeddings are not yet computed.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from .clustering import cluster_matches, cluster_summary
from .data import true_duplicate_map
from .evaluate import bcubed_scores, pair_metrics, recall_at_k
from .pairs import compute_pair_features, fusion_score, label_pairs, matched_pairs
from .retrieval import (
    VectorIndex,
    candidate_pairs_from_lists,
    coverage_report,
    union_candidates,
)
from .text_baseline import TfidfMatcher
from .utils import Timer, get_logger

logger = get_logger(__name__)


@dataclass
class PipelineResult:
    """Everything downstream consumers (metrics report, UI, notebooks) need."""

    candidate_sets: list[set[int]]
    pairs: list[tuple[int, int]]
    features: pd.DataFrame
    scores: np.ndarray
    labels: np.ndarray  # ground-truth pair labels (1 = same label_group)
    cluster_labels: np.ndarray
    metrics: dict[str, Any] = field(default_factory=dict)


def run_matching_pipeline(
    df: pd.DataFrame,
    config: dict[str, Any],
    tfidf_matcher: TfidfMatcher | None = None,
    image_embeddings: np.ndarray | None = None,
    text_embeddings: np.ndarray | None = None,
) -> PipelineResult:
    """Retrieve candidates -> score pairs -> cluster -> evaluate, on one table.

    ``df`` must carry ``title`` and ``label_group``; embeddings are optional
    (any subset of modalities works, enabling the E0-only baseline run).
    """
    titles: Sequence[str] = df["title"].tolist()
    top_k = int(config["retrieval"]["top_k"])
    backend = config["retrieval"].get("backend", "auto")

    if tfidf_matcher is None:
        tb_cfg = config.get("text_baseline", {})
        tfidf_matcher = TfidfMatcher(
            word_ngram_range=tuple(tb_cfg.get("word_ngram_range", (1, 2))),
            char_ngram_range=tuple(tb_cfg.get("char_ngram_range", (2, 4))),
            max_features_word=int(tb_cfg.get("max_features_word", 50000)),
            max_features_char=int(tb_cfg.get("max_features_char", 100000)),
            min_df=int(tb_cfg.get("min_df", 1)),
        ).fit(titles)

    ranked_lists: list[np.ndarray] = []
    with Timer("tfidf retrieval", logger):
        _, tfidf_indices = tfidf_matcher.search_self(top_k=top_k)
        ranked_lists.append(tfidf_indices)

    for name, vectors in (("image", image_embeddings), ("text", text_embeddings)):
        if vectors is not None:
            with Timer(f"{name} vector retrieval", logger):
                index = VectorIndex(backend=backend).build(vectors)
                _, indices = index.search(vectors, top_k=top_k)
                ranked_lists.append(indices)

    candidate_sets = union_candidates(ranked_lists)
    pairs = candidate_pairs_from_lists(candidate_sets)
    logger.info("Candidates: %d unique pairs from %d queries", len(pairs), len(candidate_sets))

    features = compute_pair_features(
        pairs,
        titles,
        image_embeddings=image_embeddings,
        text_embeddings=text_embeddings,
        tfidf_matcher=tfidf_matcher,
    )
    scores = fusion_score(features, dict(config["fusion"]["weights"]))
    labels = label_pairs(pairs, df["label_group"].tolist())

    threshold = float(config["fusion"]["match_threshold"])
    edges = matched_pairs(pairs, scores, threshold)
    cluster_labels = cluster_matches(
        n_items=len(df),
        matched_edges=edges,
        titles=titles,
        apply_numeric_conflict_veto=bool(
            config["clustering"].get("apply_numeric_conflict_veto", True)
        ),
        max_cluster_size_warn=int(config["clustering"].get("max_cluster_size_warn", 50)),
    )

    true_map = true_duplicate_map(df)
    metrics: dict[str, Any] = {
        "retrieval": {
            **recall_at_k(ranked_lists[0], true_map, k=top_k),
            **coverage_report(candidate_sets, true_map),
        },
        "pair": pair_metrics(labels, scores, threshold),
        "cluster": {
            **bcubed_scores(df["label_group"].tolist(), cluster_labels.tolist()),
            **cluster_summary(cluster_labels),
        },
    }
    logger.info(
        "Pipeline done: candidate_recall=%.3f pair_f1=%.3f bcubed_f1=%.3f",
        metrics["retrieval"]["candidate_recall"],
        metrics["pair"]["f1"],
        metrics["cluster"]["bcubed_f1"],
    )
    return PipelineResult(
        candidate_sets=candidate_sets,
        pairs=pairs,
        features=features,
        scores=scores,
        labels=labels,
        cluster_labels=cluster_labels,
        metrics=metrics,
    )
