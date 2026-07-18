"""End-to-end CPU smoke test — the whole pipeline on the toy marketplace.

Runs in seconds with no GPU, no FAISS requirement, and no downloaded data;
this is the regression gate CI runs on every push.
"""

from __future__ import annotations

import copy

from samesame.pipeline import run_matching_pipeline


def test_full_pipeline_end_to_end(toy_df, toy_config, toy_image_embeddings, toy_text_embeddings):
    result = run_matching_pipeline(
        toy_df,
        toy_config,
        image_embeddings=toy_image_embeddings,
        text_embeddings=toy_text_embeddings,
    )

    # retrieval layer: every true duplicate must survive candidate generation
    assert result.metrics["retrieval"]["candidate_recall"] >= 0.95

    # pair layer: fused scores separate duplicates from unrelated products
    assert result.metrics["pair"]["f1"] >= 0.55
    assert result.metrics["pair"]["pr_auc"] >= 0.60

    # cluster layer: catalog-level quality with the variant veto active
    assert result.metrics["cluster"]["bcubed_f1"] >= 0.85

    # artifact sanity: aligned shapes, no hidden state
    assert len(result.scores) == len(result.pairs) == len(result.features)
    assert len(result.cluster_labels) == len(toy_df)


def test_numeric_veto_improves_cluster_precision(
    toy_df, toy_config, toy_image_embeddings, toy_text_embeddings
):
    """g1 (128GB) and g2 (256GB) share embeddings — only the veto keeps them apart."""
    with_veto = run_matching_pipeline(
        toy_df, toy_config,
        image_embeddings=toy_image_embeddings, text_embeddings=toy_text_embeddings,
    )

    config_no_veto = copy.deepcopy(toy_config)
    config_no_veto["clustering"]["apply_numeric_conflict_veto"] = False
    without_veto = run_matching_pipeline(
        toy_df, config_no_veto,
        image_embeddings=toy_image_embeddings, text_embeddings=toy_text_embeddings,
    )

    assert (
        with_veto.metrics["cluster"]["bcubed_precision"]
        > without_veto.metrics["cluster"]["bcubed_precision"]
    ), "the variant veto must measurably reduce over-merge on the hard-negative groups"


def test_text_only_pipeline_runs_without_embeddings(toy_df, toy_config):
    """E0 baseline path: no embeddings at all, tfidf-only fusion."""
    config = copy.deepcopy(toy_config)
    config["fusion"]["weights"] = {"tfidf_cosine": 1.0}
    config["fusion"]["match_threshold"] = 0.45
    result = run_matching_pipeline(toy_df, config)
    assert result.metrics["retrieval"]["candidate_recall"] >= 0.9
    assert result.metrics["cluster"]["bcubed_f1"] >= 0.5
