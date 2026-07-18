"""Layered evaluation: retrieval (Recall@K), pair (P/R/F1, PR-AUC), and
cluster (B-cubed) metrics — measured separately so regressions localize
to the right pipeline stage instead of showing up as one blended number.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from .utils import get_logger

logger = get_logger(__name__)


def recall_at_k(
    retrieved: np.ndarray,
    true_map: dict[int, set[int]],
    k: int,
) -> dict[str, float]:
    """Mean per-query Recall@K over queries that actually have duplicates.

    ``retrieved`` is (n_queries, >=k) ranked candidate indices (self allowed —
    it is ignored). Per query: |top-k ∩ true| / |true|. Queries whose group is
    a singleton carry no signal and are excluded from the mean.
    """
    recalls: list[float] = []
    hits_any = 0
    for query_idx in range(retrieved.shape[0]):
        true_set = true_map.get(query_idx, set())
        if not true_set:
            continue
        top = [int(i) for i in retrieved[query_idx] if int(i) != query_idx][:k]
        n_hit = len(true_set & set(top))
        recalls.append(n_hit / len(true_set))
        hits_any += 1 if n_hit else 0
    if not recalls:
        return {"recall_at_k": 0.0, "hit_rate": 0.0, "n_queries": 0}
    return {
        "recall_at_k": float(np.mean(recalls)),
        "hit_rate": hits_any / len(recalls),
        "n_queries": len(recalls),
    }


def pair_metrics(
    y_true: np.ndarray,
    y_score: np.ndarray,
    threshold: float,
) -> dict[str, float]:
    """Precision/recall/F1 at the operating threshold plus threshold-free PR-AUC."""
    from sklearn.metrics import average_precision_score

    y_true = np.asarray(y_true).astype(int)
    y_pred = (np.asarray(y_score) >= threshold).astype(int)

    tp = int(np.sum((y_pred == 1) & (y_true == 1)))
    fp = int(np.sum((y_pred == 1) & (y_true == 0)))
    fn = int(np.sum((y_pred == 0) & (y_true == 1)))

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    pr_auc = float(average_precision_score(y_true, y_score)) if y_true.any() else 0.0

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "pr_auc": pr_auc,
        "threshold": float(threshold),
        "n_pairs": int(y_true.size),
        "n_positive": int(y_true.sum()),
        "false_merges": fp,
        "false_misses": fn,
    }


def bcubed_scores(
    true_labels: Sequence,
    predicted_labels: Sequence,
) -> dict[str, float]:
    """B-cubed precision/recall/F1 — the standard catalog-level dedup metric.

    Per item: precision = |pred_cluster ∩ true_group| / |pred_cluster|,
    recall = same numerator / |true_group|; averaged over items. Sensitive to
    both over-merge (precision drops) and over-split (recall drops).
    """
    true_labels = list(true_labels)
    predicted_labels = list(predicted_labels)
    assert len(true_labels) == len(predicted_labels), "label lists must align"
    n = len(true_labels)
    if n == 0:
        return {"bcubed_precision": 0.0, "bcubed_recall": 0.0, "bcubed_f1": 0.0}

    true_members: dict[object, set[int]] = {}
    pred_members: dict[object, set[int]] = {}
    for idx in range(n):
        true_members.setdefault(true_labels[idx], set()).add(idx)
        pred_members.setdefault(predicted_labels[idx], set()).add(idx)

    precision_sum = 0.0
    recall_sum = 0.0
    for idx in range(n):
        true_set = true_members[true_labels[idx]]
        pred_set = pred_members[predicted_labels[idx]]
        overlap = len(true_set & pred_set)
        precision_sum += overlap / len(pred_set)
        recall_sum += overlap / len(true_set)

    precision = precision_sum / n
    recall = recall_sum / n
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {"bcubed_precision": precision, "bcubed_recall": recall, "bcubed_f1": f1}


def pr_curve_points(
    y_true: np.ndarray,
    y_score: np.ndarray,
    thresholds: Sequence[float] = tuple(np.round(np.arange(0.30, 0.96, 0.05), 2)),
) -> list[dict[str, float]]:
    """Operating-point table for threshold/policy selection and plotting."""
    return [
        {
            "threshold": float(t),
            "precision": m["precision"],
            "recall": m["recall"],
            "f1": m["f1"],
        }
        for t in thresholds
        for m in [pair_metrics(y_true, y_score, float(t))]
    ]


def hard_negatives(
    pairs: Sequence[tuple[int, int]],
    y_true: np.ndarray,
    y_score: np.ndarray,
    top_n: int = 20,
) -> list[dict[str, float]]:
    """Highest-scoring non-duplicate pairs — the false-merge review queue."""
    order = np.argsort(-np.asarray(y_score))
    out: list[dict[str, float]] = []
    for row in order:
        if y_true[row] == 0:
            a, b = pairs[row]
            out.append({"idx_a": int(a), "idx_b": int(b), "score": float(y_score[row])})
            if len(out) >= top_n:
                break
    return out
