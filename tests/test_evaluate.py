from __future__ import annotations

import numpy as np
import pytest

from samesame.evaluate import (
    bcubed_scores,
    hard_negatives,
    pair_metrics,
    pr_curve_points,
    recall_at_k,
)


class TestRecallAtK:
    def test_hand_computed(self):
        retrieved = np.array([[0, 1, 9], [1, 0, 9], [2, 9, 8], [3, 2, 9]])
        true_map = {0: {1}, 1: {0}, 2: {3}, 3: {2}}
        # queries 0, 1, 3 find their duplicate; query 2 misses
        result = recall_at_k(retrieved, true_map, k=2)
        assert result["recall_at_k"] == pytest.approx(3 / 4)
        assert result["n_queries"] == 4

    def test_singleton_queries_excluded(self):
        retrieved = np.array([[0, 1], [1, 0]])
        result = recall_at_k(retrieved, {0: {1}, 1: set()}, k=1)
        assert result["n_queries"] == 1


class TestPairMetrics:
    def test_hand_computed(self):
        y_true = np.array([1, 1, 0, 0])
        y_score = np.array([0.9, 0.4, 0.8, 0.1])
        m = pair_metrics(y_true, y_score, threshold=0.5)
        assert m["precision"] == pytest.approx(0.5)
        assert m["recall"] == pytest.approx(0.5)
        assert m["f1"] == pytest.approx(0.5)
        assert m["false_merges"] == 1
        assert m["false_misses"] == 1

    def test_perfect_separation(self):
        m = pair_metrics(np.array([1, 0]), np.array([0.9, 0.1]), threshold=0.5)
        assert m["f1"] == pytest.approx(1.0)
        assert m["pr_auc"] == pytest.approx(1.0)


class TestBcubed:
    def test_hand_computed(self):
        # true groups: {0,1}, {2,3}; predicted: {0,1,2} merged + {3}
        result = bcubed_scores(["a", "a", "b", "b"], [0, 0, 0, 1])
        assert result["bcubed_precision"] == pytest.approx(2 / 3)
        assert result["bcubed_recall"] == pytest.approx(3 / 4)
        expected_f1 = 2 * (2 / 3) * (3 / 4) / ((2 / 3) + (3 / 4))
        assert result["bcubed_f1"] == pytest.approx(expected_f1)

    def test_perfect_clustering(self):
        result = bcubed_scores(["a", "a", "b"], [5, 5, 9])
        assert result["bcubed_f1"] == pytest.approx(1.0)

    def test_over_merge_hurts_precision_only(self):
        merged = bcubed_scores(["a", "a", "b", "b"], [0, 0, 0, 0])
        assert merged["bcubed_recall"] == pytest.approx(1.0)
        assert merged["bcubed_precision"] == pytest.approx(0.5)


def test_pr_curve_is_monotone_in_threshold_recall():
    rng = np.random.default_rng(0)
    y_true = np.array([1] * 50 + [0] * 50)
    y_score = np.clip(y_true * 0.5 + rng.uniform(0, 0.5, size=100), 0, 1)
    points = pr_curve_points(y_true, y_score, thresholds=[0.3, 0.5, 0.7])
    recalls = [p["recall"] for p in points]
    assert recalls == sorted(recalls, reverse=True)


def test_hard_negatives_returns_top_scoring_false_pairs():
    pairs = [(0, 1), (2, 3), (4, 5)]
    y_true = np.array([1, 0, 0])
    y_score = np.array([0.99, 0.9, 0.2])
    result = hard_negatives(pairs, y_true, y_score, top_n=1)
    assert result == [{"idx_a": 2, "idx_b": 3, "score": pytest.approx(0.9)}]
