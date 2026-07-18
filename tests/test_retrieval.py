from __future__ import annotations

import numpy as np
import pytest

from samesame.retrieval import (
    VectorIndex,
    candidate_pairs_from_lists,
    coverage_report,
    union_candidates,
)
from samesame.utils import l2_normalize


@pytest.fixture(params=["sklearn", "auto"])
def backend(request) -> str:
    return request.param


def test_index_returns_self_first(backend, toy_image_embeddings):
    index = VectorIndex(backend=backend).build(toy_image_embeddings)
    scores, indices = index.search(toy_image_embeddings, top_k=3)
    assert (indices[:, 0] == np.arange(len(toy_image_embeddings))).all()
    assert scores[:, 0] == pytest.approx(np.ones(len(toy_image_embeddings)), abs=1e-4)


def test_index_save_load_roundtrip(tmp_path, toy_image_embeddings):
    index = VectorIndex(backend="auto").build(toy_image_embeddings)
    _, before = index.search(toy_image_embeddings, top_k=5)
    index.save(tmp_path, "img")

    reloaded = VectorIndex.load(tmp_path, "img")
    _, after = reloaded.search(toy_image_embeddings, top_k=5)
    np.testing.assert_array_equal(before, after)


def test_top_k_clamped_to_corpus_size():
    vectors = l2_normalize(np.random.default_rng(0).normal(size=(4, 8)))
    index = VectorIndex(backend="sklearn").build(vectors)
    scores, indices = index.search(vectors, top_k=100)
    assert indices.shape == (4, 4)


def test_unknown_backend_rejected():
    with pytest.raises(ValueError, match="backend"):
        VectorIndex(backend="hnswlib")


def test_union_candidates_merges_modalities():
    text_ranked = np.array([[0, 1, 2], [1, 0, 3]])
    image_ranked = np.array([[0, 4, 5], [1, 5, 2]])
    merged = union_candidates([text_ranked, image_ranked], exclude_self=True)
    assert merged[0] == {1, 2, 4, 5}  # self (0) excluded
    assert merged[1] == {0, 3, 5, 2}


def test_candidate_pairs_deduplicated():
    pairs = candidate_pairs_from_lists([{1, 2}, {0}, {0}])
    assert pairs == [(0, 1), (0, 2)]


def test_coverage_report_counts_true_duplicates():
    candidate_sets = [{1, 5}, {0}, {3}]
    true_map = {0: {1}, 1: {0}, 2: {3}}
    report = coverage_report(candidate_sets, true_map)
    assert report["candidate_recall"] == pytest.approx(3 / 3)
    assert report["mean_candidates_per_query"] == pytest.approx(4 / 3)
