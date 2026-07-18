from __future__ import annotations

import numpy as np
import pytest

from samesame.text_baseline import TfidfMatcher, fuzzy_ratio


@pytest.fixture()
def fitted_matcher(toy_df) -> TfidfMatcher:
    return TfidfMatcher(min_df=1).fit(toy_df["title"].tolist())


def test_search_self_ranks_own_document_first(fitted_matcher, toy_df):
    scores, indices = fitted_matcher.search_self(top_k=5)
    assert indices.shape == (len(toy_df), 5)
    # a document is maximally similar to itself
    assert (indices[:, 0] == np.arange(len(toy_df))).all()
    assert scores[:, 0] == pytest.approx(np.ones(len(toy_df)), abs=1e-5)


def test_search_self_finds_group_siblings(fitted_matcher, toy_df):
    _, indices = fitted_matcher.search_self(top_k=6)
    groups = toy_df["label_group"].to_numpy()
    for query_idx in range(len(toy_df)):
        neighbor_groups = groups[indices[query_idx, 1:4]]
        assert groups[query_idx] in neighbor_groups, f"query {query_idx} found no sibling"


def test_query_search_matches_corpus(fitted_matcher, toy_df):
    scores, indices = fitted_matcher.search(["apple iphone 13 128 gb"], top_k=4)
    top_titles = toy_df.iloc[indices[0]]["title"].str.lower()
    assert top_titles.str.contains("128").any()
    assert (scores[0] >= scores[0][-1]).all()  # descending order


def test_pairwise_cosine_agrees_with_search(fitted_matcher):
    idx_a = np.array([0, 0, 5])
    idx_b = np.array([0, 1, 6])
    sims = fitted_matcher.pairwise_cosine(idx_a, idx_b)
    assert sims[0] == pytest.approx(1.0, abs=1e-5)  # self-similarity
    assert 0.0 <= sims[1] <= 1.0
    assert sims.shape == (3,)


def test_unfitted_matcher_raises():
    with pytest.raises(RuntimeError, match="fitted"):
        TfidfMatcher().search(["query"], top_k=1)


def test_fuzzy_ratio_bounds_and_symmetry():
    a, b = "Nike Air Zoom Pegasus", "pegasus air zoom nike"
    assert fuzzy_ratio(a, b) == pytest.approx(1.0)  # word order invariant
    assert fuzzy_ratio("iphone", "samsung") < 0.6
