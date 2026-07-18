from __future__ import annotations

import numpy as np
import pytest

from samesame.pairs import (
    FEATURE_COLUMNS,
    PairClassifier,
    compute_pair_features,
    fusion_score,
    label_pairs,
    matched_pairs,
)
from samesame.text_baseline import TfidfMatcher


@pytest.fixture()
def toy_features(toy_df, toy_image_embeddings, toy_text_embeddings):
    matcher = TfidfMatcher(min_df=1).fit(toy_df["title"].tolist())
    pairs = [(0, 1), (0, 4), (0, 8), (12, 13)]  # dup, variant, unrelated, dup
    features = compute_pair_features(
        pairs,
        toy_df["title"].tolist(),
        image_embeddings=toy_image_embeddings,
        text_embeddings=toy_text_embeddings,
        tfidf_matcher=matcher,
    )
    return pairs, features


def test_feature_table_shape_and_columns(toy_features):
    pairs, features = toy_features
    assert len(features) == len(pairs)
    assert set(FEATURE_COLUMNS) <= set(features.columns)


def test_variant_pair_flagged_as_conflict(toy_features):
    _, features = toy_features
    # (0, 4) = 128gb vs 256gb -> conflict; (0, 1) same variant -> no conflict
    assert features.loc[1, "numeric_conflict"] == 1.0
    assert features.loc[0, "numeric_conflict"] == 0.0


def test_duplicates_score_above_unrelated(toy_features):
    _, features = toy_features
    assert features.loc[0, "image_cosine"] > features.loc[2, "image_cosine"]
    assert features.loc[0, "tfidf_cosine"] > features.loc[2, "tfidf_cosine"]


def test_empty_pairs_produce_empty_frame():
    features = compute_pair_features([], ["a title"])
    assert len(features) == 0
    assert set(FEATURE_COLUMNS) <= set(features.columns)


def test_fusion_score_weights_and_bounds(toy_features):
    _, features = toy_features
    weights = {"image_cosine": 0.5, "tfidf_cosine": 0.5}
    scores = fusion_score(features, weights)
    assert scores.shape == (len(features),)
    assert (scores >= 0).all() and (scores <= 1).all()
    assert scores[0] > scores[2]  # duplicate beats unrelated


def test_fusion_rejects_unknown_feature(toy_features):
    _, features = toy_features
    with pytest.raises(ValueError, match="unknown features"):
        fusion_score(features, {"not_a_feature": 1.0})


def test_label_pairs(toy_df):
    labels = label_pairs([(0, 1), (0, 4)], toy_df["label_group"].tolist())
    np.testing.assert_array_equal(labels, [1, 0])


def test_matched_pairs_thresholding():
    pairs = [(0, 1), (2, 3)]
    scores = np.array([0.9, 0.3])
    kept = matched_pairs(pairs, scores, threshold=0.5)
    assert kept == [(0, 1, pytest.approx(0.9))]


def test_pair_classifier_learns_separation_and_roundtrips(tmp_path, toy_df,
                                                          toy_image_embeddings,
                                                          toy_text_embeddings):
    matcher = TfidfMatcher(min_df=1).fit(toy_df["title"].tolist())
    # all within-group + cross-group pairs
    pairs = [(i, j) for i in range(len(toy_df)) for j in range(i + 1, len(toy_df))]
    features = compute_pair_features(
        pairs, toy_df["title"].tolist(),
        image_embeddings=toy_image_embeddings,
        text_embeddings=toy_text_embeddings,
        tfidf_matcher=matcher,
    )
    labels = label_pairs(pairs, toy_df["label_group"].tolist())

    clf = PairClassifier(seed=0).fit(features, labels)
    proba = clf.predict_proba(features)
    assert proba[labels == 1].mean() > proba[labels == 0].mean() + 0.2

    path = tmp_path / "pair_clf.joblib"
    clf.save(path)
    reloaded = PairClassifier.load(path)
    np.testing.assert_allclose(reloaded.predict_proba(features), proba, atol=1e-6)
    assert set(reloaded.coefficients()) == set(FEATURE_COLUMNS)
