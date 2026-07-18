"""Shared fixtures: a tiny synthetic marketplace with known duplicate groups.

Groups g1 and g2 are the deliberate hard-negative pair — identical products
except storage size (128gb vs 256gb) with near-identical embeddings — so tests
can prove the numeric-conflict veto prevents transitive over-merge.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from samesame.utils import l2_normalize

# fmt: off
_ROWS = [
    # g1: iPhone 13 128GB (hard negative vs g2)
    ("p01", "Apple iPhone 13 128GB Blue",            "g1"),
    ("p02", "iphone 13 128 gb blue brand new",       "g1"),
    ("p03", "APPLE iPhone13 128GB - blue",           "g1"),
    ("p04", "iphone 13 blue 128gb free case",        "g1"),
    # g2: iPhone 13 256GB (same phone, different variant)
    ("p05", "Apple iPhone 13 256GB Blue",            "g2"),
    ("p06", "iphone 13 256 gb blue brand new",       "g2"),
    ("p07", "APPLE iPhone13 256GB - blue",           "g2"),
    ("p08", "iphone 13 blue 256gb free case",        "g2"),
    # g3: Samsung case
    ("p09", "Samsung Galaxy S21 silicone case black", "g3"),
    ("p10", "case for samsung galaxy s21 black soft", "g3"),
    ("p11", "black silicone cover samsung s21",       "g3"),
    ("p12", "samsung s21 black case original",        "g3"),
    # g4: Nike shoes
    ("p13", "Nike Air Zoom Pegasus running shoes",    "g4"),
    ("p14", "nike air zoom pegasus original",         "g4"),
    ("p15", "running shoes nike pegasus air zoom",    "g4"),
    ("p16", "NIKE pegasus air zoom sneakers",         "g4"),
]
# fmt: on

_EMBED_DIM = 64
# g1 and g2 share a visual/semantic centroid on purpose: photos of a 128GB and
# a 256GB phone look identical, which is exactly the over-merge trap.
_CENTROID_KEYS = {"g1": "phone", "g2": "phone", "g3": "case", "g4": "shoe"}


@pytest.fixture()
def toy_df() -> pd.DataFrame:
    return pd.DataFrame(_ROWS, columns=["posting_id", "title", "label_group"])


def _group_embeddings(df: pd.DataFrame, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    centroids = {
        key: rng.normal(size=_EMBED_DIM)
        for key in sorted(set(_CENTROID_KEYS.values()))
    }
    vectors = np.stack(
        [
            centroids[_CENTROID_KEYS[group]] + 0.05 * rng.normal(size=_EMBED_DIM)
            for group in df["label_group"]
        ]
    )
    return l2_normalize(vectors)


@pytest.fixture()
def toy_image_embeddings(toy_df: pd.DataFrame) -> np.ndarray:
    return _group_embeddings(toy_df, seed=101)


@pytest.fixture()
def toy_text_embeddings(toy_df: pd.DataFrame) -> np.ndarray:
    return _group_embeddings(toy_df, seed=202)


@pytest.fixture()
def toy_config() -> dict:
    return {
        "seed": 42,
        "paths": {"artifact_dir": "artifacts"},
        "data": {"test_size": 0.5, "group_column": "label_group"},
        "text_baseline": {
            "word_ngram_range": [1, 2],
            "char_ngram_range": [2, 4],
            "max_features_word": 5000,
            "max_features_char": 10000,
            "min_df": 1,
        },
        "retrieval": {"top_k": 8, "backend": "auto"},
        "fusion": {
            "weights": {"image_cosine": 0.45, "text_cosine": 0.35, "tfidf_cosine": 0.20},
            "match_threshold": 0.62,
        },
        "clustering": {
            "edge_threshold": 0.62,
            "apply_numeric_conflict_veto": True,
            "max_cluster_size_warn": 50,
        },
    }
