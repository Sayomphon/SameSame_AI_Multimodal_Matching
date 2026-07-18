"""Cache integrity tests — no torch/open_clip needed; only the cache layer."""

from __future__ import annotations

import numpy as np
import pytest

from samesame.embeddings import load_cached_embeddings, save_embeddings_cache
from samesame.utils import l2_normalize

MODEL = "ViT-B-32"
PRETRAINED = "laion2b_s34b_b79k"


@pytest.fixture()
def vectors() -> np.ndarray:
    return l2_normalize(np.random.default_rng(0).normal(size=(6, 16)))


def test_cache_roundtrip(tmp_path, vectors):
    ids = [f"p{i}" for i in range(6)]
    save_embeddings_cache(vectors, tmp_path, "img", ids, MODEL, PRETRAINED)
    loaded = load_cached_embeddings(tmp_path, "img", ids, MODEL, PRETRAINED)
    assert loaded is not None
    # float16 storage costs a little precision but must preserve geometry
    np.testing.assert_allclose(loaded, vectors, atol=2e-3)


def test_cache_rejected_on_id_reorder(tmp_path, vectors):
    ids = [f"p{i}" for i in range(6)]
    save_embeddings_cache(vectors, tmp_path, "img", ids, MODEL, PRETRAINED)
    reordered = list(reversed(ids))
    assert load_cached_embeddings(tmp_path, "img", reordered, MODEL, PRETRAINED) is None


def test_cache_rejected_on_model_change(tmp_path, vectors):
    ids = [f"p{i}" for i in range(6)]
    save_embeddings_cache(vectors, tmp_path, "img", ids, MODEL, PRETRAINED)
    assert load_cached_embeddings(tmp_path, "img", ids, "ViT-L-14", PRETRAINED) is None


def test_cache_miss_returns_none(tmp_path):
    assert load_cached_embeddings(tmp_path, "missing", ["a"], MODEL, PRETRAINED) is None
