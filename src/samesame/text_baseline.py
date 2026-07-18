"""E0 — classical text baseline: word + char n-gram TF-IDF with cosine top-k.

This is the interpretable minimum bar every embedding model must beat.
Char n-grams handle misspellings and glued tokens common in marketplace
titles; word n-grams keep brand/model phrases intact.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from .data import normalize_title
from .utils import get_logger

logger = get_logger(__name__)


class TfidfMatcher:
    """Fit on a corpus of titles, then query top-k nearest titles by cosine."""

    def __init__(
        self,
        word_ngram_range: tuple[int, int] = (1, 2),
        char_ngram_range: tuple[int, int] = (2, 4),
        max_features_word: int = 50000,
        max_features_char: int = 100000,
        min_df: int = 1,
    ):
        self.word_vectorizer = TfidfVectorizer(
            analyzer="word",
            ngram_range=word_ngram_range,
            max_features=max_features_word,
            min_df=min_df,
            preprocessor=normalize_title,
        )
        self.char_vectorizer = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=char_ngram_range,
            max_features=max_features_char,
            min_df=min_df,
            preprocessor=normalize_title,
        )
        self._matrix: sparse.csr_matrix = None  # type: ignore[assignment]

    def fit(self, titles: Sequence[str]) -> TfidfMatcher:
        word_matrix = self.word_vectorizer.fit_transform(titles)
        char_matrix = self.char_vectorizer.fit_transform(titles)
        self._matrix = normalize(sparse.hstack([word_matrix, char_matrix]).tocsr())
        logger.info(
            "TF-IDF fitted: %d docs, %d features", self._matrix.shape[0], self._matrix.shape[1]
        )
        return self

    def transform(self, titles: Sequence[str]) -> sparse.csr_matrix:
        if self._matrix is None:
            raise RuntimeError("TfidfMatcher must be fitted before transform()")
        word_matrix = self.word_vectorizer.transform(titles)
        char_matrix = self.char_vectorizer.transform(titles)
        return normalize(sparse.hstack([word_matrix, char_matrix]).tocsr())

    def search(
        self,
        query_titles: Sequence[str],
        top_k: int = 50,
        batch_size: int = 1024,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Top-k corpus neighbors for each query title.

        Returns ``(scores, indices)`` each of shape (n_queries, top_k).
        Batched sparse products keep memory bounded on 10k-30k corpora.
        """
        query_matrix = self.transform(query_titles)
        return self._topk_against_corpus(query_matrix, top_k, batch_size)

    def search_self(self, top_k: int = 50, batch_size: int = 1024) -> tuple[np.ndarray, np.ndarray]:
        """Top-k neighbors of every corpus document against the corpus itself."""
        if self._matrix is None:
            raise RuntimeError("TfidfMatcher must be fitted before search_self()")
        return self._topk_against_corpus(self._matrix, top_k, batch_size)

    def _topk_against_corpus(
        self, query_matrix: sparse.csr_matrix, top_k: int, batch_size: int
    ) -> tuple[np.ndarray, np.ndarray]:
        n_queries = query_matrix.shape[0]
        n_docs = self._matrix.shape[0]
        k = min(top_k, n_docs)

        all_scores: list[np.ndarray] = []
        all_indices: list[np.ndarray] = []
        corpus_t = self._matrix.T.tocsc()
        for start in range(0, n_queries, batch_size):
            block = query_matrix[start : start + batch_size]
            sims = np.asarray((block @ corpus_t).todense(), dtype=np.float32)
            top_idx = np.argpartition(-sims, kth=k - 1, axis=1)[:, :k]
            top_scores = np.take_along_axis(sims, top_idx, axis=1)
            order = np.argsort(-top_scores, axis=1, kind="stable")
            all_indices.append(np.take_along_axis(top_idx, order, axis=1))
            all_scores.append(np.take_along_axis(top_scores, order, axis=1))
        return np.vstack(all_scores), np.vstack(all_indices)

    def pairwise_cosine(self, index_a: np.ndarray, index_b: np.ndarray) -> np.ndarray:
        """Cosine similarity for aligned corpus index pairs (vectorized)."""
        if self._matrix is None:
            raise RuntimeError("TfidfMatcher must be fitted before pairwise_cosine()")
        rows_a = self._matrix[np.asarray(index_a)]
        rows_b = self._matrix[np.asarray(index_b)]
        return np.asarray(rows_a.multiply(rows_b).sum(axis=1), dtype=np.float32).ravel()


def fuzzy_ratio(title_a: str, title_b: str) -> float:
    """RapidFuzz token-set ratio in [0, 1]; robust to word order and duplicates."""
    from rapidfuzz import fuzz

    return float(fuzz.token_set_ratio(normalize_title(title_a), normalize_title(title_b))) / 100.0
