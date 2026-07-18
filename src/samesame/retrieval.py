"""Candidate retrieval over dense vectors — FAISS when available, with an
exact sklearn fallback so the whole pipeline stays runnable on any CPU.

Vectors must be L2-normalized (see ``utils.l2_normalize``); inner product then
equals cosine similarity, and both backends return identical rankings.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Union

import numpy as np

from .utils import ensure_dir, get_logger, load_json, save_json

logger = get_logger(__name__)

PathLike = Union[str, Path]


def _faiss_available() -> bool:
    try:
        import faiss  # noqa: F401

        return True
    except ImportError:
        return False


class VectorIndex:
    """Flat (exact) cosine index with a uniform API across backends.

    Flat search is the right default at 10k-30k listings; the swap to
    IVF/HNSW for millions of rows is isolated behind this class.
    """

    def __init__(self, backend: str = "auto"):
        if backend == "auto":
            backend = "faiss" if _faiss_available() else "sklearn"
        if backend not in ("faiss", "sklearn"):
            raise ValueError(f"Unknown retrieval backend: {backend}")
        self.backend = backend
        self._index = None
        self._vectors: np.ndarray = None  # type: ignore[assignment]
        self.dim: int = 0

    def build(self, vectors: np.ndarray) -> VectorIndex:
        vectors = np.ascontiguousarray(vectors, dtype=np.float32)
        self.dim = int(vectors.shape[1])
        if self.backend == "faiss":
            import faiss

            self._index = faiss.IndexFlatIP(self.dim)
            self._index.add(vectors)
        else:
            self._vectors = vectors
        logger.info("Built %s index: %d vectors, dim=%d", self.backend, len(vectors), self.dim)
        return self

    @property
    def size(self) -> int:
        if self.backend == "faiss":
            return int(self._index.ntotal) if self._index is not None else 0
        return 0 if self._vectors is None else len(self._vectors)

    def search(self, queries: np.ndarray, top_k: int) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(scores, indices)`` of shape (n_queries, top_k), best first."""
        queries = np.ascontiguousarray(queries, dtype=np.float32)
        k = min(top_k, self.size)
        if self.backend == "faiss":
            scores, indices = self._index.search(queries, k)
            return scores.astype(np.float32), indices.astype(np.int64)

        sims = queries @ self._vectors.T
        top_idx = np.argpartition(-sims, kth=k - 1, axis=1)[:, :k]
        top_scores = np.take_along_axis(sims, top_idx, axis=1)
        order = np.argsort(-top_scores, axis=1, kind="stable")
        return (
            np.take_along_axis(top_scores, order, axis=1).astype(np.float32),
            np.take_along_axis(top_idx, order, axis=1).astype(np.int64),
        )

    def save(self, directory: PathLike, name: str) -> None:
        directory = ensure_dir(directory)
        meta = {"backend": self.backend, "dim": self.dim, "size": self.size}
        if self.backend == "faiss":
            import faiss

            faiss.write_index(self._index, str(directory / f"{name}.faiss"))
        else:
            np.save(directory / f"{name}.npy", self._vectors)
        save_json(meta, directory / f"{name}.meta.json")

    @classmethod
    def load(cls, directory: PathLike, name: str) -> VectorIndex:
        directory = Path(directory)
        meta = load_json(directory / f"{name}.meta.json")
        index = cls(backend=meta["backend"])
        index.dim = int(meta["dim"])
        if index.backend == "faiss":
            import faiss

            index._index = faiss.read_index(str(directory / f"{name}.faiss"))
        else:
            index._vectors = np.load(directory / f"{name}.npy")
        logger.info("Loaded %s index '%s' (%d vectors)", index.backend, name, index.size)
        return index


def union_candidates(
    ranked_lists: Sequence[np.ndarray],
    exclude_self: bool = True,
) -> list[set[int]]:
    """Union top-k candidate indices from several modalities per query.

    High recall comes from the union: a duplicate missed by the image index can
    still be caught by the text index. Row r of each array holds the candidate
    indices for query r; ``exclude_self`` drops the query's own index.
    """
    if not ranked_lists:
        return []
    n_queries = ranked_lists[0].shape[0]
    assert all(arr.shape[0] == n_queries for arr in ranked_lists), "query counts must match"

    merged: list[set[int]] = []
    for row in range(n_queries):
        candidates: set[int] = set()
        for arr in ranked_lists:
            candidates.update(int(i) for i in arr[row] if i >= 0)
        if exclude_self:
            candidates.discard(row)
        merged.append(candidates)
    return merged


def candidate_pairs_from_lists(candidate_sets: Sequence[set[int]]) -> list[tuple[int, int]]:
    """Deduplicated undirected pairs (i < j) from per-query candidate sets."""
    pairs: set[tuple[int, int]] = set()
    for query_idx, candidates in enumerate(candidate_sets):
        for cand_idx in candidates:
            if cand_idx != query_idx:
                pairs.add((min(query_idx, cand_idx), max(query_idx, cand_idx)))
    return sorted(pairs)


def coverage_report(candidate_sets: Sequence[set[int]], true_map: dict[int, set[int]]) -> dict:
    """How many true duplicates survived candidate retrieval (recall ceiling)."""
    total_true = sum(len(v) for v in true_map.values())
    found = sum(len(true_map.get(q, set()) & cands) for q, cands in enumerate(candidate_sets))
    sizes = [len(c) for c in candidate_sets]
    return {
        "candidate_recall": found / total_true if total_true else 0.0,
        "mean_candidates_per_query": float(np.mean(sizes)) if sizes else 0.0,
        "max_candidates_per_query": int(np.max(sizes)) if sizes else 0,
    }
