"""E5 — duplicate clustering: threshold graph + connected components with
variant-conflict vetoes to limit transitive over-merge (A~B, B~C but A!=C).
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from .data import numeric_conflict
from .utils import get_logger

logger = get_logger(__name__)


class UnionFind:
    """Path-compressed union-find over positional indices 0..n-1."""

    def __init__(self, n: int):
        self.parent = list(range(n))
        self.rank = [0] * n

    def find(self, x: int) -> int:
        root = x
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[x] != root:  # path compression
            self.parent[x], x = root, self.parent[x]
        return root

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1


def cluster_matches(
    n_items: int,
    matched_edges: Sequence[tuple[int, int, float]],
    titles: Sequence[str] | None = None,
    apply_numeric_conflict_veto: bool = True,
    max_cluster_size_warn: int = 50,
) -> np.ndarray:
    """Connected-components clustering with per-edge conflict vetoes.

    Every listing gets a cluster id (singletons keep their own); edges whose
    titles disagree on a number+unit value (e.g. "128 gb" vs "256 gb") are
    dropped before union, which is the main defense against transitive
    over-merge of product variants.

    Returns an array of cluster ids of length ``n_items``, relabeled to be
    contiguous and deterministic (ordered by first member index).
    """
    uf = UnionFind(n_items)
    n_vetoed = 0
    for idx_a, idx_b, _score in matched_edges:
        if apply_numeric_conflict_veto and titles is not None:
            if numeric_conflict(str(titles[idx_a]), str(titles[idx_b])):
                n_vetoed += 1
                continue
        uf.union(idx_a, idx_b)

    if n_vetoed:
        logger.info("Vetoed %d / %d edges via numeric-unit conflict", n_vetoed, len(matched_edges))

    roots = [uf.find(i) for i in range(n_items)]
    relabel: dict[int, int] = {}
    labels = np.empty(n_items, dtype=np.int64)
    for i, root in enumerate(roots):
        if root not in relabel:
            relabel[root] = len(relabel)
        labels[i] = relabel[root]

    sizes = np.bincount(labels)
    oversized = int(np.sum(sizes > max_cluster_size_warn))
    if oversized:
        logger.warning(
            "%d clusters exceed %d members (max=%d) — inspect for over-merge",
            oversized, max_cluster_size_warn, int(sizes.max()),
        )
    return labels


def clusters_to_groups(labels: np.ndarray) -> list[set[int]]:
    """Cluster labels -> list of member-index sets (singletons included)."""
    groups: dict[int, set[int]] = {}
    for idx, label in enumerate(labels):
        groups.setdefault(int(label), set()).add(idx)
    return list(groups.values())


def cluster_summary(labels: np.ndarray) -> dict[str, float]:
    sizes = np.bincount(labels)
    multi = sizes[sizes > 1]
    return {
        "n_items": int(labels.size),
        "n_clusters": int(sizes.size),
        "n_multi_clusters": int(multi.size),
        "largest_cluster": int(sizes.max()) if sizes.size else 0,
        "mean_multi_cluster_size": float(multi.mean()) if multi.size else 0.0,
    }
