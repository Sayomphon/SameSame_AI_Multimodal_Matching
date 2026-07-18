from __future__ import annotations

import numpy as np

from samesame.clustering import UnionFind, cluster_matches, cluster_summary, clusters_to_groups


class TestUnionFind:
    def test_union_and_find(self):
        uf = UnionFind(5)
        uf.union(0, 1)
        uf.union(1, 2)
        assert uf.find(0) == uf.find(2)
        assert uf.find(3) != uf.find(0)

    def test_idempotent_union(self):
        uf = UnionFind(3)
        uf.union(0, 1)
        uf.union(0, 1)
        assert uf.find(0) == uf.find(1)


def test_transitive_merge_without_titles():
    # A-B and B-C edges merge A, B, C even though A-C was never scored
    labels = cluster_matches(4, [(0, 1, 0.9), (1, 2, 0.8)], titles=None)
    assert labels[0] == labels[1] == labels[2]
    assert labels[3] != labels[0]


def test_numeric_conflict_veto_blocks_variant_merge():
    titles = ["iphone 128 gb", "iphone 128gb new", "iphone 256 gb", "iphone 256gb new"]
    # high-score edges across the variant boundary must be vetoed
    edges = [(0, 1, 0.95), (2, 3, 0.95), (1, 2, 0.94), (0, 3, 0.94)]
    labels = cluster_matches(4, edges, titles=titles, apply_numeric_conflict_veto=True)
    assert labels[0] == labels[1]
    assert labels[2] == labels[3]
    assert labels[0] != labels[2], "128GB and 256GB variants must not merge"

    # without the veto the same edges over-merge everything — the failure mode
    merged = cluster_matches(4, edges, titles=titles, apply_numeric_conflict_veto=False)
    assert len(set(merged.tolist())) == 1


def test_labels_are_contiguous_and_deterministic():
    labels = cluster_matches(6, [(4, 5, 0.9)], titles=None)
    assert sorted(set(labels.tolist())) == list(range(5))
    # first-seen ordering: item 0 gets cluster 0
    assert labels[0] == 0


def test_clusters_to_groups_includes_singletons():
    labels = np.array([0, 0, 1, 2])
    groups = clusters_to_groups(labels)
    assert sorted(map(len, groups)) == [1, 1, 2]


def test_cluster_summary():
    labels = np.array([0, 0, 0, 1, 2])
    summary = cluster_summary(labels)
    assert summary["n_clusters"] == 3
    assert summary["n_multi_clusters"] == 1
    assert summary["largest_cluster"] == 3
