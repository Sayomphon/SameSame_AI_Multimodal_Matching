"""E3/E4 — pair features, late fusion, and an optional learned pair classifier.

The pair stage turns "these two listings look alike" into a calibrated
match decision, combining modality similarities with variant-conflict
signals that pure embeddings miss (e.g. 128gb vs 256gb).
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Union

import joblib
import numpy as np
import pandas as pd

from .data import numeric_conflict, token_set
from .text_baseline import TfidfMatcher, fuzzy_ratio
from .utils import get_logger

logger = get_logger(__name__)

PathLike = Union[str, Path]

FEATURE_COLUMNS = (
    "image_cosine",
    "text_cosine",
    "tfidf_cosine",
    "fuzzy_ratio",
    "token_jaccard",
    "numeric_conflict",
    "length_ratio",
)


def compute_pair_features(
    pairs: Sequence[tuple[int, int]],
    titles: Sequence[str],
    image_embeddings: np.ndarray | None = None,
    text_embeddings: np.ndarray | None = None,
    tfidf_matcher: TfidfMatcher | None = None,
) -> pd.DataFrame:
    """Feature table for candidate pairs; missing modalities become 0.0.

    Index columns ``idx_a``/``idx_b`` are positional indices into the corpus
    used to build the embeddings/matcher, keeping the artifact joinable.
    """
    if not pairs:
        return pd.DataFrame(columns=["idx_a", "idx_b", *FEATURE_COLUMNS])

    idx_a = np.fromiter((p[0] for p in pairs), dtype=np.int64, count=len(pairs))
    idx_b = np.fromiter((p[1] for p in pairs), dtype=np.int64, count=len(pairs))

    features: dict[str, np.ndarray] = {"idx_a": idx_a, "idx_b": idx_b}

    if image_embeddings is not None:
        features["image_cosine"] = np.einsum(
            "ij,ij->i", image_embeddings[idx_a], image_embeddings[idx_b]
        ).astype(np.float32)
    else:
        features["image_cosine"] = np.zeros(len(pairs), dtype=np.float32)

    if text_embeddings is not None:
        features["text_cosine"] = np.einsum(
            "ij,ij->i", text_embeddings[idx_a], text_embeddings[idx_b]
        ).astype(np.float32)
    else:
        features["text_cosine"] = np.zeros(len(pairs), dtype=np.float32)

    if tfidf_matcher is not None:
        features["tfidf_cosine"] = tfidf_matcher.pairwise_cosine(idx_a, idx_b)
    else:
        features["tfidf_cosine"] = np.zeros(len(pairs), dtype=np.float32)

    fuzzy_scores = np.empty(len(pairs), dtype=np.float32)
    jaccard = np.empty(len(pairs), dtype=np.float32)
    conflicts = np.empty(len(pairs), dtype=np.float32)
    length_ratio = np.empty(len(pairs), dtype=np.float32)
    for row, (a, b) in enumerate(pairs):
        title_a, title_b = str(titles[a]), str(titles[b])
        fuzzy_scores[row] = fuzzy_ratio(title_a, title_b)
        tokens_a, tokens_b = token_set(title_a), token_set(title_b)
        union = tokens_a | tokens_b
        jaccard[row] = len(tokens_a & tokens_b) / len(union) if union else 0.0
        conflicts[row] = 1.0 if numeric_conflict(title_a, title_b) else 0.0
        len_a, len_b = len(title_a), len(title_b)
        length_ratio[row] = min(len_a, len_b) / max(len_a, len_b) if max(len_a, len_b) else 0.0

    features["fuzzy_ratio"] = fuzzy_scores
    features["token_jaccard"] = jaccard
    features["numeric_conflict"] = conflicts
    features["length_ratio"] = length_ratio
    return pd.DataFrame(features)


def fusion_score(features: pd.DataFrame, weights: dict[str, float]) -> np.ndarray:
    """E3 late fusion: weighted sum of similarity features, clipped to [0, 1].

    Only similarity-typed features are eligible; the numeric-conflict veto is
    applied at the clustering stage, not blended into the score.
    """
    unknown = set(weights) - set(FEATURE_COLUMNS)
    if unknown:
        raise ValueError(f"fusion weights reference unknown features: {sorted(unknown)}")
    score = np.zeros(len(features), dtype=np.float32)
    for name, weight in weights.items():
        score += float(weight) * features[name].to_numpy(dtype=np.float32)
    return np.clip(score, 0.0, 1.0)


def label_pairs(pairs: Sequence[tuple[int, int]], label_groups: Sequence) -> np.ndarray:
    """Ground-truth labels: 1 when both listings share a label_group."""
    labels = np.fromiter(
        (1 if label_groups[a] == label_groups[b] else 0 for a, b in pairs),
        dtype=np.int8,
        count=len(pairs),
    )
    return labels


class PairClassifier:
    """E4 — logistic regression over pair features with built-in scaling.

    Deliberately simple: interpretable coefficients, well-calibrated scores
    after Platt-style sigmoid fit, and fast enough for hundreds of thousands
    of candidate pairs on CPU. Swap for LightGBM behind the same interface
    if feature interactions warrant it.
    """

    def __init__(self, feature_columns: Sequence[str] = FEATURE_COLUMNS, seed: int = 42):
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler

        self.feature_columns = list(feature_columns)
        self.pipeline = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=1000, random_state=seed)),
            ]
        )

    def fit(self, features: pd.DataFrame, labels: np.ndarray) -> PairClassifier:
        matrix = features[self.feature_columns].to_numpy(dtype=np.float32)
        self.pipeline.fit(matrix, labels)
        logger.info("PairClassifier fitted on %d pairs (%.1f%% positive)",
                    len(labels), 100.0 * float(np.mean(labels)))
        return self

    def predict_proba(self, features: pd.DataFrame) -> np.ndarray:
        matrix = features[self.feature_columns].to_numpy(dtype=np.float32)
        return self.pipeline.predict_proba(matrix)[:, 1].astype(np.float32)

    def coefficients(self) -> dict[str, float]:
        clf = self.pipeline.named_steps["clf"]
        return dict(zip(self.feature_columns, (float(c) for c in clf.coef_[0])))

    def save(self, path: PathLike) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"feature_columns": self.feature_columns, "pipeline": self.pipeline}, path)

    @classmethod
    def load(cls, path: PathLike) -> PairClassifier:
        payload = joblib.load(path)
        instance = cls(feature_columns=payload["feature_columns"])
        instance.pipeline = payload["pipeline"]
        return instance


def matched_pairs(
    pairs: Sequence[tuple[int, int]],
    scores: np.ndarray,
    threshold: float,
) -> list[tuple[int, int, float]]:
    """Pairs whose score clears the threshold, as (idx_a, idx_b, score)."""
    keep = scores >= threshold
    return [(int(a), int(b), float(s)) for (a, b), s, k in zip(pairs, scores, keep) if k]
