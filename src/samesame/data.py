"""Data loading, title normalization, and leakage-safe group splitting.

Schema follows the Shopee Product Matching dataset:
``posting_id, image, image_phash, title, label_group`` — only the columns in
``REQUIRED_COLUMNS`` are mandatory, so any marketplace export with an id,
a title, and a duplicate-group label works.
"""

from __future__ import annotations

import re
import unicodedata
from pathlib import Path
from typing import Union

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from .utils import get_logger

logger = get_logger(__name__)

PathLike = Union[str, Path]

REQUIRED_COLUMNS = ("posting_id", "title", "label_group")

# Units that matter for product variants; a mismatch on these usually means a
# *different* product (128gb vs 256gb), so they feed the numeric-conflict veto.
_UNIT_PATTERN = (
    r"(gb|tb|mb|kb|ml|l|liter|kg|mg|g|gr|gram|mm|cm|m|inch|in|ft|"
    r"w|kw|v|mv|a|ma|mah|hz|ghz|mhz|pcs|pack|pc|x|px|mp|ct|oz|yard|meter)"
)
_NUMERIC_UNIT_RE = re.compile(rf"(\d+(?:[.,]\d+)?)\s*{_UNIT_PATTERN}\b", re.IGNORECASE)
_STANDALONE_NUMBER_RE = re.compile(r"\b\d{2,}\b")


def load_listings(
    csv_path: PathLike,
    image_dir: PathLike | None = None,
    max_listings: int | None = None,
    seed: int = 42,
) -> pd.DataFrame:
    """Load and validate the listings table.

    Subsampling (``max_listings``) keeps whole ``label_group``s together so a
    duplicate group is never truncated, which would silently deflate recall.
    """
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Listings CSV not found: {csv_path}. "
            "Run scripts/download_data.py or see README for dataset setup."
        )
    df = pd.read_csv(csv_path)

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Listings CSV missing required columns: {missing}")

    before = len(df)
    df = df.drop_duplicates(subset="posting_id").reset_index(drop=True)
    if len(df) != before:
        logger.warning("Dropped %d duplicated posting_id rows", before - len(df))

    n_missing_title = int(df["title"].isna().sum())
    if n_missing_title:
        logger.warning("Dropping %d rows with missing titles", n_missing_title)
        df = df.dropna(subset=["title"]).reset_index(drop=True)

    if max_listings is not None and len(df) > max_listings:
        df = _subsample_by_group(df, max_listings, seed)

    if image_dir is not None and "image" in df.columns:
        image_dir = Path(image_dir)
        df["image_path"] = df["image"].map(lambda name: str(image_dir / str(name)))

    logger.info("Loaded %d listings, %d label groups", len(df), df["label_group"].nunique())
    return df


def _subsample_by_group(df: pd.DataFrame, max_listings: int, seed: int) -> pd.DataFrame:
    """Sample whole label groups (shuffled deterministically) up to the row budget."""
    rng = np.random.default_rng(seed)
    groups = list(df["label_group"].unique())
    groups = [groups[i] for i in rng.permutation(len(groups))]
    group_sizes = df["label_group"].value_counts()

    kept: list[object] = []
    total = 0
    for group in groups:
        size = int(group_sizes[group])
        if total + size > max_listings:
            continue
        kept.append(group)
        total += size
    sampled = df[df["label_group"].isin(kept)].reset_index(drop=True)
    logger.info("Subsampled to %d listings across %d groups", len(sampled), len(kept))
    return sampled


def normalize_title(title: str) -> str:
    """Normalize a product title without destroying variant-critical tokens.

    NFKC folds fullwidth/compatibility forms (common in SEA marketplace data),
    casing and punctuation are collapsed, but digits and unit suffixes are kept
    verbatim because they distinguish product variants.
    """
    text = unicodedata.normalize("NFKC", str(title))
    text = text.lower()
    # Split glued number+unit ("128gb" -> "128 gb") so both tokenizers agree.
    text = _NUMERIC_UNIT_RE.sub(lambda m: f"{m.group(1).replace(',', '.')} {m.group(2)}", text)
    # Strip punctuation/symbols but keep combining marks (Mn/Mc/Me) — Thai and
    # other Brahmic-script vowels are marks that plain \w would destroy.
    def _keep(ch: str) -> bool:
        return ch.isalnum() or ch.isspace() or ch == "." or unicodedata.category(ch).startswith("M")

    text = "".join(ch if _keep(ch) else " " for ch in text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def extract_numeric_units(title: str) -> dict[str, frozenset[str]]:
    """Map unit -> set of numbers appearing with it, e.g. {"gb": {"128"}}.

    Used for the variant-conflict veto: two listings that both state a value
    for the same unit but disagree are very likely different variants.
    """
    text = unicodedata.normalize("NFKC", str(title)).lower()
    found: dict[str, set[str]] = {}
    for match in _NUMERIC_UNIT_RE.finditer(text):
        number = match.group(1).replace(",", ".")
        if "." in number:  # normalize decimals only: 1.50 -> 1.5, but 20 stays 20
            number = number.rstrip("0").rstrip(".") or "0"
        unit = match.group(2).lower()
        found.setdefault(unit, set()).add(number)
    return {unit: frozenset(values) for unit, values in found.items()}


def numeric_conflict(title_a: str, title_b: str) -> bool:
    """True when both titles state a value for the same unit and disagree."""
    units_a = extract_numeric_units(title_a)
    units_b = extract_numeric_units(title_b)
    for unit in units_a.keys() & units_b.keys():
        if units_a[unit] != units_b[unit]:
            return True
    return False


def token_set(title: str) -> frozenset[str]:
    return frozenset(normalize_title(title).split())


def group_split(
    df: pd.DataFrame,
    test_size: float = 0.2,
    seed: int = 42,
    group_column: str = "label_group",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split by whole duplicate groups; a group leaking across train/test would
    make every metric optimistic, so the non-overlap invariant is asserted."""
    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    train_idx, test_idx = next(splitter.split(df, groups=df[group_column]))
    train_df = df.iloc[train_idx].reset_index(drop=True)
    test_df = df.iloc[test_idx].reset_index(drop=True)

    overlap = set(train_df[group_column]) & set(test_df[group_column])
    assert not overlap, f"label_group leakage across split: {sorted(overlap)[:5]}..."
    logger.info("Split: %d train / %d test listings", len(train_df), len(test_df))
    return train_df, test_df


def true_duplicate_map(df: pd.DataFrame) -> dict[int, set[int]]:
    """Positional index -> set of positional indices of true duplicates (excl. self)."""
    duplicates: dict[int, set[int]] = {}
    for _, indices in df.groupby("label_group").indices.items():
        index_set = set(int(i) for i in indices)
        for i in index_set:
            duplicates[i] = index_set - {i}
    return duplicates
