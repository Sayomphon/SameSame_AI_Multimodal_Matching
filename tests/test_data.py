from __future__ import annotations

import pandas as pd
import pytest

from samesame.data import (
    extract_numeric_units,
    group_split,
    load_listings,
    normalize_title,
    numeric_conflict,
    token_set,
    true_duplicate_map,
)


class TestNormalizeTitle:
    def test_preserves_model_numbers_and_units(self):
        assert normalize_title("Apple iPhone 13 128GB Blue!") == "apple iphone 13 128 gb blue"

    def test_nfkc_folds_fullwidth_characters(self):
        assert normalize_title("ｉＰｈｏｎｅ　１２８ＧＢ") == "iphone 128 gb"

    def test_splits_glued_number_unit(self):
        assert "256 gb" in normalize_title("iphone13 256gb")

    def test_collapses_whitespace_and_punctuation(self):
        assert normalize_title("  Nike   Air--Zoom  ") == "nike air zoom"

    def test_keeps_thai_text(self):
        assert normalize_title("เคสมือถือ Samsung S21") == "เคสมือถือ samsung s21"


class TestNumericUnits:
    def test_extracts_unit_value_map(self):
        units = extract_numeric_units("iPhone 13 128GB with 20W charger")
        assert units["gb"] == frozenset({"128"})
        assert units["w"] == frozenset({"20"})

    def test_conflict_on_same_unit_different_value(self):
        assert numeric_conflict("iphone 13 128gb", "iphone 13 256gb") is True

    def test_no_conflict_when_values_agree(self):
        assert numeric_conflict("iphone 13 128gb blue", "iphone 13 128 gb red") is False

    def test_no_conflict_when_units_disjoint(self):
        assert numeric_conflict("charger 20w", "cable 2 m") is False

    def test_decimal_values_normalized(self):
        assert numeric_conflict("bottle 1.5 l", "bottle 1,5 l") is False


class TestGroupSplit:
    def _many_groups_df(self) -> pd.DataFrame:
        rows = [
            (f"p{i:03d}", f"product {chr(97 + i % 25)} model {i // 2}", f"g{i // 2}")
            for i in range(100)
        ]
        return pd.DataFrame(rows, columns=["posting_id", "title", "label_group"])

    def test_no_group_overlap(self):
        train_df, test_df = group_split(self._many_groups_df(), test_size=0.2, seed=7)
        assert not set(train_df.label_group) & set(test_df.label_group)
        assert len(train_df) + len(test_df) == 100

    def test_deterministic_given_seed(self):
        df = self._many_groups_df()
        first = group_split(df, test_size=0.2, seed=7)[0]
        second = group_split(df, test_size=0.2, seed=7)[0]
        pd.testing.assert_frame_equal(first, second)


class TestLoadListings:
    def test_loads_and_subsamples_whole_groups(self, tmp_path, toy_df):
        csv_path = tmp_path / "train.csv"
        toy_df.to_csv(csv_path, index=False)
        df = load_listings(csv_path, max_listings=8, seed=1)
        assert len(df) <= 8
        # every kept group must be complete (size 4 in the toy data)
        assert (df.groupby("label_group").size() == 4).all()

    def test_missing_columns_raise(self, tmp_path):
        csv_path = tmp_path / "bad.csv"
        pd.DataFrame({"posting_id": ["a"], "title": ["t"]}).to_csv(csv_path, index=False)
        with pytest.raises(ValueError, match="label_group"):
            load_listings(csv_path)

    def test_missing_file_raises_with_guidance(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="download"):
            load_listings(tmp_path / "nope.csv")


def test_true_duplicate_map(toy_df):
    dup_map = true_duplicate_map(toy_df)
    assert dup_map[0] == {1, 2, 3}
    assert 0 not in dup_map[0]
    assert all(len(v) == 3 for v in dup_map.values())


def test_token_set_is_normalized(toy_df):
    assert "apple" in token_set("APPLE iPhone")
    assert token_set("Nike AIR") == token_set("nike air")


def test_group_split_on_toy_data(toy_df):
    train_df, test_df = group_split(toy_df, test_size=0.5, seed=42)
    assert not set(train_df.label_group) & set(test_df.label_group)
