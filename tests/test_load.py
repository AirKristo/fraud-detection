"""Tests for src/data/load.py, run on the synthetic fixture in conftest.py."""

from pathlib import Path

import pandas as pd
import pytest

from src.data.load import (
    CONSTANT_COLUMNS,
    MINUS_ONE_MEANS_MISSING,
    MONTH_COLUMN,
    SPLIT_MONTHS,
    SchemaError,
    drop_constant_columns,
    load_dataset,
    replace_missing_codes,
    split_by_month,
    validate_schema,
)

# --- Schema validation -------------------------------------------------------------


def test_valid_frame_passes_validation(raw_frame: pd.DataFrame) -> None:
    validate_schema(raw_frame)


def test_missing_column_is_rejected(raw_frame: pd.DataFrame) -> None:
    with pytest.raises(SchemaError, match="missing columns"):
        validate_schema(raw_frame.drop(columns=["velocity_6h"]))


def test_unexpected_column_is_rejected(raw_frame: pd.DataFrame) -> None:
    with pytest.raises(SchemaError, match="unexpected columns"):
        validate_schema(raw_frame.assign(surprise_column=0))


def test_wrong_dtype_is_rejected(raw_frame: pd.DataFrame) -> None:
    with pytest.raises(SchemaError, match="customer_age: expected int64"):
        validate_schema(raw_frame.astype({"customer_age": "float64"}))


def test_unknown_category_is_rejected(raw_frame: pd.DataFrame) -> None:
    raw_frame.loc[3, "device_os"] = "android"
    with pytest.raises(SchemaError, match="device_os: unknown values"):
        validate_schema(raw_frame)


def test_non_binary_flag_is_rejected(raw_frame: pd.DataFrame) -> None:
    raw_frame.loc[3, "email_is_free"] = 2
    with pytest.raises(SchemaError, match="email_is_free"):
        validate_schema(raw_frame)


def test_month_out_of_range_is_rejected(raw_frame: pd.DataFrame) -> None:
    raw_frame.loc[3, MONTH_COLUMN] = 8
    with pytest.raises(SchemaError, match="month: values outside 0-7"):
        validate_schema(raw_frame)


def test_nulls_are_rejected(raw_frame: pd.DataFrame) -> None:
    raw_frame.loc[3, "income"] = None
    with pytest.raises(SchemaError, match="null values in"):
        validate_schema(raw_frame)


def test_all_problems_are_reported_together(raw_frame: pd.DataFrame) -> None:
    broken = raw_frame.drop(columns=["velocity_6h"]).assign(surprise_column=0)
    with pytest.raises(SchemaError, match="(?s)missing columns.*unexpected columns"):
        validate_schema(broken)


# --- Missing-value codes -----------------------------------------------------------


@pytest.mark.parametrize("column", MINUS_ONE_MEANS_MISSING)
def test_minus_one_code_becomes_missing(raw_frame: pd.DataFrame, column: str) -> None:
    cleaned = replace_missing_codes(raw_frame)
    assert pd.isna(cleaned.loc[0, column])
    assert cleaned.loc[1, column] == raw_frame.loc[1, column]


def test_negative_balcon_amount_becomes_missing(raw_frame: pd.DataFrame) -> None:
    cleaned = replace_missing_codes(raw_frame)
    assert pd.isna(cleaned.loc[0, "intended_balcon_amount"])
    assert cleaned.loc[1, "intended_balcon_amount"] == raw_frame.loc[1, "intended_balcon_amount"]


def test_real_negative_values_are_kept(raw_frame: pd.DataFrame) -> None:
    cleaned = replace_missing_codes(raw_frame)
    assert cleaned.loc[0, "credit_risk_score"] == -1
    assert cleaned.loc[0, "velocity_6h"] == -3.5


def test_only_coded_values_become_missing(raw_frame: pd.DataFrame) -> None:
    cleaned = replace_missing_codes(raw_frame)
    expected_missing = len(MINUS_ONE_MEANS_MISSING) + 1  # +1 for intended_balcon_amount
    assert cleaned.isna().sum().sum() == expected_missing


def test_replacing_codes_does_not_modify_input(raw_frame: pd.DataFrame) -> None:
    original = raw_frame.copy()
    replace_missing_codes(raw_frame)
    pd.testing.assert_frame_equal(raw_frame, original)


def test_constant_columns_are_dropped(raw_frame: pd.DataFrame) -> None:
    result = drop_constant_columns(raw_frame)
    assert not set(CONSTANT_COLUMNS) & set(result.columns)


# --- Month-based split -------------------------------------------------------------


def test_split_months_are_disjoint_and_cover_all_months() -> None:
    all_months = [month for months in SPLIT_MONTHS.values() for month in months]
    assert len(all_months) == len(set(all_months))
    assert set(all_months) == set(range(8))


def test_each_split_contains_only_its_months(raw_frame: pd.DataFrame) -> None:
    splits = split_by_month(raw_frame)
    for name, split in splits.items():
        assert set(split[MONTH_COLUMN]) == set(SPLIT_MONTHS[name])


def test_splits_cover_every_row_exactly_once(raw_frame: pd.DataFrame) -> None:
    splits = split_by_month(raw_frame)
    combined_index = pd.concat(splits.values()).index
    assert combined_index.is_unique
    assert sorted(combined_index) == sorted(raw_frame.index)


def test_training_months_come_before_evaluation_months() -> None:
    assert max(SPLIT_MONTHS["train"]) < min(SPLIT_MONTHS["validation"])
    assert max(SPLIT_MONTHS["validation"]) < min(SPLIT_MONTHS["test"])
    assert max(SPLIT_MONTHS["test"]) < min(SPLIT_MONTHS["production"])


# --- End to end from a CSV on disk -------------------------------------------------


def test_load_dataset_from_csv(raw_csv_path: Path) -> None:
    df = load_dataset(raw_csv_path)
    assert "device_fraud_count" not in df.columns
    assert pd.isna(df.loc[0, "prev_address_months_count"])
    assert df["prev_address_months_count"].dtype == "float64"
    assert df.loc[0, "credit_risk_score"] == -1
