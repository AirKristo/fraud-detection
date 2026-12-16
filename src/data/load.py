"""Load, validate, clean, and split the BAF Base dataset.

The pipeline runs in a fixed order:
    read_raw -> validate_schema -> replace_missing_codes -> drop_constant_columns
    -> split_by_month

Every rule here comes from an audit of the raw file. See docs/decisions/002 and 003.

Run it on the real data to print split sizes and missing-value rates:

    python -m src.data.load
"""

from pathlib import Path

import pandas as pd
from pandas.api.types import is_string_dtype

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "Base.csv"

TARGET_COLUMN = "fraud_bool"
MONTH_COLUMN = "month"
STRING_DTYPE = "str"

# Expected type of every raw column, in file order.
RAW_SCHEMA: dict[str, str] = {
    "fraud_bool": "int64",
    "income": "float64",
    "name_email_similarity": "float64",
    "prev_address_months_count": "int64",
    "current_address_months_count": "int64",
    "customer_age": "int64",
    "days_since_request": "float64",
    "intended_balcon_amount": "float64",
    "payment_type": STRING_DTYPE,
    "zip_count_4w": "int64",
    "velocity_6h": "float64",
    "velocity_24h": "float64",
    "velocity_4w": "float64",
    "bank_branch_count_8w": "int64",
    "date_of_birth_distinct_emails_4w": "int64",
    "employment_status": STRING_DTYPE,
    "credit_risk_score": "int64",
    "email_is_free": "int64",
    "housing_status": STRING_DTYPE,
    "phone_home_valid": "int64",
    "phone_mobile_valid": "int64",
    "bank_months_count": "int64",
    "has_other_cards": "int64",
    "proposed_credit_limit": "float64",
    "foreign_request": "int64",
    "source": STRING_DTYPE,
    "session_length_in_minutes": "float64",
    "device_os": STRING_DTYPE,
    "keep_alive_session": "int64",
    "device_distinct_emails_8w": "int64",
    "device_fraud_count": "int64",
    "month": "int64",
}

# Allowed values for each categorical column. Anything else is rejected, not guessed at.
CATEGORICAL_LEVELS: dict[str, list[str]] = {
    "payment_type": ["AA", "AB", "AC", "AD", "AE"],
    "employment_status": ["CA", "CB", "CC", "CD", "CE", "CF", "CG"],
    "housing_status": ["BA", "BB", "BC", "BD", "BE", "BF", "BG"],
    "source": ["INTERNET", "TELEAPP"],
    "device_os": ["linux", "macintosh", "other", "windows", "x11"],
}

BINARY_COLUMNS: list[str] = [
    "fraud_bool",
    "email_is_free",
    "phone_home_valid",
    "phone_mobile_valid",
    "has_other_cards",
    "foreign_request",
    "keep_alive_session",
]
BINARY_VALUES = {0, 1}
VALID_MONTHS = set(range(8))

# Missing-value codes (decision note 003). Rules are per column on purpose: a blanket
# "-1 means missing" rule would wrongly erase real credit_risk_score values.
MINUS_ONE_MEANS_MISSING: list[str] = [
    "prev_address_months_count",
    "current_address_months_count",
    "bank_months_count",
    "session_length_in_minutes",
    "device_distinct_emails_8w",
]
NEGATIVE_MEANS_MISSING: list[str] = ["intended_balcon_amount"]
MISSING_CODE = -1

# Same value in every row of the raw file, so it carries no information.
CONSTANT_COLUMNS: list[str] = ["device_fraud_count"]

# Month-based split (decision note 002): train on the past, evaluate on the future.
SPLIT_MONTHS: dict[str, list[int]] = {
    "train": [0, 1, 2, 3, 4],
    "validation": [5],
    "test": [6],
    "production": [7],
}


class SchemaError(ValueError):
    """Raised when data does not match the expected raw schema."""


def read_raw(path: Path = RAW_DATA_PATH) -> pd.DataFrame:
    """Read the raw CSV with explicit column types.

    Args:
        path: Location of the raw Base.csv file.

    Returns:
        The raw data, unmodified apart from type parsing.
    """
    return pd.read_csv(path, dtype=RAW_SCHEMA)


def _missing_or_unexpected_columns(df: pd.DataFrame) -> list[str]:
    """Return problems with the set of columns present."""
    problems = []
    missing = [column for column in RAW_SCHEMA if column not in df.columns]
    unexpected = [column for column in df.columns if column not in RAW_SCHEMA]
    if missing:
        problems.append(f"missing columns: {missing}")
    if unexpected:
        problems.append(f"unexpected columns: {unexpected}")
    return problems


def _dtype_problems(df: pd.DataFrame) -> list[str]:
    """Return columns whose type differs from RAW_SCHEMA."""
    problems = []
    for column, expected in RAW_SCHEMA.items():
        if column not in df.columns:
            continue
        actual = df[column].dtype
        if expected == STRING_DTYPE:
            matches = is_string_dtype(actual)
        else:
            matches = str(actual) == expected
        if not matches:
            problems.append(f"{column}: expected {expected}, got {actual}")
    return problems


def _value_problems(df: pd.DataFrame) -> list[str]:
    """Return nulls, unknown categories, and out-of-range flags or months."""
    problems = []

    null_columns = df.columns[df.isna().any()].tolist()
    if null_columns:
        problems.append(f"null values in: {null_columns}")

    for column, levels in CATEGORICAL_LEVELS.items():
        if column in df.columns:
            unknown = set(df[column].dropna().unique()) - set(levels)
            if unknown:
                problems.append(f"{column}: unknown values {sorted(unknown)}")

    for column in BINARY_COLUMNS:
        if column in df.columns:
            invalid = set(df[column].dropna().unique()) - BINARY_VALUES
            if invalid:
                problems.append(f"{column}: values outside {{0, 1}}: {sorted(invalid)}")

    if MONTH_COLUMN in df.columns:
        invalid_months = set(df[MONTH_COLUMN].dropna().unique()) - VALID_MONTHS
        if invalid_months:
            problems.append(f"{MONTH_COLUMN}: values outside 0-7: {sorted(invalid_months)}")

    return problems


def validate_schema(df: pd.DataFrame) -> None:
    """Check columns, types, and values against the expected raw schema.

    Collects every problem before raising, so one run shows everything that is wrong.

    Args:
        df: Raw data, before any cleaning.

    Raises:
        SchemaError: If any check fails.
    """
    problems = _missing_or_unexpected_columns(df) + _dtype_problems(df) + _value_problems(df)
    if problems:
        raise SchemaError("Raw data failed validation:\n- " + "\n- ".join(problems))


def replace_missing_codes(df: pd.DataFrame) -> pd.DataFrame:
    """Turn numeric missing-value codes into NaN, column by column.

    Columns that receive NaN become float64, since int64 cannot hold missing values.

    Args:
        df: Validated raw data.

    Returns:
        A copy with missing-value codes replaced by NaN. The input is not modified.
    """
    cleaned = df.copy()
    for column in MINUS_ONE_MEANS_MISSING:
        cleaned[column] = cleaned[column].mask(cleaned[column] == MISSING_CODE).astype("float64")
    for column in NEGATIVE_MEANS_MISSING:
        cleaned[column] = cleaned[column].mask(cleaned[column] < 0).astype("float64")
    return cleaned


def drop_constant_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Drop the columns listed in CONSTANT_COLUMNS.

    The list is fixed from the audit rather than recomputed per batch. Recomputing could
    drop different columns for different months and silently change the feature set.

    Args:
        df: Data containing the constant columns.

    Returns:
        A copy without the constant columns.
    """
    return df.drop(columns=CONSTANT_COLUMNS)


def split_by_month(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Split rows into train, validation, test, and production sets by month.

    Args:
        df: Cleaned data with a month column.

    Returns:
        A dict mapping split name to its rows. Original row indexes are kept so any
        row can be traced back to the raw file.
    """
    return {name: df[df[MONTH_COLUMN].isin(months)].copy() for name, months in SPLIT_MONTHS.items()}


def load_dataset(path: Path = RAW_DATA_PATH) -> pd.DataFrame:
    """Read, validate, and clean the raw data in one step.

    Args:
        path: Location of the raw Base.csv file.

    Returns:
        Cleaned data, ready to split.
    """
    raw = read_raw(path)
    validate_schema(raw)
    return drop_constant_columns(replace_missing_codes(raw))


def summarize_splits(splits: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Count rows and fraud cases in each split.

    Args:
        splits: Output of split_by_month.

    Returns:
        One row per split with its months, row count, fraud count, and fraud rate.
    """
    return pd.DataFrame(
        {
            "months": [str(SPLIT_MONTHS[name]) for name in splits],
            "rows": [len(split) for split in splits.values()],
            "frauds": [int(split[TARGET_COLUMN].sum()) for split in splits.values()],
            "fraud_rate": [split[TARGET_COLUMN].mean() for split in splits.values()],
        },
        index=list(splits),
    )


def missing_rates(df: pd.DataFrame) -> pd.Series:
    """Return the share of missing values for each column that has any.

    Args:
        df: Cleaned data.

    Returns:
        Missing share per column, largest first.
    """
    rates = df.isna().mean()
    return rates[rates > 0].sort_values(ascending=False)


def main() -> None:
    """Load the real data and print split sizes and missing-value rates."""
    df = load_dataset()
    splits = split_by_month(df)

    print(f"Rows after cleaning: {len(df):,}, columns: {df.shape[1]}\n")
    print(summarize_splits(splits).to_string(float_format="{:.3%}".format))
    print("\nMissing values after replacing codes:")
    print(missing_rates(df).to_string(float_format="{:.2%}".format))


if __name__ == "__main__":
    main()
