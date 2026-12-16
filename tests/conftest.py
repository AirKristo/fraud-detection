"""Shared pytest fixtures.

TEST FIXTURE ONLY: the data built here is synthetic and tiny. It exists so the pipeline
can be tested in CI, where the real dataset is never available. It is never used for
any reported result.
"""

from pathlib import Path

import pandas as pd
import pytest

from src.data.load import CATEGORICAL_LEVELS, RAW_SCHEMA, SPLIT_MONTHS

ROWS_PER_MONTH = 2
ALL_MONTHS = sorted(month for months in SPLIT_MONTHS.values() for month in months)


@pytest.fixture
def raw_frame() -> pd.DataFrame:
    """Build a small raw table that passes validation, with known missing-value codes.

    Row 0 holds every kind of negative value the pipeline must handle: -1 codes, a
    negative intended_balcon_amount, and negatives that are real values and must stay
    (credit_risk_score = -1, velocity_6h < 0). All other rows hold ordinary values.
    """
    n_rows = ROWS_PER_MONTH * len(ALL_MONTHS)
    data = {}
    for column, dtype in RAW_SCHEMA.items():
        if column in CATEGORICAL_LEVELS:
            data[column] = [CATEGORICAL_LEVELS[column][0]] * n_rows
        elif dtype == "int64":
            data[column] = [1] * n_rows
        else:
            data[column] = [1.5] * n_rows

    df = pd.DataFrame(data)
    df["month"] = [month for month in ALL_MONTHS for _ in range(ROWS_PER_MONTH)]
    df["fraud_bool"] = [row % 2 for row in range(n_rows)]
    df["device_fraud_count"] = 0

    df.loc[0, "prev_address_months_count"] = -1
    df.loc[0, "current_address_months_count"] = -1
    df.loc[0, "bank_months_count"] = -1
    df.loc[0, "session_length_in_minutes"] = -1.0
    df.loc[0, "device_distinct_emails_8w"] = -1
    df.loc[0, "intended_balcon_amount"] = -4.2
    df.loc[0, "credit_risk_score"] = -1
    df.loc[0, "velocity_6h"] = -3.5
    return df


@pytest.fixture
def raw_csv_path(raw_frame: pd.DataFrame, tmp_path: Path) -> Path:
    """Write the raw fixture to a temporary CSV, like the real file on disk."""
    path = tmp_path / "Base.csv"
    raw_frame.to_csv(path, index=False)
    return path
