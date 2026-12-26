"""Tests for the statistical helpers in notebooks/eda.py."""

import numpy as np
import pandas as pd
import pytest

from notebooks.eda import compact_count, format_level, univariate_auc, wilson_interval


def test_auc_is_one_when_fraud_always_has_higher_values() -> None:
    values = pd.Series([1, 2, 3, 10, 11])
    labels = pd.Series([0, 0, 0, 1, 1])
    assert univariate_auc(values, labels) == pytest.approx(1.0)


def test_auc_is_zero_when_fraud_always_has_lower_values() -> None:
    values = pd.Series([10, 11, 12, 1, 2])
    labels = pd.Series([0, 0, 0, 1, 1])
    assert univariate_auc(values, labels) == pytest.approx(0.0)


def test_auc_is_half_for_a_constant_feature() -> None:
    values = pd.Series([5, 5, 5, 5, 5])
    labels = pd.Series([0, 1, 0, 1, 0])
    assert univariate_auc(values, labels) == pytest.approx(0.5)


def test_auc_counts_ties_as_half() -> None:
    # One fraud value ties one legit value and beats the other: (1 + 0.5) / 2 = 0.75.
    values = pd.Series([1, 2, 2])
    labels = pd.Series([0, 0, 1])
    assert univariate_auc(values, labels) == pytest.approx(0.75)


def test_wilson_interval_contains_the_observed_rate() -> None:
    frauds = np.array([0, 5, 50])
    totals = np.array([100, 100, 100])
    low, high = wilson_interval(frauds, totals)
    rates = frauds / totals
    assert np.all(low <= rates)
    assert np.all(rates <= high)


def test_wilson_interval_stays_within_zero_and_one() -> None:
    low, high = wilson_interval(np.array([0, 10]), np.array([10, 10]))
    assert np.all(low >= 0)
    assert np.all(high <= 1)


def test_wilson_interval_narrows_with_more_data() -> None:
    low_small, high_small = wilson_interval(np.array([10]), np.array([1_000]))
    low_large, high_large = wilson_interval(np.array([1_000]), np.array([100_000]))
    assert (high_large - low_large)[0] < (high_small - low_small)[0]


def test_format_level_trims_floating_point_noise() -> None:
    assert format_level(0.6000000000000001) == "0.6"


def test_format_level_keeps_strings_and_integers() -> None:
    assert format_level("CA") == "CA"
    assert format_level(10) == "10"


def test_compact_count_keeps_small_counts_exact() -> None:
    assert compact_count(289) == "289"
    assert compact_count(1_669) == "1.7K"
    assert compact_count(992_952) == "993K"
