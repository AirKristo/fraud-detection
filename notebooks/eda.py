"""Exploratory data analysis for the BAF Base dataset.

Answers six questions

1. How do fraud rate and application volume change month by month?
2. Is a missing value itself a sign of fraud?
3. Which numeric features separate fraud from legitimate applications on their own?
4. How does the fraud rate vary across categorical features?
5. How does the fraud rate vary across protected attributes (age, income, employment)?
6. Which features shift across months, relative to the training months?

Run from the project root (needs data/raw/Base.csv):

    python -m notebooks.eda
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

from src.data.load import (
    CATEGORICAL_LEVELS,
    MINUS_ONE_MEANS_MISSING,
    MONTH_COLUMN,
    NEGATIVE_MEANS_MISSING,
    SPLIT_MONTHS,
    TARGET_COLUMN,
    load_dataset,
)

FIGURES_DIR = Path(__file__).resolve().parents[1] / "docs" / "figures"
FIGURE_DPI = 150

# Colors (validated reference palette). Text never uses a series color.
BLUE = "#257de0"
ORANGE = "#f47230"
RED = "#ec4647"
TEXT_PRIMARY = "#191919"
TEXT_SECONDARY = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
NEUTRAL_MIDPOINT = "#efefef"
SHIFT_COLORMAP = LinearSegmentedColormap.from_list(
    "blue_gray_red", ["#1757ac", "#84b9f3", NEUTRAL_MIDPOINT, "#f39a9a", "#c93536"]
)

Z_95 = 1.96  # two-sided 95% normal quantile, for Wilson intervals
SHIFT_LABEL_THRESHOLD = 0.10  # label heatmap cells with |shift| at or above this
SHIFT_COLOR_LIMIT = 0.30  # colors saturate at +/- this many standard deviations

MISSING_CODED_COLUMNS = MINUS_ONE_MEANS_MISSING + NEGATIVE_MEANS_MISSING
PROTECTED_COLUMNS = ["customer_age", "income", "employment_status"]
OTHER_CATEGORICAL_COLUMNS = [c for c in CATEGORICAL_LEVELS if c not in PROTECTED_COLUMNS]
SPLIT_LABELS = {"train": "Train", "validation": "Val", "test": "Test", "production": "Prod"}
# Vertical lines between splits, halfway between the last month of one and the next.
SPLIT_BOUNDARIES = [max(months) + 0.5 for months in list(SPLIT_MONTHS.values())[:-1]]


# --- Helpers -----------------------------------------------------------------------


def apply_style() -> None:
    """Set quiet chart defaults: hairline grid, recessive axes, text in ink colors."""
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": AXIS,
            "axes.labelcolor": TEXT_SECONDARY,
            "axes.titlecolor": TEXT_PRIMARY,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": GRID,
            "grid.linewidth": 1,
            "xtick.color": TEXT_SECONDARY,
            "ytick.color": TEXT_SECONDARY,
            "xtick.labelcolor": TEXT_SECONDARY,
            "ytick.labelcolor": TEXT_SECONDARY,
            "font.size": 9,
            "legend.frameon": False,
            "legend.labelcolor": TEXT_SECONDARY,
        }
    )


def wilson_interval(frauds: np.ndarray, totals: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return 95% Wilson confidence bounds for fraud rates.

    Wilson intervals stay sensible for small counts and rates near zero, where the
    usual normal approximation can produce negative lower bounds.

    Args:
        frauds: Number of fraud cases per group.
        totals: Number of applications per group.

    Returns:
        Lower and upper bounds, as proportions.
    """
    rate = frauds / totals
    denominator = 1 + Z_95**2 / totals
    center = (rate + Z_95**2 / (2 * totals)) / denominator
    half_width = (
        Z_95 * np.sqrt(rate * (1 - rate) / totals + Z_95**2 / (4 * totals**2)) / denominator
    )
    # Clip away floating-point dust (e.g. -2e-17) at rates of exactly 0 or 1.
    return np.clip(center - half_width, 0, 1), np.clip(center + half_width, 0, 1)


def fraud_rate_table(df: pd.DataFrame, column: str) -> pd.DataFrame:
    """Return rows, frauds, fraud rate, and its 95% interval for each value of a column.

    Args:
        df: Cleaned data.
        column: Column to group by.

    Returns:
        One row per value, in sorted order.
    """
    grouped = df.groupby(column, observed=True)[TARGET_COLUMN].agg(rows="size", frauds="sum")
    grouped["fraud_rate"] = grouped["frauds"] / grouped["rows"]
    grouped["ci_low"], grouped["ci_high"] = wilson_interval(
        grouped["frauds"].to_numpy(), grouped["rows"].to_numpy()
    )
    return grouped


def univariate_auc(values: pd.Series, labels: pd.Series) -> float:
    """Return the ROC-AUC of a single feature used directly as a score.

    Uses the rank-sum (Mann-Whitney) identity, so ties count as half and no extra
    library is needed. 0.5 means no signal; above 0.5 means higher values go with
    fraud, below 0.5 means lower values do.

    Args:
        values: Feature values, without missing entries.
        labels: Fraud labels (0/1) aligned with values.

    Returns:
        The AUC, between 0 and 1.
    """
    ranks = values.rank()
    n_fraud = int(labels.sum())
    n_legit = len(labels) - n_fraud
    fraud_rank_sum = ranks[labels == 1].sum()
    return (fraud_rank_sum - n_fraud * (n_fraud + 1) / 2) / (n_fraud * n_legit)


def add_reference_line(ax: plt.Axes, value: float, label: str, vertical: bool = True) -> None:
    """Draw a dashed reference line that ends in its name and value."""
    style = {"color": TEXT_SECONDARY, "linestyle": (0, (6, 4)), "linewidth": 1.5, "zorder": 1}
    if vertical:
        ax.axvline(value, **style)
        ax.annotate(
            label,
            xy=(value, 1),
            xycoords=("data", "axes fraction"),
            xytext=(3, 2),
            textcoords="offset points",
            color=TEXT_SECONDARY,
            fontsize=8,
            va="bottom",
        )
    else:
        ax.axhline(value, **style)
        ax.annotate(
            label,
            xy=(1, value),
            xycoords=("axes fraction", "data"),
            xytext=(-2, 3),
            textcoords="offset points",
            color=TEXT_SECONDARY,
            fontsize=8,
            ha="right",
            va="bottom",
        )


def save(fig: plt.Figure, name: str) -> None:
    """Save a figure to docs/figures/ and close it."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES_DIR / name, dpi=FIGURE_DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved docs/figures/{name}")


def as_percent(table: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Return a copy with the given proportion columns formatted as percentages."""
    formatted = table.copy()
    for column in columns:
        formatted[column] = formatted[column].map("{:.2%}".format)
    return formatted


def format_level(value: object) -> str:
    """Return a category value as a short label (0.6, not 0.6000000000000001)."""
    return f"{value:g}" if isinstance(value, float) else str(value)


def compact_count(n: int) -> str:
    """Return a row count in compact form: 289, 1.7K, 26K."""
    if n < 1_000:
        return str(n)
    if n < 10_000:
        return f"{n / 1_000:.1f}K"
    return f"{n / 1_000:,.0f}K"


# --- Question 1: fraud rate and volume by month -------------------------------------


def plot_fraud_rate_by_month(df: pd.DataFrame) -> pd.DataFrame:
    """Plot monthly fraud rate (top) and application volume (bottom).

    Two panels instead of two y-axes, so each measure keeps its own honest scale.

    Args:
        df: Cleaned data.

    Returns:
        The monthly table behind the figure.
    """
    table = fraud_rate_table(df, MONTH_COLUMN)
    months = table.index.to_numpy()
    train_rate = df.loc[df[MONTH_COLUMN].isin(SPLIT_MONTHS["train"]), TARGET_COLUMN].mean()

    fig, (ax_rate, ax_volume) = plt.subplots(
        2, 1, figsize=(8, 5.5), sharex=True, height_ratios=[3, 2]
    )

    ax_rate.fill_between(
        months, table["ci_low"] * 100, table["ci_high"] * 100, color=BLUE, alpha=0.1, linewidth=0
    )
    ax_rate.plot(
        months,
        table["fraud_rate"] * 100,
        color=BLUE,
        linewidth=2,
        marker="o",
        markersize=6,
        markeredgecolor="white",
        markeredgewidth=2,
    )
    for month in (months[0], months[-1]):
        ax_rate.annotate(
            f"{table.loc[month, 'fraud_rate']:.2%}",
            xy=(month, table.loc[month, "fraud_rate"] * 100),
            xytext=(0, 9),
            textcoords="offset points",
            ha="center",
            color=TEXT_PRIMARY,
            fontsize=9,
        )
    add_reference_line(ax_rate, train_rate * 100, f"Train average {train_rate:.2%}", vertical=False)
    ax_rate.set_ylabel("Fraud rate (%)")
    ax_rate.set_title("Fraud rate climbs in the months after training", pad=22)
    ax_rate.text(
        0,
        1.02,
        "Monthly fraud rate with 95% interval; split boundaries marked",
        transform=ax_rate.transAxes,
        color=TEXT_SECONDARY,
        fontsize=9,
    )

    ax_volume.bar(months, table["rows"] / 1000, width=0.4, color=BLUE)
    ax_volume.set_ylabel("Applications (thousands)")
    ax_volume.set_xlabel("Month")
    ax_volume.set_xticks(months)
    ax_volume.grid(axis="x", visible=False)

    for ax in (ax_rate, ax_volume):
        for boundary in SPLIT_BOUNDARIES:
            ax.axvline(boundary, color=AXIS, linewidth=1, zorder=0)
    for split, split_months in SPLIT_MONTHS.items():
        ax_volume.text(
            np.mean(split_months),
            -0.42,
            SPLIT_LABELS[split],
            transform=ax_volume.get_xaxis_transform(),
            ha="center",
            color=TEXT_SECONDARY,
            fontsize=8,
        )

    save(fig, "01_fraud_rate_by_month.png")
    return table


# --- Question 2: missingness as a signal ---------------------------------------------


def missingness_table(df: pd.DataFrame) -> pd.DataFrame:
    """Compare the fraud rate when each coded column is missing versus present.

    Args:
        df: Cleaned data, with missing-value codes already turned into NaN.

    Returns:
        One row per column with counts, rates, and 95% intervals for both groups.
    """
    rows = []
    for column in MISSING_CODED_COLUMNS:
        is_missing = df[column].isna()
        for group, mask in (("missing", is_missing), ("present", ~is_missing)):
            n = int(mask.sum())
            frauds = int(df.loc[mask, TARGET_COLUMN].sum())
            low, high = wilson_interval(np.array([frauds]), np.array([n]))
            rows.append(
                {
                    "column": column,
                    "group": group,
                    "rows": n,
                    "frauds": frauds,
                    "fraud_rate": frauds / n,
                    "ci_low": low[0],
                    "ci_high": high[0],
                }
            )
    return pd.DataFrame(rows)


def plot_missingness_vs_fraud(df: pd.DataFrame) -> pd.DataFrame:
    """Plot fraud rate for missing vs present values of each coded column.

    Args:
        df: Cleaned data.

    Returns:
        The table behind the figure.
    """
    table = missingness_table(df)
    overall = df[TARGET_COLUMN].mean()
    columns = MISSING_CODED_COLUMNS
    y_positions = np.arange(len(columns))[::-1]

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for y, column in zip(y_positions, columns, strict=True):
        pair = table[table["column"] == column].set_index("group")
        ax.plot(pair["fraud_rate"] * 100, [y, y], color=AXIS, linewidth=2, zorder=1)
        for group, color in (("present", BLUE), ("missing", ORANGE)):
            row = pair.loc[group]
            ax.plot(
                [row["ci_low"] * 100, row["ci_high"] * 100],
                [y, y],
                color=color,
                linewidth=1.5,
                alpha=0.6,
                zorder=2,
            )
            ax.scatter(
                row["fraud_rate"] * 100,
                y,
                s=64,
                color=color,
                edgecolor="white",
                linewidth=2,
                zorder=3,
                label=group.capitalize() if y == y_positions[0] else None,
            )
        missing_rate = pair.loc["missing", "fraud_rate"]
        ax.annotate(
            f"missing: {missing_rate:.2%}",
            xy=(pair["ci_high"].max() * 100, y),
            xytext=(5, 0),
            textcoords="offset points",
            va="center",
            color=TEXT_PRIMARY,
            fontsize=8,
        )

    missing_counts = table[table["group"] == "missing"].set_index("column")["rows"]
    labels = [f"{column}\n{missing_counts[column]:,} missing" for column in columns]
    ax.set_yticks(y_positions, labels)
    ax.grid(axis="y", visible=False)
    add_reference_line(ax, overall * 100, f"Overall {overall:.2%}")
    ax.set_xlabel("Fraud rate (%), with 95% interval")
    ax.set_title("Is a missing value a sign of fraud?", pad=22)
    ax.legend(loc="lower right")

    save(fig, "02_missingness_vs_fraud.png")
    return table


# --- Question 3: univariate separation ----------------------------------------------


def univariate_auc_table(df: pd.DataFrame) -> pd.DataFrame:
    """Compute each numeric feature's AUC on its non-missing values.

    ROC-AUC fits this screening job because it ignores the fraud rate and is centered
    at 0.5. Model evaluation uses PR-AUC instead, which reflects the rare positive class.

    Args:
        df: Cleaned data.

    Returns:
        One row per numeric feature with its AUC and distance from 0.5, strongest first.
    """
    numeric_columns = [
        column
        for column in df.select_dtypes("number").columns
        if column not in (TARGET_COLUMN, MONTH_COLUMN)
    ]
    rows = []
    for column in numeric_columns:
        present = df[column].notna()
        auc = univariate_auc(df.loc[present, column], df.loc[present, TARGET_COLUMN])
        rows.append({"feature": column, "auc": auc, "strength": abs(auc - 0.5)})
    return pd.DataFrame(rows).sort_values("strength", ascending=False).reset_index(drop=True)


def plot_univariate_auc(df: pd.DataFrame) -> pd.DataFrame:
    """Plot each numeric feature's AUC as a bar from the no-signal line at 0.5.

    Args:
        df: Cleaned data.

    Returns:
        The table behind the figure.
    """
    table = univariate_auc_table(df)
    plotted = table.iloc[::-1]  # strongest at the top
    colors = [RED if auc > 0.5 else BLUE for auc in plotted["auc"]]

    fig, ax = plt.subplots(figsize=(8, 7.5))
    ax.barh(plotted["feature"], plotted["auc"] - 0.5, left=0.5, height=0.6, color=colors)
    for y, auc in enumerate(plotted["auc"]):
        offset = 4 if auc > 0.5 else -4
        ax.annotate(
            f"{auc:.3f}",
            xy=(auc, y),
            xytext=(offset, 0),
            textcoords="offset points",
            va="center",
            ha="left" if auc > 0.5 else "right",
            color=TEXT_PRIMARY,
            fontsize=8,
        )
    ax.axvline(0.5, color=TEXT_SECONDARY, linewidth=1)
    spread = max(table["strength"].max(), 0.05) + 0.04
    ax.set_xlim(0.5 - spread, 0.5 + spread)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("ROC-AUC of the feature alone (0.5 = no signal)")
    ax.set_title("Which features separate fraud on their own?", pad=22)
    ax.text(
        0,
        1.01,
        "Computed on non-missing values; missingness itself is in figure 2",
        transform=ax.transAxes,
        color=TEXT_SECONDARY,
        fontsize=9,
    )
    handles = [plt.Rectangle((0, 0), 1, 1, color=RED), plt.Rectangle((0, 0), 1, 1, color=BLUE)]
    ax.legend(handles, ["Higher value → more fraud", "Lower value → more fraud"], loc="lower right")

    save(fig, "03_univariate_auc.png")
    return table


# --- Questions 4 and 5: fraud rate by category ---------------------------------------


def plot_rates_by_category(
    df: pd.DataFrame, columns: list[str], title: str, file_name: str
) -> dict[str, pd.DataFrame]:
    """Plot fraud rate per value of each column as small multiples with 95% intervals.

    Args:
        df: Cleaned data.
        columns: Columns to plot, one panel each.
        title: Figure title.
        file_name: Output file name in docs/figures/.

    Returns:
        A dict mapping each column to the table behind its panel.
    """
    overall = df[TARGET_COLUMN].mean()
    tables = {column: fraud_rate_table(df, column) for column in columns}
    max_levels = max(len(table) for table in tables.values())
    height = max_levels * 0.32 + 1.4

    fig, axes = plt.subplots(1, len(columns), figsize=(3.2 * len(columns), height))
    for ax, (column, table) in zip(np.atleast_1d(axes), tables.items(), strict=True):
        labels = [
            f"{format_level(value)}  ({compact_count(rows)})"
            for value, rows in table["rows"].items()
        ]
        y_positions = np.arange(len(table))[::-1]
        ax.barh(y_positions, table["fraud_rate"] * 100, height=0.4, color=BLUE)
        ax.errorbar(
            table["fraud_rate"] * 100,
            y_positions,
            xerr=[
                (table["fraud_rate"] - table["ci_low"]) * 100,
                (table["ci_high"] - table["fraud_rate"]) * 100,
            ],
            fmt="none",
            ecolor=TEXT_SECONDARY,
            elinewidth=1,
            capsize=0,
        )
        ax.set_yticks(y_positions, labels)
        # Same row height in every panel, so a 2-level panel doesn't get fat bars.
        ax.set_ylim(len(table) - max_levels - 0.5, len(table) - 0.5)
        ax.grid(axis="y", visible=False)
        add_reference_line(ax, overall * 100, f"All {overall:.2%}")
        ax.set_title(column, fontsize=10, pad=16)
        ax.set_xlabel("Fraud rate (%)")

    fig.suptitle(title, x=0.01, ha="left", fontsize=11, fontweight="bold", color=TEXT_PRIMARY)
    fig.tight_layout()
    save(fig, file_name)
    return tables


# --- Question 6: feature shift across months -----------------------------------------


def shift_table(df: pd.DataFrame) -> pd.DataFrame:
    """Return each numeric feature's monthly mean shift, in training standard deviations.

    shift = (month mean - training mean) / training standard deviation, on non-missing
    values. A simple preview of drift; the monitoring in Week 4 uses PSI and KS tests.

    Args:
        df: Cleaned data.

    Returns:
        A features x months table, sorted by the largest shift in months 5-7.
    """
    numeric_columns = [
        column
        for column in df.select_dtypes("number").columns
        if column not in (TARGET_COLUMN, MONTH_COLUMN)
    ]
    train = df[df[MONTH_COLUMN].isin(SPLIT_MONTHS["train"])]
    monthly_means = df.groupby(MONTH_COLUMN)[numeric_columns].mean().T
    shifts = monthly_means.sub(train[numeric_columns].mean(), axis=0).div(
        train[numeric_columns].std(), axis=0
    )
    later_months = SPLIT_MONTHS["validation"] + SPLIT_MONTHS["test"] + SPLIT_MONTHS["production"]
    order = shifts[later_months].abs().max(axis=1).sort_values(ascending=False).index
    return shifts.loc[order]


def plot_feature_shift(df: pd.DataFrame) -> pd.DataFrame:
    """Plot the monthly shift of each numeric feature as a diverging heatmap.

    Args:
        df: Cleaned data.

    Returns:
        The table behind the figure.
    """
    table = shift_table(df)
    norm = TwoSlopeNorm(vmin=-SHIFT_COLOR_LIMIT, vcenter=0, vmax=SHIFT_COLOR_LIMIT)

    fig, ax = plt.subplots(figsize=(8, 8))
    image = ax.imshow(
        table.clip(-SHIFT_COLOR_LIMIT, SHIFT_COLOR_LIMIT),
        cmap=SHIFT_COLORMAP,
        norm=norm,
        aspect="auto",
    )
    for row, feature in enumerate(table.index):
        for col, month in enumerate(table.columns):
            value = table.loc[feature, month]
            if abs(value) >= SHIFT_LABEL_THRESHOLD:
                ax.text(
                    col,
                    row,
                    f"{value:+.2f}",
                    ha="center",
                    va="center",
                    fontsize=7,
                    color="white" if abs(value) >= 0.2 else TEXT_PRIMARY,
                )
    ax.set_xticks(range(len(table.columns)), [f"{m}" for m in table.columns])
    ax.set_yticks(range(len(table.index)), table.index)
    ax.set_xlabel("Month")
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    for boundary in SPLIT_BOUNDARIES:
        ax.axvline(boundary, color="white", linewidth=2)
    colorbar = fig.colorbar(image, ax=ax, shrink=0.5, pad=0.02)
    colorbar.set_label("Shift in training SDs (clipped at ±0.3)", color=TEXT_SECONDARY)
    colorbar.outline.set_visible(False)
    ax.set_title("Which features drift away from the training months?", pad=22)
    ax.text(
        0,
        1.01,
        f"(month mean − train mean) / train SD; cells labeled where |shift| ≥ "
        f"{SHIFT_LABEL_THRESHOLD}",
        transform=ax.transAxes,
        color=TEXT_SECONDARY,
        fontsize=9,
    )

    save(fig, "06_feature_shift_by_month.png")
    return table


# --- Main ----------------------------------------------------------------------------


def negative_velocity_summary(df: pd.DataFrame) -> str:
    """Summarize the rows with impossible negative velocity_6h values (decision note 003).

    Args:
        df: Cleaned data.

    Returns:
        A one-line summary: row count, fraud count, and fraud rate among those rows.
    """
    negative = df["velocity_6h"] < 0
    rows = int(negative.sum())
    frauds = int(df.loc[negative, TARGET_COLUMN].sum())
    return f"Negative velocity_6h: {rows} rows, {frauds} frauds ({frauds / rows:.2%})"


def main() -> None:
    """Load the cleaned data, save every figure, and print the numbers behind them."""
    apply_style()
    df = load_dataset()
    print(f"Loaded {len(df):,} rows; overall fraud rate {df[TARGET_COLUMN].mean():.3%}\n")

    monthly = plot_fraud_rate_by_month(df)
    print(as_percent(monthly, ["fraud_rate", "ci_low", "ci_high"]).to_string(), "\n")

    missingness = plot_missingness_vs_fraud(df)
    print(as_percent(missingness, ["fraud_rate", "ci_low", "ci_high"]).to_string(), "\n")

    auc = plot_univariate_auc(df)
    print(auc.to_string(float_format="{:.3f}".format), "\n")

    for columns, title, name in (
        (OTHER_CATEGORICAL_COLUMNS, "Fraud rate by category", "04_categorical_fraud_rates.png"),
        (PROTECTED_COLUMNS, "Fraud rate by protected attribute", "05_protected_attributes.png"),
    ):
        for column, table in plot_rates_by_category(df, columns, title, name).items():
            print(f"{column}:")
            print(as_percent(table, ["fraud_rate", "ci_low", "ci_high"]).to_string(), "\n")

    shifts = plot_feature_shift(df)
    print("Largest shifts in months 5-7 (training SDs):")
    print(shifts.head(10).to_string(float_format="{:+.2f}".format), "\n")

    print(negative_velocity_summary(df))


if __name__ == "__main__":
    main()
