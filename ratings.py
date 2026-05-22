"""Rating scale, numeric mappings, and core analytical functions.

All other modules import the rating scale and the `compute_summary` /
`sector_summary` helpers from here. Keeping them centralised guarantees that
the data generator, the CLI tracker, and the Streamlit app all interpret
ratings identically.
"""
from pathlib import Path
from typing import IO, Union

import pandas as pd

import config

# --- Rating scale (22 notches: AAA = 1, D = 22) ---------------------------

RATING_SCALE: list[str] = [
    "AAA", "AA+", "AA", "AA-",
    "A+", "A", "A-",
    "BBB+", "BBB", "BBB-",
    "BB+", "BB", "BB-",
    "B+", "B", "B-",
    "CCC+", "CCC", "CCC-",
    "CC", "C", "D",
]

RATING_TO_NUM: dict[str, int] = {r: i + 1 for i, r in enumerate(RATING_SCALE)}
NUM_TO_RATING: dict[int, str] = {v: k for k, v in RATING_TO_NUM.items()}

REQUIRED_COLUMNS: set[str] = {
    "Company", "Sector", "Date", "Old_Rating", "New_Rating", "Action_Type",
}

# Type alias for "anything pandas can read as CSV"
CsvSource = Union[str, Path, IO[str], IO[bytes]]


# --- I/O ------------------------------------------------------------------

def load_history(source: CsvSource) -> pd.DataFrame:
    """Load a rating-history CSV and validate its structure.

    Args:
        source: A file path or file-like object containing the CSV.

    Returns:
        DataFrame with a parsed `Date` column.

    Raises:
        ValueError: If required columns are missing, or if any `Old_Rating`
            or `New_Rating` value is not part of the standard 22-notch scale.
    """
    df = pd.read_csv(source)

    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"CSV is missing required columns: {sorted(missing)}")

    df["Date"] = pd.to_datetime(df["Date"])

    unknown = (set(df["Old_Rating"]) | set(df["New_Rating"])) - set(RATING_SCALE)
    if unknown:
        raise ValueError(f"Unrecognized ratings in data: {sorted(unknown)}")

    return df


# --- Analytics ------------------------------------------------------------

def trend_label(total_notches: int) -> str:
    """Map a signed total-notches value to a trend label."""
    if total_notches > 0:
        return "Deteriorating"
    if total_notches < 0:
        return "Improving"
    return "Stable"


def compute_summary(
    history: pd.DataFrame,
    trailing_years: int = config.DEFAULT_TRAILING_YEARS,
    *,
    as_of: pd.Timestamp | None = None,
    negative_watch_threshold: int = config.NEGATIVE_WATCH_THRESHOLD,
) -> pd.DataFrame:
    """Compute a per-company rating-migration summary.

    For each company, this derives:
      * starting rating (the old rating on the first recorded action)
      * current rating (the new rating on the most recent action)
      * total notches moved over the full history (signed; positive = downgrade)
      * trailing-window notches (signed; positive = downgrade)
      * trend label
      * Negative Watch flag (Yes if trailing-window downgrade >= threshold)

    Args:
        history: Rating history as returned by `load_history`.
        trailing_years: Window in years for the trailing calculation.
        as_of: Reference date. Defaults to the maximum date in `history`.
        negative_watch_threshold: Notches-down required to flag.

    Returns:
        DataFrame with one row per company, sorted by Sector then Company.
        Returns an empty DataFrame (with the expected columns) on empty input.
    """
    trailing_col = f"Trailing {trailing_years}Y Notches"
    columns = [
        "Company", "Sector", "Starting Rating", "Current Rating",
        "Total Notches Moved", trailing_col, "Trend", "Negative Watch",
    ]

    if history.empty:
        return pd.DataFrame(columns=columns)

    if as_of is None:
        as_of = history["Date"].max()
    cutoff = as_of - pd.DateOffset(years=trailing_years)

    rows = []
    for company, group in history.sort_values("Date").groupby("Company"):
        sector = group["Sector"].iloc[0]
        starting = group["Old_Rating"].iloc[0]
        current = group["New_Rating"].iloc[-1]
        start_num = RATING_TO_NUM[starting]
        curr_num = RATING_TO_NUM[current]
        total = curr_num - start_num

        prior = group[group["Date"] <= cutoff]
        rating_prior = prior["New_Rating"].iloc[-1] if len(prior) else starting
        trailing = curr_num - RATING_TO_NUM[rating_prior]

        rows.append({
            "Company": company,
            "Sector": sector,
            "Starting Rating": starting,
            "Current Rating": current,
            "Total Notches Moved": total,
            trailing_col: trailing,
            "Trend": trend_label(total),
            "Negative Watch": "Yes" if trailing >= negative_watch_threshold else "No",
        })

    return (
        pd.DataFrame(rows, columns=columns)
        .sort_values(["Sector", "Company"])
        .reset_index(drop=True)
    )


def sector_summary(
    summary: pd.DataFrame,
    trailing_years: int = config.DEFAULT_TRAILING_YEARS,
) -> pd.DataFrame:
    """Aggregate a per-company summary into a sector-level summary.

    Args:
        summary: DataFrame produced by `compute_summary`.
        trailing_years: Must match the value used to build `summary`
            (determines the trailing-column name).

    Returns:
        DataFrame with one row per sector. Empty input -> empty output.
    """
    trailing_col = f"Trailing {trailing_years}Y Notches"
    if summary.empty:
        return pd.DataFrame()

    rows = []
    for sector, g in summary.groupby("Sector"):
        n = len(g)
        rows.append({
            "Sector": sector,
            "Companies": n,
            "Avg Notches": g["Total Notches Moved"].mean(),
            "Avg Trailing": g[trailing_col].mean(),
            "Pct Upgraded": 100 * (g["Trend"] == "Improving").sum() / n,
            "Pct Downgraded": 100 * (g["Trend"] == "Deteriorating").sum() / n,
            "Pct Stable": 100 * (g["Trend"] == "Stable").sum() / n,
        })

    return pd.DataFrame(rows).sort_values("Sector").reset_index(drop=True)
