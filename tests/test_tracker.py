"""Unit tests for the rating-tracker analytics.

Run from the project root with:  python -m pytest
"""
import io

import pandas as pd
import pytest

from ratings import (
    NUM_TO_RATING,
    RATING_SCALE,
    RATING_TO_NUM,
    compute_summary,
    load_history,
    sector_summary,
    trend_label,
)


def _make_history(rows: list[dict]) -> pd.DataFrame:
    """Helper: build a parsed history DataFrame from a list of dicts."""
    df = pd.DataFrame(rows)
    df["Date"] = pd.to_datetime(df["Date"])
    return df


# --- Rating scale ---------------------------------------------------------

def test_rating_scale_anchors():
    assert len(RATING_SCALE) == 22
    assert RATING_TO_NUM["AAA"] == 1
    assert RATING_TO_NUM["D"] == 22
    assert NUM_TO_RATING[1] == "AAA"
    assert NUM_TO_RATING[22] == "D"


def test_rating_scale_is_monotonic():
    nums = [RATING_TO_NUM[r] for r in RATING_SCALE]
    assert nums == sorted(nums)
    assert nums == list(range(1, 23))


def test_trend_label():
    assert trend_label(5) == "Deteriorating"
    assert trend_label(-3) == "Improving"
    assert trend_label(0) == "Stable"


# --- compute_summary ------------------------------------------------------

def test_compute_summary_empty_input_returns_empty_frame():
    df = pd.DataFrame(columns=["Company", "Sector", "Date", "Old_Rating",
                               "New_Rating", "Action_Type"])
    df["Date"] = pd.to_datetime(df["Date"])
    out = compute_summary(df, trailing_years=2)
    assert out.empty
    assert "Trailing 2Y Notches" in out.columns


def test_compute_summary_signs_and_anchors():
    """A(6) -> BBB+(8) -> BB+(11). Starting=A, Current=BB+, total=+5."""
    df = _make_history([
        {"Company": "Acme", "Sector": "Energy", "Date": "2020-01-01",
         "Old_Rating": "A", "New_Rating": "BBB+", "Action_Type": "Downgrade"},
        {"Company": "Acme", "Sector": "Energy", "Date": "2024-01-01",
         "Old_Rating": "BBB+", "New_Rating": "BB+", "Action_Type": "Downgrade"},
    ])
    out = compute_summary(df, trailing_years=2)
    row = out.iloc[0]
    assert row["Starting Rating"] == "A"
    assert row["Current Rating"] == "BB+"
    assert row["Total Notches Moved"] == 5
    assert row["Trend"] == "Deteriorating"


def test_negative_watch_flag_triggers_at_threshold():
    """A(6) -> BBB-(10) inside the trailing window = +4 notches => flagged."""
    df = _make_history([
        {"Company": "Acme", "Sector": "Tech", "Date": "2020-01-01",
         "Old_Rating": "A", "New_Rating": "A", "Action_Type": "Affirmed"},
        {"Company": "Acme", "Sector": "Tech", "Date": "2024-06-01",
         "Old_Rating": "A", "New_Rating": "BBB-", "Action_Type": "Downgrade"},
    ])
    out = compute_summary(df, trailing_years=2,
                          as_of=pd.Timestamp("2024-12-31"))
    assert out.iloc[0]["Negative Watch"] == "Yes"


def test_negative_watch_below_threshold_not_flagged():
    """A(6) -> A-(7) = +1 notch => not flagged."""
    df = _make_history([
        {"Company": "Acme", "Sector": "Tech", "Date": "2024-06-01",
         "Old_Rating": "A", "New_Rating": "A-", "Action_Type": "Downgrade"},
    ])
    out = compute_summary(df, trailing_years=2,
                          as_of=pd.Timestamp("2024-12-31"))
    assert out.iloc[0]["Negative Watch"] == "No"


def test_trend_direction_across_companies():
    df = _make_history([
        {"Company": "Up", "Sector": "Tech", "Date": "2020-01-01",
         "Old_Rating": "BBB", "New_Rating": "A", "Action_Type": "Upgrade"},
        {"Company": "Flat", "Sector": "Tech", "Date": "2020-01-01",
         "Old_Rating": "BBB", "New_Rating": "BBB", "Action_Type": "Affirmed"},
        {"Company": "Down", "Sector": "Tech", "Date": "2020-01-01",
         "Old_Rating": "A", "New_Rating": "BB", "Action_Type": "Downgrade"},
    ])
    out = compute_summary(df, trailing_years=2).set_index("Company")
    assert out.loc["Up", "Trend"] == "Improving"
    assert out.loc["Flat", "Trend"] == "Stable"
    assert out.loc["Down", "Trend"] == "Deteriorating"


def test_trailing_falls_back_to_starting_when_no_prior_action():
    """When the trailing window predates all actions, fall back to starting."""
    df = _make_history([
        {"Company": "Acme", "Sector": "Tech", "Date": "2024-11-01",
         "Old_Rating": "AA", "New_Rating": "BBB", "Action_Type": "Downgrade"},
    ])
    out = compute_summary(df, trailing_years=2,
                          as_of=pd.Timestamp("2024-12-31"))
    # AA=3, BBB=9 -> trailing = 9 - 3 = 6
    assert out.iloc[0]["Trailing 2Y Notches"] == 6


def test_custom_negative_watch_threshold():
    """Threshold is configurable: same data, different flag outcomes."""
    df = _make_history([
        {"Company": "Acme", "Sector": "Tech", "Date": "2024-06-01",
         "Old_Rating": "A", "New_Rating": "BBB+", "Action_Type": "Downgrade"},
    ])
    # +2 notches
    lax = compute_summary(df, trailing_years=2,
                          as_of=pd.Timestamp("2024-12-31"),
                          negative_watch_threshold=5)
    strict = compute_summary(df, trailing_years=2,
                             as_of=pd.Timestamp("2024-12-31"),
                             negative_watch_threshold=2)
    assert lax.iloc[0]["Negative Watch"] == "No"
    assert strict.iloc[0]["Negative Watch"] == "Yes"


# --- load_history validation ----------------------------------------------

def test_load_history_rejects_missing_columns():
    bad = io.StringIO("Company,Sector\nAcme,Energy\n")
    with pytest.raises(ValueError, match="missing required columns"):
        load_history(bad)


def test_load_history_rejects_unknown_rating():
    bad = io.StringIO(
        "Company,Sector,Date,Old_Rating,New_Rating,Action_Type\n"
        "Acme,Energy,2020-01-01,XYZ,A,Upgrade\n"
    )
    with pytest.raises(ValueError, match="Unrecognized ratings"):
        load_history(bad)


# --- sector_summary -------------------------------------------------------

def test_sector_summary_percentages_sum_to_100():
    df = _make_history([
        {"Company": "A", "Sector": "Tech", "Date": "2020-01-01",
         "Old_Rating": "BBB", "New_Rating": "A", "Action_Type": "Upgrade"},
        {"Company": "B", "Sector": "Tech", "Date": "2020-01-01",
         "Old_Rating": "BBB", "New_Rating": "BB", "Action_Type": "Downgrade"},
        {"Company": "C", "Sector": "Tech", "Date": "2020-01-01",
         "Old_Rating": "BBB", "New_Rating": "BBB", "Action_Type": "Affirmed"},
    ])
    summary = compute_summary(df, trailing_years=2)
    sector = sector_summary(summary)
    row = sector.iloc[0]
    total = row["Pct Upgraded"] + row["Pct Downgraded"] + row["Pct Stable"]
    assert abs(total - 100) < 1e-6
    assert row["Companies"] == 3
