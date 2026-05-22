"""Unit tests for the advanced analytics module."""
import numpy as np
import pandas as pd
import pytest

from analytics import (
    LETTER_GRADES,
    LETTER_ORDER,
    annual_notch_changes,
    annual_transition_matrix,
    company_year_end_ratings,
    compute_outlook,
    drift_stats_by_sector,
    letter_grade_bucket,
    multi_year_pd,
    sector_transition_matrices,
)


def _make_history(rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    df["Date"] = pd.to_datetime(df["Date"])
    return df


# --- Letter-grade bucketing ----------------------------------------------

def test_letter_grade_bucket_basics():
    assert letter_grade_bucket("AAA") == "AAA"
    assert letter_grade_bucket("AA+") == "AA"
    assert letter_grade_bucket("BBB-") == "BBB"
    assert letter_grade_bucket("CC") == "CCC"
    assert letter_grade_bucket("D") == "D"


def test_letter_grade_bucket_rejects_unknown():
    with pytest.raises(KeyError):
        letter_grade_bucket("XYZ")


def test_letter_order_has_8_buckets():
    assert len(LETTER_ORDER) == 8
    assert LETTER_ORDER[0] == "AAA"
    assert LETTER_ORDER[-1] == "D"


def test_every_notch_maps_to_a_letter():
    from ratings import RATING_SCALE
    for notch in RATING_SCALE:
        assert notch in LETTER_GRADES
        assert LETTER_GRADES[notch] in LETTER_ORDER


# --- Year-end ratings ----------------------------------------------------

def test_company_year_end_ratings_carries_forward():
    """No action in a year => rating stays the same as the prior year-end."""
    df = _make_history([
        {"Company": "Acme", "Sector": "Tech", "Date": "2020-06-01",
         "Old_Rating": "A", "New_Rating": "BBB+", "Action_Type": "Downgrade"},
        {"Company": "Acme", "Sector": "Tech", "Date": "2024-03-01",
         "Old_Rating": "BBB+", "New_Rating": "BBB", "Action_Type": "Downgrade"},
    ])
    ye = company_year_end_ratings(df).set_index("Year")["Rating"]
    assert ye[2020] == "BBB+"
    assert ye[2021] == "BBB+"
    assert ye[2022] == "BBB+"
    assert ye[2023] == "BBB+"
    assert ye[2024] == "BBB"


# --- Transition matrices --------------------------------------------------

def test_annual_transition_matrix_rows_sum_to_one():
    """Every non-empty row must sum to 1 (within float tolerance)."""
    df = _make_history([
        {"Company": "A", "Sector": "Tech", "Date": "2020-06-01",
         "Old_Rating": "A", "New_Rating": "BBB", "Action_Type": "Downgrade"},
        {"Company": "B", "Sector": "Tech", "Date": "2021-06-01",
         "Old_Rating": "BBB", "New_Rating": "BB", "Action_Type": "Downgrade"},
        {"Company": "C", "Sector": "Tech", "Date": "2022-06-01",
         "Old_Rating": "A", "New_Rating": "A+", "Action_Type": "Upgrade"},
    ])
    matrix = annual_transition_matrix(df)
    for rating in matrix.index:
        row_sum = matrix.loc[rating].sum()
        # Each row either had no observations (sum=0) or was normalized (sum=1).
        assert abs(row_sum) < 1e-9 or abs(row_sum - 1.0) < 1e-9


def test_annual_transition_matrix_d_is_absorbing():
    """D row must always be P(D->D) = 1, even with no D->D observations."""
    df = _make_history([
        {"Company": "A", "Sector": "Tech", "Date": "2020-06-01",
         "Old_Rating": "A", "New_Rating": "BBB", "Action_Type": "Downgrade"},
    ])
    matrix = annual_transition_matrix(df)
    assert matrix.loc["D", "D"] == 1.0
    assert matrix.loc["D"].drop("D").sum() == 0.0


def test_annual_transition_matrix_is_square_with_letter_order():
    df = _make_history([
        {"Company": "A", "Sector": "Tech", "Date": "2020-06-01",
         "Old_Rating": "A", "New_Rating": "A", "Action_Type": "Affirmed"},
    ])
    matrix = annual_transition_matrix(df)
    assert list(matrix.index) == LETTER_ORDER
    assert list(matrix.columns) == LETTER_ORDER


def test_informative_prior_pushes_pd_above_zero():
    """With prior_strength > 0, every non-D bucket has nonzero implied PD."""
    df = _make_history([
        {"Company": "A", "Sector": "Tech", "Date": "2020-06-01",
         "Old_Rating": "A", "New_Rating": "A", "Action_Type": "Affirmed"},
        {"Company": "B", "Sector": "Tech", "Date": "2021-06-01",
         "Old_Rating": "BBB", "New_Rating": "BBB", "Action_Type": "Affirmed"},
    ])
    raw = annual_transition_matrix(df, prior_strength=0.0)
    shrunk = annual_transition_matrix(df, prior_strength=50.0)
    # Raw matrix: nobody defaulted, so D column is all zeros.
    assert raw["D"].drop("D").sum() == 0
    # Shrunk matrix: D column has positive entries for non-D rows.
    assert shrunk["D"].drop("D").sum() > 0
    # Rows still sum to 1 after shrinkage.
    for r in shrunk.index:
        assert abs(shrunk.loc[r].sum() - 1.0) < 1e-9


def test_prior_pds_are_monotone_in_credit_quality():
    """The published-prior table must be strictly increasing AAA -> CCC."""
    from analytics import PRIOR_1Y_PD
    ordered_buckets = ["AAA", "AA", "A", "BBB", "BB", "B", "CCC"]
    pds = [PRIOR_1Y_PD[r] for r in ordered_buckets]
    assert pds == sorted(pds), "Prior PDs must increase as quality falls"
    assert all(pds[i] < pds[i + 1] for i in range(len(pds) - 1))


def test_shrunk_matrix_pds_are_monotone():
    """The headline win: posterior PDs must be ordered AAA <= AA <= ... <= CCC.

    This is the bug we fixed by replacing uniform Laplace smoothing with
    an informative prior. Under uniform smoothing on a small sample, AAA
    could end up with a higher PD than BBB.
    """
    df = _make_history([
        {"Company": "Big", "Sector": "Tech", "Date": "2018-06-01",
         "Old_Rating": "BBB", "New_Rating": "BBB", "Action_Type": "Affirmed"},
        {"Company": "Big", "Sector": "Tech", "Date": "2019-06-01",
         "Old_Rating": "BBB", "New_Rating": "BBB", "Action_Type": "Affirmed"},
        {"Company": "Big", "Sector": "Tech", "Date": "2020-06-01",
         "Old_Rating": "BBB", "New_Rating": "BBB", "Action_Type": "Affirmed"},
        # AAA has only one observation (a small-sample bucket).
        {"Company": "Rare", "Sector": "Tech", "Date": "2018-06-01",
         "Old_Rating": "AAA", "New_Rating": "AAA", "Action_Type": "Affirmed"},
    ])
    matrix = annual_transition_matrix(df, prior_strength=50.0)
    buckets = ["AAA", "AA", "A", "BBB", "BB", "B", "CCC"]
    pds = [matrix.loc[r, "D"] for r in buckets]
    for i in range(len(pds) - 1):
        assert pds[i] <= pds[i + 1] + 1e-12, (
            f"Monotonicity violated at {buckets[i]} ({pds[i]:.4%}) > "
            f"{buckets[i+1]} ({pds[i+1]:.4%})"
        )


def test_sector_transition_matrices_returns_one_per_sector():
    df = _make_history([
        {"Company": "A", "Sector": "Tech", "Date": "2020-06-01",
         "Old_Rating": "A", "New_Rating": "BBB", "Action_Type": "Downgrade"},
        {"Company": "B", "Sector": "Energy", "Date": "2020-06-01",
         "Old_Rating": "BB", "New_Rating": "B", "Action_Type": "Downgrade"},
    ])
    matrices = sector_transition_matrices(df)
    assert set(matrices.keys()) == {"Tech", "Energy"}
    for m in matrices.values():
        assert m.shape == (8, 8)


# --- PD curves -----------------------------------------------------------

def test_multi_year_pd_1y_matches_matrix_default_column():
    """1Y PD for each rating must equal that row's 'D' column entry."""
    # Construct a deterministic toy matrix
    ratings = LETTER_ORDER
    M = pd.DataFrame(0.0, index=ratings, columns=ratings)
    # Most stay; small chance of default
    for r in ratings:
        M.loc[r, r] = 0.95
        M.loc[r, "D"] = 0.05
    M.loc["D", :] = 0.0
    M.loc["D", "D"] = 1.0
    # Renormalize non-D rows
    for r in ratings:
        if r != "D":
            M.loc[r, r] = 1.0 - M.loc[r, "D"]

    pd_df = multi_year_pd(M, horizons=[1, 3, 5])
    one_y = pd_df[pd_df["Horizon"] == 1].set_index("Rating")["PD"]
    for rating in [r for r in ratings if r != "D"]:
        assert abs(one_y[rating] - 0.05) < 1e-9


def test_multi_year_pd_monotone_in_horizon():
    """For a stable matrix, cumulative PD should rise with horizon."""
    ratings = LETTER_ORDER
    M = pd.DataFrame(0.0, index=ratings, columns=ratings)
    for r in ratings:
        M.loc[r, r] = 0.9
        M.loc[r, "D"] = 0.1
    M.loc["D", :] = 0.0
    M.loc["D", "D"] = 1.0
    for r in ratings:
        if r != "D":
            M.loc[r, r] = 1.0 - M.loc[r, "D"]

    pd_df = multi_year_pd(M, horizons=[1, 3, 5])
    pivot = pd_df.pivot(index="Rating", columns="Horizon", values="PD")
    for rating in pivot.index:
        assert pivot.loc[rating, 1] <= pivot.loc[rating, 3] <= pivot.loc[rating, 5]


def test_multi_year_pd_rejects_matrix_without_d():
    bad = pd.DataFrame(np.eye(3), index=["AAA", "AA", "A"],
                       columns=["AAA", "AA", "A"])
    with pytest.raises(ValueError, match="must include 'D'"):
        multi_year_pd(bad)


# --- Notch drift ---------------------------------------------------------

def test_annual_notch_changes_signs():
    df = _make_history([
        {"Company": "Up", "Sector": "Tech", "Date": "2020-06-01",
         "Old_Rating": "BBB", "New_Rating": "A", "Action_Type": "Upgrade"},
        {"Company": "Up", "Sector": "Tech", "Date": "2021-06-01",
         "Old_Rating": "A", "New_Rating": "A+", "Action_Type": "Upgrade"},
    ])
    changes = annual_notch_changes(df)
    # 2020 year-end = A, 2021 year-end = A+. A=6, A+=5. Delta = 5-6 = -1.
    assert (changes["Delta"] < 0).any()


def test_drift_stats_by_sector_columns():
    df = _make_history([
        {"Company": "A", "Sector": "Tech", "Date": "2020-06-01",
         "Old_Rating": "A", "New_Rating": "BBB", "Action_Type": "Downgrade"},
        {"Company": "A", "Sector": "Tech", "Date": "2021-06-01",
         "Old_Rating": "BBB", "New_Rating": "BB", "Action_Type": "Downgrade"},
    ])
    stats = drift_stats_by_sector(annual_notch_changes(df))
    assert set(stats.columns) >= {"Sector", "Mean Delta", "Std Delta", "Observations"}


# --- Outlook composite ---------------------------------------------------

def test_outlook_watchlist_contributes_2_per_action():
    df = _make_history([
        {"Company": "Acme", "Sector": "Tech", "Date": "2024-09-01",
         "Old_Rating": "A", "New_Rating": "A", "Action_Type": "Watchlist"},
    ])
    out = compute_outlook(df, as_of=pd.Timestamp("2024-12-31"),
                          lookback_months=12)
    row = out.iloc[0]
    assert row["Recent Watchlist Actions"] == 1
    assert row["Recent Notch Drift"] == 0
    assert row["Outlook Score"] == 2


def test_outlook_drift_contributes_1_per_notch_down():
    df = _make_history([
        {"Company": "Acme", "Sector": "Tech", "Date": "2023-01-01",
         "Old_Rating": "A", "New_Rating": "A", "Action_Type": "Affirmed"},
        {"Company": "Acme", "Sector": "Tech", "Date": "2024-09-01",
         "Old_Rating": "A", "New_Rating": "BBB", "Action_Type": "Downgrade"},
    ])
    out = compute_outlook(df, as_of=pd.Timestamp("2024-12-31"),
                          lookback_months=12)
    row = out.iloc[0]
    # A=6, BBB=9 -> drift = 3
    assert row["Recent Notch Drift"] == 3
    assert row["Outlook Score"] == 3
    assert row["Elevated Risk"] == "Yes"


def test_outlook_upgrades_do_not_subtract():
    df = _make_history([
        {"Company": "Acme", "Sector": "Tech", "Date": "2023-01-01",
         "Old_Rating": "BBB", "New_Rating": "BBB", "Action_Type": "Affirmed"},
        {"Company": "Acme", "Sector": "Tech", "Date": "2024-09-01",
         "Old_Rating": "BBB", "New_Rating": "A", "Action_Type": "Upgrade"},
    ])
    out = compute_outlook(df, as_of=pd.Timestamp("2024-12-31"),
                          lookback_months=12)
    row = out.iloc[0]
    assert row["Outlook Score"] == 0
    assert row["Elevated Risk"] == "No"


def test_outlook_custom_threshold():
    df = _make_history([
        {"Company": "Acme", "Sector": "Tech", "Date": "2024-09-01",
         "Old_Rating": "A", "New_Rating": "A", "Action_Type": "Watchlist"},
    ])
    out_strict = compute_outlook(df, as_of=pd.Timestamp("2024-12-31"),
                                 lookback_months=12, elevated_threshold=2)
    out_lax = compute_outlook(df, as_of=pd.Timestamp("2024-12-31"),
                              lookback_months=12, elevated_threshold=5)
    assert out_strict.iloc[0]["Elevated Risk"] == "Yes"
    assert out_lax.iloc[0]["Elevated Risk"] == "No"
