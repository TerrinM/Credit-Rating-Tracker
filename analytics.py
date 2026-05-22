"""Advanced credit-migration analytics.

Goes beyond the per-company summary into population-level views that credit
analysts actually use day to day:

- **Annual transition matrices** (letter-grade buckets) — P(rating_{t+1} | rating_t)
- **Multi-horizon PDs** via matrix powers (1Y, 3Y, 5Y)
- **Sector-conditional matrices** — how does Energy differ from Tech?
- **Notch-drift distribution** — annual volatility per sector
- **Outlook composite** — forward-looking risk score combining Watchlist
  activity and recent downward drift
"""
from typing import Iterable

import numpy as np
import pandas as pd

import config
from ratings import RATING_SCALE, RATING_TO_NUM

# --- Letter-grade bucketing ----------------------------------------------
#
# Transition matrices are conventionally built on letter grades, not on the
# fine 22-notch scale. With limited sample size, notch-level matrices are
# too sparse to be informative. Letter grades give 8 buckets — the standard
# in published S&P / Moody's transition matrices.

LETTER_GRADES: dict[str, str] = {
    "AAA": "AAA",
    "AA+": "AA", "AA": "AA", "AA-": "AA",
    "A+": "A", "A": "A", "A-": "A",
    "BBB+": "BBB", "BBB": "BBB", "BBB-": "BBB",
    "BB+": "BB", "BB": "BB", "BB-": "BB",
    "B+": "B", "B": "B", "B-": "B",
    "CCC+": "CCC", "CCC": "CCC", "CCC-": "CCC",
    "CC": "CCC", "C": "CCC",
    "D": "D",
}
LETTER_ORDER: list[str] = ["AAA", "AA", "A", "BBB", "BB", "B", "CCC", "D"]


# Published S&P long-run annual default rates by initial rating (approximate
# 1981-2022 averages, S&P Global Corporate Default Study). These serve as
# an INFORMATIVE PRIOR for Bayesian shrinkage: when an empirical row has
# little data, posterior PDs are pulled toward these published values.
#
# Crucially, this prior is *monotone* — worse ratings have strictly higher
# prior PDs — which guarantees that shrinkage cannot produce the nonsensical
# orderings you get from uniform Laplace smoothing on small samples.
PRIOR_1Y_PD: dict[str, float] = {
    "AAA": 0.0001,   # 0.01%
    "AA":  0.0002,   # 0.02%
    "A":   0.0006,   # 0.06%
    "BBB": 0.0018,   # 0.18%
    "BB":  0.0072,   # 0.72%
    "B":   0.0376,   # 3.76%
    "CCC": 0.2685,   # 26.85%
}


def letter_grade_bucket(rating: str) -> str:
    """Map a notch-level rating (e.g. 'BBB-') to its letter-grade bucket ('BBB')."""
    if rating not in LETTER_GRADES:
        raise KeyError(f"Unknown rating: {rating!r}")
    return LETTER_GRADES[rating]


# --- Year-end ratings per company ----------------------------------------

def company_year_end_ratings(history: pd.DataFrame) -> pd.DataFrame:
    """For every (company, year) in the data span, return the rating at Dec 31.

    If a company has no action before a given year-end, its starting rating
    (the `Old_Rating` of its first action) is used.

    Returns:
        DataFrame with columns: Company, Sector, Year, Rating.
    """
    if history.empty:
        return pd.DataFrame(columns=["Company", "Sector", "Year", "Rating"])

    min_year = int(history["Date"].dt.year.min())
    max_year = int(history["Date"].dt.year.max())
    years = list(range(min_year, max_year + 1))

    records = []
    for company, group in history.sort_values("Date").groupby("Company"):
        sector = group["Sector"].iloc[0]
        starting = group["Old_Rating"].iloc[0]
        for y in years:
            cutoff = pd.Timestamp(year=y, month=12, day=31)
            prior = group[group["Date"] <= cutoff]
            rating = prior["New_Rating"].iloc[-1] if len(prior) else starting
            records.append({
                "Company": company, "Sector": sector,
                "Year": y, "Rating": rating,
            })
    return pd.DataFrame(records)


# --- Transition matrices --------------------------------------------------

def annual_transition_matrix(
    history: pd.DataFrame,
    *,
    by_letter: bool = True,
    prior_strength: float = 0.0,
) -> pd.DataFrame:
    """Estimate a one-year credit transition matrix from observed year-ends.

    Cell (i, j) = P(rating_{t+1} = j | rating_t = i), estimated as the
    empirical frequency across all (company, year-pair) observations.

    `D` is treated as an absorbing state: P(D -> D) = 1, P(D -> anything else) = 0.

    **Bayesian shrinkage to an informative prior**: when `prior_strength > 0`,
    each row's implied PD is pulled toward the published S&P long-run
    default rate for that rating (see `PRIOR_1Y_PD`). The blend is:

        posterior_PD = (n * empirical_PD + k * prior_PD) / (n + k)

    where `n` is the number of observed transitions from that rating and
    `k = prior_strength` is the number of "pseudo-observations" worth of
    prior weight. Rows with many observations are dominated by the data;
    rows with few are dominated by the prior.

    This is the standard fix for the *low-default portfolio* problem.
    Because the prior is monotone (worse ratings -> higher prior PD),
    posterior PDs are always sensibly ordered — unlike uniform Laplace
    smoothing, which can rank a rarely-observed AAA above a well-observed
    BBB.

    Args:
        history: Rating history DataFrame.
        by_letter: If True, collapse to 8 letter-grade buckets (recommended
            for small samples). If False, use the full 22-notch scale and
            skip the prior (which is defined only at letter-grade level).
        prior_strength: Effective pseudo-observations of prior weight.
            0.0 = pure empirical; ~20-50 = mild shrinkage; ~500+ = prior
            dominates. Default 0.0 for backwards compatibility, but
            production callers should typically use a positive value.

    Returns:
        Square DataFrame indexed by starting rating, columns ending rating.
        Rows sum to 1.0 (within floating-point tolerance).
    """
    year_ends = company_year_end_ratings(history)
    if year_ends.empty:
        order = LETTER_ORDER if by_letter else RATING_SCALE
        return pd.DataFrame(0.0, index=order, columns=order)

    year_ends = year_ends.sort_values(["Company", "Year"])
    year_ends["Next_Rating"] = year_ends.groupby("Company")["Rating"].shift(-1)
    pairs = year_ends.dropna(subset=["Next_Rating"]).copy()

    if by_letter:
        pairs["Rating"] = pairs["Rating"].map(LETTER_GRADES)
        pairs["Next_Rating"] = pairs["Next_Rating"].map(LETTER_GRADES)
        order = LETTER_ORDER
    else:
        order = RATING_SCALE

    counts = pd.crosstab(pairs["Rating"], pairs["Next_Rating"])
    counts = counts.reindex(index=order, columns=order, fill_value=0).astype(float)
    row_totals = counts.sum(axis=1)

    matrix = counts.div(row_totals.where(row_totals > 0, 1), axis=0).astype(float)

    # Apply Bayesian shrinkage row-by-row, but only when working at
    # letter-grade level (the prior is only defined there).
    if prior_strength > 0 and by_letter:
        for r in matrix.index:
            if r == "D":
                continue
            n = float(row_totals.get(r, 0))
            empirical_pd = float(matrix.loc[r, "D"])
            prior_pd = PRIOR_1Y_PD.get(r, 0.05)

            posterior_pd = (
                (n * empirical_pd + prior_strength * prior_pd)
                / (n + prior_strength)
            )

            # Rescale the non-D entries so the full row still sums to 1.
            non_d_mass = float(matrix.loc[r].drop("D").sum())
            if non_d_mass > 0:
                scale = (1.0 - posterior_pd) / non_d_mass
                for c in matrix.columns:
                    if c != "D":
                        matrix.loc[r, c] = matrix.loc[r, c] * scale
            else:
                # No observed non-D transitions either; assume the company
                # would have stayed at its current rating.
                matrix.loc[r, r] = 1.0 - posterior_pd

            matrix.loc[r, "D"] = posterior_pd

    # Make D absorbing — even if we have no D->D observations.
    matrix.loc["D", :] = 0.0
    matrix.loc["D", "D"] = 1.0

    return matrix


def sector_transition_matrices(
    history: pd.DataFrame,
    *,
    by_letter: bool = True,
) -> dict[str, pd.DataFrame]:
    """Return a one-year transition matrix per sector."""
    return {
        sector: annual_transition_matrix(group, by_letter=by_letter)
        for sector, group in history.groupby("Sector")
    }


# --- Multi-year probabilities of default ---------------------------------

def multi_year_pd(
    matrix: pd.DataFrame,
    horizons: Iterable[int] = config.PD_HORIZONS,
) -> pd.DataFrame:
    """Compute multi-horizon PDs from a 1-year transition matrix via M^n.

    Args:
        matrix: 1-year transition matrix (must be square, with 'D' as a
            column / index).
        horizons: Year horizons to evaluate.

    Returns:
        Long-format DataFrame with columns: Rating, Horizon, PD.
    """
    if "D" not in matrix.columns or "D" not in matrix.index:
        raise ValueError("Matrix must include 'D' as both a row and a column.")

    M = matrix.values
    d_col = list(matrix.columns).index("D")

    rows = []
    for h in horizons:
        Mh = np.linalg.matrix_power(M, h)
        for i, rating in enumerate(matrix.index):
            if rating == "D":
                continue
            rows.append({
                "Rating": rating,
                "Horizon": h,
                "PD": float(Mh[i, d_col]),
            })
    return pd.DataFrame(rows)


# --- Volatility view: annual notch changes -------------------------------

def annual_notch_changes(history: pd.DataFrame) -> pd.DataFrame:
    """Year-over-year notch deltas per company-year.

    Positive delta = downgrade. Used to characterize per-sector volatility.

    Returns:
        DataFrame with columns: Company, Sector, Year, Rating, Next_Rating,
        Delta. One row per observed (year-to-next-year) transition.
    """
    year_ends = company_year_end_ratings(history)
    if year_ends.empty:
        return pd.DataFrame(columns=[
            "Company", "Sector", "Year", "Rating", "Next_Rating", "Delta",
        ])

    year_ends = year_ends.sort_values(["Company", "Year"])
    year_ends["Rating_Num"] = year_ends["Rating"].map(RATING_TO_NUM)
    year_ends["Next_Rating"] = year_ends.groupby("Company")["Rating"].shift(-1)
    year_ends["Next_Num"] = year_ends.groupby("Company")["Rating_Num"].shift(-1)
    year_ends["Delta"] = year_ends["Next_Num"] - year_ends["Rating_Num"]
    return year_ends.dropna(subset=["Delta"]).reset_index(drop=True)


def drift_stats_by_sector(annual_changes: pd.DataFrame) -> pd.DataFrame:
    """Per-sector mean and standard deviation of annual notch changes."""
    if annual_changes.empty:
        return pd.DataFrame(columns=["Sector", "Mean Delta", "Std Delta",
                                     "Observations"])
    return (
        annual_changes
        .groupby("Sector")["Delta"]
        .agg(["mean", "std", "count"])
        .reset_index()
        .rename(columns={
            "mean": "Mean Delta",
            "std": "Std Delta",
            "count": "Observations",
        })
        .sort_values("Mean Delta", ascending=False)
    )


# --- Outlook composite ----------------------------------------------------

def compute_outlook(
    history: pd.DataFrame,
    *,
    as_of: pd.Timestamp | None = None,
    lookback_months: int = config.OUTLOOK_LOOKBACK_MONTHS,
    elevated_threshold: int = config.ELEVATED_RISK_THRESHOLD,
) -> pd.DataFrame:
    """Compute a forward-looking risk score combining Watchlist activity
    and recent downward drift.

    Scoring:
        * +2 points per Watchlist action in the trailing window
        * +1 point per notch of downward drift in the trailing window
        * Upgrades do NOT subtract — this is a one-sided risk score

    A company is tagged `Elevated Risk = "Yes"` when its score meets or
    exceeds `elevated_threshold` (default 3).

    Args:
        history: Rating history DataFrame.
        as_of: Reference date. Defaults to max date in `history`.
        lookback_months: Trailing window for the calculation.
        elevated_threshold: Score required to be tagged Elevated Risk.

    Returns:
        DataFrame sorted by descending Outlook Score.
    """
    if history.empty:
        return pd.DataFrame(columns=[
            "Company", "Sector", "Current Rating",
            "Recent Watchlist Actions", "Recent Notch Drift",
            "Outlook Score", "Elevated Risk",
        ])

    if as_of is None:
        as_of = history["Date"].max()
    cutoff = as_of - pd.DateOffset(months=lookback_months)

    rows = []
    for company, group in history.sort_values("Date").groupby("Company"):
        sector = group["Sector"].iloc[0]
        starting = group["Old_Rating"].iloc[0]

        recent = group[group["Date"] > cutoff]
        watchlist_count = int((recent["Action_Type"] == "Watchlist").sum())

        current_rating = group["New_Rating"].iloc[-1]
        prior = group[group["Date"] <= cutoff]
        prior_rating = (
            prior["New_Rating"].iloc[-1] if len(prior) else starting
        )
        drift = RATING_TO_NUM[current_rating] - RATING_TO_NUM[prior_rating]

        score = 2 * watchlist_count + max(0, drift)

        rows.append({
            "Company": company,
            "Sector": sector,
            "Current Rating": current_rating,
            "Recent Watchlist Actions": watchlist_count,
            "Recent Notch Drift": int(drift),
            "Outlook Score": int(score),
            "Elevated Risk": "Yes" if score >= elevated_threshold else "No",
        })

    return (
        pd.DataFrame(rows)
        .sort_values(["Outlook Score", "Recent Notch Drift"], ascending=False)
        .reset_index(drop=True)
    )
