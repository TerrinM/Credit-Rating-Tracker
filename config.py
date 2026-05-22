"""Project-wide configuration constants for the Credit Ratings Tracker.

Centralising these values keeps magic numbers out of the analytical code and
makes the project's knobs (date windows, thresholds, file paths) obvious in
one place.
"""
from datetime import date

# --- Analysis window -------------------------------------------------------

AS_OF_DATE: date = date(2024, 12, 31)
"""Reference date used by `rating_tracker` for trailing calculations."""

DATA_START_DATE: date = date(2015, 1, 1)
DATA_END_DATE: date = date(2024, 12, 31)

# --- Trailing window controls ---------------------------------------------

DEFAULT_TRAILING_YEARS: int = 2
TRAILING_YEARS_OPTIONS: tuple[int, ...] = (1, 2, 3)

# --- Negative Watch policy ------------------------------------------------

NEGATIVE_WATCH_THRESHOLD: int = 3
"""Notches-down required within the trailing window to flag a company."""

# --- Synthetic-data generator settings ------------------------------------

SEED: int = 42
COMPANIES_PER_SECTOR: int = 10
MIN_ACTIONS_PER_COMPANY: int = 3
MAX_ACTIONS_PER_COMPANY: int = 8

# --- Advanced analytics ---------------------------------------------------

PD_HORIZONS: tuple[int, ...] = (1, 3, 5)
"""Horizons (in years) at which to project probabilities of default."""

DEFAULT_PRIOR_STRENGTH: float = 50.0
"""Bayesian-shrinkage weight applied to S&P long-run default rates.

When estimating transition matrices on a small synthetic dataset, naive
empirical probabilities are noisy and often produce 0% PDs for the
investment-grade buckets. We shrink each row's implied PD toward the
published S&P long-run default rate using the formula:

    posterior = (n * empirical + k * prior) / (n + k)

where n is the bucket's observation count and k is this value. 50
gives the prior roughly equal weight to a typical bucket in our 50-
company / 10-year synthetic sample.
"""

OUTLOOK_LOOKBACK_MONTHS: int = 12
"""Trailing window for the outlook composite score."""

ELEVATED_RISK_THRESHOLD: int = 3
"""Outlook composite score that triggers an Elevated Risk flag."""

# --- File paths (relative to project root) --------------------------------

HISTORY_PATH: str = "rating_history.csv"
SUMMARY_PATH: str = "rating_summary.csv"

CHART_HEATMAP_PATH: str = "chart_migration_heatmap.png"
CHART_SECTOR_PATH: str = "chart_sector_quality.png"
CHART_DOWNGRADES_PATH: str = "chart_top_downgrades.png"
CHART_TRANSITION_PATH: str = "chart_transition_matrix.png"
CHART_PD_CURVES_PATH: str = "chart_pd_curves.png"
CHART_SECTOR_MATRICES_PATH: str = "chart_sector_matrices.png"
CHART_DRIFT_HIST_PATH: str = "chart_drift_distribution.png"
CHART_OUTLOOK_PATH: str = "chart_outlook_composite.png"
