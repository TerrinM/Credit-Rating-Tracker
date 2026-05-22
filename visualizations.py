"""CLI: render all project charts as PNGs.

Builds the basic migration views (`make_heatmap`, `make_sector_lines`,
`make_downgrades_bar`) and the advanced analytics views (transition matrix,
PD curves, sector-conditional matrices, drift distribution, outlook).
"""
import pandas as pd
import seaborn as sns

import config
from analytics import (
    annual_notch_changes,
    annual_transition_matrix,
    compute_outlook,
    multi_year_pd,
    sector_transition_matrices,
)
from charts import (
    make_downgrades_bar,
    make_drift_histogram,
    make_heatmap,
    make_outlook_chart,
    make_pd_curve_chart,
    make_sector_lines,
    make_sector_matrix_grid,
    make_transition_heatmap,
)
from ratings import load_history


def main() -> None:
    """Build every chart and save it to disk."""
    sns.set_style("whitegrid")

    history = load_history(config.HISTORY_PATH)
    summary = pd.read_csv(config.SUMMARY_PATH)

    # --- Basic charts -----------------------------------------------------
    targets = [
        (make_heatmap(history), config.CHART_HEATMAP_PATH),
        (make_sector_lines(history), config.CHART_SECTOR_PATH),
        (make_downgrades_bar(summary), config.CHART_DOWNGRADES_PATH),
    ]

    # --- Advanced analytics ----------------------------------------------
    matrix = annual_transition_matrix(
        history, prior_strength=config.DEFAULT_PRIOR_STRENGTH)
    pd_curves = multi_year_pd(matrix)
    sector_matrices = sector_transition_matrices(history)
    drifts = annual_notch_changes(history)
    outlook = compute_outlook(history)

    targets.extend([
        (make_transition_heatmap(matrix), config.CHART_TRANSITION_PATH),
        (make_pd_curve_chart(pd_curves), config.CHART_PD_CURVES_PATH),
        (make_sector_matrix_grid(sector_matrices), config.CHART_SECTOR_MATRICES_PATH),
        (make_drift_histogram(drifts), config.CHART_DRIFT_HIST_PATH),
        (make_outlook_chart(outlook), config.CHART_OUTLOOK_PATH),
    ])

    for fig, path in targets:
        fig.savefig(path, dpi=150, bbox_inches="tight")
        print(f"Saved {path}")


if __name__ == "__main__":
    main()
