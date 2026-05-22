"""Streamlit app: interactive credit rating migration analyzer.

Organized into three tabs:
    1. Overview       — KPIs, per-company summary, sector quality lines
    2. Migration      — heatmaps, transition matrices, PD curves, drift dist.
    3. Risk Outlook   — top downgrades + forward-looking composite score

All analytical logic is delegated to `ratings.py`, `analytics.py`, and
`charts.py` so the app, CLI, and tests share one source of truth.
"""
from pathlib import Path

import pandas as pd
import seaborn as sns
import streamlit as st

import config
from analytics import (
    PRIOR_1Y_PD,
    annual_notch_changes,
    annual_transition_matrix,
    compute_outlook,
    drift_stats_by_sector,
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
from ratings import compute_summary, load_history


def highlight_watch(row) -> list[str]:
    """Pandas Styler row formatter: Negative Watch rows get red treatment."""
    if row.get("Negative Watch") == "Yes":
        return ["background-color: #f8d7da; color: #842029; font-weight: bold"] * len(row)
    return [""] * len(row)


def highlight_elevated(row) -> list[str]:
    """Pandas Styler row formatter: Elevated Risk rows get red treatment."""
    if row.get("Elevated Risk") == "Yes":
        return ["background-color: #f8d7da; color: #842029; font-weight: bold"] * len(row)
    return [""] * len(row)


def sidebar_inputs() -> tuple[pd.DataFrame, int, str, float]:
    """Render sidebar controls.

    Returns:
        (history_df, trailing_years, sector_choice, smoothing).
    """
    with st.sidebar:
        st.header("Inputs")

        uploaded = st.file_uploader("Upload rating history CSV", type=["csv"])
        if uploaded is not None:
            try:
                history = load_history(uploaded)
                source_label = f"Uploaded: {uploaded.name}"
            except Exception as e:
                st.error(f"Failed to read uploaded file: {e}")
                st.stop()
        else:
            default_path = Path(config.HISTORY_PATH)
            if not default_path.exists():
                st.error(
                    f"Default file '{config.HISTORY_PATH}' not found. "
                    "Run generate_data.py first, or upload a CSV."
                )
                st.stop()
            history = load_history(default_path)
            source_label = f"Default sample: {config.HISTORY_PATH}"

        st.caption(f"Data source: {source_label}")

        trailing_years = st.slider(
            "Trailing period (years)",
            min_value=min(config.TRAILING_YEARS_OPTIONS),
            max_value=max(config.TRAILING_YEARS_OPTIONS),
            value=config.DEFAULT_TRAILING_YEARS,
        )

        sectors = sorted(history["Sector"].unique())
        sector_choice = st.selectbox("Filter by sector", ["All"] + sectors)

        st.markdown("---")
        st.caption("**Transition matrix / PD settings**")
        smoothing = st.slider(
            "Prior strength (pseudo-observations)",
            min_value=0.0, max_value=200.0,
            value=float(config.DEFAULT_PRIOR_STRENGTH), step=5.0,
            help=(
                "Bayesian shrinkage weight applied to S&P long-run default "
                "rates (an informative, monotone prior). 0 = pure empirical "
                "(produces 0% PDs because our synthetic data has no defaults). "
                "~50 = balanced. ~200 = prior dominates."
            ),
        )

        st.markdown("---")
        st.caption(
            "**Convention:** positive notches = downgrade direction. "
            "AAA = 1, D = 22 on the numeric scale."
        )

    return history, trailing_years, sector_choice, smoothing


def render_overview_tab(history: pd.DataFrame, history_f: pd.DataFrame,
                        summary: pd.DataFrame) -> None:
    """Tab 1: KPIs, summary table, sector quality lines."""
    as_of = history["Date"].max().date()
    flagged = int((summary["Negative Watch"] == "Yes").sum()) if not summary.empty else 0
    avg_notches = summary["Total Notches Moved"].mean() if not summary.empty else 0.0

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("As-of date", as_of.isoformat())
    c2.metric("Companies in view", len(summary))
    c3.metric("Negative Watch", flagged)
    c4.metric("Avg notches moved", f"{avg_notches:+.2f}")

    st.subheader("Per-Company Summary")
    if summary.empty:
        st.info("No companies match the current filter.")
    else:
        styled = summary.style.apply(highlight_watch, axis=1)
        st.dataframe(styled, use_container_width=True, hide_index=True)
        st.download_button(
            "Download summary as CSV",
            data=summary.to_csv(index=False).encode("utf-8"),
            file_name=config.SUMMARY_PATH,
            mime="text/csv",
        )

    st.subheader("Sector Credit Quality Over Time")
    st.caption("All sectors shown so the filtered sector can be compared in context.")
    st.pyplot(make_sector_lines(history))


def render_migration_tab(history: pd.DataFrame, history_f: pd.DataFrame,
                         smoothing: float) -> None:
    """Tab 2: heatmap, transition matrix, PD curves, drift distribution."""
    st.subheader("Action-Level Migration Heatmap")
    st.caption(
        "Raw count of rating actions binned by start and end notch. "
        "Diagonal = Affirmed/Watchlist actions where the rating did not change."
    )
    if history_f.empty:
        st.info("No data to plot.")
    else:
        st.pyplot(make_heatmap(history_f))

    st.markdown("---")

    st.subheader("Annual Transition Matrix (Letter Grades)")
    caption = (
        "Empirical 1-year transition probabilities estimated from year-end "
        "ratings. Rows sum to 100%. D is treated as an absorbing state."
    )
    if smoothing > 0:
        caption += (
            f"  Each row's PD is shrunk toward the S&P long-run prior "
            f"with strength k = {smoothing:.0f} pseudo-observations, so that "
            "investment-grade buckets with no observed defaults still get "
            "realistically small (non-zero) PDs."
        )
    else:
        caption += (
            "  *Prior is OFF: any rating bucket with zero observed defaults "
            "will show implied PD = 0%. Turn the sidebar slider up to apply "
            "the S&P long-run prior.*"
        )
    st.caption(caption)
    matrix = annual_transition_matrix(
        history_f if not history_f.empty else history,
        prior_strength=smoothing,
    )
    st.pyplot(make_transition_heatmap(matrix))

    with st.expander("View the prior PDs (published S&P long-run averages)"):
        prior_df = pd.DataFrame(
            [(r, PRIOR_1Y_PD[r] * 100) for r in PRIOR_1Y_PD],
            columns=["Rating", "Prior 1Y PD (%)"],
        )
        st.dataframe(prior_df.round(4), use_container_width=True,
                     hide_index=True)
        st.caption(
            "Approximate S&P Global Corporate Default Study averages, "
            "1981-2022. These represent the credit analyst's baseline belief "
            "before looking at any specific sample."
        )

    st.markdown("---")

    st.subheader("Implied Multi-Horizon Probability of Default")
    st.caption(
        "Computed by raising the 1-year transition matrix to the n-th power. "
        "Read along a starting rating to see how cumulative PD compounds."
    )
    pd_curves = multi_year_pd(matrix)
    st.pyplot(make_pd_curve_chart(pd_curves))

    pd_pivot = pd_curves.pivot(index="Rating", columns="Horizon", values="PD") * 100
    pd_pivot.columns = [f"{int(h)}Y PD (%)" for h in pd_pivot.columns]
    st.dataframe(pd_pivot.round(2), use_container_width=True)

    st.markdown("---")

    st.subheader("Sector-Conditional Transition Matrices")
    st.caption("How does each sector's transition behavior differ from the whole?")
    matrices = sector_transition_matrices(history)
    st.pyplot(make_sector_matrix_grid(matrices))

    st.markdown("---")

    st.subheader("Annual Notch-Change Distribution")
    st.caption(
        "Per-sector distribution of year-over-year notch changes. "
        "The standard deviation captures credit-quality *volatility*; "
        "the mean captures *drift*."
    )
    drifts = annual_notch_changes(history)
    st.pyplot(make_drift_histogram(drifts))

    stats = drift_stats_by_sector(drifts)
    st.dataframe(stats.round(3), use_container_width=True, hide_index=True)


def render_outlook_tab(summary: pd.DataFrame, history: pd.DataFrame) -> None:
    """Tab 3: top downgrades + forward-looking outlook composite."""
    st.subheader("Top Realized Downgrades (Full Period)")
    st.pyplot(make_downgrades_bar(summary))

    st.markdown("---")

    st.subheader("Forward-Looking Outlook Composite")
    st.caption(
        f"Score = 2 x (Watchlist actions in last {config.OUTLOOK_LOOKBACK_MONTHS} months) "
        f"+ (notch drift in last {config.OUTLOOK_LOOKBACK_MONTHS} months). "
        f"Companies with score >= {config.ELEVATED_RISK_THRESHOLD} are flagged "
        "Elevated Risk."
    )
    outlook = compute_outlook(history)
    elevated = (outlook["Elevated Risk"] == "Yes").sum()

    c1, c2 = st.columns(2)
    c1.metric("Companies evaluated", len(outlook))
    c2.metric("Elevated Risk names", int(elevated))

    st.pyplot(make_outlook_chart(outlook))

    st.caption("Full ranked list:")
    styled = outlook.style.apply(highlight_elevated, axis=1)
    st.dataframe(styled, use_container_width=True, hide_index=True)


def main() -> None:
    """Build and render the Streamlit UI."""
    st.set_page_config(page_title="Credit Ratings Tracker", layout="wide")
    sns.set_style("whitegrid")

    st.title("Credit Ratings Tracker")
    st.caption(
        "Migration analytics, sector-conditional transition matrices, "
        "PD curves, and a forward-looking outlook score."
    )

    history, trailing_years, sector_choice, smoothing = sidebar_inputs()
    history_f = (
        history if sector_choice == "All"
        else history[history["Sector"] == sector_choice]
    )
    summary = compute_summary(history_f, trailing_years)

    tab_overview, tab_migration, tab_outlook = st.tabs([
        "Overview", "Migration Analysis", "Risk Outlook"
    ])

    with tab_overview:
        render_overview_tab(history, history_f, summary)
    with tab_migration:
        render_migration_tab(history, history_f, smoothing)
    with tab_outlook:
        render_outlook_tab(summary, history)


if __name__ == "__main__":
    main()
