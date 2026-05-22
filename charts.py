"""Chart-building functions used by both the CLI and the Streamlit app.

Each function takes a DataFrame and returns a `matplotlib.figure.Figure`.
Callers decide whether to save it to disk (`fig.savefig(...)`) or hand it to
Streamlit (`st.pyplot(fig)`).
"""
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.figure import Figure

from ratings import RATING_SCALE, RATING_TO_NUM


def make_heatmap(history: pd.DataFrame) -> Figure:
    """Build an Old_Rating x New_Rating migration-frequency heatmap.

    All rating values that appear in either column are shown, ordered by the
    standard scale (AAA at top-left, D at bottom-right).
    """
    pivot = (
        history.groupby(["Old_Rating", "New_Rating"])
        .size()
        .unstack(fill_value=0)
    )
    used = [r for r in RATING_SCALE if r in set(pivot.index) | set(pivot.columns)]
    pivot = pivot.reindex(index=used, columns=used, fill_value=0)

    fig, ax = plt.subplots(figsize=(11, 8))
    sns.heatmap(
        pivot, annot=True, fmt="d", cmap="YlOrRd", ax=ax,
        cbar_kws={"label": "Number of transitions"},
        linewidths=0.5, linecolor="lightgray",
    )
    ax.set_title("Rating Migration Frequency")
    ax.set_xlabel("Ending Rating")
    ax.set_ylabel("Starting Rating")
    fig.tight_layout()
    return fig


def make_sector_lines(history: pd.DataFrame) -> Figure:
    """Average numeric rating by sector at each year-end in the dataset.

    The y-axis is inverted so that lines moving *up* represent credit-quality
    improvement (a convention common to credit-research charts).
    """
    company_sector = (
        history.drop_duplicates("Company")
        .set_index("Company")["Sector"]
        .to_dict()
    )

    by_company: dict[str, list[tuple]] = defaultdict(list)
    for _, row in history.iterrows():
        by_company[row["Company"]].append(
            (row["Date"], row["Old_Rating"], row["New_Rating"])
        )

    min_year = int(history["Date"].dt.year.min())
    max_year = int(history["Date"].dt.year.max())
    years = list(range(min_year, max_year + 1))

    records = []
    for company, events in by_company.items():
        events.sort()
        starting = events[0][1]
        sector = company_sector[company]
        for y in years:
            cutoff = pd.Timestamp(year=y, month=12, day=31)
            prior = [e for e in events if e[0] <= cutoff]
            rating = prior[-1][2] if prior else starting
            records.append({
                "Year": y, "Sector": sector,
                "Rating_Num": RATING_TO_NUM[rating],
            })

    avg = (
        pd.DataFrame(records)
        .groupby(["Year", "Sector"])["Rating_Num"]
        .mean()
        .reset_index()
    )

    fig, ax = plt.subplots(figsize=(11, 6))
    sns.lineplot(
        data=avg, x="Year", y="Rating_Num", hue="Sector",
        marker="o", linewidth=2, ax=ax,
    )
    ax.invert_yaxis()
    ax.set_title("Average Sector Credit Quality Over Time")
    ax.set_xlabel("Year")
    ax.set_ylabel("Average Numeric Rating  (up = stronger credit)")
    fig.tight_layout()
    return fig


def make_downgrades_bar(summary: pd.DataFrame) -> Figure:
    """Top 10 most-downgraded companies, with Negative Watch annotation.

    Companies are ranked by `Total Notches Moved` (positive = downgrade).
    Negative Watch rows are tagged inline.
    """
    notches_col = "Total Notches Moved"

    if summary.empty:
        fig, ax = plt.subplots(figsize=(11, 4))
        ax.text(0.5, 0.5, "No companies in current view",
                ha="center", va="center")
        ax.axis("off")
        return fig

    top = summary.sort_values(notches_col, ascending=False).head(10)

    fig, ax = plt.subplots(figsize=(11, 6))
    bars = ax.barh(top["Company"], top[notches_col], color="#c0392b")
    ax.invert_yaxis()
    ax.set_xlabel("Total Notches Moved  (positive = downgrade)")
    ax.set_title("Top 10 Most Downgraded Companies")

    max_x = max(int(top[notches_col].max()), 1)
    ax.set_xlim(right=max_x + max(3, max_x * 0.4))

    for bar, (_, row) in zip(bars, top.iterrows()):
        x = bar.get_width()
        n = int(row[notches_col])
        label = f"  {n:+d} notches"
        watch = row["Negative Watch"] == "Yes"
        if watch:
            label += "   [NEGATIVE WATCH]"
        ax.text(
            x, bar.get_y() + bar.get_height() / 2, label,
            va="center", fontsize=9,
            fontweight="bold" if watch else "normal",
            color="#7b241c" if watch else "black",
        )

    fig.tight_layout()
    return fig


# --- Advanced analytics charts -------------------------------------------

def make_transition_heatmap(matrix: pd.DataFrame,
                            title: str = "1-Year Transition Matrix") -> Figure:
    """Heatmap of a probability transition matrix (cells shown as %)."""
    fig, ax = plt.subplots(figsize=(9, 7))
    annot = matrix.map(lambda v: f"{v*100:.1f}" if v > 0 else "")
    sns.heatmap(
        matrix * 100, annot=annot, fmt="", cmap="Blues", ax=ax,
        vmin=0, vmax=100,
        cbar_kws={"label": "Probability (%)"},
        linewidths=0.5, linecolor="lightgray",
    )
    ax.set_title(title)
    ax.set_xlabel("Rating at year-end t+1")
    ax.set_ylabel("Rating at year-end t")
    fig.tight_layout()
    return fig


def make_pd_curve_chart(pd_table: pd.DataFrame) -> Figure:
    """Plot probability of default by rating bucket, one line per horizon."""
    fig, ax = plt.subplots(figsize=(10, 6))
    pivot = pd_table.pivot(index="Rating", columns="Horizon", values="PD")

    # Order ratings by quality (best -> worst, excluding D which has no PD)
    from analytics import LETTER_ORDER
    rating_order = [r for r in LETTER_ORDER if r in pivot.index and r != "D"]
    pivot = pivot.reindex(rating_order)

    for horizon in pivot.columns:
        ax.plot(pivot.index, pivot[horizon] * 100, marker="o", linewidth=2,
                label=f"{horizon}Y")

    ax.set_title("Implied Probability of Default by Starting Rating")
    ax.set_xlabel("Starting Rating")
    ax.set_ylabel("Cumulative PD (%)")
    ax.legend(title="Horizon")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


def make_sector_matrix_grid(matrices: dict[str, pd.DataFrame]) -> Figure:
    """Render one transition heatmap per sector on a 2x3 grid."""
    n = len(matrices)
    cols = 3
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 4.2 * rows))
    axes_flat = np.array(axes).reshape(-1)

    for ax, (sector, matrix) in zip(axes_flat, sorted(matrices.items())):
        sns.heatmap(
            matrix * 100, annot=True, fmt=".0f", cmap="Blues", ax=ax,
            vmin=0, vmax=100, cbar=False,
            linewidths=0.3, linecolor="lightgray",
            annot_kws={"size": 7},
        )
        ax.set_title(sector, fontsize=11)
        ax.set_xlabel("")
        ax.set_ylabel("")
        ax.tick_params(axis="both", labelsize=8)

    for ax in axes_flat[len(matrices):]:
        ax.axis("off")

    fig.suptitle("Sector-Conditional Transition Matrices (cells in %)",
                 fontsize=13, y=1.0)
    fig.tight_layout()
    return fig


def make_drift_histogram(annual_changes: pd.DataFrame) -> Figure:
    """Distribution of annual notch changes per sector, with mean lines."""
    if annual_changes.empty:
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.text(0.5, 0.5, "No annual transitions to plot",
                ha="center", va="center")
        ax.axis("off")
        return fig

    sectors = sorted(annual_changes["Sector"].unique())
    n = len(sectors)
    cols = min(3, n)
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 3.5 * rows),
                              sharex=True, sharey=True)
    axes_flat = np.array(axes).reshape(-1)

    x_min = int(annual_changes["Delta"].min())
    x_max = int(annual_changes["Delta"].max())
    bins = range(x_min - 1, x_max + 2)

    for ax, sector in zip(axes_flat, sectors):
        data = annual_changes.loc[annual_changes["Sector"] == sector, "Delta"]
        ax.hist(data, bins=bins, color="#3b75af", edgecolor="white", alpha=0.85)
        mean = data.mean()
        std = data.std()
        ax.axvline(mean, color="#c0392b", linestyle="--", linewidth=1.5,
                   label=f"mean {mean:+.2f}")
        ax.axvline(0, color="gray", linewidth=0.8)
        ax.set_title(f"{sector}  (sigma={std:.2f}, n={len(data)})", fontsize=10)
        ax.legend(fontsize=8, loc="upper right")

    for ax in axes_flat[len(sectors):]:
        ax.axis("off")

    fig.suptitle("Annual Notch Change Distribution by Sector\n(positive = downgrade)",
                 fontsize=12, y=1.0)
    fig.supxlabel("Notch change (year-over-year)")
    fig.supylabel("Company-year observations")
    fig.tight_layout()
    return fig


def make_outlook_chart(outlook: pd.DataFrame, top_n: int = 10) -> Figure:
    """Top N companies by outlook composite score; elevated risk in red."""
    if outlook.empty:
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.text(0.5, 0.5, "No outlook scores available",
                ha="center", va="center")
        ax.axis("off")
        return fig

    top = outlook.head(top_n).iloc[::-1]
    colors = ["#c0392b" if r == "Yes" else "#7f8c8d"
              for r in top["Elevated Risk"]]

    fig, ax = plt.subplots(figsize=(11, 6))
    bars = ax.barh(top["Company"], top["Outlook Score"], color=colors)
    ax.set_xlabel("Outlook Composite Score "
                  "(2 x recent Watchlist actions + recent notch drift)")
    ax.set_title(f"Top {top_n} Companies by Forward-Looking Risk Score")

    max_x = max(int(top["Outlook Score"].max()), 1)
    ax.set_xlim(right=max_x + max(1, max_x * 0.5))

    for bar, (_, row) in zip(bars, top.iterrows()):
        x = bar.get_width()
        sector = row["Sector"]
        cur = row["Current Rating"]
        wl = int(row["Recent Watchlist Actions"])
        drift = int(row["Recent Notch Drift"])
        elev = row["Elevated Risk"] == "Yes"
        label = (f"  {sector} | {cur}  |  watchlist x{wl}, "
                 f"drift {drift:+d}")
        if elev:
            label += "  [ELEVATED]"
        ax.text(
            x, bar.get_y() + bar.get_height() / 2, label,
            va="center", fontsize=8,
            fontweight="bold" if elev else "normal",
            color="#7b241c" if elev else "black",
        )

    fig.tight_layout()
    return fig
