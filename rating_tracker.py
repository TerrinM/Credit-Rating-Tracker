"""CLI: load rating history, compute the migration summary, print a sector
table, and write `rating_summary.csv`.

This module is now a thin wrapper around `ratings.compute_summary` and
`ratings.sector_summary`. All analytical logic lives in `ratings.py`.
"""
import pandas as pd

import config
from ratings import compute_summary, load_history, sector_summary


def print_sector_table(sector_rows: pd.DataFrame, trailing_years: int) -> None:
    """Print a fixed-width sector summary table to stdout.

    Args:
        sector_rows: DataFrame from `sector_summary`.
        trailing_years: Trailing window used (purely for the header label).
    """
    headers = ["Sector", "Companies", "Avg Notches",
               f"Avg {trailing_years}Y", "Upgraded %", "Downgraded %", "Stable %"]
    widths = [14, 10, 12, 9, 11, 13, 9]

    def fmt(values: list) -> str:
        return "  ".join(str(v).ljust(w) for v, w in zip(values, widths))

    line = "-" * (sum(widths) + 2 * (len(widths) - 1))

    print()
    print("Sector Summary")
    print(line)
    print(fmt(headers))
    print(line)
    for _, r in sector_rows.iterrows():
        print(fmt([
            r["Sector"], r["Companies"],
            f"{r['Avg Notches']:+.2f}",
            f"{r['Avg Trailing']:+.2f}",
            f"{r['Pct Upgraded']:.1f}%",
            f"{r['Pct Downgraded']:.1f}%",
            f"{r['Pct Stable']:.1f}%",
        ]))
    print(line)

    worst = sector_rows.loc[sector_rows["Avg Trailing"].idxmax()]
    print(f"Worst trailing drift: {worst['Sector']} "
          f"({worst['Avg Trailing']:+.2f} avg notches)")
    print("(Positive notches = downgrade direction.)")


def main() -> None:
    """Entry point: read CSV, summarize, write CSV, print sector table."""
    trailing_years = config.DEFAULT_TRAILING_YEARS

    history = load_history(config.HISTORY_PATH)
    summary = compute_summary(history, trailing_years=trailing_years)
    sectors = sector_summary(summary, trailing_years=trailing_years)

    summary.to_csv(config.SUMMARY_PATH, index=False)

    flagged = summary[summary["Negative Watch"] == "Yes"]
    trailing_col = f"Trailing {trailing_years}Y Notches"

    print(f"Processed {len(summary)} companies. Wrote {config.SUMMARY_PATH}.")
    print(f"Negative Watch names ({len(flagged)}):")
    for _, r in flagged.iterrows():
        print(
            f"  - {r['Company']} ({r['Sector']}): "
            f"{r['Starting Rating']} -> {r['Current Rating']} "
            f"(trailing {trailing_years}Y: +{int(r[trailing_col])} notches)"
        )

    print_sector_table(sectors, trailing_years=trailing_years)


if __name__ == "__main__":
    main()
