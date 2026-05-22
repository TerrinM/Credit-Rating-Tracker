"""Generate a synthetic credit rating-action history.

Produces `rating_history.csv` with one row per rating action across 50
fictional companies (10 per sector x 5 sectors) over 2015-2024. Each company
gets between MIN_ACTIONS_PER_COMPANY and MAX_ACTIONS_PER_COMPANY actions.
"""
import csv
import random
from datetime import date, timedelta

import config
from ratings import RATING_SCALE

SECTORS: dict[str, list[str]] = {
    "Energy": [
        "Helios Petroleum", "Northwind Energy", "Cascade Resources", "BlackRock Drilling",
        "Sunridge Power", "Apex Hydrocarbons", "Polaris Gas", "Meridian Oil",
        "Vanguard Renewables", "Crestline Energy",
    ],
    "Healthcare": [
        "Vitalis Pharma", "Lumen Biotech", "Carepoint Health", "Medstream Labs",
        "Curatio Sciences", "Asclepius Medical", "Helix Genomics", "Brightwell Hospitals",
        "Phoenix Therapeutics", "Sentinel Diagnostics",
    ],
    "Industrials": [
        "Ironclad Manufacturing", "Pinnacle Steelworks", "Trident Aerospace", "Forgewright Industries",
        "Beacon Machinery", "Atlas Logistics", "Granite Construction", "Summit Rail",
        "Falcon Heavy Equipment", "Keystone Engineering",
    ],
    "Retail": [
        "Marketview Holdings", "Crimson Apparel", "Hearthstone Goods", "Bluebird Markets",
        "Lantern Outfitters", "Cobblestone Retail", "Velvet & Oak", "Pioneer Mercantile",
        "Sandpiper Stores", "Wynfield Department",
    ],
    "Technology": [
        "Quantix Systems", "Neuralink Cloud", "Cipher Software", "Photon Semiconductors",
        "Orbital Data", "Nimbus AI", "Stratos Networks", "Codex Labs",
        "Vertex Robotics", "Lumina Devices",
    ],
}

ACTION_TYPES: list[str] = ["Upgrade", "Downgrade", "Watchlist", "Affirmed"]

# Per-sector starting-rating buckets (indices into RATING_SCALE).
SECTOR_STARTING_BIAS: dict[str, tuple[int, int]] = {
    "Energy": (3, 12),
    "Healthcare": (1, 9),
    "Industrials": (3, 11),
    "Retail": (4, 13),
    "Technology": (2, 10),
}


def random_date(start: date, end: date) -> date:
    """Return a random date uniformly distributed in [start, end]."""
    delta = (end - start).days
    return start + timedelta(days=random.randint(0, delta))


def shift_rating(current_idx: int, direction: int) -> int:
    """Move the rating index by 1-3 notches in `direction` (+1 down, -1 up)."""
    step = random.choices([1, 2, 3], weights=[75, 20, 5])[0]
    new_idx = current_idx + direction * step
    return max(0, min(len(RATING_SCALE) - 1, new_idx))


def pick_starting_rating(sector: str) -> int:
    """Return an index into `RATING_SCALE`, biased by sector typical quality."""
    low, high = SECTOR_STARTING_BIAS[sector]
    return random.randint(low, high)


def generate_company_history(company: str, sector: str) -> list[dict]:
    """Generate a full rating-action history for a single company.

    Action types are drawn with a weighted bias toward Downgrade/Upgrade over
    Watchlist/Affirmed. If the company ever reaches `D`, its history ends.
    """
    num_actions = random.randint(
        config.MIN_ACTIONS_PER_COMPANY,
        config.MAX_ACTIONS_PER_COMPANY,
    )
    start = config.DATA_START_DATE
    end = config.DATA_END_DATE

    action_dates = sorted({random_date(start, end) for _ in range(num_actions)})
    while len(action_dates) < num_actions:
        action_dates = sorted(set(action_dates) | {random_date(start, end)})

    rows: list[dict] = []
    current_idx = pick_starting_rating(sector)

    for action_date in action_dates:
        action_type = random.choices(
            ACTION_TYPES,
            weights=[28, 32, 15, 25],
        )[0]
        old_rating = RATING_SCALE[current_idx]

        if action_type == "Upgrade":
            new_idx = shift_rating(current_idx, direction=-1)
            if new_idx == current_idx and current_idx > 0:
                new_idx = current_idx - 1
            current_idx = new_idx
        elif action_type == "Downgrade":
            new_idx = shift_rating(current_idx, direction=1)
            if new_idx == current_idx and current_idx < len(RATING_SCALE) - 1:
                new_idx = current_idx + 1
            current_idx = new_idx

        new_rating = RATING_SCALE[current_idx]

        rows.append({
            "Company": company,
            "Sector": sector,
            "Date": action_date.isoformat(),
            "Old_Rating": old_rating,
            "New_Rating": new_rating,
            "Action_Type": action_type,
        })

        if new_rating == "D":
            break

    return rows


def main() -> None:
    """Generate the full dataset and write it to disk."""
    random.seed(config.SEED)
    all_rows: list[dict] = []

    for sector, companies in SECTORS.items():
        for company in companies:
            all_rows.extend(generate_company_history(company, sector))

    all_rows.sort(key=lambda r: (r["Company"], r["Date"]))

    with open(config.HISTORY_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["Company", "Sector", "Date", "Old_Rating",
                        "New_Rating", "Action_Type"],
        )
        writer.writeheader()
        writer.writerows(all_rows)

    total_companies = sum(len(c) for c in SECTORS.values())
    print(f"Wrote {len(all_rows)} rating actions for "
          f"{total_companies} companies to {config.HISTORY_PATH}")


if __name__ == "__main__":
    main()
