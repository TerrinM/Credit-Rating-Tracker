# Credit Ratings Tracker

An interactive credit-migration analytics tool. Ingests a history of rating
actions, computes per-company migration metrics and population-level transition
matrices, derives multi-horizon probabilities of default via Bayesian
shrinkage to published S&P long-run averages, and flags issuers showing
forward-looking deterioration.

**Live demo:** _(add Streamlit Cloud URL after deployment — see `Deployment` below)_

**Built with:** Python, pandas, matplotlib, seaborn, Streamlit, pytest.

---

## Features

- **Per-issuer migration summary** with configurable trailing window (1-3 years)
  and a Negative Watch flag for issuers down 3+ notches.
- **Sector aggregations** — average notch drift, upgrade/downgrade mix,
  worst-drift sector identification.
- **Annual letter-grade transition matrix** with row probabilities, treating
  D as an absorbing state.
- **Multi-horizon implied PDs** (1Y / 3Y / 5Y) via matrix powers of the
  one-year transition matrix.
- **Bayesian shrinkage** of empirical PDs toward published S&P long-run
  default rates — the standard fix for the low-default-portfolio problem.
  Without it, investment-grade buckets in a small sample have implied
  PD = 0%, conflating "no data" with "no risk."
- **Sector-conditional transition matrices** as small multiples — shows how
  Energy's transition behavior differs from Tech's.
- **Per-sector notch-volatility distribution** with mean drift and σ overlays.
- **Forward-looking outlook composite** combining Watchlist activity and
  recent downward drift into a single risk score; flags Elevated Risk names.
- **Streamlit web app** with three tabs (Overview / Migration Analysis /
  Risk Outlook), file upload, sector filter, trailing-window slider, and a
  prior-strength slider so users can see the shrinkage effect in real time.

## Methodology

### Rating scale

Uses the standard 22-notch scale (AAA = 1, ..., D = 22). For transition
matrices the notch scale is collapsed to 8 letter-grade buckets (AAA, AA,
A, BBB, BB, B, CCC, D) — the standard published format.

### Per-company migration metrics

For each company, the script derives:

- **Starting rating** — the `Old_Rating` of the first recorded action.
- **Current rating** — the `New_Rating` of the most recent action.
- **Total notches moved** — signed, where positive = downgrade direction.
- **Trailing N-year notches** — change from the rating as of the
  trailing-window cutoff to the current rating.
- **Trend** — Improving / Deteriorating / Stable based on the sign of
  total notches.
- **Negative Watch** — Yes if trailing notches >= 3 (configurable).

### Transition matrices and PDs

Cell `M[i, j]` = `P(rating_{t+1} = j | rating_t = i)`, estimated as the
empirical frequency over all (company, year-pair) observations. D is
treated as absorbing: `P(D -> D) = 1`.

Multi-horizon PDs are computed as `(M^n)[i, "D"]` for `n` in {1, 3, 5}.

### Bayesian shrinkage to an informative prior

Each row's implied PD is blended toward the published S&P long-run default
rate using:

```
posterior_PD = (n * empirical_PD + k * prior_PD) / (n + k)
```

where `n` is the row's observation count and `k = prior_strength`. The
prior is monotone in credit quality (AAA prior PD = 0.01%, ..., CCC prior
PD = 26.85%), which **guarantees** the posterior PDs are sensibly ordered —
fixing the small-sample artifact where uniform Laplace smoothing can rank
a rarely-observed AAA above a well-observed BBB.

### Forward-looking outlook composite

For each company, looking back 12 months:

```
outlook_score = 2 * (Watchlist actions in window) + max(0, notch drift in window)
```

Companies scoring at or above the threshold (default 3) are flagged
Elevated Risk. Upgrades do not subtract — this is a one-sided risk score.

## Project structure

| File | Purpose |
|------|---------|
| `config.py` | All knobs: dates, thresholds, prior strength, file paths. |
| `ratings.py` | Rating scale, `load_history`, `compute_summary`, `sector_summary`. |
| `analytics.py` | Letter-grade bucketing, transition matrices, multi-year PDs, outlook composite. |
| `charts.py` | All matplotlib/seaborn chart builders (return `Figure` objects). |
| `generate_data.py` | Synthetic-data generator (50 companies x 5 sectors, 2015-2024). |
| `rating_tracker.py` | CLI: load history -> compute summary -> write CSV -> print sector table. |
| `visualizations.py` | CLI: render all charts as PNG files. |
| `app.py` | Streamlit interactive app. |
| `tests/` | pytest suite (34 tests) covering analytics and validation logic. |
| `conftest.py` | pytest bootstrap (sys.path setup). |
| `rating_history.csv` | Sample dataset (committed so the deployed app has data on load). |

## Quick start

```powershell
# 1. Install dependencies
python -m pip install -r requirements.txt

# 2. Generate the sample dataset
python generate_data.py

# 3. Run the CLI analysis (writes rating_summary.csv, prints sector table)
python rating_tracker.py

# 4. Render the chart PNGs
python visualizations.py

# 5. Launch the interactive Streamlit app
python -m streamlit run app.py
```

The Streamlit app will open at `http://localhost:8501` automatically.

## Tests

```powershell
python -m pip install pytest
python -m pytest -v
```

Coverage includes:

- Rating scale anchors and monotonicity
- Per-company summary correctness (signs, anchors, trend, trailing fallback)
- Negative Watch threshold and configurability
- Input validation (missing columns, unknown ratings)
- Letter-grade mapping completeness
- Year-end carry-forward behavior
- Transition matrix row sums, absorbing-state property, square ordering
- PD: 1Y matches D-column, monotone in horizon, matrix-without-D rejected
- **Posterior PD monotonicity under shrinkage** (the bug-fix regression test)
- Outlook scoring components and threshold configurability

## Configuration

Edit `config.py` to change:

- `AS_OF_DATE`, `DEFAULT_TRAILING_YEARS` — analysis window
- `NEGATIVE_WATCH_THRESHOLD` — notches-down to flag (default 3)
- `DEFAULT_PRIOR_STRENGTH` — shrinkage weight on the published prior (default 50)
- `OUTLOOK_LOOKBACK_MONTHS`, `ELEVATED_RISK_THRESHOLD` — outlook composite
- `SEED` — RNG seed for the synthetic-data generator
- `PD_HORIZONS` — which horizons to compute (default 1Y / 3Y / 5Y)

## Limitations

- The default dataset is **synthetic**. Numbers should not be interpreted
  as real default expectations. Replacing the input CSV with real S&P,
  Moody's, or Fitch data is the highest-leverage upgrade.
- The synthetic generator produces no observed defaults; the demo
  visibly relies on the prior to produce non-zero PDs. Slide
  `prior_strength` to 0 in the app to see this fail safely.
- The 22-notch / 8-letter scale assumes S&P / Fitch convention. Moody's
  ratings would need to be remapped before ingestion.
- Annual transition matrices assume non-overlapping calendar-year
  observations. Cohort or generator-matrix methods would improve
  precision but are out of scope.

## Deployment

Live deployment via Streamlit Community Cloud. The app reads
`rating_history.csv` by default; users can upload their own CSV in the
sidebar to analyze a different portfolio.

To deploy:

1. Push this repository to GitHub (public).
2. Sign in to [streamlit.io/cloud](https://streamlit.io/cloud) with GitHub.
3. Click "New app", select this repo, branch `main`, main file `app.py`.
4. Deploy — Streamlit Cloud picks up `requirements.txt` automatically.

## License

MIT (suggested) — see `LICENSE` if added.
