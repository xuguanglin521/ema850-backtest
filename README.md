# EMA850 Sharp-Drop Backtest

Backtest + parameter optimization for the EMA850 sharp-drop strategy:
S&P 500 + Nasdaq-100 stocks that fall sharply (10d ≥8% or 20d ≥12%) to
2–5% below their daily EMA850 after being well above it, entered after
stabilization/confirmation, traded as ATM calls / call spreads.

Methodology: self-calculated EMA850 on **split-adjusted** (not
dividend-adjusted) daily closes, long warm-up from 2010. Forward returns
are price returns. Signals from 2019, 20-day per-ticker cooldown,
next-open entry.

## Run

```bash
pip install -r requirements.txt
python optimize.py            # downloads data via yfinance, runs 288-combo grid
python optimize.py --cache data_cache.pkl   # reuse cached panel
```

Outputs `results/grid.csv`; see `results/REPORT.md` for the 2026-12-22 run
(in-sample 2019-2023, out-of-sample 2024-2026).

## Files

- `strategy.py` — data loading, indicators, signal extraction, stats
- `optimize.py` — parameter grid + walk-forward split
- `sp500_constituents.csv`, `nasdaq100_constituents.csv` — universe snapshot
- `results/` — grid output and report

## GitHub Actions (manual trigger)

The workflow file could not be pushed via API (workflows permission).
Add it manually: repo → Actions → New workflow → set up a workflow yourself,
paste the following as `.github/workflows/backtest.yml`:

```yaml
name: EMA850 backtest
on:
  workflow_dispatch:
permissions:
  contents: write
jobs:
  backtest:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: "3.12"
      - run: pip install -r requirements.txt
      - run: python optimize.py
      - name: Commit results
        run: |
          git config user.name "backtest-bot"
          git config user.email "backtest-bot@users.noreply.github.com"
          git add results/grid.csv
          git commit -m "Backtest grid $(date -u +%F)" || echo "No changes"
          git push
```

Caveats: survivorship bias (current constituents), options spreads/IV not
modeled, out-of-sample window is a bull market. Research only, not advice.
