"""Universe comparison: index constituents vs market-cap thresholds.

Groups (market cap = CURRENT cap from Yahoo screener, 2026-12-22):
  A  S&P500 + Nasdaq100 union (518)
  B  US-listed (ex-OTC) market cap > $20B
  C  US-listed (ex-OTC) market cap > $50B
  D  A + non-constituents with market cap > $50B

WARNING -- look-ahead / survivorship bias: B/C/D membership uses today's
market cap applied to 2019-2026 history. Stocks that shrank, were delisted,
or blew up are missing; stocks that grew into the threshold are included for
years when they were small. This biases B/C/D results UPWARD vs a true
point-in-time universe. A has the milder version (today's constituents).

Strategy params = live rules approved 2026-12-22: band -5%..-2%,
sharp 10d<=-8% or 20d<=-12%, prior dist 10 trading days ago >= +10%,
confirmation entry (close above signal-day high within 5 days).

Usage: python universe_compare.py [--union-cache pkl] [--extra-cache pkl]
Needs marketcap_universe.csv (symbol, marketCap) -- see README.
Writes results/universe_compare.csv and prints IS/OOS stats per group.
"""
import argparse
import pathlib
import pandas as pd
from strategy import Panel, universe

BASE = pathlib.Path(__file__).parent
IS_END = pd.Timestamp("2023-12-31")
OOS_START = pd.Timestamp("2024-01-01")
PARAMS = dict(band=(-0.05, -0.02), sharp=(-0.08, -0.12), prior=0.10, lookback=10)


def frames(data, tickers):
    tickers = [t for t in tickers if t in data.columns.get_level_values(0)]
    close = pd.DataFrame({t: data[t]["Close"] for t in tickers}).dropna(how="all")
    idx = close.index
    open_ = pd.DataFrame({t: data[t]["Open"] for t in tickers}).reindex(idx)
    high = pd.DataFrame({t: data[t]["High"] for t in tickers}).reindex(idx)
    return close, open_, high


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--union-cache", default=str(BASE / "data_cache.pkl"))
    ap.add_argument("--extra-cache", default=str(BASE / "extra_panel.pkl"))
    args = ap.parse_args()

    union = universe()
    mc = pd.read_csv(BASE / "marketcap_universe.csv")
    cap = dict(zip(mc.symbol, mc.marketCap))
    extra = sorted(set(mc[mc.marketCap > 20e9].symbol) - set(union))

    frames_all = {}
    for cache, tickers in ((args.union_cache, union), (args.extra_cache, extra)):
        c, o, h = frames(pd.read_pickle(cache), tickers)
        frames_all.update({t: (c[t], o[t], h[t]) for t in c.columns})
    all_t = sorted(frames_all)
    close = pd.DataFrame({t: frames_all[t][0] for t in all_t})
    open_ = pd.DataFrame({t: frames_all[t][1] for t in all_t})
    high = pd.DataFrame({t: frames_all[t][2] for t in all_t})
    # usable = at least 850 closes before signal era ends (EMA850 exists)
    usable = [t for t in all_t if close[t].notna().sum() >= 850]
    print(f"tickers with data {len(all_t)}, usable(>=850 bars) {len(usable)}")

    groups = {
        "A_union518": [t for t in union if t in usable],
        "B_cap>20B": [t for t in usable if cap.get(t, 0) > 20e9],
        "C_cap>50B": [t for t in usable if cap.get(t, 0) > 50e9],
        "D_union+nonconst>50B": sorted(set(
            [t for t in union if t in usable]
            + [t for t in extra if t in usable and cap.get(t, 0) > 50e9])),
        "Dextra_only": [t for t in extra if t in usable and cap.get(t, 0) > 50e9],
        "Bextra_only": [t for t in extra if t in usable],
    }
    rows = []
    for name, tickers in groups.items():
        panel = Panel(close[tickers], open_[tickers], high[tickers])
        sig = panel.signals(**PARAMS)
        for label, kw in (("IS_2019-2023", dict(date_to=IS_END)),
                          ("OOS_2024-2026", dict(date_from=OOS_START)),
                          ("ALL", {})):
            s = panel.stats(sig, confirm=True, **kw)
            years = {"IS_2019-2023": 5, "OOS_2024-2026": 3, "ALL": 8}[label]
            row = {"group": name, "tickers": len(tickers), "period": label,
                   "signals_per_year": round(s.get("n", 0) / years, 1)}
            row.update(s)
            rows.append(row)
            print(name, len(tickers), label, {k: (round(v, 4) if isinstance(v, float) else v)
                                              for k, v in s.items()})
    out = pd.DataFrame(rows)
    (BASE / "results").mkdir(exist_ok=True)
    out.to_csv(BASE / "results" / "universe_compare.csv", index=False)
    print("-> results/universe_compare.csv")


if __name__ == "__main__":
    main()
