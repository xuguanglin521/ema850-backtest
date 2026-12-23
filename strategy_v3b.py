"""V3 round 2: account-level sizing/concurrency + combined channels.

Round 1 finding: removing signal-low stop (hold 60d) lifts per-trade
expectancy dramatically (main prior>=10: mean +18.6% -> +39.1%, median
-17.9% -> +94.2%), excess-drop filter (stock fell no more than 6pp more
than sector median over 10d = sector-sync selloff / wrongly sold) lifts
further. But $1,000 account sims on long sample still die: 35-50% budgets
+ unlimited concurrency in signal clusters + contract granularity ->
death spiral (account shrinks below one contract).

Round 2: smaller budgets, concurrency caps, combined main+defensive
(both excess-filtered), direct vs confirm entry, nostop45 vs nostop60,
bootstrap geometric growth at fractional sizing.
"""
import numpy as np
import pandas as pd

from defensive_deep_dip import END, fetch_lists
from strategy_v3 import (LONG, START2, account_sim, add_sector_features,
                         build, load_panel, signals, stats)

rng = np.random.default_rng(42)


def excess_filt(p, i, j):
    return np.isfinite(p.excess10[i, j]) and p.excess10[i, j] >= -0.06


def acct(panel, trades, years, budget, conc=None):
    a = account_sim(panel, trades, budget_fn=lambda t: budget, concurrency=conc)
    ann = (a["final"] / 1000) ** (1 / years) - 1 if a["final"] > 0 else -1
    return (f"$1000->{a['final']:,.0f} ann={ann:+.1%} DD={a['maxdd']:.0%} "
            f"taken={len(a['taken'])} skip={a['skipped']}")


def bootstrap(rets, f, n_trades=20, paths=4000):
    """Sequential independent trades, fraction f of equity each."""
    idx = rng.integers(0, len(rets), size=(paths, n_trades))
    growth = np.prod(1 + f * rets[idx], axis=1)
    return (f"f={f:.0%} x{n_trades}trades: median x{np.median(growth):.2f} "
            f"P(double)={(growth >= 2).mean():.0%} P(<0.5)={(growth < 0.5).mean():.0%} "
            f"P(<0.2)={(growth < 0.2).mean():.0%}")


def main():
    tickers, sector = fetch_lists()
    panel = load_panel()
    add_sector_features(panel, sector)
    yrs_long = (END - LONG).days / 365.25
    yrs2 = (END - START2).days / 365.25

    sig_long = signals(panel, LONG)
    sig_2y = signals(panel, START2)
    def_long = signals(panel, LONG, dist_lo=-9, dist_hi=-0.10, lowvol_only=True)
    def_2y = signals(panel, START2, dist_lo=-9, dist_hi=-0.10, lowvol_only=True)

    sets = {}
    for label, sl, s2, kw in [
        ("main excess confirm nostop60", sig_long, sig_2y,
         dict(filt=excess_filt, exit_rule="nostop60")),
        ("main excess direct nostop60", sig_long, sig_2y,
         dict(filt=excess_filt, exit_rule="nostop60", entry_mode="direct")),
        ("main excess confirm nostop45", sig_long, sig_2y,
         dict(filt=excess_filt, exit_rule="nostop45")),
        ("main nofilt confirm nostop60", sig_long, sig_2y,
         dict(exit_rule="nostop60")),
    ]:
        tl, t2 = build(panel, sl, **kw), build(panel, s2, **kw)
        sets[label] = (tl, t2)
        print(f"\n{label}: LONG {stats(tl)} | 2Y {stats(t2)}")
        for budget in (0.15, 0.20, 0.25, 0.35):
            for conc in (2, 3, None):
                print(f"  budget{budget:.0%} conc{conc}: LONG {acct(panel, tl, yrs_long, budget, conc)}"
                      f" | 2Y {acct(panel, t2, yrs2, budget, conc)}")

    # combined main + defensive, both excess-filtered
    for entry in ("confirm", "direct"):
        ml = build(panel, sig_long, filt=excess_filt, exit_rule="nostop60",
                   entry_mode=entry)
        m2 = build(panel, sig_2y, filt=excess_filt, exit_rule="nostop60",
                   entry_mode=entry)
        dl = build(panel, def_long, filt=excess_filt, exit_rule="nostop60",
                   entry_mode="direct", dte=90)
        d2 = build(panel, def_2y, filt=excess_filt, exit_rule="nostop60",
                   entry_mode="direct", dte=90)
        for t in dl + d2:
            t["channel"] = "defensive"
        tl, t2 = ml + dl, m2 + d2
        print(f"\nCOMBINED main({entry})+defensive excess nostop60: "
              f"LONG {stats(tl)} | 2Y {stats(t2)}")
        for budget in (0.15, 0.20, 0.25, 0.35):
            for conc in (2, 3):
                print(f"  budget{budget:.0%} conc{conc}: LONG {acct(panel, tl, yrs_long, budget, conc)}"
                      f" | 2Y {acct(panel, t2, yrs2, budget, conc)}")

    # prior>=15 excess combined
    sl15 = signals(panel, LONG, prior_min=0.15)
    s215 = signals(panel, START2, prior_min=0.15)
    ml = build(panel, sl15, filt=excess_filt, exit_rule="nostop60")
    m2 = build(panel, s215, filt=excess_filt, exit_rule="nostop60")
    print(f"\nprior>=15 excess confirm nostop60: LONG {stats(ml)} | 2Y {stats(m2)}")
    for budget in (0.20, 0.25, 0.35, 0.50):
        for conc in (2, 3):
            print(f"  budget{budget:.0%} conc{conc}: LONG {acct(panel, ml, yrs_long, budget, conc)}"
                  f" | 2Y {acct(panel, m2, yrs2, budget, conc)}")

    # bootstrap on per-trade returns (long sample)
    print("\n== bootstrap geometric growth (long-sample per-trade rets) ==")
    for label in ("main excess confirm nostop60", "main nofilt confirm nostop60"):
        rets = np.array([t["ret"] for t in sets[label][0]])
        print(label, f"mean={rets.mean():+.1%} geo/trade@f=1: "
              f"{np.exp(np.mean(np.log1p(np.clip(rets, -0.999, None)))) - 1:+.1%}")
        for f in (0.15, 0.25, 0.35, 0.50):
            print(" ", bootstrap(rets, f))
    # defensive excess long
    dl = build(panel, def_long, filt=excess_filt, exit_rule="nostop60",
               entry_mode="direct", dte=90)
    rets = np.array([t["ret"] for t in dl])
    print("defensive excess nostop60", f"n={len(rets)} mean={rets.mean():+.1%}")
    for f in (0.15, 0.25, 0.35):
        print(" ", bootstrap(rets, f))

    # year-by-year per-trade mean, main excess confirm nostop60
    print("\n== year breakdown main excess confirm nostop60 (long) ==")
    tl = sets["main excess confirm nostop60"][0]
    by_year = {}
    for t in tl:
        by_year.setdefault(t["entry_date"].year, []).append(t["ret"])
    for y in sorted(by_year):
        r = np.array(by_year[y])
        print(f"{y}: n={len(r):3d} mean={r.mean():+.1%} med={np.median(r):+.1%} win={(r > 0).mean():.0%}")


if __name__ == "__main__":
    main()
