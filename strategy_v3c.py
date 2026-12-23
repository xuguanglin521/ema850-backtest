"""V3 final recommended config + sensitivities.

Recommended (see results/STRATEGY_V3.md):
- Main channel: dist -5%..-2%, sharp drop, prior>=10%, excess10>=-6%
  (sector-sync selloff), confirmation entry, ATM/+10 spread 75 DTE,
  NO signal-low stop, hold 60 trading days, +200% sell half.
- Defensive deep-dip: low-vol, dist<=-10%, sharp, prior>=10%,
  excess10>=-6%, direct entry, spread 90 DTE, no stop, hold 60d.
- Sizing: 20% of equity per trade, max 2 concurrent (3 = aggressive alt).
Sensitivities: cost 10%/side, IV entry x1.2 relative, IV crush on path
(iv_path_mult 0.75), combined adverse.
"""
import numpy as np

from defensive_deep_dip import END, fetch_lists
from strategy_v3 import (LONG, START2, account_sim, add_sector_features,
                         build, load_panel, signals, stats)
from strategy_v3b import acct, excess_filt


def combined(panel, start, **kw):
    main = build(panel, signals(panel, start), filt=excess_filt,
                 exit_rule="nostop60", **kw)
    defn = build(panel, signals(panel, start, dist_lo=-9, dist_hi=-0.10,
                                lowvol_only=True),
                 filt=excess_filt, exit_rule="nostop60",
                 entry_mode="direct", dte=90, **kw)
    for t in main:
        t["channel"] = "main"
    for t in defn:
        t["channel"] = "defensive"
    return main + defn


def main():
    tickers, sector = fetch_lists()
    panel = load_panel()
    add_sector_features(panel, sector)
    yrs_long = (END - LONG).days / 365.25
    yrs2 = (END - START2).days / 365.25

    for label, kw in [
        ("base", {}),
        ("cost10%/side", dict(cost_rate=0.10)),
        ("IV entry x1.2", dict(iv_mult=1.32)),
        ("IV crush path x0.75", dict(iv_path_mult=0.75)),
        ("adverse: cost10 + crush0.75", dict(cost_rate=0.10, iv_path_mult=0.75)),
    ]:
        tl = combined(panel, LONG, **kw)
        t2 = combined(panel, START2, **kw)
        print(f"\n{label}: LONG {stats(tl)} | 2Y {stats(t2)}")
        for budget, conc in ((0.20, 2), (0.20, 3), (0.15, 3)):
            print(f"  budget{budget:.0%} conc{conc}: "
                  f"LONG {acct(panel, tl, yrs_long, budget, conc)} | "
                  f"2Y {acct(panel, t2, yrs2, budget, conc)}")

    # 2y taken trades, base config budget20 conc2
    t2 = combined(panel, START2)
    a = account_sim(panel, t2, budget_fn=lambda t: 0.20, concurrency=2)
    print(f"\n2Y taken trades (budget20% conc2): final=${a['final']:,.0f} "
          f"DD={a['maxdd']:.0%}")
    for r in sorted(a["taken"], key=lambda r: r["trade"]["entry_date"]):
        t = r["trade"]
        print(f"{t['entry_date'].date()} {t['ticker']:6s} {t['channel']:9s} "
              f"prior={t['prior']:+.0%} excess={t['excess10']:+.0%} "
              f"n={r['n']} inv=${r['invested']:,.0f} pnl=${r['pnl']:+,.0f} "
              f"({r['pnl'] / r['invested']:+.0%}) exit={t['exit_date'].date()}")
    # signal frequency
    tl = combined(panel, LONG)
    print(f"\ncombined signals long={len(tl)} over {yrs_long:.1f}y "
          f"({len(tl) / yrs_long:.0f}/yr), 2y={len(t2)}")


if __name__ == "__main__":
    main()
