"""Dual-channel account simulation at $10,000 vs $1,000.

Same signals/rules as dual_channel_sim.py. Two sizing versions at $10k:
- same-pct: main high-vol routine35/aggr50, low-vol 25/35, defensive35
- diversified: main high-vol routine15/aggr25, low-vol 10/15, defensive15
Budget pct is stored per trade in build_trades; rescale via mapping.
"""
import os

import numpy as np
import pandas as pd

from defensive_deep_dip import BASE, START, END, Panel, fetch_lists, load_data
from dual_channel_sim import IV_MULT, build_trades

# budget pct mapping: original -> diversified
# main high-vol routine .35->.15, aggr .50->.25; low-vol routine .25->.10,
# aggr .35->.15 (collides with high-vol routine .35; disambiguate by vol)
# defensive .35->.15 (channel known)
from defensive_deep_dip import VOL_THRESH


def rescale(trades, mode):
    out = []
    for t in trades:
        t = dict(t)
        if mode == "diversified":
            high = t["vol_inherent"] >= VOL_THRESH
            if t["channel"] == "defensive":
                t["budget_pct"] = 0.15
            elif high:
                t["budget_pct"] = 0.25 if t["tier"] == "aggressive" else 0.15
            else:
                t["budget_pct"] = 0.15 if t["tier"] == "aggressive" else 0.10
        out.append(t)
    return out


def account_sim(panel, trades, start_cash):
    trades = sorted(trades, key=lambda t: (t["entry_i"],
                                           0 if t["channel"] == "main" else 1,
                                           -t["prior"]))
    cash, open_pos, taken = float(start_cash), [], []
    skipped = {"budget": 0, "cash": 0}
    entry_by_day = {}
    for t in trades:
        entry_by_day.setdefault(t["entry_i"], []).append(t)
    equity_curve, cash_frac, conc = [], [], []
    start_i = min([t["entry_i"] for t in trades], default=len(panel.idx) - 1)
    for i in range(start_i, len(panel.idx)):
        for t in entry_by_day.get(i, []):
            book = cash + sum(p["cost_basis"] for p in open_pos)
            n_by_budget = int((t["budget_pct"] * book)
                              // t["cost_per_contract"])
            n_by_cash = int(cash // t["cost_per_contract"])
            n = min(n_by_budget, n_by_cash)
            if n <= 0:
                skipped["budget" if n_by_budget <= 0 else "cash"] += 1
                continue
            invested = n * t["cost_per_contract"]
            cash -= invested
            rec = {"trade": t, "n": n, "invested": invested, "proceeds": 0.0}
            open_pos.append({"trade": t, "remaining": n,
                             "cost_basis": invested, "rec": rec})
            taken.append(rec)
        still = []
        for p in open_pos:
            t, daily = p["trade"], dict(p["trade"]["daily"])
            cr = t["cost_rate"]
            if t["sell_half_i"] == i and p["remaining"] >= 2:
                sell_n = p["remaining"] // 2
                amt = sell_n * daily[i] * (1 - cr)
                cash += amt
                p["rec"]["proceeds"] += amt
                p["cost_basis"] *= (p["remaining"] - sell_n) / p["remaining"]
                p["remaining"] -= sell_n
            if t["exit_i"] == i:
                amt = p["remaining"] * daily[i] * (1 - cr)
                cash += amt
                p["rec"]["proceeds"] += amt
                p["remaining"] = 0
            if p["remaining"] > 0:
                still.append(p)
        open_pos = still
        eq = cash
        for p in open_pos:
            daily = dict(p["trade"]["daily"])
            v = daily.get(i)
            if v is None:
                past = [vv for ii, vv in p["trade"]["daily"] if ii <= i]
                v = past[-1] if past else p["trade"]["cost_per_contract"]
            eq += p["remaining"] * v
        equity_curve.append((panel.idx[i], eq))
        cash_frac.append(cash / eq if eq > 0 else 1.0)
        conc.append(len(open_pos))
    eqs = np.array([float(start_cash)] + [e for _, e in equity_curve])
    peak = np.maximum.accumulate(eqs)
    for rec in taken:
        rec["pnl"] = rec["proceeds"] - rec["invested"]
    return {"final": float(eqs[-1]), "maxdd": float((eqs / peak - 1).min()),
            "taken": taken, "skipped": skipped,
            "avg_cash_frac": float(np.mean(cash_frac)),
            "med_cash_frac": float(np.median(cash_frac)),
            "max_conc": int(max(conc)) if conc else 0,
            "avg_conc": float(np.mean(conc)) if conc else 0.0,
            "min_eq": float(eqs.min())}


def report(label, panel, trades, start_cash):
    acct = account_sim(panel, trades, start_cash)
    taken = acct["taken"]
    print(f"\n=== {label} (start ${start_cash:,}) ===")
    print(f"candidates={len(trades)} FINAL=${acct['final']:,.2f} "
          f"ret={acct['final']/start_cash-1:+.1%} maxDD={acct['maxdd']:.1%} "
          f"min_eq=${acct['min_eq']:,.0f} taken={len(taken)} "
          f"skip={acct['skipped']} coverage={len(taken)/len(trades):.0%}")
    print(f"max_concurrent={acct['max_conc']} avg_concurrent={acct['avg_conc']:.1f} "
          f"avg_cash_frac={acct['avg_cash_frac']:.0%} "
          f"median_cash_frac={acct['med_cash_frac']:.0%}")
    for ch in ("main", "defensive"):
        sub = [r for r in taken if r["trade"]["channel"] == ch]
        if sub:
            pnls = np.array([r["pnl"] for r in sub])
            rets = np.array([r["pnl"] / r["invested"] for r in sub])
            print(f" {ch}: n={len(sub)} win={(pnls>0).mean():.0%} "
                  f"avg_pnl=${pnls.mean():+,.0f} avg_ret={rets.mean():+.1%} "
                  f"total_pnl=${pnls.sum():+,.0f}")
    if taken:
        pnls = np.array([r["pnl"] for r in taken])
        print(f" ALL: win={(pnls>0).mean():.0%} avg_pnl=${pnls.mean():+,.0f} "
              f"median_pnl=${np.median(pnls):+,.0f}")
    return acct


def main():
    tickers, sector = fetch_lists()
    cache = os.path.join(BASE, "panel_cache.npz")
    z = np.load(cache, allow_pickle=False)
    cols = [str(c) for c in z["cols"]]
    idx = pd.to_datetime([str(d) for d in z["idx"]])
    data = {t: pd.DataFrame({"open": z["open"][:, k], "high": z["high"][:, k],
                             "low": z["low"][:, k], "close": z["close"][:, k]},
                            index=idx)
            for k, t in enumerate(cols)}
    spy = data.pop("SPY", None)
    panel = Panel(data)
    print(f"panel {panel.close.shape} {panel.idx[0].date()}..{panel.idx[-1].date()}")
    if spy is not None:
        s = spy["close"].dropna()
        a = s[s.index <= START].iloc[-1]
        b = s[s.index <= END].iloc[-1]
        print(f"SPY {START.date()}..{END.date()}: {b/a-1:+.1%}")

    trades, stats = build_trades(panel, sector)
    print(f"stats={stats} candidates={len(trades)}")
    # single-contract cost distribution of candidates
    costs = np.array([t["cost_per_contract"] for t in trades])
    print(f"single-contract cost: median=${np.median(costs):,.0f} "
          f"p75=${np.percentile(costs,75):,.0f} max=${costs.max():,.0f}")

    report("1K same-pct (replicate)", panel, trades, 1000)
    acct_same = report("10K same-pct", panel, trades, 10000)
    acct_div = report("10K diversified", panel,
                      rescale(trades, "diversified"), 10000)

    for label, acct in [("10K same-pct", acct_same),
                        ("10K diversified", acct_div)]:
        print(f"\n--- {label} taken trades ---")
        for r in sorted(acct["taken"], key=lambda r: r["trade"]["entry_date"]):
            t = r["trade"]
            print(f"{t['entry_date'].date()} {t['ticker']:6s} {t['channel']:9s} "
                  f"{t['tier']:10s} vol={t['vol_inherent']:.0%} "
                  f"dist={t['dist']:+.1%} prior={t['prior']:+.1%} "
                  f"n={r['n']} invested=${r['invested']:,.0f} "
                  f"pnl=${r['pnl']:+,.0f} ({r['pnl']/r['invested']:+.0%}) "
                  f"exit={t['exit_date'].date()}"
                  f"{' STOP' if t['stopped'] else ''}"
                  f"{' OPEN' if t['open_ended'] else ''}")

    for label, kw in [("IV x0.8", dict(iv_mult=IV_MULT * 0.8)),
                      ("IV x1.2", dict(iv_mult=IV_MULT * 1.2)),
                      ("cost doubled", dict(cost_rate=0.10))]:
        tr, _ = build_trades(panel, sector, **kw)
        report(f"10K same-pct sens {label}", panel, tr, 10000)
        report(f"10K diversified sens {label}", panel,
               rescale(tr, "diversified"), 10000)


if __name__ == "__main__":
    main()
