"""V3 parameter challenge: prior window + excess10 filter (2026-12-23).

Guanglin questioned two V3 parameters:
1. prior window too strict: idea is long-term uptrend stock that fell
   hard over the past month / a period to EMA850. V3 requires dist
   >=+10% exactly 10 trading days before signal day; slow declines
   (e.g. GL -9% in a month) decay out of the window.
2. excess10 >= -6pp (stock 10d return minus GICS sector median 10d
   return) feels unreasonable: sector too broad (semi equipment
   export-control selloff is sub-industry sync, Info Tech median
   doesn't fall), threshold/window maybe wrong.

Method: long sample 2019-2026 for selection, last 2y validation.
Sequential variant testing, main channel first (spread ATM/+10%,
75 DTE, confirm entry, no stop hold 60d, +200% sell half -- V3 ops),
then combined with defensive channel for finalists.
Account: $1,000, 20% budget, concurrency 2 (V3 sizing).

Sections:
 A. prior definition variants (excess10>=-6 fixed, sharp fixed)
    + incremental added-signal quality vs V3
 B. drop-window variants (month-scale declines) x prior variants
    + long-uptrend confirmations (EMA850 slope, above EMA200)
 C. excess variants (threshold/window/sector vs sub-industry/SPY/none)
    + excess bucket analysis + sub-industry-sync-but-sector-fail subset
 D. finalists combined with defensive channel + account sims
"""
import os

import numpy as np
import pandas as pd

from defensive_deep_dip import BASE, END, VOL_THRESH, fetch_lists
from strategy_v3 import (LONG, START2, account_sim, add_sector_features,
                         build as _build_uncached, confirmed_entry,
                         load_panel, make_trade, stats)

_TRADE_CACHE = {}


def build(panel, sigs, entry_mode="confirm", filt=None, dte=75, **kw):
    trades = []
    for i, j in sigs:
        if filt and not filt(panel, i, j):
            continue
        key = (i, j, entry_mode, dte)
        if key not in _TRADE_CACHE:
            if entry_mode == "confirm":
                ei = confirmed_entry(panel, i, j)
            else:
                ei = i + 1
            _TRADE_CACHE[key] = (None if ei is None else
                                 make_trade(panel, i, j, ei, dte=dte, **kw))
        t = _TRADE_CACHE[key]
        if t:
            trades.append(t)
    return trades

YRS_LONG = (END - LONG).days / 365.25
YRS2 = (END - START2).days / 365.25


def add_features(panel):
    close = pd.DataFrame(panel.close, index=panel.idx, columns=panel.cols)
    dist = pd.DataFrame(panel.dist, index=panel.idx, columns=panel.cols)
    ema850 = close / (1 + dist)
    ema200 = close.ewm(span=200, adjust=False, min_periods=200).mean()
    panel.dist_lag = {k: dist.shift(k).values for k in (10, 20, 40, 60)}
    # max dist over past N trading days ending yesterday (excl. signal day)
    panel.dist_max = {k: dist.shift(1).rolling(k).max().values
                      for k in (20, 40, 60, 90)}
    panel.ret = {k: (close / close.shift(k) - 1).values
                 for k in (10, 20, 40, 60)}
    panel.ema850_slope60 = (ema850 / ema850.shift(60) - 1).values
    panel.ema850_slope120 = (ema850 / ema850.shift(120) - 1).values
    panel.dist200_lag = {k: (close / ema200 - 1).shift(k).values
                         for k in (10, 20, 40)}
    # fraction of past 120d above EMA200 (ending 10d ago)
    above200 = (close > ema200).astype(float)
    panel.above200_frac = above200.shift(10).rolling(120).mean().values
    panel.ret250 = (close / close.shift(250) - 1).values
    return panel


def load_groups(panel):
    """Sector (GICS) + sub-industry (GICS sub-industry; ICB subsector
    for Nasdaq-100-only names)."""
    sp = pd.read_csv(os.path.join(BASE, "sp500_constituents.csv"))
    ndx = pd.read_csv(os.path.join(BASE, "nasdaq100_constituents.csv"))
    sector, sub = {}, {}
    for _, r in sp.iterrows():
        t = str(r["Symbol"]).replace(".", "-")
        sector[t] = r["GICS Sector"]
        sub[t] = r["GICS Sub-Industry"]
    for _, r in ndx.iterrows():
        t = str(r["Ticker"]).replace(".", "-")
        if t not in sub:
            sub[t] = "ICB:" + str(r["ICB Subsector[2]"])
            sector.setdefault(t, "NDX-only")
    return sector, sub


def group_median(panel, ret_mat, group_of, min_members=5):
    """Median return of group peers per day (incl. self, as V3 sector)."""
    ret = pd.DataFrame(ret_mat, index=panel.idx, columns=panel.cols)
    out = np.full_like(ret_mat, np.nan, dtype=float)
    groups = {}
    for t in panel.cols:
        groups.setdefault(group_of.get(t, "NA"), []).append(t)
    for g, members in groups.items():
        if len(members) < min_members:
            continue
        med = ret[members].median(axis=1).values
        for t in members:
            out[:, panel.cols.index(t)] = med
    return out


def add_excess_features(panel, sector, sub):
    for w in (10, 20):
        sec_med = group_median(panel, panel.ret[w], sector)
        sub_med = group_median(panel, panel.ret[w], sub)
        # hybrid: sub-industry if available (>=5 members) else sector
        hyb_med = np.where(np.isfinite(sub_med), sub_med, sec_med)
        setattr(panel, f"excess_sec{w}", panel.ret[w] - sec_med)
        setattr(panel, f"excess_sub{w}", panel.ret[w] - sub_med)
        setattr(panel, f"excess_hyb{w}", panel.ret[w] - hyb_med)
        setattr(panel, f"sec_ret{w}", sec_med)
        setattr(panel, f"sub_ret{w}", sub_med)
    if hasattr(panel, "spy_ret10"):
        panel.excess_spy10 = panel.ret[10] - panel.spy_ret10[:, None]
    # coverage
    n_sub = np.isfinite(panel.excess_sub10).mean()
    print(f"sub-industry excess coverage (share of panel cells): {n_sub:.0%}")
    return panel


def sig_mask(panel, start, prior_cond, drop_cond=None, dist_lo=-0.05,
             dist_hi=-0.02, lowvol_only=False):
    in_win = np.asarray((panel.idx >= start) & (panel.idx <= END))
    if drop_cond is None:
        drop_cond = (panel.ret[10] <= -0.08) | (panel.ret[20] <= -0.12)
    mask = ((panel.dist >= dist_lo) & (panel.dist <= dist_hi)
            & drop_cond & prior_cond)
    if lowvol_only:
        mask &= panel.vol_inherent < VOL_THRESH
    mask = np.array(mask, dtype=bool)
    mask[~in_win] = False
    return panel.extract(mask)


def acct(panel, trades, years):
    a = account_sim(panel, trades, budget_fn=lambda t: 0.20, concurrency=2)
    ann = (a["final"] / 1000) ** (1 / years) - 1 if a["final"] > 0 else -1
    return (f"${a['final']:,.0f} ann={ann:+.0%} DD={a['maxdd']:.0%} "
            f"taken={len(a['taken'])}")


def run_variant(panel, name, prior_cond, filt, drop_cond=None,
                dist_lo=-0.05, dist_hi=-0.02, lowvol_only=False,
                entry_mode="confirm", dte=75, show_acct=True):
    out = {}
    line = f"{name:44s}"
    for label, start, yrs in (("LONG", LONG, YRS_LONG), ("2Y", START2, YRS2)):
        sigs = sig_mask(panel, start, prior_cond, drop_cond,
                        dist_lo, dist_hi, lowvol_only)
        trades = build(panel, sigs, filt=filt, entry_mode=entry_mode,
                       dte=dte, exit_rule="nostop60")
        out[label] = (sigs, trades)
        line += f" | {label} raw={len(sigs):3d} {stats(trades)}"
        if show_acct:
            line += f" acct {acct(panel, trades, yrs)}"
    print(line)
    return out


def excess_filt(mat_name, thr):
    def f(p, i, j):
        v = getattr(p, mat_name)[i, j]
        return np.isfinite(v) and v >= thr
    return f


def main():
    tickers, sector0 = fetch_lists()
    panel = load_panel()
    add_sector_features(panel, sector0)  # V3 sector_ret10/excess10 for replication
    panel = add_features(panel)
    _, sub = load_groups(panel)
    sector = {t: sector0.get(t, "NDX-only") for t in panel.cols}
    panel = add_excess_features(panel, sector, sub)
    print(f"panel {panel.close.shape} {panel.idx[0].date()}..{panel.idx[-1].date()}")

    # sanity: excess_sec10 should match V3 excess10 where sector known
    both = np.isfinite(panel.excess_sec10) & np.isfinite(panel.excess10)
    print(f"excess_sec10 vs V3 excess10 max diff: "
          f"{np.nanmax(np.abs(panel.excess_sec10[both] - panel.excess10[both])):.2e}")

    F_EX6 = excess_filt("excess_sec10", -0.06)
    P_V3 = panel.dist_lag[10] >= 0.10

    print("\n== A. prior definition (sharp fixed, excess_sec10>=-6) ==")
    prior_variants = [
        ("A0 V3 lag10>=10%", P_V3),
        ("A1 lag20>=10%", panel.dist_lag[20] >= 0.10),
        ("A2 lag40>=10%", panel.dist_lag[40] >= 0.10),
        ("A3 lag60>=10%", panel.dist_lag[60] >= 0.10),
        ("A4 lag20>=15%", panel.dist_lag[20] >= 0.15),
        ("A5 lag40>=15%", panel.dist_lag[40] >= 0.15),
        ("A6 lag60>=15%", panel.dist_lag[60] >= 0.15),
        ("A7 maxdist20>=15%", panel.dist_max[20] >= 0.15),
        ("A8 maxdist40>=15%", panel.dist_max[40] >= 0.15),
        ("A9 maxdist60>=15%", panel.dist_max[60] >= 0.15),
        ("A10 maxdist60>=10%", panel.dist_max[60] >= 0.10),
        ("A11 maxdist90>=15%", panel.dist_max[90] >= 0.15),
        ("A12 lag10>=10% OR lag40>=10%",
         (panel.dist_lag[10] >= 0.10) | (panel.dist_lag[40] >= 0.10)),
        ("A13 no prior", np.ones_like(panel.dist, dtype=bool)),
        ("A14 lag10>=5%", panel.dist_lag[10] >= 0.05),
    ]
    resA = {}
    for name, pc in prior_variants:
        resA[name] = run_variant(panel, name, pc, F_EX6)

    print("\n-- A incremental: trades added vs V3 (long sample) --")
    v3_keys = {(t["sig_i"], t["ticker"]) for t in resA["A0 V3 lag10>=10%"]["LONG"][1]}
    for name, _ in prior_variants[1:]:
        trades = resA[name]["LONG"][1]
        added = [t for t in trades if (t["sig_i"], t["ticker"]) not in v3_keys]
        kept = [t for t in trades if (t["sig_i"], t["ticker"]) in v3_keys]
        print(f"{name:44s} added {stats(added)} | kept {stats(kept)}")

    print("\n== B. drop window x prior (excess_sec10>=-6) ==")
    drops = [
        ("D0 sharp ret10<=-8|ret20<=-12",
         (panel.ret[10] <= -0.08) | (panel.ret[20] <= -0.12)),
        ("D1 ret20<=-8|ret40<=-12",
         (panel.ret[20] <= -0.08) | (panel.ret[40] <= -0.12)),
        ("D2 ret20<=-10|ret40<=-15",
         (panel.ret[20] <= -0.10) | (panel.ret[40] <= -0.15)),
        ("D3 ret40<=-12|ret60<=-15",
         (panel.ret[40] <= -0.12) | (panel.ret[60] <= -0.15)),
        ("D4 ret20<=-8 only", panel.ret[20] <= -0.08),
        ("D5 sharp OR ret40<=-15",
         (panel.ret[10] <= -0.08) | (panel.ret[20] <= -0.12)
         | (panel.ret[40] <= -0.15)),
        ("D6 no drop cond", np.ones_like(panel.dist, dtype=bool)),
    ]
    for pname, pc in [("lag10>=10%", P_V3),
                      ("lag40>=10%", panel.dist_lag[40] >= 0.10),
                      ("maxdist60>=15%", panel.dist_max[60] >= 0.15)]:
        print(f"-- prior {pname} --")
        for dname, dc in drops:
            run_variant(panel, f"{pname} + {dname}", pc, F_EX6, drop_cond=dc)

    print("\n== B2. long-uptrend confirmation (sharp, excess>=-6) ==")
    up_variants = [
        ("U0 max60>=15% + EMA850slope60>0",
         (panel.dist_max[60] >= 0.15) & (panel.ema850_slope60 > 0)),
        ("U1 max60>=15% + EMA850slope120>0",
         (panel.dist_max[60] >= 0.15) & (panel.ema850_slope120 > 0)),
        ("U2 lag40>=10% + aboveEMA200lag40",
         (panel.dist_lag[40] >= 0.10) & (panel.dist200_lag[40] > 0)),
        ("U3 max60>=15% + above200frac>=70%",
         (panel.dist_max[60] >= 0.15) & (panel.above200_frac >= 0.70)),
        ("U4 EMA850slope60>0 only (no prior dist)",
         panel.ema850_slope60 > 0),
        ("U5 slope60>0 + above200frac>=70%",
         (panel.ema850_slope60 > 0) & (panel.above200_frac >= 0.70)),
        ("U6 lag10>=10% + slope60>0",
         P_V3 & (panel.ema850_slope60 > 0)),
    ]
    for name, pc in up_variants:
        run_variant(panel, name, pc, F_EX6)
    # uptrend + month drop
    run_variant(panel, "U7 max60>=15%+slope60>0 + D1 month drop",
                (panel.dist_max[60] >= 0.15) & (panel.ema850_slope60 > 0),
                F_EX6, drop_cond=drops[1][1])
    run_variant(panel, "U8 lag40>=10% + D1 month drop",
                panel.dist_lag[40] >= 0.10, F_EX6, drop_cond=drops[1][1])

    print("\n== C. excess variants (V3 prior lag10>=10%, sharp) ==")
    def or_filt(f1, f2):
        return lambda p, i, j: f1(p, i, j) or f2(p, i, j)
    excess_variants = [
        ("C0 none", None),
        ("C1 V3 sector10>=-6", F_EX6),
        ("C2 sector10>=-10", excess_filt("excess_sec10", -0.10)),
        ("C3 sector10>=-15", excess_filt("excess_sec10", -0.15)),
        ("C4 sector20>=-6", excess_filt("excess_sec20", -0.06)),
        ("C5 sector20>=-10", excess_filt("excess_sec20", -0.10)),
        ("C6 sub10>=-6 (fallback fail)", excess_filt("excess_sub10", -0.06)),
        ("C7 hybrid sub/sec10>=-6", excess_filt("excess_hyb10", -0.06)),
        ("C8 hybrid sub/sec10>=-10", excess_filt("excess_hyb10", -0.10)),
        ("C9 sector10>=-6 OR sub10>=-6",
         or_filt(F_EX6, excess_filt("excess_sub10", -0.06))),
        ("C10 sector10>=-10 OR sub10>=-6",
         or_filt(excess_filt("excess_sec10", -0.10),
                 excess_filt("excess_sub10", -0.06))),
        ("C11 SPY10>=-6", excess_filt("excess_spy10", -0.06)),
        ("C12 SPY10>=-10", excess_filt("excess_spy10", -0.10)),
        ("C13 hybrid20>=-10", excess_filt("excess_hyb20", -0.10)),
        ("C14 sector10>=-6 OR hybrid20>=-10",
         or_filt(F_EX6, excess_filt("excess_hyb20", -0.10))),
    ]
    resC = {}
    for name, f in excess_variants:
        resC[name] = run_variant(panel, name, P_V3, f)

    print("\n-- C buckets: per-trade ret by excess_sec10 (V3 prior, no filt) --")
    all_trades = resC["C0 none"]["LONG"][1]
    for lo, hi in ((-9, -0.15), (-0.15, -0.10), (-0.10, -0.06),
                   (-0.06, 0.0), (0.0, 9)):
        sub_tr = [t for t in all_trades
                  if lo <= panel.excess_sec10[t["sig_i"],
                                              panel.cols.index(t["ticker"])] < hi]
        print(f"excess_sec10 [{lo:+.0%},{hi:+.0%}): {stats(sub_tr)}")
    print("-- buckets by excess_hyb10 --")
    for lo, hi in ((-9, -0.15), (-0.15, -0.10), (-0.10, -0.06),
                   (-0.06, 0.0), (0.0, 9)):
        sub_tr = [t for t in all_trades
                  if np.isfinite(panel.excess_hyb10[t["sig_i"], panel.cols.index(t["ticker"])])
                  and lo <= panel.excess_hyb10[t["sig_i"],
                                               panel.cols.index(t["ticker"])] < hi]
        print(f"excess_hyb10 [{lo:+.0%},{hi:+.0%}): {stats(sub_tr)}")

    print("\n-- C subset: sector-fail (<-6) but sub-industry-sync (>=-6) --")
    subset = [t for t in all_trades
              if panel.excess_sec10[t["sig_i"], panel.cols.index(t["ticker"])] < -0.06
              and np.isfinite(panel.excess_sub10[t["sig_i"], panel.cols.index(t["ticker"])])
              and panel.excess_sub10[t["sig_i"], panel.cols.index(t["ticker"])] >= -0.06]
    print(f"sector-fail & sub-sync: {stats(subset)}")
    for t in sorted(subset, key=lambda x: x["entry_date"]):
        j = panel.cols.index(t["ticker"])
        print(f"  {t['entry_date'].date()} {t['ticker']:6s} "
              f"{sub.get(t['ticker'],''):38s} sec_ex={panel.excess_sec10[t['sig_i'],j]:+.1%} "
              f"sub_ex={panel.excess_sub10[t['sig_i'],j]:+.1%} ret={t['ret']:+.0%}")
    subset2 = [t for t in all_trades
               if panel.excess_sec10[t["sig_i"], panel.cols.index(t["ticker"])] < -0.06
               and not (np.isfinite(panel.excess_sub10[t["sig_i"], panel.cols.index(t["ticker"])])
                        and panel.excess_sub10[t["sig_i"], panel.cols.index(t["ticker"])] >= -0.06)]
    print(f"sector-fail & sub-fail/NA: {stats(subset2)}")

    print("\n== D. finalists combined main+defensive ==")
    # filled in after seeing A-C; placeholder combos evaluated here:
    combos = [
        ("V3 baseline", P_V3, F_EX6, None),
    ]
    for name, pc, f, dc in combos:
        for label, start, yrs in (("LONG", LONG, YRS_LONG), ("2Y", START2, YRS2)):
            main_tr = build(panel, sig_mask(panel, start, pc, dc),
                            filt=f, exit_rule="nostop60")
            def_tr = build(panel, sig_mask(panel, start, pc, dc,
                                           dist_lo=-9, dist_hi=-0.10,
                                           lowvol_only=True),
                           filt=f, entry_mode="direct", dte=90,
                           exit_rule="nostop60")
            both = main_tr + def_tr
            print(f"{name} {label}: main {stats(main_tr)} def {stats(def_tr)} "
                  f"combined {stats(both)} acct {acct(panel, both, yrs)}")


if __name__ == "__main__":
    main()
