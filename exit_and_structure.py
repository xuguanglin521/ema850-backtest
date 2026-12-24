"""Exit rules, holding period, and short-DTE OTM structure tests for V3.1.

Guanglin's three questions (2026-12-23), after the 2025 signal list showed
HPQ (worst signal of the year) occupying a concurrency slot for 60 trading
days and blocking the April tariff-crash cluster:
 1. How to avoid wrong signals squatting on a slot -- lose small when wrong,
    win big when right? Variants: time stop (20/30d checkpoint), wide
    signal-low stop (-5%/-10%), cluster swap (new prior>=15% signal evicts
    worst position), concurrency 3-4 at 15% budget.
 2. Is holding 60 trading days necessary? 30/45/60/90d + where in the
    0-20/20-40/40-60d segments the rebound profit is made.
 3. Why not 1-month OTM calls (cheaper, more upside)? 30 DTE +5%/+10% OTM
    naked, 30 DTE ATM naked, 45 DTE OTM naked, 30 DTE ATM/+10% spread
    vs production 60-75 DTE (75 main / 90 defensive) ATM/+10% spread.
    IV-crush sensitivity: IV drops 20% right after entry.

Baseline = V3.1 production: dual channel (main dist -5..-2% confirm entry;
defensive low-vol dist<=-10% direct), sharp drop, prior>=+10%@lag10,
excess10>=-10pp, ATM/+10% spread, no stop, hold 60d, +200% sell half,
BS IV=30d RV x1.1, cost 5%/side, $1,000 account 20% budget concurrency 2.
Windows: LONG 2019-01-01..2026-12-22, 2Y 2024-12-23.., 2025 signals only
(account starts $1,000 on 2025-01-01; exits may run into 2026).
Signal cooldown is continuous over full history, then window-filtered
(same as v31_2025_signals.py).

Short-DTE structures exit at expiry (last trading day on/before expiry)
unless a fixed hold is stated; sell-half +200% still applies. Early-exit
checks use close prices (idealized same-close execution, as prior reports).
Cluster-swap decisions use prior-close marks (no lookahead); the evicted
position is sold at that prior-close mark.
"""
import math

import numpy as np
import pandas as pd

from defensive_deep_dip import END, VOL_THRESH, bs_call, fetch_lists
from strategy_v3 import (LONG, START2, add_sector_features, confirmed_entry,
                         load_panel)

Y2025 = (pd.Timestamp("2025-01-01"), pd.Timestamp("2025-12-31"))
WINDOWS = [("LONG", LONG, END), ("2Y", START2, END),
           ("2025", Y2025[0], Y2025[1])]


# ---------------------------------------------------------------- signals
def signal_list(panel, lo, hi):
    """(i_sig, j, channel, entry_i) for V3.1 signals with sig date in window."""
    sharp = (panel.ret10 <= -0.08) | (panel.ret20 <= -0.12)
    out = []
    for channel, mask in (
            ("main", (panel.dist >= -0.05) & (panel.dist <= -0.02)),
            ("def", (panel.dist <= -0.10)
             & (panel.vol_inherent < VOL_THRESH))):
        mask = mask & sharp & (panel.dist_lag10 >= 0.10)
        for i, j in panel.extract(mask):
            if not (lo <= panel.idx[i] <= hi):
                continue
            if not (np.isfinite(panel.excess10[i, j])
                    and panel.excess10[i, j] >= -0.10):
                continue
            ei = confirmed_entry(panel, i, j) if channel == "main" else i + 1
            if ei is not None and ei < len(panel.idx):
                out.append((i, j, channel, ei))
    return sorted(out, key=lambda x: (x[3], -panel.dist_lag10[x[0], x[1]]))


# ---------------------------------------------------------------- trades
def make(panel, i_sig, j, entry_i, channel, k1_mult=1.0, k2_mult=1.10,
         dte_main=75, dte_def=90, hold=60, exit_at_expiry=False,
         exit_rule="none", iv_path_mult=1.0, cost_rate=0.05,
         sell_half_mult=3.0):
    """One BS-simulated option trade. k2_mult=None -> naked call."""
    S0 = panel.open[entry_i, j]
    iv_base = panel.vol30[entry_i - 1, j]
    if not (np.isfinite(S0) and S0 > 0 and np.isfinite(iv_base)
            and iv_base > 0):
        return None
    iv = float(iv_base) * 1.1
    dte = dte_main if channel == "main" else dte_def
    entry_date = panel.idx[entry_i]
    expiry = entry_date + pd.Timedelta(days=dte)
    K1 = float(S0) * k1_mult
    K2 = float(S0) * k2_mult if k2_mult else None
    sig_low = float(panel.low[i_sig, j])

    def value(S, date, sigma):
        T = max((expiry - date).days, 0) / 365.0
        v = bs_call(S, K1, T, sigma)
        if K2:
            v -= bs_call(S, K2, T, sigma)
        return max(v, 0.0)

    debit = value(float(S0), entry_date, iv)
    if debit <= 0.01:
        return None

    if exit_at_expiry:
        cand = [i for i in range(entry_i, len(panel.idx))
                if panel.idx[i] <= expiry]
        planned_exit = cand[-1] if cand else entry_i
    else:
        planned_exit = min(entry_i + hold, len(panel.idx) - 1)

    daily, sell_half_i, exit_i, exit_reason = [], None, None, "hold"
    for i in range(entry_i, planned_exit + 1):
        S = panel.close[i, j]
        if not np.isfinite(S):
            continue
        v = value(float(S), panel.idx[i],
                  iv if i == entry_i else iv * iv_path_mult)
        daily.append((i, v * 100))
        if i == entry_i:
            continue
        if sell_half_i is None and v >= sell_half_mult * debit:
            sell_half_i = i
        reason = None
        held = i - entry_i
        if exit_rule == "siglow5" and S < sig_low * 0.95:
            reason = "siglow-5%"
        elif exit_rule == "siglow10" and S < sig_low * 0.90:
            reason = "siglow-10%"
        elif exit_rule in ("time20or", "time30or", "time20and", "time30and"):
            chk = 20 if "20" in exit_rule else 30
            if held == chk:
                below = panel.dist[i, j] < 0
                floored = v < 0.5 * debit
                hit = (below or floored) if exit_rule.endswith("or") \
                    else (below and floored)
                if hit:
                    reason = exit_rule
        elif exit_rule.startswith("loss"):
            # loss50_15: at day15 checkpoint, spread value <50% of debit
            thr, chk = exit_rule[4:].split("_")
            if held == int(chk) and v < (1 - int(thr) / 100) * debit:
                reason = exit_rule
        elif exit_rule.startswith("tp"):
            # tp100: sell all when spread value >= 2x debit (+100%)
            if v >= (1 + int(exit_rule[2:]) / 100) * debit:
                reason = exit_rule
        if reason or i == planned_exit:
            exit_i, exit_reason = i, (reason or "hold")
            break
    if not daily:
        return None
    if exit_i is None:
        exit_i = daily[-1][0]
    daily = [(i, v) for i, v in daily if i <= exit_i]
    dmap = dict(daily)
    cr = cost_rate
    if sell_half_i is not None and sell_half_i < exit_i:
        proceeds = (0.5 * dmap[sell_half_i] / 100 * (1 - cr)
                    + 0.5 * dmap[exit_i] / 100 * (1 - cr))
    else:
        sell_half_i = None
        proceeds = dmap[exit_i] / 100 * (1 - cr)
    cost = debit * (1 + cr)
    return {
        "ticker": panel.cols[j], "j": j, "channel": channel,
        "sig_i": i_sig, "entry_i": entry_i, "entry_date": entry_date,
        "exit_i": exit_i, "exit_reason": exit_reason,
        "held_days": exit_i - entry_i,
        "spot": float(S0), "K1": K1, "K2": K2, "iv": iv, "debit": debit,
        "cost_per_contract": cost * 100, "daily": daily, "dmap": dmap,
        "sell_half_i": sell_half_i, "ret": proceeds / cost - 1,
        "cost_rate": cr, "prior": float(panel.dist_lag10[i_sig, j]),
        "excess10": float(panel.excess10[i_sig, j]),
        "open_ended": exit_i < planned_exit,
    }


def build(panel, sigs, **kw):
    trades = []
    for i, j, ch, ei in sigs:
        t = make(panel, i, j, ei, ch, **kw)
        if t:
            trades.append(t)
    return trades


# ---------------------------------------------------------------- account
def account(panel, trades, budget=0.20, concurrency=2, capital=1000.0,
            swap=None):
    """Sequential account sim. swap in {None,'worst','worst_neg','room'}:
    a new prior>=15% signal arriving at full concurrency evicts one open
    position (worst prior-close floating return, optionally only if
    negative; or smallest remaining space to short strike)."""
    trades = sorted(trades, key=lambda t: (t["entry_i"], -t["prior"]))
    if not trades:
        return {"final": capital, "maxdd": 0.0, "taken": [], "skips": {},
                "swaps": 0, "avg_held": 0.0, "pos_days": 0}
    by_day = {}
    for t in trades:
        by_day.setdefault(t["entry_i"], []).append(t)
    cash, open_pos, taken, skips, swaps = capital, [], [], {}, 0
    equity, pos_days = [], 0

    def mark(p, i):
        d = p["trade"]["dmap"]
        past = [v for ii, v in p["trade"]["daily"] if ii <= i]
        return past[-1] if past else p["trade"]["cost_per_contract"]

    def close_pos(p, price_per_contract):
        nonlocal cash
        amt = p["remaining"] * price_per_contract * (1 - p["trade"]["cost_rate"])
        cash += amt
        p["rec"]["proceeds"] += amt
        p["rec"]["exit_i"] = p.get("closed_i")
        p["remaining"] = 0

    start_i = min(t["entry_i"] for t in trades)
    last_i = max(t["exit_i"] for t in trades)
    for i in range(start_i, last_i + 1):
        for t in by_day.get(i, []):
            if concurrency and len(open_pos) >= concurrency:
                evicted = False
                if swap and t["prior"] >= 0.15 and open_pos:
                    def float_ret(p):
                        return mark(p, i - 1) / p["trade"]["cost_per_contract"] - 1
                    def room(p):
                        S = panel.close[i - 1, p["trade"]["j"]]
                        k2 = p["trade"]["K2"] or p["trade"]["K1"] * 1.10
                        return k2 / S - 1 if np.isfinite(S) and S > 0 else 9
                    if swap == "room":
                        victim = min(open_pos, key=room)
                        do = True
                    else:
                        victim = min(open_pos, key=float_ret)
                        do = swap == "worst" or float_ret(victim) < 0
                    if do:
                        victim["closed_i"] = i
                        close_pos(victim, mark(victim, i - 1))
                        victim["rec"]["swapped_out"] = True
                        open_pos.remove(victim)
                        swaps += 1
                        evicted = True
                if not evicted:
                    skips["conc"] = skips.get("conc", 0) + 1
                    continue
            book = cash + sum(p["cost_basis"] for p in open_pos)
            n = min(int((budget * book) // t["cost_per_contract"]),
                    int(cash // t["cost_per_contract"]))
            if n <= 0:
                key = ("budget" if int((budget * book)
                                       // t["cost_per_contract"]) <= 0
                       else "cash")
                skips[key] = skips.get(key, 0) + 1
                continue
            invested = n * t["cost_per_contract"]
            cash -= invested
            rec = {"trade": t, "n": n, "invested": invested, "proceeds": 0.0,
                   "swapped_out": False, "entry_i": i}
            open_pos.append({"trade": t, "remaining": n,
                             "cost_basis": invested, "rec": rec})
            taken.append(rec)
        still = []
        for p in open_pos:
            t = p["trade"]
            if t["sell_half_i"] == i and p["remaining"] >= 2:
                sell_n = int(p["remaining"]) // 2
                amt = sell_n * t["dmap"][i] * (1 - t["cost_rate"])
                cash += amt
                p["rec"]["proceeds"] += amt
                p["cost_basis"] *= (p["remaining"] - sell_n) / p["remaining"]
                p["remaining"] -= sell_n
            if t["exit_i"] == i:
                p["closed_i"] = i
                close_pos(p, t["dmap"][i])
            if p["remaining"] > 0:
                still.append(p)
        open_pos = still
        pos_days += len(open_pos)
        equity.append(cash + sum(p["remaining"] * mark(p, i)
                                 for p in open_pos))
    eqs = np.array([capital] + equity)
    peak = np.maximum.accumulate(eqs)
    held = [ (r["trade"]["exit_i"] if not r["swapped_out"]
              else r.get("exit_i", r["trade"]["exit_i"])) - r["entry_i"]
             for r in taken]
    return {"final": float(eqs[-1]),
            "maxdd": float((eqs / peak - 1).min()),
            "taken": taken, "skips": skips, "swaps": swaps,
            "avg_held": float(np.mean(held)) if held else 0.0,
            "pos_days": pos_days}


# ---------------------------------------------------------------- stats
def st(trades):
    if not trades:
        return "n=0"
    r = np.array([t["ret"] for t in trades])
    return (f"n={len(r):3d} mean={r.mean():+.1%} med={np.median(r):+.1%} "
            f"win={(r > 0).mean():.0%} fullloss={(r <= -0.90).mean():.0%} "
            f"p90={np.percentile(r, 90):+.0%} max={r.max():+.0%}")


def acct_str(panel, trades, **kw):
    a = account(panel, trades, **kw)
    return (f"${a['final']:,.0f} DD={a['maxdd']:.0%} taken={len(a['taken'])} "
            f"skip={a['skips']} swaps={a['swaps']} "
            f"avgheld={a['avg_held']:.0f}d"), a


def row(panel, name, trades_by_win, acct_kw=None):
    parts = [f"{name:34s}"]
    accts = {}
    for label, trades in trades_by_win.items():
        s, a = acct_str(panel, trades, **(acct_kw or {}))
        accts[label] = a
        parts.append(f"{label}: {st(trades)} acct {s}")
    print(" | ".join(parts))
    return accts


def main():
    _, sector = fetch_lists()
    panel = load_panel()
    add_sector_features(panel, sector)
    print(f"panel {panel.close.shape} {panel.idx[0].date()}.."
          f"{panel.idx[-1].date()}")
    sigs = {label: signal_list(panel, lo, hi) for label, lo, hi in WINDOWS}
    for label in sigs:
        print(f"{label} confirmed signals: {len(sigs[label])} "
              f"(main {sum(1 for s in sigs[label] if s[2]=='main')}, "
              f"def {sum(1 for s in sigs[label] if s[2]=='def')})")

    def B(**kw):
        return {label: build(panel, sigs[label], **kw) for label in sigs}

    print("\n== 0. BASELINE V3.1 (spread 75/90, hold60, no stop) ==")
    base = B()
    row(panel, "baseline", base)

    print("\n== 1a/1b. EXIT RULES (structure/hold otherwise baseline) ==")
    for rule in ("time20or", "time30or", "time20and", "time30and",
                 "siglow5", "siglow10"):
        trades = B(exit_rule=rule)
        row(panel, rule, trades)
        for label in ("LONG", "2025"):
            fired = [t for t in trades[label]
                     if t["exit_reason"] not in ("hold",)]
            if fired:
                base_by = {(t["sig_i"], t["ticker"]): t for t in base[label]}
                delta = np.mean([t["ret"] - base_by[(t["sig_i"],
                                 t["ticker"])]["ret"] for t in fired])
                print(f"   {label} fired {len(fired)}/{len(trades[label])} "
                      f"({len(fired)/len(trades[label]):.0%}), fired-trade ret "
                      f"mean={np.mean([t['ret'] for t in fired]):+.1%} vs "
                      f"baseline same trades delta={delta:+.1%}, "
                      f"avg exit day={np.mean([t['held_days'] for t in fired]):.0f}")

    print("\n== 1b2. LOSS-CHECKPOINT THRESHOLDS / TAKE-PROFIT (free the slot) ==")
    for rule in ("loss50_10", "loss50_15", "loss50_25", "loss70_20",
                 "loss70_30"):
        row(panel, rule, B(exit_rule=rule))
    for rule in ("tp100", "tp135"):
        row(panel, rule + " sell-all",
            B(exit_rule=rule, sell_half_mult=99.0))
    row(panel, "sell-half at +100% (2x)", B(sell_half_mult=2.0))
    fired_sh = [t for t in base["LONG"] if t["sell_half_i"] is not None]
    print(f"   baseline +200% sell-half triggered: {len(fired_sh)}/"
          f"{len(base['LONG'])} LONG trades")

    print("\n== 1c. CLUSTER SWAP (baseline trades, account-level) ==")
    for swap in ("worst", "worst_neg", "room"):
        row(panel, f"swap={swap}", base, acct_kw=dict(swap=swap))

    print("\n== 1d. CONCURRENCY / BUDGET (baseline trades) ==")
    for conc, bud in ((2, 0.20), (3, 0.15), (4, 0.15), (3, 0.20), (4, 0.20)):
        row(panel, f"conc{conc} budget{bud:.0%}", base,
            acct_kw=dict(concurrency=conc, budget=bud))

    print("\n== 1e. COMBOS: exit rule x conc3/15% ; swap+conc3 ==")
    row(panel, "time30and + conc3/15", B(exit_rule="time30and"),
        acct_kw=dict(concurrency=3, budget=0.15))
    row(panel, "siglow10 + conc3/15", B(exit_rule="siglow10"),
        acct_kw=dict(concurrency=3, budget=0.15))
    row(panel, "swap worst_neg + conc3/15", base,
        acct_kw=dict(concurrency=3, budget=0.15, swap="worst_neg"))

    print("\n== 2. HOLDING PERIOD (spread; DTE=hold+15 main / +30 def) ==")
    for hold in (20, 30, 45, 60, 90):
        trades = B(hold=hold, dte_main=hold + 15, dte_def=hold + 30)
        row(panel, f"hold{hold} DTE{hold+15}/{hold+30}", trades)
    print("-- hold with production DTE fixed 75/90 (30/45 only) --")
    for hold in (30, 45):
        row(panel, f"hold{hold} DTE75/90", B(hold=hold))

    print("\n== 2b. WHERE THE PROFIT IS MADE (baseline trades, marks) ==")
    for label in ("LONG", "2Y", "2025"):
        # rebuild with 90d horizon marks on production structure
        trades90 = build(panel, sigs[label], hold=90, dte_main=105,
                         dte_def=120)
        print(f"{label} n={len(trades90)}")
        for day in (10, 20, 30, 40, 45, 60, 90):
            sret, vret = [], []
            for t in trades90:
                i = t["entry_i"] + day
                if i >= len(panel.idx):
                    continue
                S = panel.close[i, t["j"]]
                v = t["dmap"].get(i)
                if np.isfinite(S) and v is not None:
                    sret.append(S / t["spot"] - 1)
                    vret.append(v / t["cost_per_contract"] - 1)
            if sret:
                print(f"  day{day:2d}: stock mean={np.mean(sret):+.1%} "
                      f"med={np.median(sret):+.1%} | spread mark "
                      f"mean={np.mean(vret):+.1%} med={np.median(vret):+.1%} "
                      f"win={(np.array(vret) > 0).mean():.0%}")
        # segment increments of stock return
        for a, b in ((0, 20), (20, 40), (40, 60), (60, 90)):
            inc = []
            for t in trades90:
                ia, ib = t["entry_i"] + a, t["entry_i"] + b
                if ib >= len(panel.idx):
                    continue
                Sa = t["spot"] if a == 0 else panel.close[ia, t["j"]]
                Sb = panel.close[ib, t["j"]]
                if np.isfinite(Sa) and np.isfinite(Sb) and Sa > 0:
                    inc.append(Sb / Sa - 1)
            if inc:
                print(f"  stock {a}-{b}d increment: mean={np.mean(inc):+.1%} "
                      f"med={np.median(inc):+.1%}")
        # conditional: trades still below EMA850 / spread down at day20/30
        for day in (20, 30):
            for cond_name, cond in (
                    ("dist<0", lambda t, i: panel.dist[i, t["j"]] < 0),
                    ("spread<-50%", lambda t, i: t["dmap"].get(i, 9e9)
                     < 0.5 * t["cost_per_contract"]),
                    ("both", lambda t, i: panel.dist[i, t["j"]] < 0
                     and t["dmap"].get(i, 9e9)
                     < 0.5 * t["cost_per_contract"])):
                sub, rest = [], []
                for t in trades90:
                    i = t["entry_i"] + day
                    if i >= len(panel.idx) or i not in t["dmap"]:
                        continue
                    # eventual 60d outcome on production structure approx:
                    v60 = t["dmap"].get(t["entry_i"] + 60)
                    if v60 is None:
                        continue
                    r60 = v60 / t["cost_per_contract"] - 1
                    (sub if cond(t, i) else rest).append(r60)
                if sub:
                    print(f"  day{day} {cond_name}: n={len(sub)} "
                          f"({len(sub)/(len(sub)+len(rest)):.0%}) eventual60 "
                          f"mean={np.mean(sub):+.1%} med={np.median(sub):+.1%} "
                          f"win={(np.array(sub) > 0).mean():.0%} | rest "
                          f"n={len(rest)} mean={np.mean(rest):+.1%} "
                          f"win={(np.array(rest) > 0).mean():.0%}")

    print("\n== 3. STRUCTURE: short-DTE OTM naked vs spread ==")
    structs = [
        ("baseline spread75/90 hold60", dict()),
        ("spread45/60 hold30", dict(dte_main=45, dte_def=60, hold=30)),
        ("spread30/45 expiry", dict(dte_main=30, dte_def=45,
                                    exit_at_expiry=True)),
        ("spread30/45 hold20", dict(dte_main=30, dte_def=45, hold=20)),
        ("ATM call30 expiry", dict(k2_mult=None, dte_main=30, dte_def=45,
                                   exit_at_expiry=True)),
        ("+5% OTM call30 expiry", dict(k1_mult=1.05, k2_mult=None,
                                       dte_main=30, dte_def=45,
                                       exit_at_expiry=True)),
        ("+10% OTM call30 expiry", dict(k1_mult=1.10, k2_mult=None,
                                        dte_main=30, dte_def=45,
                                        exit_at_expiry=True)),
        ("+5% OTM call30 hold20", dict(k1_mult=1.05, k2_mult=None,
                                       dte_main=30, dte_def=45, hold=20)),
        ("+5% OTM call45 expiry", dict(k1_mult=1.05, k2_mult=None,
                                       dte_main=45, dte_def=60,
                                       exit_at_expiry=True)),
        ("+10% OTM call45 expiry", dict(k1_mult=1.10, k2_mult=None,
                                        dte_main=45, dte_def=60,
                                        exit_at_expiry=True)),
        ("ATM call45 expiry", dict(k2_mult=None, dte_main=45, dte_def=60,
                                   exit_at_expiry=True)),
        ("ATM call75/90 hold60", dict(k2_mult=None)),
        ("+5% OTM call75/90 hold60", dict(k1_mult=1.05, k2_mult=None)),
    ]
    for name, kw in structs:
        trades = B(**kw)
        row(panel, name, trades)
        for label in ("LONG",):
            costs = np.array([t["cost_per_contract"] for t in trades[label]])
            afford = costs <= 200
            n_contracts = np.floor(200 / costs[afford]) if afford.any() else []
            print(f"   {label} cost/contract med=${np.median(costs):.0f} "
                  f"p25=${np.percentile(costs,25):.0f} "
                  f"p75=${np.percentile(costs,75):.0f}; <=$200 (20% of $1k): "
                  f"{afford.mean():.0%}; contracts at $200 med="
                  f"{np.median(n_contracts):.0f} if affordable; "
                  f"avg held={np.mean([t['held_days'] for t in trades[label]]):.0f}d")

    print("\n== 3b. IV CRUSH -20% after entry (iv_path_mult=0.8) ==")
    for name, kw in structs[:11]:
        row(panel, name + " crush", B(iv_path_mult=0.8, **kw))

    print("\n== 3c. COST 10%/side sensitivity (OTM bid-ask reality) ==")
    for name, kw in (structs[0], structs[2], structs[5], structs[6],
                     structs[8]):
        row(panel, name + " cost10", B(cost_rate=0.10, **kw))

    print("\n== 4. 2025 APRIL CLUSTER DETAIL by variant ==")
    apr = [s for s in sigs["2025"] if panel.idx[s[0]].month == 4]
    print(f"April confirmed signals: {len(apr)}")
    variants2025 = [
        ("baseline conc2/20", base["2025"], {}),
        ("time20or", build(panel, sigs["2025"], exit_rule="time20or"), {}),
        ("time30and", build(panel, sigs["2025"], exit_rule="time30and"), {}),
        ("siglow10", build(panel, sigs["2025"], exit_rule="siglow10"), {}),
        ("swap worst", base["2025"], dict(swap="worst")),
        ("swap worst_neg", base["2025"], dict(swap="worst_neg")),
        ("swap room", base["2025"], dict(swap="room")),
        ("conc3/15", base["2025"], dict(concurrency=3, budget=0.15)),
        ("conc4/15", base["2025"], dict(concurrency=4, budget=0.15)),
        ("hold30", build(panel, sigs["2025"], hold=30, dte_main=45,
                         dte_def=60), {}),
        ("+5%OTM30", build(panel, sigs["2025"], k1_mult=1.05, k2_mult=None,
                            dte_main=30, dte_def=45, exit_at_expiry=True), {}),
        ("spread30", build(panel, sigs["2025"], dte_main=30, dte_def=45,
                           exit_at_expiry=True), {}),
    ]
    for name, trades, kw in variants2025:
        a = account(panel, trades, **kw)
        taken_apr = [r for r in a["taken"]
                     if panel.idx[r["trade"]["sig_i"]].month == 4]
        names = ",".join(f"{r['trade']['ticker']}x{r['n']}"
                         + ("(换出)" if r["swapped_out"] else "")
                         for r in a["taken"])
        print(f"{name:18s} final=${a['final']:,.0f} DD={a['maxdd']:.0%} "
              f"taken={len(a['taken'])} (April {len(taken_apr)}) "
              f"swaps={a['swaps']} skips={a['skips']} [{names}]")

    print("\n== 6. FINALIST COMBOS + ROBUSTNESS ==")
    finalists = [
        ("V3.1 baseline conc2/20", dict(), {}),
        ("time20and conc2/20", dict(exit_rule="time20and"), {}),
        ("loss50_15 conc2/20", dict(exit_rule="loss50_15"), {}),
        ("baseline conc4/15", dict(), dict(concurrency=4, budget=0.15)),
        ("baseline conc3/20", dict(), dict(concurrency=3, budget=0.20)),
        ("time20and conc4/15", dict(exit_rule="time20and"),
         dict(concurrency=4, budget=0.15)),
        ("time20and conc3/20", dict(exit_rule="time20and"),
         dict(concurrency=3, budget=0.20)),
        ("hold45 DTE60/75 conc2/20", dict(hold=45, dte_main=60, dte_def=75),
         {}),
        ("hold45+loss50_15 conc4/15",
         dict(hold=45, dte_main=60, dte_def=75, exit_rule="loss50_15"),
         dict(concurrency=4, budget=0.15)),
        ("loss50_15 conc3/20", dict(exit_rule="loss50_15"),
         dict(concurrency=3, budget=0.20)),
        ("loss50_15 conc4/15", dict(exit_rule="loss50_15"),
         dict(concurrency=4, budget=0.15)),
        ("loss70_20 conc2/20", dict(exit_rule="loss70_20"), {}),
        ("loss70_20 conc3/20", dict(exit_rule="loss70_20"),
         dict(concurrency=3, budget=0.20)),
    ]
    for name, kw, akw in finalists:
        row(panel, name, B(**kw), acct_kw=akw)
    print("-- split sample by entry date (LONG trades, acct restarts $1k) --")
    for name, kw, akw in finalists:
        trades = build(panel, sigs["LONG"], **kw)
        early = [t for t in trades if t["entry_date"] < pd.Timestamp("2023-01-01")]
        late = [t for t in trades if t["entry_date"] >= pd.Timestamp("2023-01-01")]
        se, _ = acct_str(panel, early, **akw)
        sl, _ = acct_str(panel, late, **akw)
        print(f"{name:34s} 2019-22: {st(early)} acct {se} | "
              f"2023-26: {st(late)} acct {sl}")
    print("-- adverse: cost 10%/side + IV crush x0.75 --")
    for name, kw, akw in finalists:
        row(panel, name + " adverse",
            B(cost_rate=0.10, iv_path_mult=0.75, **kw), acct_kw=akw)

    print("\n== 5. HPQ 2025 case study under exit rules ==")
    for rule in ("none", "time20or", "time30or", "time20and", "time30and",
                 "siglow5", "siglow10"):
        trades = build(panel, sigs["2025"], exit_rule=rule)
        hpq = [t for t in trades if t["ticker"] == "HPQ"]
        if hpq:
            t = hpq[0]
            print(f"{rule:10s} HPQ entry {t['entry_date'].date()} "
                  f"exit_i-held={t['held_days']}d reason={t['exit_reason']} "
                  f"ret={t['ret']:+.1%}")


if __name__ == "__main__":
    main()
