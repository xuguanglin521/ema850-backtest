"""Strategy V3 design + backtest.

Goal (Guanglin, 2026-12-23): keep core idea -- find good stocks wrongly
sold off in a sharp drop; EMA850 break is the rebound point -- but fix
negative/thin expectancy found in DUAL_CHANNEL_SIM / DUAL_CHANNEL_10K.
All other coefficients/operations are up for redesign, evidence-driven.

Method: parameter selection on long sample 2019-2026, validation on
2024-12-23..2026-12-22 two-year window. Sequential (not full factorial)
variant testing to limit overfitting:
 1. prior tier (>=10 / >=15 / >=20)
 2. exit rule (signal-low stop / no-stop 45d / no-stop 60d / wide stop)
 3. structure (ATM/+10 spread / deep-ITM call K=0.85S / ATM call / stock)
 4. "wrongly sold" proxy filters: sector-sync drop (sector median ret10,
    excess drop vs sector), quality (above EMA200 10d ago, 1y return > 0)
 5. DTE 60/75/90/120
 6. defensive deep-dip channel: pause vs filtered versions (long sample)
 7. sizing / concurrency for finalists, $1,000 account, 2yr + long sample

Options BS simulation as before: IV = 30d realized vol at entry x1.1,
r=4%, cost 5% of premium per side (stock: 0.1%/side, fractional shares).
Sell-half: spread/ATM call at +200% value, deep-ITM at +100%.
"""
import math
import os

import numpy as np
import pandas as pd

from defensive_deep_dip import BASE, END, VOL_THRESH, Panel, bs_call, fetch_lists

START2 = pd.Timestamp("2024-12-23")
LONG = pd.Timestamp("2019-01-01")


def load_panel():
    z = np.load(os.path.join(BASE, "panel_cache.npz"), allow_pickle=False)
    cols = [str(c) for c in z["cols"]]
    idx = pd.to_datetime([str(d) for d in z["idx"]])
    data = {t: pd.DataFrame({"open": z["open"][:, k], "high": z["high"][:, k],
                             "low": z["low"][:, k], "close": z["close"][:, k]},
                            index=idx) for k, t in enumerate(cols)}
    spy = data.pop("SPY", None)
    panel = Panel(data)
    # extra features
    close = pd.DataFrame(panel.close, index=panel.idx, columns=panel.cols)
    ema200 = close.ewm(span=200, adjust=False, min_periods=200).mean()
    panel.dist200_lag10 = (close / ema200 - 1).shift(10).values
    panel.ret250_lag10 = (close / close.shift(250) - 1).shift(10).values
    panel.ret60_lag10 = (close / close.shift(60) - 1).shift(10).values
    if spy is not None:
        s = spy["close"].reindex(panel.idx)
        panel.spy_ret10 = (s / s.shift(10) - 1).values
        panel.spy_close = s.values
    return panel


def add_sector_features(panel, sector):
    """Sector median ret10 per day (leave-one-out approx: median incl. self)."""
    ret10 = pd.DataFrame(panel.ret10, index=panel.idx, columns=panel.cols)
    sec_of = {t: sector.get(t, "NDX-only") for t in panel.cols}
    panel.sector_ret10 = np.full_like(panel.ret10, np.nan)
    panel.sector = sec_of
    for sec in set(sec_of.values()):
        members = [t for t in panel.cols if sec_of[t] == sec]
        if len(members) < 5:
            continue
        med = ret10[members].median(axis=1)
        for t in members:
            panel.sector_ret10[:, panel.cols.index(t)] = med.values
    panel.excess10 = panel.ret10 - panel.sector_ret10


def make_trade(panel, i_sig, j, entry_i, structure="spread", dte=75,
               exit_rule="stop45", sell_half_mult=3.0, cost_rate=0.05,
               iv_mult=1.1, iv_path_mult=1.0):
    if entry_i >= len(panel.idx):
        return None
    S0 = panel.open[entry_i, j]
    if not np.isfinite(S0) or S0 <= 0:
        return None
    iv_base = panel.vol30[entry_i - 1, j]
    if not np.isfinite(iv_base) or iv_base <= 0:
        return None
    iv = float(iv_base) * iv_mult
    entry_date = panel.idx[entry_i]
    expiry = entry_date + pd.Timedelta(days=dte)
    hold = 60 if exit_rule == "nostop60" else 45
    sig_low = float(panel.low[i_sig, j])

    if structure == "spread":
        K1, K2 = float(S0), float(S0) * 1.10
    elif structure == "deepitm":
        K1, K2 = float(S0) * 0.85, None
    elif structure == "call":
        K1, K2 = float(S0), None
    else:  # stock
        K1 = K2 = None

    def value(S, date, sigma=None):
        if structure == "stock":
            return float(S)
        T = max((expiry - date).days, 0) / 365.0
        sg = iv if sigma is None else sigma
        v = bs_call(S, K1, T, sg)
        if K2:
            v -= bs_call(S, K2, T, sg)
        return max(v, 0.0)

    debit = value(float(S0), entry_date)
    if debit <= 0.01:
        return None
    cr = 0.001 if structure == "stock" else cost_rate
    daily, sell_half_i, exit_i = [], None, None
    last_i = min(entry_i + hold, len(panel.idx) - 1)
    for i in range(entry_i, last_i + 1):
        S = panel.close[i, j]
        if not np.isfinite(S):
            continue
        v = value(float(S), panel.idx[i],
                  sigma=iv if i == entry_i else iv * iv_path_mult)
        daily.append((i, v * 100))
        if i == entry_i:
            continue
        if structure != "stock" and sell_half_i is None and v >= sell_half_mult * debit:
            sell_half_i = i
        stop_hit = False
        if exit_rule == "stop45":
            stop_hit = S < sig_low
        elif exit_rule == "widestop":
            stop_hit = S < sig_low * 0.95
        if stop_hit or i == entry_i + hold:
            exit_i = i
            break
    if not daily:
        return None
    open_ended = False
    if exit_i is None:
        exit_i = daily[-1][0]
        open_ended = exit_i < entry_i + hold
    daily = [(i, v) for i, v in daily if i <= exit_i]
    dmap = dict(daily)
    exit_mid = dmap[exit_i] / 100
    cost = debit * (1 + cr)
    if sell_half_i is not None and sell_half_i < exit_i:
        proceeds = 0.5 * dmap[sell_half_i] / 100 * (1 - cr) + 0.5 * exit_mid * (1 - cr)
    else:
        sell_half_i = None
        proceeds = exit_mid * (1 - cr)
    return {
        "ticker": panel.cols[j], "sig_i": i_sig, "entry_i": entry_i,
        "entry_date": entry_date, "exit_i": exit_i, "exit_date": panel.idx[exit_i],
        "structure": structure, "spot": float(S0), "iv": iv, "debit": debit,
        "cost_per_contract": cost * 100, "daily": daily,
        "sell_half_i": sell_half_i, "open_ended": open_ended,
        "ret": proceeds / cost - 1, "cost_rate": cr,
        "dist": float(panel.dist[i_sig, j]),
        "prior": float(panel.dist_lag10[i_sig, j]),
        "vol_inherent": float(panel.vol_inherent[i_sig, j]),
        "sector_ret10": float(panel.sector_ret10[i_sig, j]),
        "excess10": float(panel.excess10[i_sig, j]),
        "dist200_lag10": float(panel.dist200_lag10[i_sig, j]),
        "ret250_lag10": float(panel.ret250_lag10[i_sig, j]),
        "budget_pct": 0.35,
    }


def signals(panel, start, prior_min=0.10, dist_lo=-0.05, dist_hi=-0.02,
            lowvol_only=False):
    in_win = np.asarray((panel.idx >= start) & (panel.idx <= END))
    sharp = (panel.ret10 <= -0.08) | (panel.ret20 <= -0.12)
    mask = ((panel.dist >= dist_lo) & (panel.dist <= dist_hi) & sharp
            & (panel.dist_lag10 >= prior_min))
    if lowvol_only:
        mask &= panel.vol_inherent < VOL_THRESH
    mask[~in_win] = False
    return panel.extract(mask)


def confirmed_entry(panel, i, j, confirm_days=5):
    trig = next((i + h for h in range(1, confirm_days + 1)
                 if i + h < len(panel.idx) and np.isfinite(panel.close[i + h, j])
                 and panel.close[i + h, j] > panel.high[i, j]), None)
    return None if trig is None else trig + 1


def build(panel, sigs, entry_mode="confirm", filt=None, **kw):
    trades = []
    for i, j in sigs:
        if filt and not filt(panel, i, j):
            continue
        if entry_mode == "confirm":
            ei = confirmed_entry(panel, i, j)
            if ei is None:
                continue
        elif entry_mode == "confirm_delay2":
            ei = confirmed_entry(panel, i, j)
            if ei is None:
                continue
            ei += 2
        else:  # direct
            ei = i + 1
        t = make_trade(panel, i, j, ei, **kw)
        if t:
            trades.append(t)
    return trades


def stats(trades):
    if not trades:
        return "n=0"
    r = np.array([t["ret"] for t in trades])
    return (f"n={len(r):3d} mean={r.mean():+.1%} med={np.median(r):+.1%} "
            f"win={(r > 0).mean():.0%} p10={np.percentile(r, 10):+.0%} "
            f"p90={np.percentile(r, 90):+.0%}")


def account_sim(panel, trades, budget_fn=None, concurrency=None, capital=1000.0):
    trades = sorted(trades, key=lambda t: (t["entry_i"], -t["prior"]))
    cash, open_pos, taken = capital, [], []
    skipped = {"budget": 0, "cash": 0, "conc": 0}
    entry_by_day = {}
    for t in trades:
        entry_by_day.setdefault(t["entry_i"], []).append(t)
    equity = []
    if not trades:
        return {"final": capital, "maxdd": 0.0, "taken": [], "skipped": skipped}
    start_i = min(t["entry_i"] for t in trades)
    for i in range(start_i, len(panel.idx)):
        for t in entry_by_day.get(i, []):
            if concurrency and len(open_pos) >= concurrency:
                skipped["conc"] += 1
                continue
            book = cash + sum(p["cost_basis"] for p in open_pos)
            pct = budget_fn(t) if budget_fn else t["budget_pct"]
            if t["structure"] == "stock":
                invested = min(pct * book, cash)
                if invested < 50:
                    skipped["cash"] += 1
                    continue
                n = invested / t["cost_per_contract"]  # fractional units of 100sh
            else:
                n = min(int((pct * book) // t["cost_per_contract"]),
                        int(cash // t["cost_per_contract"]))
                if n <= 0:
                    skipped["budget" if int((pct * book) // t["cost_per_contract"]) <= 0
                            else "cash"] += 1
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
                sell_n = int(p["remaining"]) // 2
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
        equity.append((panel.idx[i], eq))
    eqs = np.array([capital] + [e for _, e in equity])
    peak = np.maximum.accumulate(eqs)
    for rec in taken:
        rec["pnl"] = rec["proceeds"] - rec["invested"]
    return {"final": float(eqs[-1]), "maxdd": float((eqs / peak - 1).min()),
            "taken": taken, "skipped": skipped, "equity": equity}


def acct_line(panel, trades, years, **kw):
    a = account_sim(panel, trades, **kw)
    ann = (a["final"] / 1000) ** (1 / years) - 1 if a["final"] > 0 else -1
    return (f"$1000->{a['final']:,.0f} ann={ann:+.1%} maxDD={a['maxdd']:.0%} "
            f"taken={len(a['taken'])} skip={a['skipped']}")


def main():
    tickers, sector = fetch_lists()
    panel = load_panel()
    add_sector_features(panel, sector)
    print(f"panel {panel.close.shape} {panel.idx[0].date()}..{panel.idx[-1].date()}")
    yrs_long = (END - LONG).days / 365.25
    yrs2 = (END - START2).days / 365.25

    sig_long = signals(panel, LONG)
    sig_2y = signals(panel, START2)
    print(f"main raw signals long={len(sig_long)} 2y={len(sig_2y)}")

    print("\n== 1. prior tier (spread, stop45, confirm) ==")
    for pm in (0.10, 0.15, 0.20):
        sl = signals(panel, LONG, prior_min=pm)
        s2 = signals(panel, START2, prior_min=pm)
        print(f"prior>={pm:.0%} LONG {stats(build(panel, sl))} | 2Y {stats(build(panel, s2))}")

    print("\n== 2. exit rule (prior>=10, spread, confirm) ==")
    for er in ("stop45", "widestop", "nostop45", "nostop60"):
        print(f"{er:9s} LONG {stats(build(panel, sig_long, exit_rule=er))} | "
              f"2Y {stats(build(panel, sig_2y, exit_rule=er))}")
    print("-- exit rule, prior>=15 --")
    sl15 = signals(panel, LONG, prior_min=0.15)
    s215 = signals(panel, START2, prior_min=0.15)
    for er in ("stop45", "nostop45", "nostop60"):
        print(f"{er:9s} LONG {stats(build(panel, sl15, exit_rule=er))} | "
              f"2Y {stats(build(panel, s215, exit_rule=er))}")

    print("\n== 3. structure (prior>=10, confirm, nostop60 for opt / hold60 stock) ==")
    for st, kw in (("spread", dict(structure="spread", exit_rule="nostop60")),
                   ("deepitm", dict(structure="deepitm", exit_rule="nostop60",
                                    sell_half_mult=2.0)),
                   ("call", dict(structure="call", exit_rule="nostop60")),
                   ("stock", dict(structure="stock", exit_rule="nostop60"))):
        print(f"{st:8s} LONG {stats(build(panel, sig_long, **kw))} | "
              f"2Y {stats(build(panel, sig_2y, **kw))}")
    print("-- structure, prior>=15 --")
    for st, kw in (("spread", dict(structure="spread", exit_rule="nostop60")),
                   ("deepitm", dict(structure="deepitm", exit_rule="nostop60",
                                    sell_half_mult=2.0)),
                   ("stock", dict(structure="stock", exit_rule="nostop60"))):
        print(f"{st:8s} LONG {stats(build(panel, sl15, **kw))} | "
              f"2Y {stats(build(panel, s215, **kw))}")

    print("\n== 4. wrongly-sold proxy filters (prior>=10, spread, nostop60) ==")
    filters = {
        "none": None,
        "sector_ret10<=-2%": lambda p, i, j: np.isfinite(p.sector_ret10[i, j]) and p.sector_ret10[i, j] <= -0.02,
        "excess10>=-6%": lambda p, i, j: np.isfinite(p.excess10[i, j]) and p.excess10[i, j] >= -0.06,
        "excess10>=-4%": lambda p, i, j: np.isfinite(p.excess10[i, j]) and p.excess10[i, j] >= -0.04,
        "spy_ret10<=-2%": lambda p, i, j: np.isfinite(p.spy_ret10[i]) and p.spy_ret10[i] <= -0.02,
        "aboveEMA200lag": lambda p, i, j: np.isfinite(p.dist200_lag10[i, j]) and p.dist200_lag10[i, j] > 0,
        "ret250lag>0": lambda p, i, j: np.isfinite(p.ret250_lag10[i, j]) and p.ret250_lag10[i, j] > 0,
        "excess>=-6 & above200": lambda p, i, j: (np.isfinite(p.excess10[i, j]) and p.excess10[i, j] >= -0.06
                                                  and np.isfinite(p.dist200_lag10[i, j]) and p.dist200_lag10[i, j] > 0),
    }
    for name, f in filters.items():
        print(f"{name:24s} LONG {stats(build(panel, sig_long, filt=f, exit_rule='nostop60'))} | "
              f"2Y {stats(build(panel, sig_2y, filt=f, exit_rule='nostop60'))}")
    print("-- filters, prior>=15 --")
    for name in ("none", "excess10>=-6%", "aboveEMA200lag", "excess>=-6 & above200"):
        f = filters[name]
        print(f"{name:24s} LONG {stats(build(panel, sl15, filt=f, exit_rule='nostop60'))} | "
              f"2Y {stats(build(panel, s215, filt=f, exit_rule='nostop60'))}")

    print("\n== 5. DTE (prior>=10, spread, nostop60) ==")
    for dte in (60, 75, 90, 120):
        print(f"DTE{dte:4d} LONG {stats(build(panel, sig_long, dte=dte, exit_rule='nostop60'))} | "
              f"2Y {stats(build(panel, sig_2y, dte=dte, exit_rule='nostop60'))}")

    print("\n== 6. entry mode (prior>=10, spread, nostop60) ==")
    for em in ("direct", "confirm", "confirm_delay2"):
        print(f"{em:15s} LONG {stats(build(panel, sig_long, entry_mode=em, exit_rule='nostop60'))} | "
              f"2Y {stats(build(panel, sig_2y, entry_mode=em, exit_rule='nostop60'))}")

    print("\n== 7. defensive deep-dip channel variants (spread, nostop60, direct) ==")
    def_long = signals(panel, LONG, dist_lo=-9, dist_hi=-0.10, lowvol_only=True)
    def_2y = signals(panel, START2, dist_lo=-9, dist_hi=-0.10, lowvol_only=True)
    print(f"def raw long={len(def_long)} 2y={len(def_2y)}")
    for name, f in (("none", None),
                    ("excess10>=-6%", filters["excess10>=-6%"]),
                    ("aboveEMA200lag", filters["aboveEMA200lag"]),
                    ("excess>=-6 & above200", filters["excess>=-6 & above200"])):
        print(f"{name:24s} LONG {stats(build(panel, def_long, entry_mode='direct', filt=f, dte=90, exit_rule='nostop60'))} | "
              f"2Y {stats(build(panel, def_2y, entry_mode='direct', filt=f, dte=90, exit_rule='nostop60'))}")

    print("\n== 8. finalist account sims ==")
    # F1: current-ish main only, prior>=10, stop45, budget 35/50
    # F2: prior>=15 only, spread nostop60
    # F3: prior>=10 + excess filter, spread nostop60
    # F4: prior>=15 + excess filter, spread nostop60
    # F5: F4 with deepitm; F6: F4 stock
    def budget_tier(t):
        return 0.50 if t["prior"] >= 0.15 else 0.35
    finalists = [
        ("F1 main prior>=10 stop45", sig_long, sig_2y, dict(exit_rule="stop45")),
        ("F2 prior>=15 nostop60", sl15, s215, dict(exit_rule="nostop60")),
        ("F3 prior>=10 excess>=-6 nostop60", sig_long, sig_2y,
         dict(exit_rule="nostop60", filt=filters["excess10>=-6%"])),
        ("F4 prior>=15 excess>=-6 nostop60", sl15, s215,
         dict(exit_rule="nostop60", filt=filters["excess10>=-6%"])),
        ("F5 F4 deepitm", sl15, s215,
         dict(exit_rule="nostop60", filt=filters["excess10>=-6%"],
              structure="deepitm", sell_half_mult=2.0)),
        ("F6 F4 stock", sl15, s215,
         dict(exit_rule="nostop60", filt=filters["excess10>=-6%"],
              structure="stock")),
    ]
    for name, sl, s2, kw in finalists:
        tl, t2 = build(panel, sl, **kw), build(panel, s2, **kw)
        print(f"{name}: LONG {stats(tl)} acct {acct_line(panel, tl, yrs_long, budget_fn=budget_tier)}")
        print(f"{'':{len(name)}}  2Y   {stats(t2)} acct {acct_line(panel, t2, yrs2, budget_fn=budget_tier)}")

    print("\n== 9. sizing/concurrency on F4 ==")
    kw = dict(exit_rule="nostop60", filt=filters["excess10>=-6%"])
    tl, t2 = build(panel, sl15, **kw), build(panel, s215, **kw)
    for label, bf, conc in (
            ("35/50 conc-", budget_tier, None),
            ("25/35 conc-", lambda t: 0.35 if t["prior"] >= 0.15 else 0.25, None),
            ("50/70 conc-", lambda t: 0.70 if t["prior"] >= 0.15 else 0.50, None),
            ("35/50 conc1", budget_tier, 1),
            ("35/50 conc2", budget_tier, 2),
            ("50/70 conc2", lambda t: 0.70 if t["prior"] >= 0.15 else 0.50, 2)):
        print(f"{label}: LONG {acct_line(panel, tl, yrs_long, budget_fn=bf, concurrency=conc)} | "
              f"2Y {acct_line(panel, t2, yrs2, budget_fn=bf, concurrency=conc)}")


if __name__ == "__main__":
    main()
