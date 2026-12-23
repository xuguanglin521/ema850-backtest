"""Dual-channel $1,000 account simulation, past two years.

Approved scheme (Guanglin, 2026-12-23, based on DEFENSIVE_DEEP_DIP.md):
- Main channel: S&P500+Nasdaq100 union, self-calculated split-adjusted EMA850,
  dist -5%..-2%, ret10<=-8% or ret20<=-12%, dist 10d ago >=+10% (>=15%
  aggressive tier), confirmation (close above signal-day high within 5d),
  entry next open, ATM/+10% call spread, 75 calendar DTE.
  Elasticity as conviction weighting (not hard filter): inherent vol
  (60d realized ending 10d before signal) >=30% -> routine 35% / aggressive
  50% budget; low-vol -> routine 25% / aggressive 35%.
  Remaining-space hard check: rebound since signal-day low to entry vs
  remaining space to spread cap (+10% strike); skip if remaining < rebound.
- Defensive deep-dip channel: low-vol (<30%), dist <= -10%, sharp drop and
  prior >=+10% retained, no confirmation, entry next open, call spread
  ATM/+10%, 90 calendar DTE, NO signal-low stop, hold ~60 trading days,
  budget 35% flat.
- Options BS simulation: IV = 30d realized vol at entry x1.1, r=4%,
  spread cost 5% of premium per side. Main exit: +200% sell half (if >=2
  contracts), close below signal-day low, or 45 trading days. Defensive
  exit: +200% sell half (if >=2), or 60 trading days.
- Account: $1,000 start, cash constraint, contracts=floor(budget/cost),
  0 contracts = skip (counted by reason). No concurrency cap beyond cash;
  same-day order: main before defensive, higher prior first.
- Window: signals 2024-12-23..2026-12-22.
- Sensitivities: IV x0.8, IV x1.2, transaction cost doubled (10%/side).
"""
import math
import os

import numpy as np
import pandas as pd

from defensive_deep_dip import (BASE, START, END, VOL_THRESH, Panel, bs_call,
                                fetch_lists, load_data)

IV_MULT = 1.1
COST = 0.05


def make_trade2(panel, i_sig, j, entry_i, channel, tier, budget_pct,
                iv_mult=IV_MULT, cost_rate=COST):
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
    dte = 90 if channel == "defensive" else 75
    hold_days = 60 if channel == "defensive" else 45
    use_stop = channel == "main"
    expiry = entry_date + pd.Timedelta(days=dte)
    K1, K2 = float(S0), float(S0) * 1.10

    def value(S, date):
        T = max((expiry - date).days, 0) / 365.0
        return max(bs_call(S, K1, T, iv) - bs_call(S, K2, T, iv), 0.0)

    debit_mid = value(S0, entry_date)
    if debit_mid <= 0.01:
        return None
    sig_low = float(panel.low[i_sig, j])
    daily, sell_half_i, exit_i = [], None, None
    last_i = min(entry_i + hold_days, len(panel.idx) - 1)
    for i in range(entry_i, last_i + 1):
        S = panel.close[i, j]
        if not np.isfinite(S):
            continue
        v = value(float(S), panel.idx[i])
        daily.append((i, v * 100))
        if i == entry_i:
            continue
        if sell_half_i is None and v >= 3 * debit_mid:
            sell_half_i = i
        if (use_stop and S < sig_low) or i == entry_i + hold_days:
            exit_i = i
            break
    if not daily:
        return None
    open_ended = False
    if exit_i is None:
        exit_i = daily[-1][0]
        open_ended = exit_i < entry_i + hold_days
    daily = [(i, v) for i, v in daily if i <= exit_i]
    dmap = dict(daily)
    exit_mid = dmap[exit_i] / 100
    cost = debit_mid * (1 + cost_rate)
    if sell_half_i is not None and sell_half_i < exit_i:
        proceeds = 0.5 * dmap[sell_half_i] / 100 * (1 - cost_rate) \
            + 0.5 * exit_mid * (1 - cost_rate)
    else:
        sell_half_i = None
        proceeds = exit_mid * (1 - cost_rate)
    return {
        "ticker": panel.cols[j], "channel": channel, "tier": tier,
        "budget_pct": budget_pct, "sig_i": i_sig, "entry_i": entry_i,
        "entry_date": entry_date, "exit_i": exit_i,
        "exit_date": panel.idx[exit_i], "spot": float(S0), "iv": iv,
        "debit_mid": debit_mid, "cost_per_contract": cost * 100,
        "daily": daily, "sell_half_i": sell_half_i,
        "open_ended": open_ended, "ret": proceeds / cost - 1,
        "stopped": bool(use_stop and panel.close[exit_i, j] < sig_low
                        and exit_i < entry_i + hold_days),
        "dist": float(panel.dist[i_sig, j]),
        "prior": float(panel.dist_lag10[i_sig, j]),
        "vol_inherent": float(panel.vol_inherent[i_sig, j]),
        "cost_rate": cost_rate,
    }


def build_trades(panel, sector, iv_mult=IV_MULT, cost_rate=COST,
                 dual=True, rebound_from='low'):
    in_window = np.asarray((panel.idx >= START) & (panel.idx <= END))
    sharp = (panel.ret10 <= -0.08) | (panel.ret20 <= -0.12)
    main_mask = ((panel.dist >= -0.05) & (panel.dist <= -0.02) & sharp
                 & (panel.dist_lag10 >= 0.10))
    main_mask[~in_window] = False
    main_sigs = panel.extract(main_mask)
    trades, stats = [], {"main_raw": len(main_sigs), "unconfirmed": 0,
                         "remaining_skip": 0, "def_raw": 0}
    for i, j in main_sigs:
        trig = next((i + h for h in range(1, 6)
                     if i + h < len(panel.idx)
                     and np.isfinite(panel.close[i + h, j])
                     and panel.close[i + h, j] > panel.high[i, j]), None)
        if trig is None:
            stats["unconfirmed"] += 1
            continue
        entry_i = trig + 1
        if entry_i >= len(panel.idx) or not np.isfinite(panel.open[entry_i, j]):
            continue
        # remaining-space hard check
        ref = float(panel.low[i, j]) if rebound_from == 'low' else float(panel.close[i, j])
        rebound = float(panel.open[entry_i, j]) / ref - 1
        remaining = 0.10  # to +10% spread cap strike
        if dual and rebound_from != 'none' and remaining < rebound:
            stats["remaining_skip"] += 1
            continue
        vol = panel.vol_inherent[i, j]
        high_vol = np.isfinite(vol) and vol >= VOL_THRESH
        aggressive = panel.dist_lag10[i, j] >= 0.15
        tier = "aggressive" if aggressive else "routine"
        if dual:
            budget = (0.50 if aggressive else 0.35) if high_vol \
                else (0.35 if aggressive else 0.25)
        else:
            budget = 0.50 if aggressive else 0.35
        t = make_trade2(panel, i, j, entry_i, "main", tier, budget,
                        iv_mult, cost_rate)
        if t:
            t["rebound"] = rebound
            trades.append(t)
    if dual:
        def_mask = ((panel.dist <= -0.10) & (panel.vol_inherent < VOL_THRESH)
                    & sharp & (panel.dist_lag10 >= 0.10))
        def_mask[~in_window] = False
        def_sigs = panel.extract(def_mask)
        stats["def_raw"] = len(def_sigs)
        for i, j in def_sigs:
            t = make_trade2(panel, i, j, i + 1, "defensive", "routine",
                            0.35, iv_mult, cost_rate)
            if t:
                t["rebound"] = np.nan
                trades.append(t)
    return trades, stats


def account_sim(panel, trades):
    trades = sorted(trades, key=lambda t: (t["entry_i"],
                                           0 if t["channel"] == "main" else 1,
                                           -t["prior"]))
    cash, open_pos, taken = 1000.0, [], []
    skipped = {"budget": 0, "cash": 0}
    entry_by_day = {}
    for t in trades:
        entry_by_day.setdefault(t["entry_i"], []).append(t)
    equity_curve = []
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
            rec = {"trade": t, "n": n, "invested": invested,
                   "proceeds": 0.0}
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
    eqs = np.array([1000.0] + [e for _, e in equity_curve])
    peak = np.maximum.accumulate(eqs)
    for rec in taken:
        rec["pnl"] = rec["proceeds"] - rec["invested"]
    return {"final": float(eqs[-1]), "maxdd": float((eqs / peak - 1).min()),
            "taken": taken, "skipped": skipped,
            "equity_curve": equity_curve}


def report(label, panel, trades, stats):
    acct = account_sim(panel, trades)
    taken = acct["taken"]
    print(f"\n=== {label} ===")
    print(f"stats={stats}")
    print(f"candidate trades={len(trades)} "
          f"(main={sum(t['channel']=='main' for t in trades)}, "
          f"def={sum(t['channel']=='defensive' for t in trades)})")
    print(f"FINAL=${acct['final']:,.2f} ret={acct['final']/1000-1:+.1%} "
          f"maxDD={acct['maxdd']:.1%} taken={len(taken)} "
          f"skip={acct['skipped']}")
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
        print(f" ALL: win={(pnls>0).mean():.0%} avg_pnl=${pnls.mean():+,.0f}")
    return acct


def main():
    tickers, sector = fetch_lists()
    cache = os.path.join(BASE, "panel_cache.npz")
    if os.path.exists(cache):
        z = np.load(cache, allow_pickle=False)
        cols = [str(c) for c in z["cols"]]
        idx = pd.to_datetime([str(d) for d in z["idx"]])
        data = {t: pd.DataFrame({"open": z["open"][:, k],
                                 "high": z["high"][:, k],
                                 "low": z["low"][:, k],
                                 "close": z["close"][:, k]}, index=idx)
                for k, t in enumerate(cols)}
        print(f"loaded cache {len(data)}")
    else:
        data = load_data(tickers + ["SPY"])
        print(f"downloaded {len(data)}")
        cols = sorted(data.keys())
        close = pd.DataFrame({t: data[t]["close"] for t in cols})
        idx = close.index
        np.savez_compressed(
            cache, cols=np.array(cols),
            idx=np.array([str(d.date()) for d in idx]),
            open=pd.DataFrame({t: data[t]["open"] for t in cols}).reindex(idx).values,
            high=pd.DataFrame({t: data[t]["high"] for t in cols}).reindex(idx).values,
            low=pd.DataFrame({t: data[t]["low"] for t in cols}).reindex(idx).values,
            close=close.values)
    spy = data.pop("SPY", None)
    panel = Panel(data)
    print(f"panel {panel.close.shape} {panel.idx[0].date()}..{panel.idx[-1].date()}")
    if spy is not None:
        s = spy["close"].dropna()
        a = s[s.index <= START].iloc[-1]
        b = s[s.index <= END].iloc[-1]
        print(f"SPY {START.date()}..{END.date()}: {b/a-1:+.1%} ({a:.2f}->{b:.2f})")

    trades, stats = build_trades(panel, sector)
    acct = report("DUAL CHANNEL base", panel, trades, stats)
    print("\n--- taken trades ---")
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
    # skipped candidate detail (budget)
    print("\n--- candidate trades not taken count check ---")
    print(f"candidates {len(trades)} taken {len(acct['taken'])} "
          f"skipped {acct['skipped']}")

    # baseline A for reference
    trA, stA = build_trades(panel, sector, dual=False)
    report("BASELINE A main-only old sizing", panel, trA, stA)

    for rf in ('close', 'none'):
        tr, st = build_trades(panel, sector, rebound_from=rf)
        report(f"DUAL rebound_from={rf}", panel, tr, st)

    # sensitivities
    for label, kw in [("IV x0.8", dict(iv_mult=IV_MULT * 0.8)),
                      ("IV x1.2", dict(iv_mult=IV_MULT * 1.2)),
                      ("cost doubled 10%/side", dict(cost_rate=0.10))]:
        tr, st = build_trades(panel, sector, **kw)
        report(f"DUAL sensitivity {label}", panel, tr, st)


if __name__ == "__main__":
    main()
