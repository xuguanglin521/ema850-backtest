"""Past-year (2025-12-22..2026-12-22) full trade simulation of current EMA850 strategy.

$1,000 start. Signals: union S&P500+Nasdaq100, self-calc split-adj EMA850,
band -5%~-2%, sharp 10d<=-8% or 20d<=-12%, prior dist 10d ago >=10%
(>=15% aggressive tier), confirmation = close above signal-day high within
5 trading days, entry next open.
Options: BS-simulated (no historical quotes). IV = 30d realized vol * 1.1.
Regular tier: 25% of equity, ATM/+10% call spread, 75 DTE.
Aggressive tier: 50% of equity, ATM/+17.5% wide spread, 75 DTE.
Spread cost: 5% of premium each side (entry+exit). +100% -> sell half.
Exit: close below signal-day low, or 45 trading days held, or expiry.
Cash constraint: premium occupies cash; skip signal if insufficient cash.
"""
import math
import pathlib
import numpy as np
import pandas as pd
class _Norm:
    @staticmethod
    def cdf(x):
        return 0.5 * (1 + math.erf(x / math.sqrt(2)))


norm = _Norm()

START, END = pd.Timestamp("2025-12-22"), pd.Timestamp("2026-12-22")
R = 0.04

data = pd.read_pickle(pathlib.Path.home() /
                      "workspace/robinhood-ema850/union_daily_2010_2026_splitadj.pkl")
tickers = sorted(set(data.columns.get_level_values(0)))
close = pd.DataFrame({t: data[t]["Close"] for t in tickers}).dropna(how="all")
open_ = pd.DataFrame({t: data[t]["Open"] for t in tickers}).reindex(close.index)
high = pd.DataFrame({t: data[t]["High"] for t in tickers}).reindex(close.index)
low = pd.DataFrame({t: data[t]["Low"] for t in tickers}).reindex(close.index)
idx, cols = close.index, list(close.columns)
C, O, H, L = close.values, open_.values, high.values, low.values

ema = close.ewm(span=850, adjust=False, min_periods=850).mean()
dist = (close / ema - 1).values
ret10 = (close / close.shift(10) - 1).values
ret20 = (close / close.shift(20) - 1).values
prior10 = pd.DataFrame(dist, index=idx).shift(10).values
logret = np.log(close / close.shift(1))
rv30 = (logret.rolling(30).std() * np.sqrt(252)).values


def bs_call(S, K, T, vol):
    if T <= 0:
        return max(S - K, 0.0)
    vol = max(vol, 0.05)
    d1 = (math.log(S / K) + (R + vol**2 / 2) * T) / (vol * math.sqrt(T))
    d2 = d1 - vol * math.sqrt(T)
    return S * norm.cdf(d1) - K * math.exp(-R * T) * norm.cdf(d2)


def find_signals():
    mask = ((dist >= -0.05) & (dist <= -0.02)
            & ((ret10 <= -0.08) | (ret20 <= -0.12)) & (prior10 >= 0.10))
    mask = np.nan_to_num(mask, nan=False)
    sigs, last = [], np.full(len(cols), -10**9)
    rows, js = np.where(mask)
    for i, j in zip(rows, js):
        if idx[i] < START - pd.Timedelta(days=30) or idx[i] > END:
            continue
        if i - last[j] > 20:  # cooldown, same as optimize.py
            sigs.append((i, j))
            last[j] = i
    # confirmation + entry
    out = []
    for i, j in sigs:
        trig = next((i + h for h in range(1, 6)
                     if i + h < len(idx) and C[i + h, j] > H[i, j]), None)
        if trig is None or trig + 1 >= len(idx):
            out.append(dict(sig_i=i, j=j, confirmed=False))
            continue
        e = trig + 1
        if idx[e] < START or idx[e] > END:
            out.append(dict(sig_i=i, j=j, confirmed=True, entry_i=e, outside=True))
            continue
        out.append(dict(sig_i=i, j=j, confirmed=True, entry_i=e,
                        prior=prior10[i, j], sig_low=L[i, j]))
    return out


def simulate(iv_mult=1.1, cost=0.05, verbose=False):
    cash, equity_curve = 1000.0, []
    positions, trades, skipped = [], [], []
    signals = [s for s in find_signals() if s.get("confirmed") and not s.get("outside")]
    unconfirmed = [s for s in find_signals() if not s.get("confirmed")]
    by_entry = {}
    for s in signals:
        by_entry.setdefault(s["entry_i"], []).append(s)
    # aggressive first when same-day entries compete for cash
    for k in by_entry:
        by_entry[k].sort(key=lambda s: -s["prior"])

    start_i = int(np.searchsorted(idx.values, np.datetime64(START)))
    end_i = len(idx) - 1

    def pos_value(p, i):
        S = C[i, p["j"]]
        if not np.isfinite(S):
            S = p["entry_px"]
        T = max(p["expiry_i"] - i, 0) / 252
        vol = (rv30[i, p["j"]] if np.isfinite(rv30[i, p["j"]]) else 0.3) * iv_mult
        v = bs_call(S, p["K1"], T, vol) - bs_call(S, p["K2"], T, vol)
        return max(v, 0.0) * 100 * p["contracts"]

    for i in range(start_i, end_i + 1):
        # exits / take-profit (checked at close)
        for p in list(positions):
            val = pos_value(p, i)
            held = i - p["entry_i"]
            reason = None
            if not p["half_sold"] and val >= 2 * p["cost_basis"]:
                sell_val = val / 2 * (1 - cost)
                cash += sell_val
                p["realized"] += sell_val - p["cost_basis"] / 2
                p["contracts"] /= 2
                p["cost_basis"] /= 2
                p["half_sold"] = True
                val = pos_value(p, i)
            if C[i, p["j"]] < p["sig_low"]:
                reason = "跌破信号低点"
            elif held >= 45:
                reason = "持有满45日"
            elif i >= p["expiry_i"]:
                reason = "到期"
            if reason:
                proceeds = val * (1 - cost)
                cash += proceeds
                pnl = p["realized"] + proceeds - p["cost_basis"]
                trades.append(dict(ticker=cols[p["j"]], tier=p["tier"],
                                   entry=str(idx[p["entry_i"]].date()),
                                   exit=str(idx[i].date()), reason=reason,
                                   invested=p["invested"], pnl=pnl,
                                   half=p["half_sold"]))
                positions.remove(p)
        # entries at open
        equity = cash + sum(pos_value(p, i) for p in positions)
        for s in by_entry.get(i, []):
            j, S = s["j"], O[i, s["j"]]
            if not np.isfinite(S) or S <= 0:
                skipped.append((str(idx[i].date()), cols[j], "无开盘价"))
                continue
            aggressive = s["prior"] >= 0.15
            frac = 0.50 if aggressive else 0.25
            width = 0.175 if aggressive else 0.10
            budget = frac * equity
            vol = (rv30[i, j] if np.isfinite(rv30[i, j]) else 0.3) * iv_mult
            K1 = round(S)  # ATM approx
            K2 = round(S * (1 + width))
            prem = (bs_call(S, K1, 75 / 365, vol)
                    - bs_call(S, K2, 75 / 365, vol)) * 100
            prem_cost = prem * (1 + cost)
            n = int(budget // prem_cost)
            if n < 1:
                skipped.append((str(idx[i].date()), cols[j],
                                f"单张权利金${prem_cost:.0f}超预算${budget:.0f}"))
                continue
            total = n * prem_cost
            if total > cash:
                n = int(cash // prem_cost)
                if n < 1:
                    skipped.append((str(idx[i].date()), cols[j], "现金不足(持仓占用)"))
                    continue
                total = n * prem_cost
            cash -= total
            positions.append(dict(j=j, entry_i=i, entry_px=S, K1=K1, K2=K2,
                                  contracts=float(n), cost_basis=total,
                                  invested=total, realized=0.0, half_sold=False,
                                  sig_low=s["sig_low"],
                                  expiry_i=i + 53,  # ~75 calendar days
                                  tier="激进≥15%" if aggressive else "常规"))
            equity = cash + sum(pos_value(p, i) for p in positions)
        equity_curve.append((idx[i], cash + sum(pos_value(p, i) for p in positions)))

    # mark open positions at end
    open_val = sum(pos_value(p, end_i) * (1 - cost) for p in positions)
    final = cash + open_val
    for p in positions:
        trades.append(dict(ticker=cols[p["j"]], tier=p["tier"],
                           entry=str(idx[p["entry_i"]].date()), exit="年末未平仓",
                           reason="年末市值", invested=p["invested"],
                           pnl=p["realized"] + pos_value(p, end_i) * (1 - cost)
                           - p["cost_basis"], half=p["half_sold"]))
    eq = pd.Series([v for _, v in equity_curve], index=[d for d, _ in equity_curve])
    dd = (eq / eq.cummax() - 1).min()
    return dict(final=final, max_dd=dd, trades=trades, skipped=skipped,
                n_signals=len(signals), n_unconfirmed=len(unconfirmed), eq=eq)


if __name__ == "__main__":
    base = simulate()
    print(f"确认信号 {base['n_signals']}，未确认放弃 {base['n_unconfirmed']}，"
          f"跳过 {len(base['skipped'])}，实际交易 {len(base['trades'])}")
    print(f"$1000 -> ${base['final']:.2f}  ({base['final']/10-100:+.1f}%)  "
          f"最大回撤 {base['max_dd']*100:.1f}%")
    for t in base["trades"]:
        print(t)
    print("skipped:", base["skipped"])
    for label, kw in [("IV-20%", dict(iv_mult=0.88)), ("IV+20%", dict(iv_mult=1.32)),
                      ("价差成本翻倍", dict(cost=0.10))]:
        r = simulate(**kw)
        print(label, f"${r['final']:.2f}", f"回撤{r['max_dd']*100:.1f}%")
    # SPY comparison
    import yfinance as yf
    spy = yf.download("SPY", start="2025-12-19", end="2026-12-23",
                      auto_adjust=True, progress=False)["Close"].squeeze().dropna()
    s0 = float(spy[spy.index <= START].iloc[-1])
    s1 = float(spy.iloc[-1])
    print(f"SPY {spy.index[spy.index<=START][-1].date()} {s0:.2f} -> "
          f"{spy.index[-1].date()} {s1:.2f}  {s1/s0-1:+.2%}")
