"""Defensive deep-dip channel + elasticity filter backtest.

Question (Guanglin, 2026-12-23): experiment account wants elasticity.
- Main channel: high-volatility stocks only?
- Defensive (low-vol) stocks: only if they fall >=10% below EMA850,
  enter immediately (no confirmation) buying naked ATM calls. Does it work?

Methodology consistent with prior work:
- Universe: current S&P 500 + Nasdaq-100 union (Wikipedia lists fetched live).
- Self-calculated EMA850 on split-adjusted (NOT dividend-adjusted) daily closes,
  warm-up from 2010. Yahoo chart quote OHLC is split-adjusted.
- Main signal: dist in [-5%,-2%], ret10<=-8% or ret20<=-12%,
  dist 10 trading days ago >= +10% (>=15% aggressive tier), cooldown 20d.
  Confirmation: close above signal-day high within 5 trading days, entry next open.
- Elasticity: realized vol over 60 trading days ending 10 trading days before
  signal day (inherent vol, excluding the drop itself), annualized.
  High elasticity >= 30%; low-vol (defensive-eligible) < 30%.
- Defensive deep-dip: low-vol, dist <= -10%, entry next open, no confirmation,
  naked ATM call. Variants test retaining sharp-drop / prior conditions;
  D2/D3 also require fresh break (dist 10d ago > -10%).
- Options: Black-Scholes simulation, IV = 30d realized vol at entry x 1.1,
  r=4%, q=0, 75 calendar DTE, spread cost 5% of premium per side.
  Main channel: ATM/+10% call spread. Defensive: naked ATM call.
  Exit: +200% sell half; close below signal-day low; or 45 trading days.
- $1,000 account: routine budget 35% of equity, aggressive tier 50%;
  contracts = floor(budget / cost per contract); 0 contracts => skip (counted).
  Cash constraint for concurrency.
- Window: signals 2024-12-23..2026-12-22 (past two years). Extra context
  run 2019-2026 labelled as such.

Note: written fresh 2026-12-23 (does not import strategy.py); downloads data
from Yahoo chart API and caches arrays in panel_cache.npz (not committed).
"""
import concurrent.futures as cf
import datetime as dt
import json
import math
import os
import urllib.request

import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.abspath(__file__))
START = pd.Timestamp("2024-12-23")
END = pd.Timestamp("2026-12-22")
VOL_THRESH = 0.30


def fetch_lists():
    for fname, url in (("sp500.html", "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"),
                       ("ndx2.html", "https://en.wikipedia.org/wiki/List_of_NASDAQ-100_companies")):
        path = os.path.join(BASE, fname)
        if not os.path.exists(path):
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=30) as r:
                open(path, "wb").write(r.read())
    sp = pd.read_html(os.path.join(BASE, "sp500.html"))[0]
    ndx = pd.read_html(os.path.join(BASE, "ndx2.html"))[0]
    sector = {str(s).replace(".", "-"): sec for s, sec in zip(sp["Symbol"], sp["GICS Sector"])}
    tickers = sorted(set([str(s).replace(".", "-") for s in sp["Symbol"]] +
                         [str(t).replace(".", "-") for t in ndx["Ticker"]]))
    return tickers, sector


def fetch_one(sym):
    p1 = int(dt.datetime(2010, 1, 1, tzinfo=dt.timezone.utc).timestamp())
    p2 = int(dt.datetime(2026, 12, 23, tzinfo=dt.timezone.utc).timestamp())
    url = (f"https://query2.finance.yahoo.com/v8/finance/chart/{sym}"
           f"?period1={p1}&period2={p2}&interval=1d&events=splits")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            d = json.load(r)
        res = d["chart"]["result"][0]
        ts = res["timestamp"]
        q = res["indicators"]["quote"][0]
        idx = pd.to_datetime([dt.datetime.fromtimestamp(t, dt.timezone.utc).date() for t in ts])
        df = pd.DataFrame({"open": q["open"], "high": q["high"], "low": q["low"],
                           "close": q["close"]}, index=idx)
        df = df[~df.index.duplicated(keep="last")].sort_index()
        return sym, df
    except Exception:
        return sym, None


def load_data(tickers):
    out = {}
    with cf.ThreadPoolExecutor(max_workers=10) as ex:
        for sym, df in ex.map(fetch_one, tickers):
            if df is not None and len(df) > 900:
                out[sym] = df
    return out


class Panel:
    def __init__(self, data):
        self.cols = sorted(data.keys())
        close = pd.DataFrame({t: data[t]["close"] for t in self.cols})
        self.idx = close.index
        self.open = pd.DataFrame({t: data[t]["open"] for t in self.cols}).reindex(self.idx).values
        self.high = pd.DataFrame({t: data[t]["high"] for t in self.cols}).reindex(self.idx).values
        self.low = pd.DataFrame({t: data[t]["low"] for t in self.cols}).reindex(self.idx).values
        self.close = close.values
        ema = close.ewm(span=850, adjust=False, min_periods=850).mean()
        dist = close / ema - 1
        self.dist = dist.values
        self.dist_lag10 = dist.shift(10).values
        self.ret10 = (close / close.shift(10) - 1).values
        self.ret20 = (close / close.shift(20) - 1).values
        logret = np.log(close / close.shift(1))
        self.vol_inherent = (logret.rolling(60).std() * math.sqrt(252)).shift(10).values
        self.vol30 = (logret.rolling(30).std() * math.sqrt(252)).values

    def extract(self, mask, cooldown=20):
        mask = np.nan_to_num(mask, nan=False)
        out, last = [], np.full(len(self.cols), -10**9)
        rows, cols_idx = np.where(mask)
        for i, j in zip(rows, cols_idx):
            if i - last[j] > cooldown:
                out.append((int(i), int(j)))
                last[j] = i
        return out


def ncdf(x):
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def bs_call(S, K, T, sigma, r=0.04):
    if T <= 0 or sigma <= 0 or S <= 0:
        return max(S - K, 0.0)
    d1 = (math.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * math.sqrt(T))
    d2 = d1 - sigma * math.sqrt(T)
    return S * ncdf(d1) - K * math.exp(-r * T) * ncdf(d2)


def make_trade(panel, i_sig, j, entry_i, structure, tier, use_stop=True, hold_days=45):
    if entry_i >= len(panel.idx):
        return None
    S0 = panel.open[entry_i, j]
    if not np.isfinite(S0) or S0 <= 0:
        return None
    iv_base = panel.vol30[entry_i - 1, j]
    if not np.isfinite(iv_base) or iv_base <= 0:
        return None
    iv = float(iv_base) * 1.1
    entry_date = panel.idx[entry_i]
    expiry = entry_date + pd.Timedelta(days=75)
    K1, K2 = float(S0), float(S0) * 1.10

    def value(S, date):
        T = max((expiry - date).days, 0) / 365.0
        v = bs_call(S, K1, T, iv)
        if structure == "spread":
            v -= bs_call(S, K2, T, iv)
        return max(v, 0.0)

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
    exit_mid = dict(daily)[exit_i] / 100
    cost = debit_mid * 1.05
    if sell_half_i is not None and sell_half_i < exit_i:
        sh_mid = dict(daily)[sell_half_i] / 100
        proceeds = 0.5 * sh_mid * 0.95 + 0.5 * exit_mid * 0.95
    else:
        sell_half_i = None
        proceeds = exit_mid * 0.95
    return {
        "ticker": panel.cols[j], "sig_i": i_sig, "entry_i": entry_i,
        "entry_date": entry_date, "exit_i": exit_i, "exit_date": panel.idx[exit_i],
        "structure": structure, "tier": tier, "spot": float(S0), "iv": iv,
        "debit_mid": debit_mid, "cost_per_contract": cost * 100,
        "daily": daily, "sell_half_i": sell_half_i, "open_ended": open_ended,
        "ret": proceeds / cost - 1,
        "stopped": bool(use_stop and panel.close[exit_i, j] < sig_low
                        and exit_i < entry_i + hold_days),
        "dist": float(panel.dist[i_sig, j]),
        "prior": float(panel.dist_lag10[i_sig, j]) if np.isfinite(panel.dist_lag10[i_sig, j]) else np.nan,
        "vol_inherent": float(panel.vol_inherent[i_sig, j]),
    }


def fwd_stats(panel, entries):
    out = {}
    for h in (40, 60):
        rs = []
        for ei, j in entries:
            xi = ei + h
            if xi < len(panel.idx) and np.isfinite(panel.open[ei, j]) and np.isfinite(panel.close[xi, j]):
                rs.append(panel.close[xi, j] / panel.open[ei, j] - 1)
        rs = np.array(rs)
        out[h] = (len(rs), rs.mean() if len(rs) else np.nan,
                  np.median(rs) if len(rs) else np.nan,
                  (rs > 0).mean() if len(rs) else np.nan)
    return out


def account_sim(panel, trades, label):
    trades = sorted(trades, key=lambda t: (t["entry_i"], t["ticker"]))
    cash, open_pos, taken = 1000.0, [], []
    skipped_budget = skipped_cash = 0
    entry_by_day = {}
    for t in trades:
        entry_by_day.setdefault(t["entry_i"], []).append(t)
    equity_curve = []
    start_i = min([t["entry_i"] for t in trades], default=len(panel.idx) - 1)
    for i in range(start_i, len(panel.idx)):
        for t in entry_by_day.get(i, []):
            book = cash + sum(p["cost_basis"] for p in open_pos)
            pct = 0.50 if t["tier"] == "aggressive" else 0.35
            n_by_budget = int((pct * book) // t["cost_per_contract"])
            n_by_cash = int(cash // t["cost_per_contract"])
            n = min(n_by_budget, n_by_cash)
            if n <= 0:
                if n_by_budget <= 0:
                    skipped_budget += 1
                else:
                    skipped_cash += 1
                continue
            cash -= n * t["cost_per_contract"]
            open_pos.append({"trade": t, "remaining": n,
                             "cost_basis": n * t["cost_per_contract"]})
            taken.append((t, n))
        still = []
        for p in open_pos:
            t, daily = p["trade"], dict(p["trade"]["daily"])
            if t["sell_half_i"] == i and p["remaining"] >= 2:
                sell_n = p["remaining"] // 2
                cash += sell_n * daily[i] * 0.95
                p["cost_basis"] *= (p["remaining"] - sell_n) / p["remaining"]
                p["remaining"] -= sell_n
            if t["exit_i"] == i:
                cash += p["remaining"] * daily[i] * 0.95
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
    return {"label": label, "final": float(eqs[-1]),
            "maxdd": float((eqs / peak - 1).min()),
            "taken": taken, "skipped_budget": skipped_budget,
            "skipped_cash": skipped_cash, "equity_curve": equity_curve}


def summarize(name, panel, trades, entries):
    fs = fwd_stats(panel, entries)
    rets = np.array([t["ret"] for t in trades]) if trades else np.array([])
    acct = account_sim(panel, trades, name)
    print(f"\n=== {name} ===")
    print(f"trades(signals entered)={len(trades)}")
    for h in (40, 60):
        n, m, med, w = fs[h]
        print(f" stock fwd{h}: n={n} mean={m:+.2%} median={med:+.2%} win={w:.1%}")
    if len(rets):
        print(f" option per-trade: mean={rets.mean():+.1%} median={np.median(rets):+.1%} "
              f"win={(rets > 0).mean():.1%}")
    print(f" $1000 acct: final=${acct['final']:,.2f} maxDD={acct['maxdd']:.1%} "
          f"taken={len(acct['taken'])} skip_budget={acct['skipped_budget']} "
          f"skip_cash={acct['skipped_cash']}")
    return {"name": name, "n": len(trades), "fwd": fs, "acct": acct, "trades": trades}


def main():
    tickers, sector = fetch_lists()
    print(f"universe tickers: {len(tickers)}")
    cache = os.path.join(BASE, "panel_cache.npz")
    if os.path.exists(cache):
        z = np.load(cache, allow_pickle=False)
        cols = [str(c) for c in z["cols"]]
        idx = pd.to_datetime([str(d) for d in z["idx"]])
        data = {t: pd.DataFrame({"open": z["open"][:, k], "high": z["high"][:, k],
                                 "low": z["low"][:, k], "close": z["close"][:, k]},
                                index=idx) for k, t in enumerate(cols)}
        print(f"loaded cache: {len(data)} tickers")
    else:
        data = load_data(tickers + ["SPY"])
        print(f"downloaded with >900 bars: {len(data)}")
        cols = sorted(data.keys())
        close = pd.DataFrame({t: data[t]["close"] for t in cols})
        idx = close.index
        np.savez_compressed(
            cache, cols=np.array(cols), idx=np.array([str(d.date()) for d in idx]),
            open=pd.DataFrame({t: data[t]["open"] for t in cols}).reindex(idx).values,
            high=pd.DataFrame({t: data[t]["high"] for t in cols}).reindex(idx).values,
            low=pd.DataFrame({t: data[t]["low"] for t in cols}).reindex(idx).values,
            close=close.values)
    spy = data.pop("SPY", None)
    panel = Panel(data)
    print(f"panel {panel.close.shape}, {panel.idx[0].date()}..{panel.idx[-1].date()}")
    if spy is not None:
        s = spy["close"].dropna()
        a, b = s[s.index <= START].iloc[-1], s[s.index <= END].iloc[-1]
        print(f"SPY {START.date()}..{END.date()}: {b / a - 1:+.1%} ({a:.2f}->{b:.2f})")

    in_window = np.asarray((panel.idx >= START) & (panel.idx <= END))
    in_long = np.asarray((panel.idx >= pd.Timestamp("2019-01-01")) & (panel.idx <= END))
    sharp = (panel.ret10 <= -0.08) | (panel.ret20 <= -0.12)
    main_base = ((panel.dist >= -0.05) & (panel.dist <= -0.02) & sharp
                 & (panel.dist_lag10 >= 0.10))
    main_mask = main_base.copy()
    main_mask[~in_window] = False
    main_sigs = panel.extract(main_mask)
    print(f"main raw signals in window: {len(main_sigs)}")

    def confirmed_trades(sigs, vol_filter=None):
        trades, entries, unconfirmed = [], [], 0
        for i, j in sigs:
            if vol_filter is not None and not vol_filter(panel.vol_inherent[i, j]):
                continue
            trig = next((i + h for h in range(1, 6)
                         if i + h < len(panel.idx) and np.isfinite(panel.close[i + h, j])
                         and panel.close[i + h, j] > panel.high[i, j]), None)
            if trig is None:
                unconfirmed += 1
                continue
            tier = "aggressive" if panel.dist_lag10[i, j] >= 0.15 else "routine"
            t = make_trade(panel, i, j, trig + 1, "spread", tier)
            if t:
                t["sector"] = sector.get(panel.cols[j], "NDX-only")
                trades.append(t)
                entries.append((trig + 1, j))
        return trades, entries, unconfirmed

    trA, enA, uncA = confirmed_trades(main_sigs)
    print(f"A unconfirmed abandoned: {uncA}")
    trB, enB, uncB = confirmed_trades(main_sigs, lambda v: np.isfinite(v) and v >= VOL_THRESH)
    trLow, enLow, _ = confirmed_trades(main_sigs, lambda v: np.isfinite(v) and v < VOL_THRESH)
    print(f"B unconfirmed: {uncB}; low-vol main trades excluded: {len(trLow)}")

    lowvol = panel.vol_inherent < VOL_THRESH
    def_base = (panel.dist <= -0.10) & lowvol
    variants = {
        "D1 sharp+prior": def_base & sharp & (panel.dist_lag10 >= 0.10),
        "D2 sharp only": def_base & sharp & (panel.dist_lag10 > -0.10),
        "D3 deep only": def_base & (panel.dist_lag10 > -0.10),
        "D1-sector": def_base & sharp & (panel.dist_lag10 >= 0.10),
    }
    def_trades = {}
    for name, mask in variants.items():
        m = mask.copy()
        m[~in_window] = False
        sigs = panel.extract(m)
        if name == "D1-sector":
            sigs = [(i, j) for i, j in sigs
                    if sector.get(panel.cols[j]) in ("Health Care", "Utilities", "Consumer Staples")]
        trades, entries = [], []
        for i, j in sigs:
            t = make_trade(panel, i, j, i + 1, "call", "routine")
            if t:
                t["sector"] = sector.get(panel.cols[j], "NDX-only")
                trades.append(t)
                entries.append((i + 1, j))
        def_trades[name] = (trades, entries, sigs)
        print(f"{name}: raw signals={len(sigs)} trades={len(trades)}")

    results = {}
    results["A"] = summarize("A current rules (all)", panel, trA, enA)
    results["B"] = summarize("B elasticity filter vol>=30%", panel, trB, enB)
    results["LowMain"] = summarize("low-vol main excluded by B", panel, trLow, enLow)
    trD, enD, _ = def_trades["D1 sharp+prior"]
    results["D"] = summarize("D defensive deep-dip D1", panel, trD, enD)
    results["C"] = summarize("C = B + defensive D1", panel, trB + trD, enB + enD)
    for name in ("D2 sharp only", "D3 deep only", "D1-sector"):
        tr, en, _ = def_trades[name]
        results[name] = summarize(f"defensive {name}", panel, tr, en)

    for key in ("B", "LowMain", "D"):
        print(f"\n--- trades {key} ---")
        for t in sorted(results[key]["trades"], key=lambda x: x["entry_date"]):
            print(f"{t['entry_date'].date()} {t['ticker']:6s} {t.get('sector', ''):22s} "
                  f"dist={t['dist']:+.1%} prior={t['prior']:+.1%} vol={t['vol_inherent']:.0%} "
                  f"spot=${t['spot']:.2f} debit=${t['debit_mid']:.2f} ret={t['ret']:+.0%} "
                  f"{'OPEN' if t['open_ended'] else ''}")

    # Defensive D1 exit/structure sensitivities
    print("\n=== defensive D1 sensitivities ===")
    for wname, win in (("2yr", in_window), ("2019-2026", in_long)):
        m = variants["D1 sharp+prior"].copy()
        m[~win] = False
        sigs = panel.extract(m)
        configs = [
            ("naked direct stop45 (rule as stated)", dict(structure="call", use_stop=True, hold_days=45), False),
            ("naked direct no-stop 45d", dict(structure="call", use_stop=False, hold_days=45), False),
            ("naked direct no-stop 60d", dict(structure="call", use_stop=False, hold_days=60), False),
            ("spread direct stop45", dict(structure="spread", use_stop=True, hold_days=45), False),
            ("spread direct no-stop 60d", dict(structure="spread", use_stop=False, hold_days=60), False),
            ("naked confirmed stop45", dict(structure="call", use_stop=True, hold_days=45), True),
        ]
        for cname, kw, confirm in configs:
            trades, entries = [], []
            for i, j in sigs:
                ei = i + 1
                if confirm:
                    trig = next((i + h for h in range(1, 6)
                                 if i + h < len(panel.idx) and np.isfinite(panel.close[i + h, j])
                                 and panel.close[i + h, j] > panel.high[i, j]), None)
                    if trig is None:
                        continue
                    ei = trig + 1
                t = make_trade(panel, i, j, ei, tier="routine", **kw)
                if t:
                    trades.append(t)
                    entries.append((ei, j))
            summarize(f"{wname} D1 {cname}", panel, trades, entries)
            if trades:
                print(f"  stopped share={np.mean([t['stopped'] for t in trades]):.0%} "
                      f"median IV={np.median([t['iv'] for t in trades]):.0%} "
                      f"median debit/spot={np.median([t['debit_mid'] / t['spot'] for t in trades]):.1%}")

    # Elasticity threshold sensitivity
    print("\n=== elasticity threshold sensitivity ===")
    for thr in (0.25, 0.30, 0.35, 0.40):
        tr, en, _ = confirmed_trades(main_sigs, lambda v, thr=thr: np.isfinite(v) and v >= thr)
        summarize(f"2yr B vol>={thr:.0%}", panel, tr, en)

    # Longer context 2019-2026
    print("\n=== longer context 2019-2026 ===")
    for name in ("D1 sharp+prior", "D2 sharp only", "D3 deep only"):
        m = variants[name].copy()
        m[~in_long] = False
        sigs = panel.extract(m)
        trades, entries = [], []
        for i, j in sigs:
            t = make_trade(panel, i, j, i + 1, "call", "routine")
            if t:
                trades.append(t)
                entries.append((i + 1, j))
        summarize(f"2019-2026 defensive {name}", panel, trades, entries)
    mm = main_base.copy()
    mm[~in_long] = False
    sigs = panel.extract(mm)
    tr, en, unc = confirmed_trades(sigs)
    print(f"2019-2026 main raw={len(sigs)} unconfirmed={unc}")
    summarize("2019-2026 main A", panel, tr, en)
    trB2, enB2, _ = confirmed_trades(sigs, lambda v: np.isfinite(v) and v >= VOL_THRESH)
    summarize("2019-2026 main B high-vol", panel, trB2, enB2)
    trL2, enL2, _ = confirmed_trades(sigs, lambda v: np.isfinite(v) and v < VOL_THRESH)
    summarize("2019-2026 main low-vol", panel, trL2, enL2)


if __name__ == "__main__":
    main()
