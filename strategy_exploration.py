"""Five-direction strategy exploration (Guanglin, 2026-12-23).

Authorized: open-minded bold strategy design + GitHub backtest, all five:
 1. PEAD (post-earnings drift) -- earnings dates/EPS surprise not available
    (yfinance not installed, Nasdaq API timeout, Yahoo quoteSummary 401),
    so proxy: gap-up >=5% + relative volume >=2x (labelled proxy).
 2. Volatility squeeze breakout (Bollinger bandwidth / ATR percentile).
 3. Sector rotation momentum pullback to EMA50.
 4. Low realized-vol percentile (IV proxy) + above EMA200, buy call/spread.
 5. V3.1 variants: +RSI<35, +volume expansion, deep-ITM vs spread,
    confirmation variants.

Common basis (same as V3.1): S&P500+Nasdaq100 union current constituents,
self-calculated split-adjusted panel (panel_cache.npz) + volume_cache.npz
(fetch_volume.py), BS options IV=30d RV x1.1, r=4%, cost 5%/side,
ATM/+10% spread 75 DTE default, hold 60 trading days, +200% sell half,
no stop, $1,000 account 20% budget concurrency 2. Deviations per strategy
labelled. Long sample signals 2019-2026 for parameter choice, last two
years (2024-12-23..2026-12-22) validation. Entry next open after signal
close (no lookahead). Per-ticker cooldown to avoid overlapping duplicates.
"""
import math
import os

import numpy as np
import pandas as pd

from defensive_deep_dip import BASE, END, bs_call, fetch_lists
from strategy_v3 import (LONG, START2, account_sim, add_sector_features,
                         confirmed_entry, load_panel, signals as v3_signals,
                         stats)

BUDGET = lambda t: 0.20  # noqa: E731
CONC = 2


def pct_rank(mat, win=252, minp=200):
    """Trailing percentile rank of each cell vs own past `win` rows (incl)."""
    n, m = mat.shape
    out = np.full_like(mat, np.nan, dtype=float)
    for i in range(minp, n):
        lo = max(0, i - win + 1)
        w = mat[lo:i + 1]
        cur = mat[i]
        valid = np.isfinite(w)
        cnt = valid.sum(axis=0)
        le = np.nansum((w <= cur) & valid, axis=0)
        out[i] = np.where((cnt >= minp) & np.isfinite(cur), le / np.maximum(cnt, 1), np.nan)
    return out


class Feat:
    def __init__(self, panel, sector):
        idx, cols = panel.idx, panel.cols
        close = pd.DataFrame(panel.close, index=idx, columns=cols)
        open_ = pd.DataFrame(panel.open, index=idx, columns=cols)
        high = pd.DataFrame(panel.high, index=idx, columns=cols)
        low = pd.DataFrame(panel.low, index=idx, columns=cols)
        z = np.load(os.path.join(BASE, "volume_cache.npz"), allow_pickle=False)
        vcols = [str(c) for c in z["cols"]]
        vol = pd.DataFrame(z["volume"], index=idx, columns=vcols)[cols]
        self.panel, self.sector = panel, sector
        self.gap = (open_ / close.shift(1) - 1).values
        self.dayret = (close / close.shift(1) - 1).values
        med20 = vol.shift(1).rolling(20).median()
        self.relvol = (vol / med20).values
        ema50 = close.ewm(span=50, adjust=False, min_periods=50).mean()
        ema200 = close.ewm(span=200, adjust=False, min_periods=200).mean()
        self.dist50 = (close / ema50 - 1).values
        self.dist200 = (close / ema200 - 1).values
        self.ema50_gt_200 = (ema50 > ema200).values
        # RSI14 (Wilder)
        d = close.diff()
        gain = d.clip(lower=0).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
        loss = (-d.clip(upper=0)).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
        self.rsi = (100 - 100 / (1 + gain / loss.replace(0, np.nan))).values
        # Bollinger bandwidth 20d
        sma20 = close.rolling(20).mean()
        bw = (4 * close.rolling(20).std() / sma20).values
        self.bw_pct = pct_rank(bw)
        # ATR14 / close
        tr = pd.concat([high - low, (high - close.shift(1)).abs(),
                        (low - close.shift(1)).abs()], axis=1)
        # proper TR per column:
        tr = np.maximum(high.values - low.values,
                        np.maximum(np.abs(high.values - np.roll(close.values, 1, axis=0)),
                                   np.abs(low.values - np.roll(close.values, 1, axis=0))))
        tr[:1] = np.nan
        atr = pd.DataFrame(tr, index=idx, columns=cols).ewm(
            alpha=1 / 14, adjust=False, min_periods=14).mean()
        self.atr_pct = pct_rank((atr / close).values)
        self.rv_pct = pct_rank(panel.vol30.copy())
        self.ret60 = (close / close.shift(60) - 1).values
        self.ret20s = (close / close.shift(20) - 1).values
        self.high20_prev = high.shift(1).rolling(20).max().values
        self.high55_prev = high.shift(1).rolling(55).max().values
        self.close_v, self.open_v = panel.close, panel.open
        # sector median ret60 + SPY ret60 -> sector excess rank per day
        spy = pd.Series(panel.spy_close, index=idx)
        spy60 = (spy / spy.shift(60) - 1).values
        ret60df = pd.DataFrame(self.ret60, index=idx, columns=cols)
        sec_of = {t: sector.get(t, "NDX-only") for t in cols}
        self.sec_excess60 = np.full_like(self.ret60, np.nan)
        sec_med = {}
        for sec in set(sec_of.values()):
            mem = [t for t in cols if sec_of[t] == sec]
            if len(mem) < 5:
                continue
            sec_med[sec] = ret60df[mem].median(axis=1).values - spy60
        # rank sectors per day (1 = strongest)
        secs = list(sec_med)
        mat = np.vstack([sec_med[s] for s in secs])  # sec x day
        order = np.argsort(-np.nan_to_num(mat, nan=-9), axis=0)
        rank = np.empty_like(order)
        for dcol in range(mat.shape[1]):
            rank[order[:, dcol], dcol] = np.arange(len(secs))
        self.sec_rank60 = np.full_like(self.ret60, np.nan)
        for si, sec in enumerate(secs):
            mem = [cols.index(t) for t in cols if sec_of[t] == sec]
            self.sec_rank60[:, mem] = rank[si][:, None]
            self.sec_excess60[:, mem] = sec_med[sec][:, None]


def make_trade(panel, i_sig, j, entry_i, structure="spread", dte=75, hold=60,
               sell_half_mult=3.0, cost_rate=0.05, iv_mult=1.1,
               iv_path_mult=1.0, conviction=0.10, label=""):
    if entry_i >= len(panel.idx):
        return None
    S0 = panel.open[entry_i, j]
    iv_base = panel.vol30[entry_i - 1, j]
    if not np.isfinite(S0) or S0 <= 0 or not np.isfinite(iv_base) or iv_base <= 0:
        return None
    iv = float(iv_base) * iv_mult
    entry_date = panel.idx[entry_i]
    expiry = entry_date + pd.Timedelta(days=dte)
    if structure == "spread":
        K1, K2 = float(S0), float(S0) * 1.10
    elif structure == "deepitm":
        K1, K2 = float(S0) * 0.85, None
    elif structure == "call":
        K1, K2 = float(S0), None
    else:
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
        if i == entry_i + hold:
            exit_i = i
            break
    if not daily:
        return None
    if exit_i is None:
        exit_i = daily[-1][0]
    daily = [(i, v) for i, v in daily if i <= exit_i]
    dmap = dict(daily)
    exit_mid = dmap[exit_i] / 100
    cost = debit * (1 + cr)
    if sell_half_i is not None and sell_half_i < exit_i:
        proceeds = 0.5 * dmap[sell_half_i] / 100 * (1 - cr) + 0.5 * exit_mid * (1 - cr)
    else:
        sell_half_i = None
        proceeds = exit_mid * (1 - cr)
    return {"ticker": panel.cols[j], "sig_i": i_sig, "entry_i": entry_i,
            "entry_date": entry_date, "exit_i": exit_i,
            "exit_date": panel.idx[exit_i], "structure": structure,
            "spot": float(S0), "iv": iv, "debit": debit,
            "cost_per_contract": cost * 100, "daily": daily,
            "sell_half_i": sell_half_i, "open_ended": exit_i < entry_i + hold,
            "ret": proceeds / cost - 1, "cost_rate": cr,
            "prior": conviction, "budget_pct": 0.20, "label": label}


def extract(panel, mask, start, cooldown=60):
    in_win = np.asarray((panel.idx >= start) & (panel.idx <= END))
    m = np.nan_to_num(mask, nan=False).copy()
    m[~in_win] = False
    return panel.extract(m, cooldown=cooldown)


def build(panel, sigs, entry_delay=1, filt=None, **kw):
    trades = []
    for i, j in sigs:
        if filt and not filt(i, j):
            continue
        t = make_trade(panel, i, j, i + entry_delay, **kw)
        if t:
            trades.append(t)
    return trades


def acct(panel, trades):
    if not trades:
        return "acct n/a"
    a = account_sim(panel, trades, budget_fn=BUDGET, concurrency=CONC)
    return (f"$1000->{a['final']:,.0f} DD={a['maxdd']:.0%} "
            f"taken={len(a['taken'])} skip={a['skipped']}")


def line(panel, name, tl, t2, raw_l=None, raw_2=None):
    yrs_l = (END - LONG).days / 365.25
    freq = f"{len(tl)/yrs_l:.0f}/yr" if tl else "-"
    print(f"{name:44s} LONG {stats(tl)} {freq} | 2Y {stats(t2)}")
    print(f"{'':44s} acctL {acct(panel, tl)} | acct2Y {acct(panel, t2)}")


def stock_fwd(panel, sigs, hold=60, entry_delay=1):
    rs = []
    for i, j in sigs:
        ei, xi = i + entry_delay, i + entry_delay + hold
        if xi < len(panel.idx) and np.isfinite(panel.open[ei, j]) and np.isfinite(panel.close[xi, j]):
            rs.append(panel.close[xi, j] / panel.open[ei, j] - 1)
    rs = np.array(rs)
    if not len(rs):
        return "stockfwd n=0"
    return (f"stock fwd{hold} n={len(rs)} mean={rs.mean():+.1%} "
            f"med={np.median(rs):+.1%} win={(rs>0).mean():.0%}")


def main():
    tickers, sector = fetch_lists()
    panel = load_panel()
    add_sector_features(panel, sector)
    print(f"panel {panel.close.shape} {panel.idx[0].date()}..{panel.idx[-1].date()}")
    F = Feat(panel, sector)
    print("features done")
    C, H = panel.close, panel.high

    # ---------- 1. PEAD proxy ----------
    print("\n== 1. PEAD proxy: gap-up + relvol (spread75) ==")
    for gap, rv, hold, dte in [(0.05, 2.0, 45, 75), (0.05, 2.0, 60, 90),
                               (0.05, 2.0, 30, 60), (0.03, 2.0, 45, 75),
                               (0.08, 2.0, 45, 75), (0.05, 1.5, 45, 75),
                               (0.05, 3.0, 45, 75)]:
        mask = (F.gap >= gap) & (F.relvol >= rv) & (F.dayret >= gap)
        sl, s2 = extract(panel, mask, LONG), extract(panel, mask, START2)
        kw = dict(hold=hold, dte=dte, label="pead")
        line(panel, f"gap>={gap:.0%} relvol>={rv} hold{hold}",
             build(panel, sl, **kw), build(panel, s2, **kw))
        print(f"{'':44s} {stock_fwd(panel, sl, hold)} | {stock_fwd(panel, s2, hold)}")
    # PEAD refinements on base
    base_mask = (F.gap >= 0.05) & (F.relvol >= 2.0) & (F.dayret >= 0.05)
    sl, s2 = extract(panel, base_mask, LONG), extract(panel, base_mask, START2)
    for name, filt in [
            ("+aboveEMA200", lambda i, j: F.dist200[i, j] > 0),
            ("+dist200<20%", lambda i, j: F.dist200[i, j] < 0.20),
            ("+close>open", lambda i, j: C[i, j] > panel.open[i, j]),
            ("+gap5-10% only", lambda i, j: F.gap[i, j] <= 0.10)]:
        line(panel, f"PEAD base {name}",
             build(panel, sl, filt=filt, hold=45), build(panel, s2, filt=filt, hold=45))
    line(panel, "PEAD base entry+5d",
         build(panel, sl, entry_delay=6, hold=45), build(panel, s2, entry_delay=6, hold=45))
    line(panel, "PEAD base naked call DTE75 hold45",
         build(panel, sl, structure="call", hold=45),
         build(panel, s2, structure="call", hold=45))

    # ---------- 2. Squeeze breakout ----------
    print("\n== 2. Squeeze breakout (spread75 hold60) ==")
    for pct, hi, rv in [(0.10, 20, 0), (0.10, 20, 1.5), (0.05, 20, 1.5),
                        (0.20, 20, 1.5), (0.10, 55, 1.5)]:
        himat = F.high20_prev if hi == 20 else F.high55_prev
        mask = (F.bw_pct <= pct) & (C > himat) & (F.dayret > 0)
        if rv:
            mask &= F.relvol >= rv
        sl, s2 = extract(panel, mask, LONG), extract(panel, mask, START2)
        line(panel, f"bw_pct<={pct:.0%} break{hi}d relvol>={rv}",
             build(panel, sl, label="squeeze"), build(panel, s2, label="squeeze"))
        print(f"{'':44s} {stock_fwd(panel, sl)} | {stock_fwd(panel, s2)}")
    mask = (F.atr_pct <= 0.10) & (C > F.high20_prev) & (F.relvol >= 1.5)
    sl, s2 = extract(panel, mask, LONG), extract(panel, mask, START2)
    line(panel, "atr_pct<=10% break20d relvol>=1.5",
         build(panel, sl, label="squeeze"), build(panel, s2, label="squeeze"))
    mask = (F.bw_pct <= 0.10) & (C > F.high20_prev) & (F.relvol >= 1.5) & (F.dist200 > 0)
    sl, s2 = extract(panel, mask, LONG), extract(panel, mask, START2)
    line(panel, "bw<=10% break20 relvol1.5 +aboveEMA200",
         build(panel, sl, label="squeeze"), build(panel, s2, label="squeeze"))

    # ---------- 3. Sector momentum pullback ----------
    print("\n== 3. Sector momentum pullback EMA50 (spread75 hold60) ==")
    for topn, band in [(3, 0.03), (3, 0.02), (5, 0.03), (3, 0.05), (1, 0.03)]:
        mask = ((F.sec_rank60 < topn) & (np.abs(F.dist50) <= band)
                & F.ema50_gt_200 & (F.dist200 > 0))
        sl, s2 = extract(panel, mask, LONG), extract(panel, mask, START2)
        line(panel, f"sector top{topn} |dist50|<={band:.0%}",
             build(panel, sl, label="secmom"), build(panel, s2, label="secmom"))
        print(f"{'':44s} {stock_fwd(panel, sl)} | {stock_fwd(panel, s2)}")
    # fresh pullback: dist50 was >3% within prior 10d, now in band; stock ret60>0
    dist50df = pd.DataFrame(F.dist50, index=panel.idx, columns=panel.cols)
    was_above = (dist50df.shift(1).rolling(10).max() > 0.03).values
    mask = ((F.sec_rank60 < 3) & (np.abs(F.dist50) <= 0.03) & F.ema50_gt_200
            & (F.dist200 > 0) & was_above & (F.ret60 > 0))
    sl, s2 = extract(panel, mask, LONG), extract(panel, mask, START2)
    line(panel, "top3 fresh pullback ret60>0",
         build(panel, sl, label="secmom"), build(panel, s2, label="secmom"))
    mask2 = mask & (F.rsi >= 40) & (F.rsi <= 60)
    sl, s2 = extract(panel, mask2, LONG), extract(panel, mask2, START2)
    line(panel, "top3 fresh +RSI40-60",
         build(panel, sl, label="secmom"), build(panel, s2, label="secmom"))

    # ---------- 4. Low RV percentile ----------
    print("\n== 4. Low RV pct (IV proxy) + above EMA200 ==")
    for pct in (0.20, 0.10, 0.30):
        mask = (F.rv_pct < pct) & (F.dist200 > 0) & (F.dist200 < 0.15)
        sl = extract(panel, mask, LONG, cooldown=90)
        s2 = extract(panel, mask, START2, cooldown=90)
        line(panel, f"rv_pct<{pct:.0%} spread DTE90 hold60",
             build(panel, sl, dte=90, label="lowiv"),
             build(panel, s2, dte=90, label="lowiv"))
        print(f"{'':44s} {stock_fwd(panel, sl)} | {stock_fwd(panel, s2)}")
    mask = (F.rv_pct < 0.20) & (F.dist200 > 0) & (F.dist200 < 0.15)
    sl = extract(panel, mask, LONG, cooldown=90)
    s2 = extract(panel, mask, START2, cooldown=90)
    line(panel, "rv<20% naked ATM call DTE90",
         build(panel, sl, structure="call", dte=90, label="lowiv"),
         build(panel, s2, structure="call", dte=90, label="lowiv"))
    line(panel, "rv<20% spread iv_mult1.4 (IV>RV sens)",
         build(panel, sl, dte=90, iv_mult=1.4, label="lowiv"),
         build(panel, s2, dte=90, iv_mult=1.4, label="lowiv"))
    line(panel, "rv<20% spread iv_path x1.2 (vol expand)",
         build(panel, sl, dte=90, iv_path_mult=1.2, label="lowiv"),
         build(panel, s2, dte=90, iv_path_mult=1.2, label="lowiv"))
    mask = (F.rv_pct < 0.20) & (F.dist200 > 0) & (F.ret60 > 0.05)
    sl = extract(panel, mask, LONG, cooldown=90)
    s2 = extract(panel, mask, START2, cooldown=90)
    line(panel, "rv<20% +ret60>5% spread DTE90",
         build(panel, sl, dte=90, label="lowiv"),
         build(panel, s2, dte=90, label="lowiv"))

    # ---------- 5. V3.1 variants ----------
    print("\n== 5. V3.1 main variants (excess>=-10pp) ==")
    sig_l = v3_signals(panel, LONG)
    sig_2 = v3_signals(panel, START2)
    exc = lambda i, j: np.isfinite(panel.excess10[i, j]) and panel.excess10[i, j] >= -0.10  # noqa: E731

    def v3_build(sigs, filt=None, entry="confirm", **kw):
        trades = []
        for i, j in sigs:
            if not exc(i, j):
                continue
            if filt and not filt(i, j):
                continue
            if entry == "confirm":
                ei = confirmed_entry(panel, i, j)
                if ei is None:
                    continue
            elif entry == "confirm3":
                ei = confirmed_entry(panel, i, j, confirm_days=3)
                if ei is None:
                    continue
            elif entry == "confirm_delay2":
                ei = confirmed_entry(panel, i, j)
                if ei is None:
                    continue
                ei += 2
            elif entry == "direct":
                ei = i + 1
            elif entry == "stab3":  # enter i+4 if no close below signal low in 3d
                if any(panel.close[i + h, j] < panel.low[i, j] for h in (1, 2, 3)
                       if i + h < len(panel.idx)):
                    continue
                ei = i + 4
            t = make_trade(panel, i, j, ei,
                           conviction=float(panel.dist_lag10[i, j]),
                           label="v31", **kw)
            if t:
                trades.append(t)
        return trades

    relvol10max = pd.DataFrame(F.relvol, index=panel.idx,
                               columns=panel.cols).rolling(10).max().values
    variants = [
        ("V3.1 base", None, "confirm", {}),
        ("+RSI<35", lambda i, j: F.rsi[i, j] < 35, "confirm", {}),
        ("+RSI<30", lambda i, j: F.rsi[i, j] < 30, "confirm", {}),
        ("+relvol_sig>=1.5", lambda i, j: F.relvol[i, j] >= 1.5, "confirm", {}),
        ("+relvol10max>=2", lambda i, j: relvol10max[i, j] >= 2, "confirm", {}),
        ("+RSI<35 & relvol10max>=2",
         lambda i, j: F.rsi[i, j] < 35 and relvol10max[i, j] >= 2, "confirm", {}),
        ("deepitm K0.85 sellhalf+100%", None, "confirm",
         dict(structure="deepitm", sell_half_mult=2.0)),
        ("naked ATM call", None, "confirm", dict(structure="call")),
        ("entry direct", None, "direct", {}),
        ("entry confirm3", None, "confirm3", {}),
        ("entry confirm+delay2", None, "confirm_delay2", {}),
        ("entry stab3", None, "stab3", {}),
    ]
    v31_l = v31_2 = None
    for name, filt, entry, kw in variants:
        tl, t2 = v3_build(sig_l, filt, entry, **kw), v3_build(sig_2, filt, entry, **kw)
        if name == "V3.1 base":
            v31_l, v31_2 = tl, t2
        line(panel, name, tl, t2)

    # ---------- 6. Complementarity / combined ----------
    print("\n== 6. Signal-month coverage & combined portfolio ==")
    def months(trades):
        return set((t["entry_date"].year, t["entry_date"].month) for t in trades)
    # rebuild headline candidates (base definitions)
    cand = {}
    m = (F.gap >= 0.05) & (F.relvol >= 2.0) & (F.dayret >= 0.05)
    cand["PEAD"] = (build(panel, extract(panel, m, LONG), hold=45, label="pead"),
                    build(panel, extract(panel, m, START2), hold=45, label="pead"))
    m = (F.bw_pct <= 0.10) & (C > F.high20_prev) & (F.relvol >= 1.5) & (F.dist200 > 0)
    cand["SQUEEZE"] = (build(panel, extract(panel, m, LONG), label="squeeze"),
                       build(panel, extract(panel, m, START2), label="squeeze"))
    m = ((F.sec_rank60 < 3) & (np.abs(F.dist50) <= 0.03) & F.ema50_gt_200
         & (F.dist200 > 0) & was_above & (F.ret60 > 0))
    cand["SECMOM"] = (build(panel, extract(panel, m, LONG), label="secmom"),
                      build(panel, extract(panel, m, START2), label="secmom"))
    m = (F.rv_pct < 0.20) & (F.dist200 > 0) & (F.dist200 < 0.15)
    cand["LOWIV"] = (build(panel, extract(panel, m, LONG, cooldown=90), dte=90, label="lowiv"),
                     build(panel, extract(panel, m, START2, cooldown=90), dte=90, label="lowiv"))
    all_months = pd.period_range(LONG, END, freq="M")
    v31_m = months(v31_l)
    print(f"V3.1 main: {len(v31_l)} trades, active months {len(v31_m)}/{len(all_months)}")
    for name, (tl, t2) in cand.items():
        mm = months(tl)
        print(f"{name}: {len(tl)} trades, active months {len(mm)}/{len(all_months)}, "
              f"months V3.1 silent but {name} active: {len(mm - v31_m)}, "
              f"union coverage {len(mm | v31_m)}/{len(all_months)}")
        comb_l, comb_2 = v31_l + tl, v31_2 + t2
        print(f"  V3.1+{name} acctL {acct(panel, comb_l)} | acct2Y {acct(panel, comb_2)}")
    # all combined
    comb_l = v31_l + sum((v[0] for v in cand.values()), [])
    comb_2 = v31_2 + sum((v[1] for v in cand.values()), [])
    print(f"V3.1+ALL acctL {acct(panel, comb_l)} | acct2Y {acct(panel, comb_2)}")
    # adverse sensitivity on headline candidates
    print("\n== adverse sensitivity cost10% + IV crush x0.85 (long) ==")
    for name, (tl, t2) in cand.items():
        print(name, "base", stats(tl))


if __name__ == "__main__":
    main()
