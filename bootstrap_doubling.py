"""Bootstrap doubling-probability optimization for $1,000 EMA850 account.

Signals: current params (band -5%~-2%, sharp 10d<=-8%/20d<=-12%, prior10>=10%,
confirmation close>signal high within 5d, entry next open), 2019-2026.
Trade-level option returns BS-simulated (IV=30d RV*1.1, cost 5%/side) for
structure x DTE x take-profit combos. Regular tier always ATM/+10% spread;
structure choice applies to aggressive (>=15% prior) tier.
Paths: resample historical 252-trading-day windows (weekly starts) with
replacement, 2000 paths/combo, cash constraint + contract granularity
(single-contract premium > budget => skip), compounding on current equity.
"""
import math, pathlib, itertools, json
import numpy as np
import pandas as pd

R = 0.04
COST = 0.05
rng = np.random.default_rng(42)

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

def bs(S, K, T, vol):
    if T <= 0: return max(S - K, 0.0)
    vol = max(vol, 0.05)
    d1 = (math.log(S / K) + (R + vol**2 / 2) * T) / (vol * math.sqrt(T))
    d2 = d1 - vol * math.sqrt(T)
    cdf = lambda x: 0.5 * (1 + math.erf(x / math.sqrt(2)))
    return S * cdf(d1) - K * math.exp(-R * T) * cdf(d2)

# --- signals ---
mask = ((dist >= -0.05) & (dist <= -0.02)
        & ((ret10 <= -0.08) | (ret20 <= -0.12)) & (prior10 >= 0.10))
mask = np.nan_to_num(mask, nan=False)
mask[idx < pd.Timestamp("2019-01-01")] = False
sigs, last = [], np.full(len(cols), -10**9)
for i, j in zip(*np.where(mask)):
    if i - last[j] > 20:
        sigs.append((i, j)); last[j] = i
trades_sig = []
for i, j in sigs:
    trig = next((i + h for h in range(1, 6)
                 if i + h < len(idx) and C[i + h, j] > H[i, j]), None)
    if trig is None or trig + 1 >= len(idx):
        continue
    e = trig + 1
    if not np.isfinite(O[e, j]) or O[e, j] <= 0:
        continue
    trades_sig.append(dict(entry_i=e, j=j, prior=prior10[i, j], sig_low=L[i, j],
                           aggressive=prior10[i, j] >= 0.15))
print(f"raw signals {len(sigs)}, confirmed {len(trades_sig)}, "
      f"aggressive {sum(t['aggressive'] for t in trades_sig)}")
yrs = pd.Series([idx[t['entry_i']].year for t in trades_sig]).value_counts().sort_index()
print("confirmed by year:\n", yrs.to_dict())

STRUCTS = ["spread10", "spread17.5", "nakedATM", "nakedOTM5"]
DTES = [45, 60, 75, 90]
TPS = ["tp100half", "tp200half", "run300"]

def trade_return(t, struct, dte, tp):
    """Return (ret_on_premium, exit_offset_days, premium_per_contract_incl_cost)."""
    j, e = t["j"], t["entry_i"]
    S0 = O[e, j]
    if not t["aggressive"]:
        struct = "spread10"  # regular tier fixed
    K1 = round(S0 * 1.05) if struct == "nakedOTM5" else round(S0)
    K2 = round(S0 * (1.10 if struct == "spread10" else 1.175)) \
        if struct.startswith("spread") else None
    def val(S, days_left_cal, vol):
        T = max(days_left_cal, 0) / 365
        v = bs(S, K1, T, vol)
        if K2: v -= bs(S, K2, T, vol)
        return max(v, 0.0)
    vol0 = (rv30[e, j] if np.isfinite(rv30[e, j]) else 0.3) * 1.1
    prem = val(S0, dte, vol0) * 100 * (1 + COST)
    if prem <= 0:
        return None
    expiry_td = int(round(dte * 252 / 365))
    max_hold = min(45, expiry_td)
    realized_frac = 0.0   # proceeds as fraction of initial premium
    remaining = 1.0
    half_done = False
    tp_mult = {"tp100half": 2.0, "tp200half": 3.0, "run300": 4.0}[tp]
    for h in range(0, max_hold + 1):
        i = e + h
        if i >= len(idx):
            break
        S = C[i, j]
        if not np.isfinite(S):
            continue
        vol = (rv30[i, j] if np.isfinite(rv30[i, j]) else 0.3) * 1.1
        v = val(S, dte - h * 365 / 252, vol) * 100  # per contract, gross
        ratio = v / prem  # vs cost incl entry cost
        if tp == "run300" and ratio >= tp_mult:
            realized_frac += remaining * ratio * (1 - COST)
            return realized_frac - 1, h, prem
        if tp != "run300" and not half_done and ratio >= tp_mult:
            realized_frac += 0.5 * ratio * (1 - COST)
            remaining = 0.5
            half_done = True
        if S < t["sig_low"] or h == max_hold:
            realized_frac += remaining * ratio * (1 - COST)
            return realized_frac - 1, h, prem
    # ran out of data: mark at last
    return realized_frac + remaining * ratio * (1 - COST) - 1, max_hold, prem

# precompute returns[struct][dte][tp] = arrays ret, exit_off, prem
RET = {}
for struct, dte, tp in itertools.product(STRUCTS, DTES, TPS):
    rr, ee, pp = [], [], []
    for t in trades_sig:
        out = trade_return(t, struct, dte, tp)
        if out is None:
            rr.append(np.nan); ee.append(0); pp.append(np.inf)
        else:
            rr.append(out[0]); ee.append(out[1]); pp.append(out[2])
    RET[(struct, dte, tp)] = (np.array(rr), np.array(ee), np.array(pp))

entry_i = np.array([t["entry_i"] for t in trades_sig])
aggr = np.array([t["aggressive"] for t in trades_sig])
order = np.argsort(entry_i)
entry_i, aggr = entry_i[order], aggr[order]
for k in RET:
    RET[k] = tuple(a[order] for a in RET[k])

# windows: weekly starts, 252 trading days, full window within data
starts = np.arange(int(np.searchsorted(idx.values, np.datetime64("2019-01-01"))),
                   len(idx) - 252, 5)
win_trades = []
for s in starts:
    sel = np.where((entry_i >= s) & (entry_i < s + 252))[0]
    win_trades.append(sel)
counts = np.array([len(w) for w in win_trades])
print(f"windows {len(starts)}, trades/window median {np.median(counts):.0f} "
      f"p10 {np.percentile(counts,10):.0f} p90 {np.percentile(counts,90):.0f}")
maxlen = counts.max()

P = 2000
sampled = rng.integers(0, len(starts), P)
# padded trade-index matrix [P, maxlen], entry offsets
TIDX = np.full((P, maxlen), -1)
EOFF = np.zeros((P, maxlen), dtype=int)
for p, w in enumerate(sampled):
    sel = win_trades[w]
    TIDX[p, :len(sel)] = sel
    EOFF[p, :len(sel)] = entry_i[sel] - starts[w]

def run_combo(struct, dte, tp, frac_reg, frac_aggr, aggr_cap):
    ret, exit_off, prem = RET[(struct, dte, tp)]
    cash = np.full(P, 1000.0)
    peak = np.full(P, 1000.0)
    maxdd = np.zeros(P)
    # open positions: list of dicts of arrays (exit_off_abs, proceeds, cost, is_aggr)
    opens = []
    for k in range(maxlen):
        ti = TIDX[:, k]
        valid = ti >= 0
        if not valid.any():
            break
        eoff = EOFF[:, k]
        # release matured positions (exit <= this entry offset); settle all at end
        still = []
        for op in opens:
            done = op["exit"] <= eoff
            cash = cash + np.where(done, op["proceeds"], 0.0)
            if (~done).any():
                still.append({kk: np.where(done, 0, vv) if isinstance(vv, np.ndarray) else vv
                              for kk, vv in op.items()})
                still[-1]["exit"] = np.where(done, 10**9, op["exit"])
        opens = still
        open_cost = sum(op["cost"] for op in opens) if opens else np.zeros(P)
        equity = cash + open_cost
        peak = np.maximum(peak, equity)
        maxdd = np.minimum(maxdd, equity / peak - 1)
        ti_safe = np.where(valid, ti, 0)
        is_aggr = aggr[ti_safe]
        frac = np.where(is_aggr, frac_aggr, frac_reg)
        budget = frac * equity
        pr = prem[ti_safe]
        n = np.floor(np.minimum(budget, cash) / pr)
        if aggr_cap:
            n_aggr_open = sum(op["is_aggr"].astype(float) for op in opens) \
                if opens else np.zeros(P)
            blocked = is_aggr & (n_aggr_open >= 1)
            n = np.where(blocked, 0, n)
        n = np.where(valid & np.isfinite(ret[ti_safe]), n, 0)
        invested = np.where(n>0, n*np.where(np.isfinite(pr),pr,0), 0.0)
        cash = cash - invested
        proceeds = np.where(invested>0, invested*(1+np.maximum(np.nan_to_num(ret[ti_safe]),-1)), 0.0)
        opens.append(dict(exit=eoff + exit_off[ti_safe], proceeds=proceeds,
                          cost=invested, is_aggr=is_aggr & (n > 0)))
    for op in opens:
        cash = cash + op["proceeds"]
    peak = np.maximum(peak, cash)
    maxdd = np.minimum(maxdd, cash / peak - 1)
    return cash, maxdd

rows = []
for (fr, fa), struct, dte, tp, cap in itertools.product(
        [(0.25, 0.50), (0.35, 0.50), (0.50, 0.50)], STRUCTS, DTES, TPS, [True, False]):
    final, dd = run_combo(struct, dte, tp, fr, fa, cap)
    rows.append(dict(frac=f"{int(fr*100)}/{int(fa*100)}", struct=struct, dte=dte,
                     tp=tp, aggr_cap1=cap,
                     p_double=(final >= 2000).mean(), p_5k=(final >= 5000).mean(),
                     p_bust=(final <= 200).mean(), p_loss=(final < 1000).mean(),
                     median=np.median(final), p90=np.percentile(final, 90),
                     dd_med=np.median(dd)))
    print(rows[-1])
res = pd.DataFrame(rows)
out = pathlib.Path(__file__).parent / "results"
res.to_csv(out / "bootstrap_doubling.csv", index=False)
print(res.sort_values("p_double", ascending=False).head(15).to_string())
print("\ncurrent config:")
print(res[(res.frac == "25/50") & (res.struct == "spread17.5") &
          (res.dte == 75) & (res.tp == "tp100half")].to_string())
