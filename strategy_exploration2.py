"""Phase 2: selective/ranked versions of the four new directions.

Phase 1 (strategy_exploration.py) showed raw signal floods (100-650/yr)
with per-trade means +5..+16% vs V3.1 +50.7% -- theta eats small stock
drifts (+1..+7% fwd60). Account sims there take first-come signals,
which is arbitrary. Phase 2 tests whether selectivity fixes it:
 - stricter thresholds (gap>=8/10%, bw_pct<=5%, sector top1 + strong
   stock momentum, rv_pct<10% + trend)
 - shorter holds / DTE for momentum-type signals
 - weekly ranking: keep only top-2 signals per ISO week by conviction
   score, then $1,000 / 20% / concurrency-2 account sim
 - adverse sensitivity (cost 10%/side + IV path x0.85) on finalists
 - combined V3.1 + best selective candidate (ranked)
"""
import numpy as np
import pandas as pd

from defensive_deep_dip import END, fetch_lists
from strategy_exploration import Feat, acct, build, extract, line, make_trade, stock_fwd
from strategy_v3 import (LONG, START2, add_sector_features, confirmed_entry,
                         load_panel, signals as v3_signals, stats)


def ranked(trades, per_week=2):
    """Keep top `per_week` trades per ISO week by conviction (prior field)."""
    by = {}
    for t in trades:
        d = t["entry_date"]
        key = (d.isocalendar().year, d.isocalendar().week)
        by.setdefault(key, []).append(t)
    out = []
    for key in sorted(by):
        out += sorted(by[key], key=lambda t: -t["prior"])[:per_week]
    return sorted(out, key=lambda t: t["entry_i"])


def build_conv(panel, sigs, conv_fn, **kw):
    trades = []
    for i, j in sigs:
        t = make_trade(panel, i, j, i + 1, conviction=float(conv_fn(i, j)), **kw)
        if t:
            trades.append(t)
    return trades


def rline(panel, name, tl, t2):
    line(panel, name + " [all]", tl, t2)
    rl, r2 = ranked(tl), ranked(t2)
    print(f"{name+' [top2/wk]':44s} LONG {stats(rl)} | 2Y {stats(r2)}")
    print(f"{'':44s} acctL {acct(panel, rl)} | acct2Y {acct(panel, r2)}")
    return rl, r2


def main():
    tickers, sector = fetch_lists()
    panel = load_panel()
    add_sector_features(panel, sector)
    F = Feat(panel, sector)
    C = panel.close
    print("features done")

    print("\n== PEAD selective ==")
    for gap, hold, dte in [(0.08, 60, 90), (0.10, 45, 75), (0.08, 30, 60)]:
        m = (F.gap >= gap) & (F.relvol >= 2.0) & (F.dayret >= gap)
        sl, s2 = extract(panel, m, LONG), extract(panel, m, START2)
        conv = lambda i, j: F.gap[i, j]  # noqa: E731
        rline(panel, f"PEAD gap>={gap:.0%} hold{hold}",
              build_conv(panel, sl, conv, hold=hold, dte=dte, label="pead"),
              build_conv(panel, s2, conv, hold=hold, dte=dte, label="pead"))
    # PEAD + squeeze-like quality: gap>=8 and above EMA200 and dist200<25
    m = (F.gap >= 0.08) & (F.relvol >= 2.0) & (F.dayret >= 0.08) \
        & (F.dist200 > 0) & (F.dist200 < 0.25)
    sl, s2 = extract(panel, m, LONG), extract(panel, m, START2)
    pead_l = build_conv(panel, sl, lambda i, j: F.gap[i, j], hold=60, dte=90, label="pead")
    pead_2 = build_conv(panel, s2, lambda i, j: F.gap[i, j], hold=60, dte=90, label="pead")
    pead_rl, pead_r2 = rline(panel, "PEAD gap>=8% trend hold60", pead_l, pead_2)

    print("\n== Squeeze selective ==")
    for name, m, hold, dte in [
            ("bw<=5% break20 rv1.5 above200 hold60",
             (F.bw_pct <= 0.05) & (C > F.high20_prev) & (F.relvol >= 1.5) & (F.dist200 > 0), 60, 75),
            ("bw<=5% break20 rv1.5 above200 hold30",
             (F.bw_pct <= 0.05) & (C > F.high20_prev) & (F.relvol >= 1.5) & (F.dist200 > 0), 30, 60),
            ("bw<=10% break55 rv1.5 above200 hold60",
             (F.bw_pct <= 0.10) & (C > F.high55_prev) & (F.relvol >= 1.5) & (F.dist200 > 0), 60, 75)]:
        sl, s2 = extract(panel, m, LONG), extract(panel, m, START2)
        conv = lambda i, j: F.relvol[i, j] - F.bw_pct[i, j]  # noqa: E731
        tl = build_conv(panel, sl, conv, hold=hold, dte=dte, label="squeeze")
        t2 = build_conv(panel, s2, conv, hold=hold, dte=dte, label="squeeze")
        rl, r2 = rline(panel, "SQUEEZE " + name, tl, t2)
        if "bw<=5%" in name and hold == 60:
            sq_rl, sq_r2, sq_sl, sq_s2 = rl, r2, sl, s2

    print("\n== Sector momentum selective ==")
    dist50df = pd.DataFrame(F.dist50, index=panel.idx, columns=panel.cols)
    was_above = (dist50df.shift(1).rolling(10).max() > 0.03).values
    for name, m in [
            ("top1 fresh ret60>10%",
             (F.sec_rank60 < 1) & (np.abs(F.dist50) <= 0.03) & F.ema50_gt_200
             & (F.dist200 > 0) & was_above & (F.ret60 > 0.10)),
            ("top3 fresh ret60>15% rsi45-65",
             (F.sec_rank60 < 3) & (np.abs(F.dist50) <= 0.03) & F.ema50_gt_200
             & (F.dist200 > 0) & was_above & (F.ret60 > 0.15)
             & (F.rsi >= 45) & (F.rsi <= 65)),
            ("top3 dist50[-1,3%] ret60>10% hold30",
             (F.sec_rank60 < 3) & (F.dist50 >= -0.01) & (F.dist50 <= 0.03)
             & F.ema50_gt_200 & (F.dist200 > 0) & (F.ret60 > 0.10))]:
        hold = 30 if "hold30" in name else 60
        dte = 60 if hold == 30 else 75
        sl, s2 = extract(panel, m, LONG), extract(panel, m, START2)
        conv = lambda i, j: F.ret60[i, j] + F.sec_excess60[i, j]  # noqa: E731
        rline(panel, "SECMOM " + name,
              build_conv(panel, sl, conv, hold=hold, dte=dte, label="secmom"),
              build_conv(panel, s2, conv, hold=hold, dte=dte, label="secmom"))

    print("\n== Low RV selective ==")
    for name, m, struct in [
            ("rv<10% dist200[0,15%] spread",
             (F.rv_pct < 0.10) & (F.dist200 > 0) & (F.dist200 < 0.15), "spread"),
            ("rv<20% dist200[5,20%] ret60>0 spread",
             (F.rv_pct < 0.20) & (F.dist200 > 0.05) & (F.dist200 < 0.20)
             & (F.ret60 > 0), "spread"),
            ("rv<10% dist200[0,15%] naked call",
             (F.rv_pct < 0.10) & (F.dist200 > 0) & (F.dist200 < 0.15), "call")]:
        sl = extract(panel, m, LONG, cooldown=90)
        s2 = extract(panel, m, START2, cooldown=90)
        conv = lambda i, j: -F.rv_pct[i, j] + F.ret60[i, j]  # noqa: E731
        rline(panel, "LOWIV " + name,
              build_conv(panel, sl, conv, structure=struct, dte=90, label="lowiv"),
              build_conv(panel, s2, conv, structure=struct, dte=90, label="lowiv"))

    print("\n== Adverse sensitivity: cost10%/side + IV path x0.85 ==")
    # rebuild finalists with adverse params (same signals)
    m = (F.gap >= 0.08) & (F.relvol >= 2.0) & (F.dayret >= 0.08) \
        & (F.dist200 > 0) & (F.dist200 < 0.25)
    sl, s2 = extract(panel, m, LONG), extract(panel, m, START2)
    for nm, sigs, kw in [("PEAD adv LONG", sl, dict(hold=60, dte=90)),
                         ("PEAD adv 2Y", s2, dict(hold=60, dte=90)),
                         ("SQUEEZE adv LONG", sq_sl, dict(hold=60, dte=75)),
                         ("SQUEEZE adv 2Y", sq_s2, dict(hold=60, dte=75))]:
        tr = build_conv(panel, sigs, lambda i, j: 0.1,
                        cost_rate=0.10, iv_path_mult=0.85, **kw)
        print(f"{nm:20s} {stats(tr)} acct {acct(panel, ranked(tr))}")

    print("\n== Combined V3.1 + ranked selective candidates ==")
    sig_l, sig_2 = v3_signals(panel, LONG), v3_signals(panel, START2)

    def v31(sigs):
        out = []
        for i, j in sigs:
            if not (np.isfinite(panel.excess10[i, j]) and panel.excess10[i, j] >= -0.10):
                continue
            ei = confirmed_entry(panel, i, j)
            if ei is None:
                continue
            t = make_trade(panel, i, j, ei,
                           conviction=float(panel.dist_lag10[i, j]), label="v31")
            if t:
                out.append(t)
        return out
    v_l, v_2 = v31(sig_l), v31(sig_2)
    print(f"V3.1 alone acctL {acct(panel, v_l)} | acct2Y {acct(panel, v_2)}")
    for nm, rl, r2 in [("PEAD-ranked", pead_rl, pead_r2),
                       ("SQUEEZE-ranked", sq_rl, sq_r2)]:
        print(f"V3.1+{nm} acctL {acct(panel, v_l + rl)} | "
              f"acct2Y {acct(panel, v_2 + r2)}")
    print(f"V3.1+PEAD+SQUEEZE acctL {acct(panel, v_l + pead_rl + sq_rl)} | "
          f"acct2Y {acct(panel, v_2 + pead_r2 + sq_r2)}")


if __name__ == "__main__":
    main()
