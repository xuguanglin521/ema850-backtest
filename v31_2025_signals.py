"""V3.1 signal list for calendar 2025 (Guanglin question 2026-12-23).

V3.1 production spec: dual channel (main dist -5..-2% confirm entry;
defensive low-vol dist <=-10% direct entry), sharp drop ret10<=-8% or
ret20<=-12%, prior dist_lag10 >= +10%, excess10 (stock ret10 - GICS
sector median ret10) >= -10pp, ATM/+10% call spread BS sim
(IV=30d RV x1.1, cost 5%/side), main 75 DTE / defensive 90 DTE,
no stop, hold 60 trading days, +200% sell half.
Account: $1,000 start 2025-01-01, single-trade 20% budget,
concurrency <= 2, unaffordable skipped (account_sim logic, instrumented
to record per-trade status; final value cross-checked vs account_sim).

Signal extraction uses continuous 20-trading-day per-ticker cooldown
over full history, then filters signal date into 2025 (production
scanning does not reset cooldown at year boundary).
"""
import os

import numpy as np
import pandas as pd

from defensive_deep_dip import VOL_THRESH, fetch_lists
from strategy_v3 import (account_sim, add_sector_features, confirmed_entry,
                         load_panel, make_trade, stats)

Y2025 = (pd.Timestamp("2025-01-01"), pd.Timestamp("2025-12-31"))


def channel_signals(panel, channel):
    sharp = (panel.ret10 <= -0.08) | (panel.ret20 <= -0.12)
    if channel == "main":
        mask = (panel.dist >= -0.05) & (panel.dist <= -0.02)
    else:
        mask = (panel.dist <= -0.10) & (panel.vol_inherent < VOL_THRESH)
    mask = mask & sharp & (panel.dist_lag10 >= 0.10)
    raw = panel.extract(mask)  # continuous cooldown
    lo, hi = Y2025
    raw25 = [(i, j) for i, j in raw if lo <= panel.idx[i] <= hi]
    kept = [(i, j) for i, j in raw25
            if np.isfinite(panel.excess10[i, j]) and panel.excess10[i, j] >= -0.10]
    return raw25, kept


def instrumented_account(panel, trades, capital=1000.0):
    """account_sim replica recording per-trade outcome; assert same final."""
    ref = account_sim(panel, trades, budget_fn=lambda t: 0.20, concurrency=2)
    trades = sorted(trades, key=lambda t: (t["entry_i"], -t["prior"]))
    cash, open_pos, taken = capital, [], []
    status = {}
    entry_by_day = {}
    for t in trades:
        entry_by_day.setdefault(t["entry_i"], []).append(t)
    equity = []
    start_i = min(t["entry_i"] for t in trades)
    for i in range(start_i, len(panel.idx)):
        for t in entry_by_day.get(i, []):
            key = id(t)
            if len(open_pos) >= 2:
                status[key] = "跳过·并发已满2"
                continue
            book = cash + sum(p["cost_basis"] for p in open_pos)
            n = min(int((0.20 * book) // t["cost_per_contract"]),
                    int(cash // t["cost_per_contract"]))
            if n <= 0:
                status[key] = ("跳过·单张超20%预算"
                               if int((0.20 * book) // t["cost_per_contract"]) <= 0
                               else "跳过·现金不足")
                continue
            invested = n * t["cost_per_contract"]
            cash -= invested
            rec = {"trade": t, "n": n, "invested": invested, "proceeds": 0.0}
            open_pos.append({"trade": t, "remaining": n,
                             "cost_basis": invested, "rec": rec})
            taken.append(rec)
            status[key] = f"成交{n}张"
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
        # stop once all 2025 trades exited and past year end
        if panel.idx[i] > Y2025[1] and not open_pos and i >= max(t["exit_i"] for t in trades):
            break
    eqs = np.array([capital] + [e for _, e in equity])
    peak = np.maximum.accumulate(eqs)
    for rec in taken:
        rec["pnl"] = rec["proceeds"] - rec["invested"]
    out = {"final": float(eqs[-1]), "maxdd": float((eqs / peak - 1).min()),
           "taken": taken, "status": status, "equity": equity}
    assert abs(out["final"] - ref["final"]) < 0.01, (out["final"], ref["final"])
    assert len(taken) == len(ref["taken"])
    return out


def main():
    tickers, sector = fetch_lists()
    panel = load_panel()
    add_sector_features(panel, sector)
    print(f"panel {panel.close.shape} {panel.idx[0].date()}..{panel.idx[-1].date()}")

    rows, trades = [], []
    counts = {}
    for channel, dte in (("main", 75), ("defensive", 90)):
        raw25, kept = channel_signals(panel, channel)
        counts[channel] = (len(raw25), len(kept))
        print(f"{channel}: raw2025={len(raw25)} after excess>=-10pp={len(kept)}")
        for i, j in kept:
            if channel == "main":
                ei = confirmed_entry(panel, i, j)
            else:
                ei = i + 1
            row = {
                "channel": "主" if channel == "main" else "防御",
                "ticker": panel.cols[j],
                "sector": panel.sector.get(panel.cols[j], ""),
                "sig_date": panel.idx[i],
                "sig_close": float(panel.close[i, j]),
                "dist": float(panel.dist[i, j]),
                "prior": float(panel.dist_lag10[i, j]),
                "excess10": float(panel.excess10[i, j]),
                "ret10": float(panel.ret10[i, j]),
                "ret20": float(panel.ret20[i, j]),
                "vol": float(panel.vol_inherent[i, j]),
                "entry_date": None, "entry_price": None, "stock60": None,
                "spread_ret": None, "debit": None, "cost_contract": None,
                "status": "未确认·放弃" if ei is None else None,
                "trade": None,
            }
            if ei is not None:
                t = make_trade(panel, i, j, ei, dte=dte, exit_rule="nostop60")
                if t is None:
                    row["status"] = "无法定价·跳过"
                else:
                    t["channel"] = channel
                    trades.append(t)
                    row.update({
                        "entry_date": t["entry_date"], "entry_price": t["spot"],
                        "stock60": float(panel.close[t["exit_i"], j]) / t["spot"] - 1,
                        "spread_ret": t["ret"], "debit": t["debit"],
                        "cost_contract": t["cost_per_contract"], "trade": t,
                    })
            rows.append(row)

    rows.sort(key=lambda r: (r["sig_date"], r["ticker"]))
    trades.sort(key=lambda t: (t["entry_i"], -t["prior"]))
    acct = instrumented_account(panel, trades)
    for r in rows:
        if r["trade"] is not None:
            r["status"] = acct["status"][id(r["trade"])]

    # summaries
    confirmed = [r for r in rows if r["trade"] is not None]
    taken_recs = acct["taken"]
    taken_trades = [rec["trade"] for rec in taken_recs]
    def summ(ts):
        if not ts:
            return "n=0"
        r = np.array([t["ret"] for t in ts])
        return (f"n={len(r)} mean={r.mean():+.1%} med={np.median(r):+.1%} "
                f"win={(r > 0).mean():.0%}")
    print(f"signals kept={len(rows)} confirmed={len(confirmed)} "
          f"unconfirmed={len(rows)-len(confirmed)}")
    print(f"all confirmed trades: {summ(trades)}")
    print(f"taken: {summ(taken_trades)} final=${acct['final']:,.2f} "
          f"maxDD={acct['maxdd']:.1%} taken={len(taken_recs)}")
    skip_reasons = {}
    for r in confirmed:
        if not r["status"].startswith("成交"):
            skip_reasons[r["status"]] = skip_reasons.get(r["status"], 0) + 1
    print("skips:", skip_reasons)
    # SPY 2025
    spy = pd.Series(panel.spy_close, index=panel.idx)
    spy25 = spy[(spy.index >= "2024-12-31") & (spy.index <= "2025-12-31")]
    print(f"SPY 2025: {spy25.iloc[-1]/spy25.iloc[0]-1:+.1%} "
          f"({spy25.index[0].date()} {spy25.iloc[0]:.2f} -> "
          f"{spy25.index[-1].date()} {spy25.iloc[-1]:.2f})")
    apr = [r for r in rows if r["sig_date"].month == 4]
    print(f"April signals: {len(apr)}: {[r['ticker'] for r in apr]}")
    by_month = pd.Series([r["sig_date"].month for r in rows]).value_counts().sort_index()
    print("by month:", dict(by_month))

    # ---- markdown report ----
    L = []
    L.append("# V3.1 在 2025 年的操作机会全清单（2026-12-23）\n")
    L.append("Guanglin 问：按 V3.1 策略，去年（2025 年）会有哪几只股票出现"
             "操作机会。用现有框架（S&P 500 + Nasdaq-100 并集、自算 "
             "split-adjusted EMA850、BS 期权模拟）跑 2025-01-01..2025-12-31。\n")
    L.append("**口径**：双通道（主通道距 EMA850 -5%~-2% 等确认入场；防御"
             "低波动通道 ≤-10% 直接入场）；急跌 10 日 ≥8% 或 20 日 ≥12%；"
             "prior = 信号日 10 个交易日前距离 ≥+10%（≥15% 激进档）；"
             "错杀过滤 excess10 ≥ -10pp；ATM/+10% call 价差，主 75 DTE / "
             "防御 90 DTE，IV=30 日已实现波动×1.1，成本 5%/边，不设止损"
             "持有 60 个交易日，+200% 卖半。每股 20 个交易日冷却（连续"
             "计算、不在年初重置）。账户 $1,000 于 2025 年初起步，单笔 "
             "20% 预算、并发上限 2、买不起跳过。股票 60 日涨幅 = 入场价"
             "到入场后第 60 个交易日收盘。\n")
    n_main_raw, n_main = counts["main"]
    n_def_raw, n_def = counts["defensive"]
    r_all = np.array([t["ret"] for t in trades]) if trades else np.array([])
    r_taken = np.array([t["ret"] for t in taken_trades]) if taken_trades else np.array([])
    L.append("## 汇总\n")
    L.append(f"- 信号（过错杀过滤）：**{len(rows)} 个**"
             f"（主通道 {n_main}，防御通道 {n_def}）；"
             f"过滤前主 {n_main_raw} / 防御 {n_def_raw}。")
    L.append(f"- 主通道确认入场 {len(confirmed)} 个"
             f"（未确认放弃 {len(rows)-len(confirmed)} 个）。")
    L.append(f"- $1,000 账户实际成交 **{len(taken_recs)} 笔**；"
             + "；".join(f"{k} {v} 笔" for k, v in skip_reasons.items()) + "。")
    if len(r_all):
        L.append(f"- 全部确认信号价差收益：均值 {r_all.mean():+.1%}、"
                 f"中位数 {np.median(r_all):+.1%}、胜率 {(r_all>0).mean():.0%}。")
    if len(r_taken):
        L.append(f"- 实际成交每笔：均值 {r_taken.mean():+.1%}、"
                 f"中位数 {np.median(r_taken):+.1%}、胜率 {(r_taken>0).mean():.0%}。")
    L.append(f"- **账户 $1,000 → ${acct['final']:,.0f}**"
             f"（最大回撤 {acct['maxdd']:.0%}，持有至全部 2025 信号退出）；"
             f"SPY 2025 年 {spy25.iloc[-1]/spy25.iloc[0]-1:+.1%}。")
    L.append(f"- 信号按月分布：" +
             "、".join(f"{m}月{v}个" for m, v in by_month.items()) + "。\n")
    L.append("## 2025 年 4 月关税崩盘集群\n")
    if apr:
        apr_conf = [r for r in apr if r["trade"] is not None]
        apr_taken = [r for r in apr if r["status"].startswith("成交")]
        L.append(f"4 月共 {len(apr)} 个信号（"
                 + "、".join(f"{r['ticker']} {r['sig_date'].date()}" for r in apr)
                 + f"），确认 {len(apr_conf)} 个，账户实际成交 "
                 f"{len(apr_taken)} 笔（并发上限 2 + 20% 预算在集群里是"
                 "主要约束——信号扎堆时只能挑先到/高 prior 的，其余错过，"
                 "这是 V3.1 在崩盘簇里的结构性代价）。\n")
    else:
        L.append("4 月无信号。\n")
    L.append("## 全清单（按信号日排序）\n")
    L.append("| 信号日 | 股票 | 通道 | 距EMA850 | prior | excess10 | 入场日 | 入场价 | 股票60日 | 价差收益 | 单张成本 | 账户执行 |")
    L.append("|---|---|---|---:|---:|---:|---|---:|---:|---:|---:|---|")
    for r in rows:
        star = " ⭐" if r["sig_date"].month == 4 else ""
        if r["trade"] is not None:
            L.append(
                f"| {r['sig_date'].date()}{star} | {r['ticker']} | {r['channel']} "
                f"| {r['dist']:+.1%} | {r['prior']:+.1%} | {r['excess10']*100:+.1f}pp "
                f"| {r['entry_date'].date()} | ${r['entry_price']:.2f} "
                f"| {r['stock60']:+.1%} | {r['spread_ret']:+.0%} "
                f"| ${r['cost_contract']:.0f} | {r['status']} |")
        else:
            L.append(
                f"| {r['sig_date'].date()}{star} | {r['ticker']} | {r['channel']} "
                f"| {r['dist']:+.1%} | {r['prior']:+.1%} | {r['excess10']*100:+.1f}pp "
                f"| — | — | — | — | — | {r['status']} |")
    L.append("\n⭐ = 2025 年 4 月关税崩盘期间信号。\n")
    L.append("## 读法与局限\n")
    L.append("- 这是**事后全清单**：含当时人工基本面否决可能剔除的名字"
             "（回测不含人工核查），也含买不起/并发满被跳过的信号——"
             "「操作机会」与「$1,000 账户真能做的」是两个数，表里分开标了。")
    L.append("- 价差收益为 BS 模拟（IV=RV×1.1、无真实 IV crush、行权价"
             "按入场价精确 ATM/+10%），非真实报价；成本 5%/边。")
    L.append("- 成分股为当前名单回填（幸存者偏差）；2025 是单一年份、"
             "信号含 4 月崩盘簇，胜率/终值不可外推成年化期望。")
    L.append("- 账户终值对集群内成交顺序敏感（同日按 prior 高低排序）；"
             "判断以每笔质量与成交笔数为主。")
    L.append("\n代码：`v31_2025_signals.py`。未下单。")
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       "results", "V31_2025_SIGNALS.md")
    with open(out, "w") as f:
        f.write("\n".join(L) + "\n")
    print("wrote", out)

    # console table for handoff
    for r in rows:
        print(r["sig_date"].date(), r["ticker"], r["channel"],
              f"dist={r['dist']:+.1%} prior={r['prior']:+.1%} "
              f"ex={r['excess10']*100:+.1f}pp",
              (f"entry={r['entry_date'].date()} ${r['entry_price']:.2f} "
               f"stk60={r['stock60']:+.1%} spread={r['spread_ret']:+.0%} "
               f"cost=${r['cost_contract']:.0f}" if r["trade"] else "-"),
              r["status"])


if __name__ == "__main__":
    main()
