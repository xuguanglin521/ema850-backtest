"""V3 params round 2: combinations, tiered prior, stability splits,
slow-decline subset, finalists combined with defensive channel.

Round 1 (strategy_v3_params.py) findings to combine:
- Relaxing prior (lag20/40/60>=10%) doubles signals, added trades
  still positive (+28..36% mean) but dilutes quality (win 67%->60-63%),
  2y much weaker except lag60.
- lag20>=15% / maxdist20>=15% / max60>=15%+above200frac>=70% keep
  count similar with equal/better long-sample quality.
- excess sector10>=-10pp: mean +50.7%/win65% (vs -6pp +52.9%/67%),
  +42% signals, 2y +87.4%/83%. Bucket [-15,-10) is toxic (-7%/38%).
- Sub-industry sync does NOT rescue sector-fail names (+12.4%/-30% med).
- sector20>=-6pp strong long sample (+58.8%/69%).
"""
import numpy as np
import pandas as pd

from defensive_deep_dip import END, fetch_lists
from strategy_v3 import (LONG, START2, account_sim, add_sector_features,
                         build as build_uncached, load_panel, stats)
from strategy_v3_params import (YRS2, YRS_LONG, acct, add_excess_features,
                                add_features, build, excess_filt,
                                load_groups, run_variant, sig_mask)

SPLIT = pd.Timestamp("2023-01-01")


def or_filt(f1, f2):
    return lambda p, i, j: f1(p, i, j) or f2(p, i, j)


def main():
    tickers, sector0 = fetch_lists()
    panel = load_panel()
    add_sector_features(panel, sector0)
    panel = add_features(panel)
    _, sub = load_groups(panel)
    sector = {t: sector0.get(t, "NDX-only") for t in panel.cols}
    panel = add_excess_features(panel, sector, sub)

    priors = {
        "lag10>=10% (V3)": panel.dist_lag[10] >= 0.10,
        "lag20>=15%": panel.dist_lag[20] >= 0.15,
        "max20>=15%": panel.dist_max[20] >= 0.15,
        "lag60>=10%": panel.dist_lag[60] >= 0.10,
        "max60>=15%+above200f70": (panel.dist_max[60] >= 0.15)
        & (panel.above200_frac >= 0.70),
        "slope60>0+above200f70": (panel.ema850_slope60 > 0)
        & (panel.above200_frac >= 0.70),
        "lag10>=5%": panel.dist_lag[10] >= 0.05,
        "lag40>=10%": panel.dist_lag[40] >= 0.10,
    }
    excesses = {
        "sec10>=-6": excess_filt("excess_sec10", -0.06),
        "sec10>=-10": excess_filt("excess_sec10", -0.10),
        "sec20>=-6": excess_filt("excess_sec20", -0.06),
        "sec20>=-10": excess_filt("excess_sec20", -0.10),
        "sec10>=-10|sec20>=-6": or_filt(excess_filt("excess_sec10", -0.10),
                                         excess_filt("excess_sec20", -0.06)),
        "none": None,
    }

    print("== E. prior x excess combos (main channel) ==")
    for pname, pc in priors.items():
        for ename, f in excesses.items():
            run_variant(panel, f"{pname} + {ename}", pc, f)

    print("\n== F. tiered: core V3 OR extended slow-decline w/ stricter gates ==")
    core = panel.dist_lag[10] >= 0.10
    tiered = [
        ("T1 core OR (lag40>=10 & above200f70)",
         core | ((panel.dist_lag[40] >= 0.10)
                 & (panel.above200_frac >= 0.70)),
         excess_filt("excess_sec10", -0.10), None),
        ("T2 core OR (max60>=15 & above200f70)",
         core | ((panel.dist_max[60] >= 0.15)
                 & (panel.above200_frac >= 0.70)),
         excess_filt("excess_sec10", -0.10), None),
        ("T3 max60>=15 & above200f70 (replace prior)",
         (panel.dist_max[60] >= 0.15) & (panel.above200_frac >= 0.70),
         excess_filt("excess_sec10", -0.10), None),
        ("T4 core OR (lag60>=10 & slope60>0)",
         core | ((panel.dist_lag[60] >= 0.10)
                 & (panel.ema850_slope60 > 0)),
         excess_filt("excess_sec10", -0.10), None),
        ("T5 (lag10>=10 OR lag40>=15) ",
         core | (panel.dist_lag[40] >= 0.15),
         excess_filt("excess_sec10", -0.10), None),
        ("T6 core OR (lag40>=10 & ret40<=-12) month-drop ext",
         core | (panel.dist_lag[40] >= 0.10),
         excess_filt("excess_sec10", -0.10),
         (panel.ret[10] <= -0.08) | (panel.ret[20] <= -0.12)
         | (panel.ret[40] <= -0.15)),
    ]
    for name, pc, f, dc in tiered:
        run_variant(panel, name, pc, f, drop_cond=dc)

    print("\n== G. slow-decline subset (lag40>=10, sec10>=-10, band) ==")
    sigs = sig_mask(panel, LONG, panel.dist_lag[40] >= 0.10)
    trades = build(panel, sigs, filt=excess_filt("excess_sec10", -0.10),
                   exit_rule="nostop60")
    def feat(t, mat):
        return mat[t["sig_i"], panel.cols.index(t["ticker"])]
    for label, sel in [
            ("sharp ret10<=-8%", lambda t: feat(t, panel.ret[10]) <= -0.08),
            ("slow ret10>-8%", lambda t: feat(t, panel.ret[10]) > -0.08),
            ("ret20<=-12%", lambda t: feat(t, panel.ret[20]) <= -0.12),
            ("ret20 -12..-8%", lambda t: -0.12 < feat(t, panel.ret[20]) <= -0.08),
            ("ret20>-8%", lambda t: feat(t, panel.ret[20]) > -0.08),
            ("lag10dist>=10% (V3 prior ok)",
             lambda t: feat(t, panel.dist_lag[10]) >= 0.10),
            ("lag10dist 5..10%",
             lambda t: 0.05 <= feat(t, panel.dist_lag[10]) < 0.10),
            ("lag10dist <5%",
             lambda t: feat(t, panel.dist_lag[10]) < 0.05)]:
        print(f"{label:32s} {stats([t for t in trades if sel(t)])}")

    print("\n== H. stability split 2019-22 vs 2023-26 (main) ==")
    finalists_main = [
        ("V3 lag10>=10 sec10>=-6", priors["lag10>=10% (V3)"],
         excesses["sec10>=-6"]),
        ("lag10>=10 sec10>=-10", priors["lag10>=10% (V3)"],
         excesses["sec10>=-10"]),
        ("lag20>=15 sec10>=-10", priors["lag20>=15%"],
         excesses["sec10>=-10"]),
        ("max60>=15+above200f70 sec10>=-10",
         priors["max60>=15%+above200f70"], excesses["sec10>=-10"]),
        ("lag60>=10 sec10>=-10", priors["lag60>=10%"],
         excesses["sec10>=-10"]),
        ("lag10>=5 sec10>=-10", priors["lag10>=5%"],
         excesses["sec10>=-10"]),
    ]
    for name, pc, f in finalists_main:
        sigs = sig_mask(panel, LONG, pc)
        trades = build(panel, sigs, filt=f, exit_rule="nostop60")
        early = [t for t in trades if t["entry_date"] < SPLIT]
        late = [t for t in trades if t["entry_date"] >= SPLIT]
        print(f"{name:38s} 2019-22 {stats(early)} | 2023-26 {stats(late)}")

    print("\n== I. finalists combined main+defensive (same prior+excess both) ==")
    for name, pc, f in finalists_main:
        for label, start, yrs in (("LONG", LONG, YRS_LONG),
                                  ("2Y", START2, YRS2)):
            main_tr = build(panel, sig_mask(panel, start, pc), filt=f,
                            exit_rule="nostop60")
            def_tr = build(panel, sig_mask(panel, start, pc, dist_lo=-9,
                                           dist_hi=-0.10, lowvol_only=True),
                           filt=f, entry_mode="direct", dte=90,
                           exit_rule="nostop60")
            both = main_tr + def_tr
            print(f"{name:38s} {label}: main {stats(main_tr)} | "
                  f"def {stats(def_tr)} | combined {stats(both)} "
                  f"acct {acct(panel, both, yrs)}")

    print("\n== J. adverse sensitivity on two finalists (combined) ==")
    for name, pc, f in [finalists_main[0], finalists_main[3],
                        finalists_main[1]]:
        for label, kw in [("base", {}),
                          ("adverse cost10+crush0.75",
                           dict(cost_rate=0.10, iv_path_mult=0.75))]:
            for wlabel, start, yrs in (("LONG", LONG, YRS_LONG),
                                       ("2Y", START2, YRS2)):
                main_tr = build_uncached(
                    panel, sig_mask(panel, start, pc), filt=f,
                    exit_rule="nostop60", **kw)
                def_tr = build_uncached(
                    panel, sig_mask(panel, start, pc, dist_lo=-9,
                                    dist_hi=-0.10, lowvol_only=True),
                    filt=f, entry_mode="direct", dte=90,
                    exit_rule="nostop60", **kw)
                both = main_tr + def_tr
                print(f"{name:38s} {label:26s} {wlabel}: {stats(both)} "
                      f"acct {acct(panel, both, yrs)}")


if __name__ == "__main__":
    main()
