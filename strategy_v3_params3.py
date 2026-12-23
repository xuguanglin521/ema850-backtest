import numpy as np, pandas as pd
from defensive_deep_dip import fetch_lists
from strategy_v3 import LONG, START2, account_sim, add_sector_features, load_panel, stats
from strategy_v3_params import YRS2, YRS_LONG, add_excess_features, add_features, build, excess_filt, load_groups, sig_mask
tickers, sector0 = fetch_lists(); panel = load_panel(); add_sector_features(panel, sector0)
panel = add_features(panel); _, sub = load_groups(panel)
sector = {t: sector0.get(t, "NDX-only") for t in panel.cols}
panel = add_excess_features(panel, sector, sub)
core = panel.dist_lag[10] >= 0.10
F10 = excess_filt("excess_sec10", -0.10); F6 = excess_filt("excess_sec10", -0.06)
def acct2(trades, years, ext_budget):
    a = account_sim(panel, trades, budget_fn=lambda t: 0.20 if t["prior"]>=0.10 else ext_budget, concurrency=2)
    ann = (a["final"]/1000)**(1/years)-1 if a["final"]>0 else -1
    return f"${a['final']:,.0f} ann={ann:+.0%} DD={a['maxdd']:.0%} taken={len(a['taken'])}"
variants = [
 ("T1 coreOR(lag40>=10&above200f70) sec-10", core | ((panel.dist_lag[40]>=0.10)&(panel.above200_frac>=0.70))),
 ("T2 coreOR(max60>=15&above200f70) sec-10", core | ((panel.dist_max[60]>=0.15)&(panel.above200_frac>=0.70))),
 ("T4 coreOR(lag60>=10&slope>0) sec-10", core | ((panel.dist_lag[60]>=0.10)&(panel.ema850_slope60>0))),
]
for name, pc in variants:
    for label,start,yrs in (("LONG",LONG,YRS_LONG),("2Y",START2,YRS2)):
        main_tr = build(panel, sig_mask(panel,start,pc), filt=F10, exit_rule="nostop60")
        ext = [t for t in main_tr if t["prior"]<0.10]; cor=[t for t in main_tr if t["prior"]>=0.10]
        print(f"{name} {label}: main {stats(main_tr)} core {stats(cor)} ext {stats(ext)}")
        for eb in (0.10,0.15,0.20):
            print(f"   ext_budget {eb:.0%}: acct {acct2(main_tr,yrs,eb)}")
        # combined with defensive V3-prior sec-10
        def_tr = build(panel, sig_mask(panel,start,core,dist_lo=-9,dist_hi=-0.10,lowvol_only=True), filt=F10, entry_mode="direct", dte=90, exit_rule="nostop60")
        both = main_tr+def_tr
        print(f"   +def(V3prior,sec-10) {stats(both)} ext10% acct {acct2(both,yrs,0.10)} ext15% acct {acct2(both,yrs,0.15)}")
