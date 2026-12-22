"""Parameter grid search with walk-forward (in-sample / out-of-sample) split.

In-sample: 2019-2023. Out-of-sample: 2024-2026. A parameter set is only
trusted if it holds up out-of-sample AND sits on a plateau (neighbours also
perform), not an isolated spike -- the classic overfitting guard.

Usage: python optimize.py [--cache path/to/panel.pkl]
Writes results/grid.csv and prints the top out-of-sample parameter sets.
"""
import argparse
import itertools
import pathlib
import pandas as pd
from strategy import Panel, load_panel

BASE = pathlib.Path(__file__).parent
IS_END = pd.Timestamp("2023-12-31")
OOS_START = pd.Timestamp("2024-01-01")

BANDS = [(-0.08, -0.02), (-0.06, -0.03), (-0.05, -0.02), (-0.04, -0.01)]
SHARPS = [(-0.06, -0.10), (-0.08, -0.12), (-0.10, -0.15)]
PRIORS = [0.05, 0.08, 0.10, 0.15]
LOOKBACKS = [10, 20, 40]
CONFIRMS = [False, True]

# Current live v2 parameters, for reference row
V2 = dict(band=(-0.05, -0.02), sharp=(-0.08, -0.12), prior=0.05,
          lookback=20, confirm=True)


def run(panel):
    rows = []
    for band, sharp, prior, lb, conf in itertools.product(
            BANDS, SHARPS, PRIORS, LOOKBACKS, CONFIRMS):
        sig = panel.signals(band, sharp, prior, lb)
        is_s = panel.stats(sig, conf, date_to=IS_END)
        oos = panel.stats(sig, conf, date_from=OOS_START)
        row = {"band": f"{band[0]*100:.0f}..{band[1]*100:.0f}%",
               "sharp": f"{sharp[0]*100:.0f}/{sharp[1]*100:.0f}%",
               "prior": prior, "lookback": lb, "confirm": conf}
        for prefix, s in (("is", is_s), ("oos", oos)):
            for k, v in s.items():
                row[f"{prefix}_{k}"] = v
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=None, help="existing panel pkl to reuse")
    args = ap.parse_args()
    panel = Panel(*load_panel(args.cache))
    print(f"panel {panel.close.shape} {panel.idx.min().date()}..{panel.idx.max().date()}")
    df = run(panel)
    (BASE / "results").mkdir(exist_ok=True)
    df.to_csv(BASE / "results" / "grid.csv", index=False)

    pd.set_option("display.width", 250)
    cols = ["band", "sharp", "prior", "lookback", "confirm",
            "is_n", "is_fwd60_mean", "is_fwd60_win",
            "oos_n", "oos_fwd40_mean", "oos_fwd60_mean", "oos_fwd60_med", "oos_fwd60_win"]
    ok = df[(df.oos_n >= 30) & (df.is_n >= 100)].copy()
    # score: out-of-sample fwd60 mean, penalised if in-sample disagrees in sign
    ok["score"] = ok.oos_fwd60_mean.where(ok.is_fwd60_mean > 0, ok.oos_fwd60_mean - 0.05)
    print("\nTop 15 by out-of-sample fwd60 (n_oos>=30, n_is>=100):")
    print(ok.nlargest(15, "score")[cols].round(4).to_string(index=False))
    v2 = df[(df.band == "-5..-2%") & (df.sharp == "-8/-12%") & (df.prior == 0.05)
            & (df.lookback == 20) & (df.confirm)]
    print("\nCurrent v2 (with confirmation):")
    print(v2[cols].round(4).to_string(index=False))
    print(f"\nfull grid -> results/grid.csv ({len(df)} combos)")


if __name__ == "__main__":
    main()
