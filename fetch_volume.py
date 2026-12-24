"""Fetch daily volume for panel tickers from Yahoo chart API, cache volume_cache.npz.

panel_cache.npz has OHLC only; PEAD proxy / squeeze / V3.1 volume variants
need volume. Split-adjusted prices in panel; Yahoo volume is as-traded
(not split-adjusted historically in a consistent way) -- only relative
volume (vs own 20d median) is used, so level shifts at splits are a
minor, disclosed caveat.
"""
import concurrent.futures as cf
import datetime as dt
import json
import os
import urllib.request

import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.abspath(__file__))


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
        vol = res["indicators"]["quote"][0].get("volume")
        idx = pd.to_datetime([dt.datetime.fromtimestamp(t, dt.timezone.utc).date()
                              for t in ts])
        s = pd.Series(vol, index=idx, dtype=float)
        return sym, s[~s.index.duplicated(keep="last")].sort_index()
    except Exception as e:
        print("FAIL", sym, e)
        return sym, None


def main():
    z = np.load(os.path.join(BASE, "panel_cache.npz"), allow_pickle=False)
    cols = [str(c) for c in z["cols"]]
    idx = pd.to_datetime([str(d) for d in z["idx"]])
    out = {}
    with cf.ThreadPoolExecutor(max_workers=12) as ex:
        for sym, s in ex.map(fetch_one, cols):
            if s is not None and len(s) > 900:
                out[sym] = s.reindex(idx).values
    print(f"volume fetched {len(out)}/{len(cols)}")
    mat = np.full((len(idx), len(cols)), np.nan)
    for k, c in enumerate(cols):
        if c in out:
            mat[:, k] = out[c]
    np.savez_compressed(os.path.join(BASE, "volume_cache.npz"),
                        volume=mat, cols=np.array(cols),
                        idx=np.array([str(d.date()) for d in idx]))
    print("saved volume_cache.npz", mat.shape,
          "finite frac", np.isfinite(mat).mean())


if __name__ == "__main__":
    main()
