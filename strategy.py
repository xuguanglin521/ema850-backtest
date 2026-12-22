"""EMA850 sharp-drop strategy: data loading, indicators, signal extraction.

Governing methodology (decided 2026-12-22): self-calculated EMA850 on
split-adjusted (NOT dividend-adjusted) daily closes, long warm-up from 2010.
Forward returns are price returns (dividends excluded).
"""
import pathlib
import numpy as np
import pandas as pd

BASE = pathlib.Path(__file__).parent
CACHE = BASE / "data_cache.pkl"


def universe():
    sp = pd.read_csv(BASE / "sp500_constituents.csv")
    ndx = pd.read_csv(BASE / "nasdaq100_constituents.csv")
    tickers = sorted(set([t.replace(".", "-") for t in sp["Symbol"]] +
                         [t.replace(".", "-") for t in ndx["Ticker"]]))
    return tickers


def download(end="2026-12-22"):
    """Download split-adjusted daily OHLC for the S&P500+Nasdaq100 union."""
    import yfinance as yf
    tickers = universe()
    data = yf.download(tickers, start="2010-01-01", end=end, auto_adjust=False,
                       group_by="ticker", threads=True, progress=False)
    data.to_pickle(CACHE)
    return data


def load_panel(cache=None):
    """Return (close, open, high) DataFrames from cache, downloading if needed."""
    cache = pathlib.Path(cache) if cache else CACHE
    data = pd.read_pickle(cache) if cache.exists() else download()
    tickers = [t for t in universe() if t in data.columns.get_level_values(0)]
    close = pd.DataFrame({t: data[t]["Close"] for t in tickers}).dropna(how="all")
    idx = close.index
    open_ = pd.DataFrame({t: data[t]["Open"] for t in tickers}).reindex(idx)
    high = pd.DataFrame({t: data[t]["High"] for t in tickers}).reindex(idx)
    return close, open_, high


class Panel:
    """Precomputed indicator/return matrices for fast grid search."""

    def __init__(self, close, open_, high, start="2019-01-01"):
        self.idx = close.index
        self.cols = list(close.columns)
        self.close, self.open, self.high = close.values, open_.values, high.values
        ema = close.ewm(span=850, adjust=False, min_periods=850).mean()
        dist = close / ema - 1
        self.dist = dist.values
        self.ret10 = (close / close.shift(10) - 1).values
        self.ret20 = (close / close.shift(20) - 1).values
        self.dist_lag = {lb: dist.shift(lb).values for lb in (10, 20, 40)}
        self.valid = np.asarray(self.idx >= pd.Timestamp(start))
        # forward price returns: entry next open, exit close after h days
        self.fwd = {}
        for h in (40, 60):
            entry = np.vstack([self.open[1:], np.full((1, len(self.cols)), np.nan)])
            exit_ = np.full_like(self.close, np.nan, dtype=float)
            exit_[:-(1 + h)] = self.close[1 + h:]
            with np.errstate(invalid="ignore", divide="ignore"):
                self.fwd[h] = exit_ / entry - 1

    def signals(self, band, sharp, prior, lookback, cooldown=20):
        """band=(lo,hi) distance, sharp=(ret10_max,ret20_max), prior=min lagged dist."""
        lo, hi = band
        mask = ((self.dist >= lo) & (self.dist <= hi)
                & ((self.ret10 <= sharp[0]) | (self.ret20 <= sharp[1]))
                & (self.dist_lag[lookback] >= prior))
        mask[~self.valid] = False
        mask = np.nan_to_num(mask, nan=False)
        out, last = [], np.full(len(self.cols), -10**9)
        rows, cols_idx = np.where(mask)
        for i, j in zip(rows, cols_idx):  # row-major = chronological
            if i - last[j] > cooldown:
                out.append((i, j))
                last[j] = i
        return out

    def stats(self, sig, confirm=False, date_from=None, date_to=None):
        """Forward 40/60d stats, optionally split by signal-date window."""
        r40, r60 = [], []
        for i, j in sig:
            d = self.idx[i]
            if date_from and d < date_from:
                continue
            if date_to and d > date_to:
                continue
            if confirm:
                trig = next((i + h for h in range(1, 6)
                             if i + h < len(self.idx)
                             and self.close[i + h, j] > self.high[i, j]), None)
                if trig is None:
                    continue
                i = trig
            a, b = self.fwd[40][i, j], self.fwd[60][i, j]
            if np.isfinite(a) and np.isfinite(b):
                r40.append(a)
                r60.append(b)
        if not r40:
            return {"n": 0}
        r40, r60 = np.array(r40), np.array(r60)
        return {"n": len(r40),
                "fwd40_mean": r40.mean(), "fwd40_med": np.median(r40),
                "fwd40_win": (r40 > 0).mean(),
                "fwd60_mean": r60.mean(), "fwd60_med": np.median(r60),
                "fwd60_win": (r60 > 0).mean()}
