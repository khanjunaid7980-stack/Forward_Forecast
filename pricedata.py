"""
Price-side helpers shared by the live screener and the backtest.

- beta: slope of a stock's monthly returns on the market's, over 60 months (Yahoo's own
  definition, so the number is comparable with what the app shows).
- split_factor: EDGAR share counts are as filed, Yahoo prices are adjusted for splits. The
  factor puts the two on the same basis (see edgar.build_data).
- live_inputs: one Yahoo history call that works even while the `info` endpoint is blocked.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd


def _naive(idx) -> pd.DatetimeIndex:
    idx = pd.DatetimeIndex(idx)
    return idx.tz_localize(None) if idx.tz is not None else idx


def month_end_returns(close: pd.Series) -> pd.Series:
    s = close.dropna()
    s.index = _naive(s.index)
    return s.resample("ME").last().pct_change().dropna()


def beta(stock: pd.Series, market: pd.Series, asof=None, months: int = 60, min_months: int = 36) -> float:
    """OLS slope of monthly stock returns on market returns, using prices up to `asof` only.

    NaN when there are fewer than `min_months` overlapping months.
    """
    def upto(x):
        x = x.dropna().copy()
        x.index = _naive(x.index)
        return x if asof is None else x[x.index <= pd.Timestamp(asof)]

    rs, rm = month_end_returns(upto(stock)), month_end_returns(upto(market))
    df = pd.concat({"s": rs, "m": rm}, axis=1).dropna().tail(months)
    if len(df) < min_months or df["m"].var() <= 0:
        return np.nan
    return float(df["s"].cov(df["m"]) / df["m"].var())


def split_factor(splits: pd.Series | None, after, upto=None) -> float:
    """Product of split ratios with an ex-date in (after, upto]. 1.0 when none."""
    if splits is None or len(splits) == 0:
        return 1.0
    s = splits[splits > 0].copy()
    s.index = _naive(s.index)
    m = s.index > pd.Timestamp(after)
    if upto is not None:
        m &= s.index <= pd.Timestamp(upto)
    return float(np.prod(s[m].values)) if m.any() else 1.0


@lru_cache(maxsize=1)
def _spy_close() -> pd.Series:
    import yfinance as yf
    h = yf.Ticker("SPY").history(period="7y", interval="1d", auto_adjust=True)
    return h["Close"].dropna()


def live_inputs(ticker: str) -> dict:
    """Latest price, beta and the split history of one stock, from Yahoo's price endpoint."""
    import yfinance as yf
    h = yf.Ticker(ticker).history(period="7y", interval="1d", auto_adjust=False, actions=True)
    if h is None or h.empty:
        raise ValueError(f"No price history for {ticker}.")
    close = h["Close"].dropna()
    adj = h["Adj Close"].dropna() if "Adj Close" in h else close
    splits = h["Stock Splits"] if "Stock Splits" in h else pd.Series(dtype=float)
    return dict(price=float(close.iloc[-1]), beta=beta(adj, _spy_close()), splits=splits,
                asof=_naive(close.index)[-1])
