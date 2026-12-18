"""
Base rates: how often do companies actually sustain a given revenue growth rate?

A reverse DCF returns "the price needs 14% revenue growth for 10 years". That number is only
useful against a yardstick. This module builds the yardstick from reported history: for every
company-year in the S&P 500 filings (EDGAR, 2009 onwards) it records the revenue CAGR the
company then delivered over the next 7 and 10 years, grouped by starting revenue size.

`share_above(g, revenue_usd, horizon)` then answers "of comparable companies, what share
sustained at least g?". A price that needs growth only 2% of comparables ever delivered is a
bet, whatever the DCF says.

Read it as a ceiling, not a probability. The sample is today's S&P 500, so every company
survived and many grew into the index: failures and shrinkers are missing. The true share is
lower. Cells with fewer than 30 observations are dropped, and observations from overlapping
windows are not independent, so treat the table as a rough ruler.

    python baserates.py        rebuild data/baserates.csv from the cached EDGAR facts
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

import edgar

OUT = Path(__file__).parent / "data" / "baserates.csv"
# Revenue size buckets in US dollars at the start of the window.
BUCKETS = [(0, 2e9, "under 2B"), (2e9, 10e9, "2B to 10B"), (10e9, 40e9, "10B to 40B"), (40e9, 1e15, "over 40B")]
HORIZONS = (7, 10)
QUANTILES = (0.10, 0.25, 0.50, 0.75, 0.90, 0.95)
THRESHOLDS = (0.05, 0.10, 0.15, 0.20, 0.25)
MIN_N = 30


def bucket_of(rev_usd: float) -> str | None:
    for lo, hi, name in BUCKETS:
        if lo <= rev_usd < hi:
            return name
    return None


def annual_revenue(facts: edgar.Facts) -> pd.Series:
    """Fiscal-year revenue as of today's filings, one value per year."""
    s = facts.view().annual("rev")
    s = s[s > 0]
    return s[~s.index.duplicated(keep="last")]


def observations(rev: pd.Series, horizon: int) -> pd.DataFrame:
    """Every (start year, revenue, forward CAGR) for one company, windows measured in fiscal years."""
    if len(rev) < horizon + 1:
        return pd.DataFrame(columns=["start", "rev0", "cagr"])
    rows = []
    idx = rev.index
    for i in range(len(rev) - horizon):
        j = i + horizon
        years = (idx[j] - idx[i]).days / 365.25
        if abs(years - horizon) > 0.6:      # a gap in the filings: skip rather than mis-scale
            continue
        rows.append((idx[i], float(rev.iloc[i]), float((rev.iloc[j] / rev.iloc[i]) ** (1 / years) - 1)))
    return pd.DataFrame(rows, columns=["start", "rev0", "cagr"])


def build(ciks, cache: Path | None = None) -> pd.DataFrame:
    """Pool every company's windows and summarise by horizon and size bucket."""
    pools = {h: [] for h in HORIZONS}
    for cik in ciks:
        path = (cache or edgar.CACHE) / f"{int(cik)}.csv.gz"
        if not path.exists():
            continue
        rev = annual_revenue(edgar.Facts.from_csv(path))
        for h in HORIZONS:
            o = observations(rev, h)
            if len(o):
                o["cik"] = int(cik)
                pools[h].append(o)
    rows = []
    for h, parts in pools.items():
        if not parts:
            continue
        df = pd.concat(parts, ignore_index=True)
        df["bucket"] = df["rev0"].map(bucket_of)
        for name in [b[2] for b in BUCKETS] + ["all"]:
            sub = df if name == "all" else df[df["bucket"] == name]
            if len(sub) < MIN_N:
                continue
            row = dict(horizon=h, bucket=name, n=len(sub), n_companies=sub["cik"].nunique())
            for q in QUANTILES:
                row[f"p{int(q * 100)}"] = float(sub["cagr"].quantile(q))
            for t in THRESHOLDS:
                row[f"share_ge_{int(t * 100)}"] = float((sub["cagr"] >= t).mean())
            rows.append(row)
    return pd.DataFrame(rows)


_TABLE: pd.DataFrame | None = None


def _table() -> pd.DataFrame:
    global _TABLE
    if _TABLE is None:
        _TABLE = pd.read_csv(OUT) if OUT.exists() else pd.DataFrame()
    return _TABLE


def share_above(g: float, revenue_usd: float, horizon: int = 10) -> float:
    """Share of comparable companies that sustained at least g, interpolated from the table.

    Comparable means same size bucket and horizon (7 or 10; other horizons use the nearest).
    NaN when the table is missing, the inputs are unusable, or the bucket has too few cases.
    """
    t = _table()
    if t.empty or g is None or not np.isfinite(g) or revenue_usd is None or not np.isfinite(revenue_usd) \
            or revenue_usd <= 0:
        return np.nan
    h = min(HORIZONS, key=lambda x: abs(x - horizon))
    name = bucket_of(revenue_usd)
    row = t[(t["horizon"] == h) & (t["bucket"] == name)]
    if row.empty:
        return np.nan
    r = row.iloc[0]
    # Survival function from the quantiles we kept: P(CAGR >= q-value) = 1 - q.
    xs = [r[f"p{int(q * 100)}"] for q in QUANTILES]
    ps = [1 - q for q in QUANTILES]
    if g <= xs[0]:
        return float(min(1.0, 1 - QUANTILES[0] * max(0.0, (g - (xs[0] - 0.10)) / 0.10)))
    if g >= xs[-1]:
        # beyond the 95th percentile: extrapolate the tail geometrically, floored at 0.1%
        return float(max(0.001, ps[-1] * np.exp(-(g - xs[-1]) / 0.03)))
    return float(np.interp(g, xs, ps))


def label(p: float) -> str:
    if not np.isfinite(p):
        return ""
    return f"{p:.0%}" if p >= 0.01 else "under 1%"


if __name__ == "__main__":
    uni = pd.read_csv(Path(__file__).parent / "data" / "universe" / "sp500.csv")
    tbl = build(uni["CIK"].dropna().astype(int).unique())
    OUT.parent.mkdir(parents=True, exist_ok=True)
    tbl.round(4).to_csv(OUT, index=False)
    print(tbl.round(3).to_string(index=False))
