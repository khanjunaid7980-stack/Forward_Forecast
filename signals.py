"""
Confirmation signals: context to read beside the valuation, never part of the rank.

The backtest (docs/BACKTEST.md) found no evidence that the rank predicts returns, so nothing
here feeds it. These are things a research analyst would check next, gathered in one place and
labelled honestly: each signal says where it comes from, how fresh it is, and whether it has
been tested. Only share dilution has been (exploratory, one hypothesis among many). The rest
are untested because point-in-time history is not available free.

  dilution     shrinking or growing share count and buyback yield (SEC filings)
  revisions    net direction of analyst EPS estimate changes in the last 30 days (Yahoo)
  insiders     open-market insider purchases in the last 180 days (Yahoo)
  hiring       year-on-year change in US job postings for the company's sector (Indeed Hiring Lab)
  alt data     any series you drop into data/alt/<TICKER>.csv (columns: date,value[,name]), for
               example a nowcast of toll trips or card spend, compared with reported growth

Market context (not per company): yield curve, high-yield spread and unemployment from FRED.

    python signals.py --refresh      weekly: download Hiring Lab and FRED into data/alt/
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

ALT = Path(__file__).parent / "data" / "alt"
SEP = " | "

# What each signal's evidence is. Updated by hand when a backtest changes it.
VALIDATION = {
    "dilution": "Exploratory backtest: IC +0.065 (t 2.6) over 12 months, one of about twenty checks, so a hypothesis.",
    "revisions": "Untested: free point-in-time estimate history does not exist.",
    "insiders": "Untested: free point-in-time insider history was not collected.",
    "hiring": "Untested. Sector level and US only, so weakly tied to one company.",
    "alt": "Untested. Whatever you feed it.",
}

SECTOR_POSTINGS = {                       # GICS sector (or the Yahoo name) -> Indeed Hiring Lab categories
    "Information Technology": ["Software Development", "IT Systems & Solutions", "IT Infrastructure, Operations & Support",
                               "Data & Analytics"],
    "Health Care": ["Nursing", "Physicians & Surgeons", "Pharmacy", "Medical Technician", "Scientific Research & Development"],
    "Consumer Discretionary": ["Retail", "Hospitality & Tourism", "Food Preparation & Service"],
    "Consumer Staples": ["Retail", "Loading & Stocking", "Food Preparation & Service"],
    "Industrials": ["Production & Manufacturing", "Logistic Support", "Driving", "Installation & Maintenance", "Aviation"],
    "Materials": ["Production & Manufacturing", "Mechanical Engineering"],
    "Energy": ["Mechanical Engineering", "Electrical Engineering", "Civil Engineering"],
    "Utilities": ["Electrical Engineering", "Installation & Maintenance"],
    "Communication Services": ["Media & Communications", "Marketing", "Arts & Entertainment"],
    "Real Estate": ["Construction", "Architecture"],
    "Financials": ["Banking & Finance", "Insurance", "Accounting"],
}
YAHOO_TO_GICS = {"Technology": "Information Technology", "Healthcare": "Health Care",
                 "Consumer Cyclical": "Consumer Discretionary", "Consumer Defensive": "Consumer Staples",
                 "Basic Materials": "Materials", "Financial Services": "Financials"}


@dataclass
class Signal:
    kind: str                 # dilution, revisions, insiders, hiring, alt
    direction: str            # supportive, cautionary or neutral
    text: str
    value: float = np.nan
    tested: str = ""

    def code(self) -> str:
        return f"{self.kind}:{self.direction[0]}"


def _col(df: pd.DataFrame, *names):
    lookup = {str(c).lower(): c for c in df.columns}
    for n in names:
        if n.lower() in lookup:
            return df[lookup[n.lower()]]
    return None


# ── from SEC filings ──────────────────────────────────────────────────────────

def dilution(d: dict) -> Signal | None:
    """Three-year change in the diluted share count and the cash spent on buybacks, from filings."""
    q = d.get("quality") or {}
    dil, by = q.get("dilution_3y", np.nan), d.get("buyback_yield", np.nan)
    if not np.isfinite(dil):
        return None
    parts = [f"diluted share count {dil:+.1%} a year over three years"]
    if np.isfinite(by):
        parts.append(f"buybacks of {by:.1%} of market value in the last twelve months")
    direction = "supportive" if dil < -0.01 else ("cautionary" if dil > 0.03 else "neutral")
    return Signal("dilution", direction, ", ".join(parts).capitalize() + ".", dil, VALIDATION["dilution"])


# ── from Yahoo ────────────────────────────────────────────────────────────────

def revisions(rev: pd.DataFrame | None) -> Signal | None:
    """Net share of analyst EPS revisions that were upward in the last 30 days, current fiscal year."""
    if rev is None or getattr(rev, "empty", True):
        return None
    up, dn = _col(rev, "upLast30days"), _col(rev, "downLast30days")
    if up is None or dn is None:
        return None
    row = "0y" if "0y" in rev.index else rev.index[0]
    u, v = float(up.loc[row]), float(dn.loc[row])
    if not np.isfinite(u + v) or u + v < 3:
        return None                                        # too few analysts moved to say anything
    net = (u - v) / (u + v)
    direction = "supportive" if net >= 0.5 else ("cautionary" if net <= -0.5 else "neutral")
    return Signal("revisions", direction,
                  f"{int(u)} upward and {int(v)} downward EPS revisions in the last 30 days for the current year.",
                  net, VALIDATION["revisions"])


def insiders(tx: pd.DataFrame | None, today=None, days: int = 180) -> Signal | None:
    """Open-market insider purchases in the last `days`. Sales are not reported: they are too noisy."""
    if tx is None or getattr(tx, "empty", True):
        return None
    text, who, when = _col(tx, "Text", "Transaction"), _col(tx, "Insider"), _col(tx, "Start Date", "Date")
    value = _col(tx, "Value")
    if text is None or when is None:
        return None
    today = pd.Timestamp(today) if today is not None else pd.Timestamp.today().normalize()
    dates = pd.to_datetime(when, errors="coerce")
    recent = (dates >= today - pd.Timedelta(days=days)) & (dates <= today)
    buys = text.astype(str).str.contains(r"purchase|buy", case=False, regex=True) & ~text.astype(str).str.contains(
        r"sale|sell|award|grant|gift", case=False, regex=True)
    b = tx[recent & buys]
    if b.empty:
        return None
    n = int(who[b.index].nunique()) if who is not None else len(b)
    val = float(pd.to_numeric(value[b.index], errors="coerce").sum()) if value is not None else np.nan
    direction = "supportive" if n >= 2 else "neutral"
    amount = f", about {val / 1e6:.1f} million in total" if np.isfinite(val) and val > 0 else ""
    return Signal("insiders", direction,
                  f"{n} insider{'s' if n != 1 else ''} bought on the open market in the last {days} days{amount}.",
                  float(n), VALIDATION["insiders"])


# ── from files refreshed weekly ───────────────────────────────────────────────

def hiring(sector: str | None, table: pd.DataFrame | None = None) -> Signal | None:
    """Average year-on-year change in US job postings across the categories that match a sector."""
    sector = YAHOO_TO_GICS.get(sector or "", sector or "")
    cats = SECTOR_POSTINGS.get(sector)
    if not cats:
        return None
    if table is None:
        path = ALT / "hiring_lab.csv"
        table = pd.read_csv(path) if path.exists() else None
    if table is None or table.empty:
        return None
    t = table[table["category"].isin(cats)]
    if t.empty:
        return None
    yoy = float(t["yoy"].mean())
    direction = "supportive" if yoy > 0.10 else ("cautionary" if yoy < -0.10 else "neutral")
    asof = str(t["as_of"].iloc[0])
    return Signal("hiring", direction, f"US job postings in {sector.lower()} categories are {yoy:+.0%} year on year (to {asof}).",
                  yoy, VALIDATION["hiring"])


def alt_series(ticker: str, reported_growth: float = np.nan, folder: Path | None = None) -> Signal | None:
    """Year-on-year growth of a user-supplied series: last three months against the same months a year earlier."""
    path = (folder or ALT) / f"{ticker.upper().replace('.', '_')}.csv"
    if not path.exists():
        return None
    df = pd.read_csv(path)
    date, val = _col(df, "date"), _col(df, "value")
    if date is None or val is None:
        return None
    s = pd.Series(pd.to_numeric(val, errors="coerce").to_numpy(), index=pd.to_datetime(date, errors="coerce")).dropna()
    s = s[s.index.notna()].sort_index()
    if len(s) < 6:
        return None
    end = s.index[-1]
    cur = s[s.index > end - pd.DateOffset(months=3)]
    prev = s[(s.index > end - pd.DateOffset(months=15)) & (s.index <= end - pd.DateOffset(months=12))]
    if prev.empty or prev.mean() == 0:
        return None
    yoy = float(cur.mean() / prev.mean() - 1)
    name = str(_col(df, "name").iloc[0]) if _col(df, "name") is not None else "Alt-data series"
    cmp_ = ""
    direction = "neutral"
    if np.isfinite(reported_growth):
        cmp_ = f", against reported revenue growth of {reported_growth:+.1%}"
        direction = "supportive" if yoy - reported_growth > 0.03 else ("cautionary" if yoy - reported_growth < -0.03 else "neutral")
    return Signal("alt", direction, f"{name}: {yoy:+.1%} year on year over the last three months{cmp_}.", yoy, VALIDATION["alt"])


def macro_context(path: Path | None = None) -> list[str]:
    """One line per market-wide series: latest value and where it sits in its own history. Not per company."""
    path = path or ALT / "macro.csv"
    if not path.exists():
        return []
    m = pd.read_csv(path)
    return [f"{r['label']}: {r['value']:.2f}, higher than {r['percentile']:.0%} of readings in the last ten years (as of {r['as_of']})"
            for _, r in m.iterrows()]


# ── bundle used by the screener ───────────────────────────────────────────────

def collect(d: dict, ticker: str, tk=None, table: pd.DataFrame | None = None) -> list[Signal]:
    """All available signals for one company. Every source fails quietly: absent data is just absent."""
    out: list[Signal] = []

    def add(fn, *a, **k):
        try:
            s = fn(*a, **k)
            if s is not None:
                out.append(s)
        except Exception:                                    # noqa: BLE001 - confirmation is optional
            pass

    add(dilution, d)
    if tk is not None:
        add(lambda: revisions(getattr(tk, "eps_revisions", None)))
        add(lambda: insiders(getattr(tk, "insider_transactions", None)))
    gics = d.get("gics_sector") or d.get("sector")
    if d.get("country", "United States") == "United States":
        add(hiring, gics, table)
    g = d.get("g1", np.nan)
    add(alt_series, ticker, g)
    return out


def as_columns(signals: list[Signal]) -> dict:
    """Flatten for the screener CSV."""
    by = {s.kind: s for s in signals}
    return dict(
        confirm_flags=";".join(s.code() for s in signals), confirm_text=SEP.join(f"{s.text} [{s.tested}]" for s in signals),
        rev_net_30d=by["revisions"].value if "revisions" in by else np.nan,
        insider_buyers=by["insiders"].value if "insiders" in by else np.nan,
        sector_postings_yoy=by["hiring"].value if "hiring" in by else np.nan,
        alt_yoy=by["alt"].value if "alt" in by else np.nan)


# ── weekly refresh ────────────────────────────────────────────────────────────

HIRING_URL = "https://raw.githubusercontent.com/hiring-lab/job_postings_tracker/master/US/job_postings_by_sector_US.csv"
FRED = {"T10Y2Y": "10y minus 2y Treasury spread (percentage points)",
        "BAMLH0A0HYM2": "High-yield credit spread (percentage points)", "UNRATE": "US unemployment rate (percent)"}


def refresh_hiring() -> pd.DataFrame:
    import io
    import priors
    raw = pd.read_csv(io.BytesIO(priors._get(HIRING_URL)), usecols=["date", "indeed_job_postings_index", "variable", "display_name"])
    raw = raw[raw["variable"] == "total postings"]
    raw["date"] = pd.to_datetime(raw["date"])
    last = raw["date"].max()
    cur = raw[raw["date"] > last - pd.Timedelta(days=28)].groupby("display_name")["indeed_job_postings_index"].mean()
    prev = raw[(raw["date"] > last - pd.Timedelta(days=28 + 365)) & (raw["date"] <= last - pd.Timedelta(days=365))] \
        .groupby("display_name")["indeed_job_postings_index"].mean()
    out = pd.DataFrame({"category": cur.index, "index": cur.values, "yoy": (cur / prev.reindex(cur.index)).values - 1,
                        "as_of": str(last.date())}).dropna()
    ALT.mkdir(parents=True, exist_ok=True)
    out.round(4).to_csv(ALT / "hiring_lab.csv", index=False)
    return out


def refresh_macro() -> pd.DataFrame:
    import io
    import priors
    rows = []
    for sid, label in FRED.items():
        s = pd.read_csv(io.BytesIO(priors._get(f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}")))
        s.columns = ["date", "v"]
        s["v"] = pd.to_numeric(s["v"], errors="coerce")
        s = s.dropna()
        s["date"] = pd.to_datetime(s["date"])
        hist = s[s["date"] >= s["date"].max() - pd.DateOffset(years=10)]["v"]
        rows.append(dict(series=sid, label=label, value=float(s["v"].iloc[-1]), as_of=str(s["date"].iloc[-1].date()),
                         percentile=float((hist <= s["v"].iloc[-1]).mean())))
    out = pd.DataFrame(rows)
    ALT.mkdir(parents=True, exist_ok=True)
    out.round(4).to_csv(ALT / "macro.csv", index=False)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--refresh", action="store_true")
    if ap.parse_args().refresh:
        for fn in (refresh_hiring, refresh_macro):
            try:
                print(fn().to_string(index=False))
            except Exception as ex:                          # noqa: BLE001
                print(f"{fn.__name__} failed: {type(ex).__name__}: {ex}")
    else:
        ap.print_help()
