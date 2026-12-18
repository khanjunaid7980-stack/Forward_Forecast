"""
Walk-forward backtest: does the screener's rank predict returns?

    python backtest.py download      prices for the S&P 500 (Yahoo) and SEC filings (EDGAR)
    python backtest.py run           build the dated panel of signals and forward returns
    python backtest.py report        statistics and docs/BACKTEST.md

What is tested
- Every quarter-end from 2013 to 2026, for every non-financial S&P 500 member that had
  joined the index by that date, the production code (edgar.build_data, engine.compute_model,
  screener.add_scores) is run on what had been filed by that date, and the names are ranked.
- Forward total returns over 3, 6 and 12 months are then compared with the rank.
- The headline statistic is the rank information coefficient (Spearman) per quarter. Quintile
  spreads, Fama-MacBeth regressions with controls, sector-neutral versions and a permutation
  test for chance follow.
- Baselines run on the same names and dates: earnings yield, free cash flow yield, 12-1 month
  momentum, Piotroski F, small size, and each half of the score on its own.

What is fixed in advance (so the result cannot be tuned): the score is the one the screener
already uses, 10-year horizon, WACC, anchor and fit gate as shipped. Nothing here was changed
after looking at results. Two variants are reported: the shipped configuration, and one with
the Damodaran industry priors switched off (they are a 2026 snapshot).

Honest limits, repeated in the report
- Survivorship bias: the sample is today's S&P 500. Companies that failed or were acquired
  and left the index are missing, which flatters every strategy that buys cheap or troubled
  names. Names are only included from their S&P date-added, which removes the other half of
  the problem (buying names because they were later added).
- No point-in-time analyst estimates, so the plausible anchor uses reported history only.
- Prices are Yahoo's adjusted closes. No transaction costs, no taxes, no capacity limits.
- The sample has about 50 quarters. Overlapping 6 and 12 month returns are corrected with
  Newey-West errors, but the effective number of independent observations is small.
"""
from __future__ import annotations

import argparse
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent
CACHE = ROOT / "data" / "backtest" / "cache"
PANEL = ROOT / "data" / "backtest" / "panel.csv.gz"
REPORT = ROOT / "docs" / "BACKTEST.md"

START = "2013-03-31"
HORIZONS = {"3m": 3, "6m": 6, "12m": 12}
EXPLORATORY = {"24m": 24, "36m": 36}           # added after the first run showed a null at 12m: not pre-specified
ALL_HORIZONS = {**HORIZONS, **EXPLORATORY}
SPLIT_DATE = pd.Timestamp("2021-01-01")       # development sample before, holdout after
MIN_NAMES = 25                                # skip a quarter with fewer ranked names than this
BASE_SIGNALS = {                              # name -> (column, direction). Direction +1: higher is better
    "score": ("score", 1),
    "gap only": ("gap", -1),
    "growth dependence only": ("growth_dependence", -1),
    "earnings yield (NOPAT/EV)": ("nopat_yield", 1),
    "FCF yield": ("fcf_yield", 1),
    "momentum 12-1": ("momentum", 1),
    "Piotroski F": ("piotroski", 1),
    "small size": ("log_mcap", -1),
}


# ── data ──────────────────────────────────────────────────────────────────────

def load_universe() -> pd.DataFrame:
    sp = pd.read_csv(ROOT / "data" / "universe" / "sp500.csv")
    sp = sp[sp["GICS Sector"] != "Financials"].copy()
    sp["sym"] = sp["Symbol"].str.replace(".", "-", regex=False)
    sp["added"] = pd.to_datetime(sp["Date added"], errors="coerce")
    sp = sp.rename(columns={"GICS Sector": "gics_sector", "GICS Sub-Industry": "gics_sub"})
    return sp[["sym", "CIK", "gics_sector", "gics_sub", "added"]].reset_index(drop=True)


def _history(sym: str, tries: int = 3) -> pd.DataFrame | None:
    import yfinance as yf
    for k in range(tries):
        try:
            h = yf.Ticker(sym).history(period="max", auto_adjust=False, actions=True)
            if h is not None and len(h):
                h = h[["Close", "Adj Close", "Stock Splits"]].copy()
                h.index = pd.DatetimeIndex(h.index).tz_localize(None).normalize()
                return h[~h.index.duplicated(keep="last")]
        except Exception:                                        # noqa: BLE001
            pass
        time.sleep(1.5 * (k + 1))
    return None


def download(workers: int = 4) -> None:
    import edgar
    CACHE.mkdir(parents=True, exist_ok=True)
    uni = load_universe()
    print(f"Prices for {len(uni)} companies plus SPY and the 10-year yield...")
    syms = list(uni["sym"]) + ["SPY", "^TNX"]
    with ThreadPoolExecutor(workers) as pool:
        got = list(pool.map(_history, syms))
    prices = {s: h for s, h in zip(syms, got) if h is not None}
    missing = [s for s in syms if s not in prices]
    with open(CACHE / "prices.pkl", "wb") as f:
        pickle.dump(prices, f)
    print(f"  {len(prices)} downloaded, {len(missing)} missing: {missing[:20]}")
    print("SEC filings...")
    res = edgar.fetch_many(uni["CIK"].astype(int).unique(), workers=workers, refresh_days=30.0)
    bad = {k: v for k, v in res.items() if not v.startswith("ok")}
    print(f"  {len(res) - len(bad)} ok, {len(bad)} failed")


# ── one quarter-end ───────────────────────────────────────────────────────────

_STATE: dict = {}


def _init() -> None:
    import edgar
    with open(CACHE / "prices.pkl", "rb") as f:
        _STATE["prices"] = pickle.load(f)
    _STATE["uni"] = load_universe().set_index("sym")
    _STATE["facts"] = {}
    _STATE["edgar"] = edgar


def _facts(cik: int):
    cache = _STATE["facts"]
    if cik not in cache:
        cache[cik] = _STATE["edgar"].Facts.from_csv(_STATE["edgar"].CACHE / f"{cik}.csv.gz")
    return cache[cik]


def _at(series: pd.Series, t: pd.Timestamp, max_stale_days: int = 7) -> float:
    """Last value on or before t, NaN if it is older than a week (a halted or delisted name)."""
    i = series.index.searchsorted(t, side="right") - 1
    if i < 0 or (t - series.index[i]).days > max_stale_days:
        return np.nan
    return float(series.iloc[i])


def signals_at(t: pd.Timestamp, sym: str) -> dict | None:
    """Everything the screener would have shown for `sym` on date t, or None if it can't be built."""
    import engine as e
    import pricedata
    import quality
    import screener as sc
    prices, uni, edgar = _STATE["prices"], _STATE["uni"], _STATE["edgar"]
    px, spy, tnx = prices.get(sym), prices.get("SPY"), prices.get("^TNX")
    if px is None or spy is None or tnx is None:
        return None
    close = _at(px["Close"], t)
    if not np.isfinite(close) or close <= 0:
        return None
    meta = uni.loc[sym]
    facts = _facts(int(meta["CIK"]))
    v = facts.view(t)
    _sh, sh_end = v.shares()
    sf = pricedata.split_factor(px["Stock Splits"], sh_end) if sh_end is not None else 1.0
    rf = _at(tnx["Close"], t) / 100.0
    beta = pricedata.beta(px["Adj Close"], spy["Adj Close"], asof=t)
    sector = edgar.GICS_TO_YAHOO.get(meta["gics_sector"], "N/A")
    try:
        d = edgar.build_data(facts, t, close, ticker=sym, sector=sector, industry=meta["gics_sub"],
                             beta=beta, usd_rf=rf if np.isfinite(rf) else None, split_factor=sf)
    except ValueError:
        return None
    d["quality"] = quality.quality(v)
    out = {}
    for variant, data in (("priors", d), ("noprior", {**d, "beta_unlev_prior": np.nan, "s2c_prior": np.nan,
                                                      "prior_industry": "", "margin_prior": np.nan})):
        row = sc.screen_one(sym, lambda _t, data=data: data, as_of=str(t.date()), light=True)
        out[variant] = row
    adj = px["Adj Close"]
    a_now, a_1m, a_12m = _at(adj, t), _at(adj, t - pd.DateOffset(months=1)), _at(adj, t - pd.DateOffset(months=12))
    extra = dict(date=t, sector=meta["gics_sector"], log_mcap=float(np.log(d["mkt_cap"])),
                 momentum=a_1m / a_12m - 1 if np.isfinite(a_1m) and np.isfinite(a_12m) and a_12m > 0 else np.nan,
                 fcf_yield=d["fcf_yield"], beta=beta)
    for h, m in ALL_HORIZONS.items():
        target = t + pd.DateOffset(months=m)
        end = _at(adj, target, max_stale_days=10) if target <= adj.index[-1] else np.nan
        extra[f"fwd_{h}"] = end / a_now - 1 if np.isfinite(end) and np.isfinite(a_now) and a_now > 0 else np.nan
    return {v_: {**r, **extra, "variant": v_} for v_, r in out.items()}


def _quarter(t: pd.Timestamp) -> list[dict]:
    uni = _STATE["uni"]
    rows = []
    for sym, meta in uni.iterrows():
        if pd.isna(meta["added"]) or meta["added"] > t:
            continue
        try:
            res = signals_at(t, sym)
        except Exception as ex:                                  # noqa: BLE001 - one bad name must not stop a run
            res = None
            print(f"  {sym} {t.date()}: {type(ex).__name__}: {str(ex)[:80]}")
        if res:
            rows.extend(res.values())
    return rows


def quarter_ends(last: str | None = None) -> list[pd.Timestamp]:
    prices = pickle.load(open(CACHE / "prices.pkl", "rb"))
    end = pd.Timestamp(last) if last else prices["SPY"].index[-1]
    return list(pd.date_range(START, end, freq="QE"))


def run(workers: int = 4, last: str | None = None, limit: int | None = None) -> pd.DataFrame:
    """Build the panel: one row per (date, company, variant) with signals, scores and forward returns."""
    import screener as sc
    dates = quarter_ends(last)[:limit]
    print(f"{len(dates)} quarter-ends, {START} to {dates[-1].date()}")
    t0 = time.time()
    with ProcessPoolExecutor(workers, initializer=_init) as pool:
        parts = []
        for i, rows in enumerate(pool.map(_quarter, dates), 1):
            parts.extend(rows)
            if i % 8 == 0 or i == len(dates):
                print(f"  {i}/{len(dates)} quarters, {len(parts)} rows, {time.time() - t0:.0f}s")
    panel = pd.DataFrame(parts)
    scored = []
    for (variant, date), g in panel.groupby(["variant", "date"]):          # rank within each date, as the screener does
        scored.append(sc.add_scores(g.drop(columns=["score", "rank"])))
    panel = pd.concat(scored, ignore_index=True)
    keep = ["date", "variant", "ticker", "sector", "status", "fit_grade", "fit_flags", "lens", "score", "rank",
            "implied_g", "g_anchor", "gap", "epv_ev", "growth_dependence", "nopat_yield", "fcf_yield", "momentum",
            "log_mcap", "beta", "piotroski", "altman_z", "beneish_m", "accruals", "dilution_3y", "interest_cover",
            "q_grade", "q_flags", "wacc", "tv_pct"] + [f"fwd_{h}" for h in ALL_HORIZONS]
    panel = panel[keep].sort_values(["variant", "date", "ticker"])
    PANEL.parent.mkdir(parents=True, exist_ok=True)
    panel.to_csv(PANEL, index=False, compression="gzip", float_format="%.6g")
    print(f"Wrote {PANEL} ({len(panel)} rows)")
    return panel


# ── statistics ────────────────────────────────────────────────────────────────

def ic_by_date(panel: pd.DataFrame, sig: str, ret: str, direction: int = 1, min_n: int = MIN_NAMES) -> pd.Series:
    """Spearman rank correlation of signal and forward return in each quarter."""
    out = {}
    for date, g in panel.groupby("date"):
        g = g[[sig, ret]].dropna()
        if len(g) >= min_n and g[sig].nunique() > 1:
            out[date] = direction * g[sig].rank().corr(g[ret].rank())
    return pd.Series(out, dtype=float)


def nw_mean_t(x: pd.Series, lags: int) -> tuple[float, float]:
    """Mean and Newey-West t-statistic (Bartlett weights) of a series."""
    x = x.dropna().to_numpy(dtype=float)
    n = len(x)
    if n < 4:
        return (float(np.mean(x)) if n else np.nan), np.nan
    m = x.mean()
    u = x - m
    var = (u @ u) / n
    for k in range(1, min(lags, n - 1) + 1):
        var += 2 * (1 - k / (lags + 1)) * (u[k:] @ u[:-k]) / n
    se = np.sqrt(var / n)
    return float(m), float(m / se) if se > 0 else np.nan


def block_bootstrap_ci(x: pd.Series, block: int = 4, n: int = 4000, seed: int = 0) -> tuple[float, float]:
    x = x.dropna().to_numpy(dtype=float)
    if len(x) < block * 2:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    k = int(np.ceil(len(x) / block))
    starts = rng.integers(0, len(x) - block + 1, size=(n, k))
    idx = (starts[:, :, None] + np.arange(block)).reshape(n, -1)[:, :len(x)]
    means = x[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def lags_for(h: str) -> int:
    return max(ALL_HORIZONS[h] // 3 - 1, 0) + 1      # overlap in quarters, plus one


def quintiles(panel: pd.DataFrame, sig: str, ret: str, direction: int = 1) -> pd.DataFrame:
    """Equal-weight mean return of each signal quintile per quarter (Q5 = best) and the Q5-Q1 spread."""
    rows = {}
    for date, g in panel.groupby("date"):
        g = g[[sig, ret]].dropna()
        if len(g) < MIN_NAMES or g[sig].nunique() < 5:
            continue
        q = pd.qcut((direction * g[sig]).rank(method="first"), 5, labels=False)
        m = g[ret].groupby(q).mean()
        if len(m) == 5:
            rows[date] = {**{f"Q{i + 1}": m.iloc[i] for i in range(5)}, "universe": g[ret].mean()}
    df = pd.DataFrame(rows).T
    if len(df):
        df["spread"] = df["Q5"] - df["Q1"]
    return df


def sector_neutral_ic(panel: pd.DataFrame, sig: str, ret: str, direction: int = 1) -> pd.Series:
    """IC after ranking the signal within each sector and demeaning returns within each sector."""
    out = {}
    for date, g in panel.groupby("date"):
        g = g[["sector", sig, ret]].dropna()
        if len(g) < MIN_NAMES:
            continue
        s = g.groupby("sector")[sig].rank(pct=True)
        r = g[ret] - g.groupby("sector")[ret].transform("mean")
        if s.nunique() > 1:
            out[date] = direction * s.rank().corr(r.rank())
    return pd.Series(out, dtype=float)


def fama_macbeth(panel: pd.DataFrame, ret: str, xs: list[str], lags: int) -> pd.DataFrame:
    """Per-quarter cross-sectional OLS of the return on percentile-ranked regressors; mean slope and NW t."""
    coefs = []
    for date, g in panel.groupby("date"):
        g = g[xs + [ret]].dropna()
        if len(g) < max(MIN_NAMES, 3 * (len(xs) + 1)):
            continue
        X = g[xs].rank(pct=True).to_numpy()
        X = np.column_stack([np.ones(len(X)), X - 0.5])
        beta, *_ = np.linalg.lstsq(X, g[ret].to_numpy(), rcond=None)
        coefs.append(pd.Series(beta[1:], index=xs, name=date))
    if not coefs:
        return pd.DataFrame(columns=["mean", "t"])
    cdf = pd.DataFrame(coefs)
    rows = {c: nw_mean_t(cdf[c], lags) for c in xs}
    return pd.DataFrame(rows, index=["mean", "t"]).T


def permutation_p(panel: pd.DataFrame, sig: str, ret: str, observed: float, n: int = 500, seed: int = 0) -> float:
    """Share of random re-rankings (within each quarter) whose mean IC is at least the observed one."""
    rng = np.random.default_rng(seed)
    groups = [g[[sig, ret]].dropna() for _, g in panel.groupby("date")]
    groups = [g for g in groups if len(g) >= MIN_NAMES]
    rets = [g[ret].rank().to_numpy() for g in groups]
    hits = 0
    for _ in range(n):
        ics = []
        for r in rets:
            ics.append(np.corrcoef(rng.permutation(len(r)).astype(float), r)[0, 1])
        hits += np.mean(ics) >= observed
    return (hits + 1) / (n + 1)


def evaluate(panel: pd.DataFrame) -> dict:
    """All statistics for one variant of the panel (rows already restricted to ranked names)."""
    res: dict = {}
    for h in HORIZONS:
        ret = f"fwd_{h}"
        for name, (col, direction) in BASE_SIGNALS.items():
            for label, sub in (("all", panel), ("development", panel[panel["date"] < SPLIT_DATE]),
                               ("holdout", panel[panel["date"] >= SPLIT_DATE])):
                ics = ic_by_date(sub, col, ret, direction)
                m, t = nw_mean_t(ics, lags_for(h))
                lo, hi = block_bootstrap_ci(ics)
                res[(name, h, label)] = dict(mean_ic=m, t=t, ci_lo=lo, ci_hi=hi, n_quarters=len(ics),
                                             pct_positive=float((ics > 0).mean()) if len(ics) else np.nan)
    return res


# ── report ────────────────────────────────────────────────────────────────────

def _fmt(x, p=3):
    return "n/a" if x is None or not np.isfinite(x) else f"{x:.{p}f}"


def _pct(x, p=1):
    return "n/a" if x is None or not np.isfinite(x) else f"{x * 100:.{p}f}%"


def build_report(panel: pd.DataFrame, reading: str = "") -> str:
    """Markdown report. Every number is recomputed from the saved panel; `reading` is hand-written prose."""
    out = ["# Does the Forward Forecast rank predict returns?\n"]
    if reading:
        out += [reading.strip(), ""]
    ranked = panel[panel["variant"] == "priors"]
    sc_rows = ranked[ranked["score"].notna()]
    n_dates = sc_rows["date"].nunique()
    out.append(
        f"**Sample.** {ranked['date'].nunique()} quarter-ends from {ranked['date'].min().date()} to "
        f"{ranked['date'].max().date()}; {len(ranked)} company-quarters could be built from filings and "
        f"{len(sc_rows)} were ranked (fit grade A or B), about {len(sc_rows) / max(n_dates, 1):.0f} names per quarter. "
        "Universe: non-financial S&P 500 members from the date they joined the index. "
        "Development sample: 2013 to 2020. Holdout: 2021 onwards.\n")

    def sub(variant):
        return panel[(panel["variant"] == variant) & panel["score"].notna()]

    P = sub("priors")
    res = evaluate(P)

    for h in HORIZONS:
        out.append(f"## Rank IC against the {h} forward return\n")
        out.append("IC is the Spearman correlation between a signal and the next return across names, computed "
                   "each quarter and averaged. A positive number means the names the signal likes did better. "
                   "About 0.02 is a useful signal in practice and 0.05 a strong one. The t-statistic uses "
                   "Newey-West errors because 6 and 12 month returns overlap between quarters.\n")
        lines = ["| Signal | Mean IC | t | 95% bootstrap CI | Quarters positive | Development | Holdout |",
                 "|---|---|---|---|---|---|---|"]
        for name in BASE_SIGNALS:
            a_, d_, o_ = res[(name, h, "all")], res[(name, h, "development")], res[(name, h, "holdout")]
            lines.append(f"| {name} | {_fmt(a_['mean_ic'])} | {_fmt(a_['t'], 2)} | {_fmt(a_['ci_lo'])} to {_fmt(a_['ci_hi'])}"
                         f" | {_pct(a_['pct_positive'], 0)} | {_fmt(d_['mean_ic'])} (t {_fmt(d_['t'], 1)}) |"
                         f" {_fmt(o_['mean_ic'])} (t {_fmt(o_['t'], 1)}) |")
        out.append("\n".join(lines) + "\n")

    out.append("## Quintile returns\n")
    out.append("Each quarter the ranked names are split into five equal groups by score. Q5 is the group the "
               "score likes best. Returns are equal-weighted averages of the following 3, 6 or 12 months, "
               "before costs.\n")
    lines = ["| Horizon | Q1 (worst) | Q2 | Q3 | Q4 | Q5 (best) | Q5 minus Q1 | t (NW) | Quarters Q5 > Q1 |",
             "|---|---|---|---|---|---|---|---|---|"]
    for h in HORIZONS:
        qd = quintiles(P, "score", f"fwd_{h}")
        if qd.empty:
            continue
        m, t = nw_mean_t(qd["spread"], lags_for(h))
        lines.append(f"| {h} | " + " | ".join(_pct(qd[c].mean()) for c in ("Q1", "Q2", "Q3", "Q4", "Q5"))
                     + f" | {_pct(m)} | {_fmt(t, 2)} | {_pct((qd['spread'] > 0).mean(), 0)} |")
    out.append("\n".join(lines) + "\n")

    out.append("## Is it just a value factor? Fama-MacBeth with controls (12m)\n")
    out.append("Each quarter the 12 month return is regressed on percentile ranks of the listed signals. "
               "The slope is the return gap between the lowest and highest ranked name for that signal, "
               "holding the others equal. If the score is only repackaged cheapness or momentum, its slope "
               "falls to zero once those are included.\n")
    P2 = P.assign(neg_gap=-P["gap"], neg_gd=-P["growth_dependence"], small=-P["log_mcap"])
    lines = ["| Specification | Regressor | Slope | t (NW) |", "|---|---|---|---|"]
    for label, xs in (("Score alone", ["score"]),
                      ("Score + earnings yield + FCF yield", ["score", "nopat_yield", "fcf_yield"]),
                      ("Score + all controls", ["score", "nopat_yield", "fcf_yield", "momentum", "piotroski", "small"])):
        d = P2 if "small" in xs else P2.assign(small=-P2["log_mcap"])
        fm = fama_macbeth(d, "fwd_12m", xs, lags_for("12m"))
        for x in xs:
            lines.append(f"| {label} | {x} | {_pct(fm.loc[x, 'mean']) if x in fm.index else 'n/a'} | "
                         f"{_fmt(fm.loc[x, 't'], 2) if x in fm.index else 'n/a'} |")
    out.append("\n".join(lines) + "\n")

    out.append("## Robustness\n")
    sn = sector_neutral_ic(P, "score", "fwd_12m")
    m, t = nw_mean_t(sn, lags_for("12m"))
    np_ = sub("noprior")
    npi = ic_by_date(np_, "score", "fwd_12m")
    npm, npt = nw_mean_t(npi, lags_for("12m"))
    ok = P[P["q_grade"].isin(["OK", "N/A"]) | P["q_grade"].isna()]
    oki = ic_by_date(ok, "score", "fwd_12m")
    okm, okt = nw_mean_t(oki, lags_for("12m"))
    obs = res[("score", "12m", "all")]["mean_ic"]
    pp = permutation_p(P, "score", "fwd_12m", obs, n=300) if np.isfinite(obs) else np.nan
    lines = ["| Check | Mean IC (12m) | t | Note |", "|---|---|---|---|",
             f"| Shipped score | {_fmt(obs)} | {_fmt(res[('score', '12m', 'all')]['t'], 2)} | baseline |",
             f"| Sector-neutral (rank within sector) | {_fmt(m)} | {_fmt(t, 2)} | removes sector bets |",
             f"| Damodaran priors off | {_fmt(npm)} | {_fmt(npt, 2)} | priors are a 2026 snapshot |",
             f"| Quality RED names removed | {_fmt(okm)} | {_fmt(okt, 2)} | does the quality gate help? |",
             f"| Permutation p-value | | | share of 300 random rankings with a mean IC at least as high: {_fmt(pp, 3)} |"]
    out.append("\n".join(lines) + "\n")

    out.append("### By fit grade and quality (12m forward return, equal-weighted)\n")
    allv = panel[(panel["variant"] == "priors") & panel["fwd_12m"].notna()]
    lines = ["| Group | Company-quarters | Mean 12m return | Median |", "|---|---|---|---|"]
    for label, mask in (("All built names", allv["fit_grade"].notna()), ("Grade A", allv["fit_grade"] == "A"),
                        ("Grade B", allv["fit_grade"] == "B"), ("Grade ROUTE (unranked)", allv["fit_grade"] == "ROUTE"),
                        ("Quality OK", allv["q_grade"] == "OK"), ("Quality CAUTION", allv["q_grade"] == "CAUTION"),
                        ("Quality RED", allv["q_grade"] == "RED")):
        g = allv.loc[mask, "fwd_12m"].dropna()
        lines.append(f"| {label} | {len(g)} | {_pct(g.mean())} | {_pct(g.median())} |")
    out.append("\n".join(lines) + "\n")

    out.append("### Score IC by calendar year (12m)\n")
    P3 = P.assign(year=P["date"].dt.year)
    lines = ["| Year of rebalance | Quarters | Score IC | Earnings yield IC |", "|---|---|---|---|"]
    for y, g in P3.groupby("year"):
        a_ = ic_by_date(g, "score", "fwd_12m")
        b_ = ic_by_date(g, "nopat_yield", "fwd_12m")
        if len(a_):
            lines.append(f"| {y} | {len(a_)} | {_fmt(a_.mean())} | {_fmt(b_.mean())} |")
    out.append("\n".join(lines) + "\n")

    out.append("## Exploratory, added after seeing the results above\n")
    out.append("These were not specified in advance, so they are explanations to test next, not findings. "
               "Longer horizons are included because an intrinsic-value signal may need more than a year to pay.\n")
    lines = ["| Signal | Horizon | Mean IC | t (NW) |", "|---|---|---|---|"]
    for h in EXPLORATORY:
        for name in ("score", "growth dependence only", "earnings yield (NOPAT/EV)", "small size"):
            col, d = BASE_SIGNALS[name]
            m, t = nw_mean_t(ic_by_date(P, col, f"fwd_{h}", d), lags_for(h))
            lines.append(f"| {name} | {h} | {_fmt(m)} | {_fmt(t, 2)} |")
    out.append("\n".join(lines) + "\n")
    P4 = P.assign(ey_over_wacc=P["nopat_yield"] / P["wacc"])
    lines = ["| Variant of the earnings yield | Mean IC (12m) | t (NW) |", "|---|---|---|"]
    for label, col, d in (("NOPAT / EV", "nopat_yield", 1), ("NOPAT / EV / WACC (what the score uses)", "ey_over_wacc", 1),
                          ("Low WACC", "wacc", -1), ("High beta", "beta", 1)):
        m, t = nw_mean_t(ic_by_date(P4, col, "fwd_12m", d), lags_for("12m"))
        lines.append(f"| {label} | {_fmt(m)} | {_fmt(t, 2)} |")
    out.append("\n".join(lines) + "\n")
    P5 = P.dropna(subset=["fwd_12m"]).copy()
    P5["q"] = P5.groupby("date")["score"].transform(lambda x: pd.qcut(x.rank(method="first"), 5, labels=False) + 1)
    g = P5.groupby("q")["fwd_12m"]
    lines = ["| Score quintile (5 = best) | Mean 12m | Median 12m | Lost more than 30% | Gained more than 30% | Average beta |",
             "|---|---|---|---|---|---|"]
    for q, x in g:
        lines.append(f"| {int(q)} | {_pct(x.mean())} | {_pct(x.median())} | {_pct((x < -0.3).mean())} | "
                     f"{_pct((x > 0.3).mean())} | {_fmt(P5.loc[x.index, 'beta'].mean(), 2)} |")
    out.append("\n".join(lines) + "\n")

    lines = ["| Quality and dilution measure | Direction | Mean IC (12m) | t (NW) |", "|---|---|---|---|"]
    for label, col, d in (("Piotroski F", "piotroski", 1), ("Altman Z'' (higher is safer)", "altman_z", 1),
                          ("Beneish M (lower is cleaner)", "beneish_m", -1), ("Accruals (lower is better)", "accruals", -1),
                          ("Share dilution, 3 years (lower is better)", "dilution_3y", -1),
                          ("Interest cover (higher is better)", "interest_cover", 1)):
        m, t = nw_mean_t(ic_by_date(P, col, "fwd_12m", d), lags_for("12m"))
        lines.append(f"| {label} | {'+' if d > 0 else '-'} | {_fmt(m)} | {_fmt(t, 2)} |")
    out.append("\n".join(lines) + "\n")

    out.append("## What this does and does not show\n")
    out.append("""- **Survivorship bias.** The sample is today's S&P 500. Companies that failed or were bought and left the index are missing, which flatters anything that buys cheap or troubled names. Names are only included from the date they joined the index, which removes the opposite problem (buying names because they were later added).
- **No point-in-time analyst estimates.** The plausible-growth anchor here uses reported history only. The live app can also use consensus, which this test did not evaluate.
- **The base rate column is not tested.** It is computed from full-history windows that include the future, so using it here would leak.
- **Prices and costs.** Yahoo adjusted closes, equal weights, no trading costs or taxes. Quintile spreads that look large may not survive turnover.
- **Few independent observations.** About 50 quarters. Overlapping 6 and 12 month returns are corrected with Newey-West errors, but the effective sample is small, so treat a t-statistic near 2 as suggestive rather than settled.
- **Large-cap US only.** Nothing here speaks to India, the UAE or small caps, where the same code runs but has not been tested.
- **Not advice.** This is a test of a screening heuristic, not a recommendation to buy anything.
""")
    return "\n".join(out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=("download", "run", "report"))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, help="Only the first N quarters (smoke test).")
    args = ap.parse_args(argv)
    if args.step == "download":
        download(args.workers)
    elif args.step == "run":
        run(args.workers, limit=args.limit)
    else:
        panel = pd.read_csv(PANEL, parse_dates=["date"])
        reading = REPORT.with_name("backtest_reading.md")
        REPORT.parent.mkdir(parents=True, exist_ok=True)
        REPORT.write_text(build_report(panel, reading.read_text() if reading.exists() else ""))
        print(f"Wrote {REPORT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
