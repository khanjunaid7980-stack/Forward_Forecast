"""
Batch screen: run the reverse DCF over a universe and write ranked CSV snapshots.

    python screener.py --universe data/universe/starter.csv --out data

Outputs
    data/screen.csv               latest snapshot, read by the Streamlit Screener page
    data/history/YYYY-MM-DD.csv   dated copy, so changes in the rank can be followed over time

Design rules
- Rank, never price. The score orders names by "how little does the price ask of the
  company"; it is not a target price. A walk-forward test (docs/BACKTEST.md) found no evidence that it predicts returns.
- Every row carries the fit grade and reason codes from engine.model_fit().
- A failed fetch never deletes a good row: the previous values are carried forward
  and marked "stale".
- Yahoo rate limits and blocks are expected on shared cloud IPs, so the run stops early
  after a run of refused requests instead of hammering the server.
"""
from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

import edgar
import engine as e
import financials as fin
import quality as qual
import signals

HORIZON = 10
FLAG_SEP = ";"
MAX_CONSECUTIVE_RATE_LIMITS = 8
MIN_NAMES_TO_RANK = 3
GRADE_ORDER = {"A": 0, "B": 1}

COLUMNS = [
    "ticker", "company", "sector", "industry", "currency", "lens", "status", "error", "as_of",
    "fit_grade", "fit_flags", "route_hint",
    "rank", "score",
    "implied_g", "g_anchor", "gap", "g_hist", "g_est",
    "epv_ev", "growth_dependence", "nopat_yield",
    "implied_margin", "margin_used", "margin_ttm", "margin_norm", "implied_g_norm",
    "tv_pct", "incr_roic", "wacc", "s2c", "s2c_src",
    "price", "mkt_cap", "ev", "basis", "revenue",
    "implied_roe", "roe_median", "roe_gap", "pb", "fair_pb",
    "source", "base_rate", "q_grade", "q_flags", "piotroski", "altman_z", "beneish_m", "accruals",
    "dilution_3y", "interest_cover",
    "buyback_yield", "rev_net_30d", "insider_buyers", "sector_postings_yoy", "alt_yoy", "confirm_flags", "confirm_text",
]


def market_of(ticker: str) -> str:
    """Coarse market label from the Yahoo ticker suffix."""
    t = ticker.upper()
    for suffix, name in ((".NS", "India"), (".BO", "India"), (".AE", "UAE"), (".AD", "UAE"),
                         (".L", "UK"), (".TO", "Canada"), (".HK", "Hong Kong")):
        if t.endswith(suffix):
            return name
    return "US" if "." not in t else "Other"


# ── universe ──────────────────────────────────────────────────────────────────

def load_universe(path) -> pd.DataFrame:
    """CSV with a `ticker` column and optional `name`, `group`. Upper-cased and de-duplicated."""
    df = pd.read_csv(path, dtype=str).fillna("")
    df.columns = [c.strip().lower() for c in df.columns]
    if "ticker" not in df.columns:
        raise ValueError(f"{path} needs a 'ticker' column.")
    df["ticker"] = df["ticker"].str.strip().str.upper()
    df = df[df["ticker"] != ""].drop_duplicates("ticker").reset_index(drop=True)
    for col in ("name", "group", "cik"):
        if col not in df.columns:
            df[col] = ""
    # US names that are in the S&P 500 get their SEC identifier automatically.
    sp = edgar._gics()
    if len(sp):
        by_symbol = {str(sym).replace(".", "-").upper(): str(int(cik)) for sym, cik in
                     pd.read_csv(Path(edgar.__file__).parent / "data" / "universe" / "sp500.csv")[["Symbol", "CIK"]].values}
        fill = df["cik"].eq("") & df["ticker"].map(market_of).eq("US")
        df.loc[fill, "cik"] = df.loc[fill, "ticker"].map(by_symbol).fillna("")
    return df[["ticker", "name", "group", "cik"]]


# ── one ticker ────────────────────────────────────────────────────────────────

def _nan_row(ticker: str, status: str, error: str, as_of: str) -> dict:
    row = {c: np.nan for c in COLUMNS}
    row.update(ticker=ticker, status=status, error=error, as_of=as_of, lens="fcff")
    return row


def _financial_row(ticker: str, fetch_fin, as_of: str) -> dict:
    try:
        r = fin.compute_financial(fetch_fin(ticker))
    except Exception as ex:
        row = _nan_row(ticker, "error", f"financials: {type(ex).__name__}: {str(ex)[:200]}", as_of)
        row["lens"] = "pb_roe"                    # it is a bank, even if its figures could not be fetched today
        return row
    row = _nan_row(ticker, "ok", "", as_of)
    row.update(
        lens="pb_roe", company=r["company"], sector=r["sector"], industry=r["industry"], currency=r["currency"],
        fit_grade=r["grade"], fit_flags=FLAG_SEP.join(r["flags"]),
        route_hint="Check book value and ROE history." if r["grade"] == "ROUTE" else "",
        implied_roe=r["implied_roe"], roe_median=r["roe_median"], roe_gap=r["roe_gap"], pb=r["pb"], fair_pb=r["fair_pb"],
        wacc=r["ke"], price=r["price"], mkt_cap=r["mkt_cap"], basis="annual ROE",
    )
    return row


def screen_one(ticker: str, fetch, *, horizon: int = HORIZON, margin_basis: str = "ttm",
               as_of: str = "", fetch_fin=None, light: bool = False, confirm=None) -> dict:
    """Fetch and model one ticker. Never raises; failures come back as a status row."""
    try:
        d = fetch(ticker)
    except e.FinancialCompanyError:
        return _financial_row(ticker, fetch_fin or fin.fetch_financial, as_of)
    except e.UnsupportedCompanyError as ex:
        return _nan_row(ticker, "unsupported", str(ex)[:200], as_of)
    except Exception as ex:                                        # network, data, rate limit
        return _nan_row(ticker, "error", f"{type(ex).__name__}: {str(ex)[:200]}", as_of)
    try:
        r = e.compute_model(d, horizon=horizon, margin_basis=margin_basis, light=light)
        norm = d.get("margin_norm", np.nan)
        rn = (e.compute_model(d, horizon=horizon, margin_basis="normalised", light=light)
              if np.isfinite(norm) and margin_basis != "normalised" else None)
    except Exception as ex:
        return _nan_row(ticker, "error", f"model: {type(ex).__name__}: {str(ex)[:200]}", as_of)

    fit = r["fit"]
    anchor = r["g_anchor"]
    gap = r["implied_g"] - anchor if np.isfinite(r["implied_g"]) and np.isfinite(anchor) else np.nan
    row = _nan_row(ticker, "ok", "", as_of)
    row.update(
        company=r["company"], sector=r["sector"], industry=r["industry"], currency=r["currency"],
        fit_grade=fit["grade"], fit_flags=FLAG_SEP.join(fit["flags"]), route_hint=fit["hint"],
        implied_g=r["implied_g"], g_anchor=anchor, gap=gap, g_hist=r["g_long"], g_est=r.get("g_est", np.nan),
        epv_ev=r["epv_ev"], growth_dependence=r["growth_dependence"], nopat_yield=r["nopat_yield"],
        implied_margin=r["implied_margin"], margin_used=r["margin"], margin_ttm=r["op_margin"],
        margin_norm=norm, implied_g_norm=(rn["implied_g"] if rn else np.nan),
        tv_pct=r["tv_pct"], incr_roic=r["incr_roic"], wacc=r["wacc"], s2c=r["s2c"], s2c_src=r["s2c_src"],
        price=r["price"], mkt_cap=r["mkt_cap"], ev=r["ev"], basis=r["basis"], revenue=r["base_rev"],
        source=d.get("source", "yahoo"), base_rate=r.get("base_rate", np.nan),
        buyback_yield=d.get("buyback_yield", np.nan),
    )
    if confirm is not None:                      # context for the analyst; never part of the score
        try:
            row.update(signals.as_columns(confirm(d, ticker)))
        except Exception:                        # noqa: BLE001
            pass
    q = d.get("quality")
    if q:
        row.update(q_grade=q["q_grade"], q_flags=FLAG_SEP.join(q["q_flags"]), piotroski=q["piotroski"],
                   altman_z=q["altman_z"], beneish_m=q["beneish_m"], accruals=q["accruals"],
                   dilution_3y=q["dilution_3y"], interest_cover=q["interest_cover"])
    return row


# ── data sources ──────────────────────────────────────────────────────────────

def make_fetch(universe: pd.DataFrame, source: str = "auto", log=print):
    """Pick the data path per ticker.

    auto   US names with an SEC identifier use EDGAR fundamentals plus Yahoo's price endpoint
           (same code path as the backtest, works while Yahoo's `info` is blocked). Everything
           else, and any EDGAR failure, uses Yahoo.
    yahoo  Yahoo only. Quality scores are still added for names with an SEC identifier.
    edgar  EDGAR only, for names that have an identifier.
    """
    ciks = {t: int(c) for t, c in zip(universe["ticker"], universe.get("cik", [""] * len(universe))) if str(c).strip()}

    def fetch(ticker: str) -> dict:
        cik = ciks.get(ticker)
        if cik and source in ("auto", "edgar"):
            try:
                return edgar.fetch_us(ticker, cik)
            except e.UnsupportedCompanyError:            # a bank: let the screener route it, do not retry on Yahoo
                raise
            except Exception as ex:                      # noqa: BLE001
                if source == "edgar":
                    raise
                log(f"  {ticker}: EDGAR path failed ({type(ex).__name__}: {str(ex)[:80]}); trying Yahoo")
        d = e.fetch_data(ticker)
        if cik:
            try:
                d["quality"] = qual.quality(edgar.fetch_facts(cik).view())
            except Exception:                            # noqa: BLE001 - quality is optional
                pass
        return d

    return fetch


# ── a whole run ───────────────────────────────────────────────────────────────

def _carry(ticker: str, prev: pd.Series, error: str) -> dict:
    row = {c: prev.get(c, np.nan) for c in COLUMNS}
    row.update(ticker=ticker, status="stale", error=error[:200])   # as_of stays the date of the good data
    return row


def _looks_blocked(error: str) -> bool:
    """Rate limits, and Yahoo's habit of answering a blocked or crumbless request with an empty
    record, which yfinance surfaces as 'No data found'. A run of these means Yahoo is refusing us."""
    text = error.lower()
    return e._is_rate_limit(Exception(error)) or any(
        x in text for x in ("no data found", "unauthorized", "invalid crumb", "401"))


def make_confirm():
    """Callback that gathers confirmation signals, using Yahoo for revisions and insiders."""
    def confirm(d: dict, ticker: str) -> list:
        import yfinance as yf
        return signals.collect(d, ticker, yf.Ticker(ticker))
    return confirm


def run_screen(universe: pd.DataFrame, *, fetch=None, fetch_fin=None, horizon: int = HORIZON,
               margin_basis: str = "ttm", sleep: float = 1.5, previous: pd.DataFrame | None = None,
               as_of: str | None = None, max_rate_limits: int = MAX_CONSECUTIVE_RATE_LIMITS, log=print,
               confirm=None) -> pd.DataFrame:
    fetch = fetch or e.fetch_data
    as_of = as_of or datetime.now(timezone.utc).date().isoformat()
    prev = (previous.set_index("ticker") if previous is not None and len(previous) else None)
    meta = universe.set_index("ticker")

    rows, consecutive, stopped = [], 0, False
    for i, ticker in enumerate(universe["ticker"], 1):
        if stopped:
            row = _nan_row(ticker, "skipped", "Run stopped early: Yahoo kept refusing requests.", as_of)
        else:
            row = screen_one(ticker, fetch, horizon=horizon, margin_basis=margin_basis, as_of=as_of,
                             fetch_fin=fetch_fin, confirm=confirm)
            if row["status"] == "error" and _looks_blocked(row["error"]):
                consecutive += 1
                if consecutive >= max_rate_limits:
                    stopped = True
                    log(f"Stopping early: {consecutive} blocked or rate-limited requests in a row.")
            elif row["status"] != "error":
                consecutive = 0
            if sleep and i < len(universe):
                time.sleep(sleep)
        if row["status"] in ("error", "skipped") and prev is not None and ticker in prev.index \
                and prev.loc[ticker].get("status") in ("ok", "stale"):
            row = _carry(ticker, prev.loc[ticker], row["error"])
        if not row.get("company") or (isinstance(row["company"], float) and np.isnan(row["company"])):
            row["company"] = meta.loc[ticker, "name"] or np.nan
        rows.append(row)
        log(f"[{i}/{len(universe)}] {ticker}: {row['status']}"
            + (f" {row['fit_grade']}" if row["status"] in ("ok", "stale") else ""))
    return add_scores(pd.DataFrame(rows, columns=COLUMNS))


def add_scores(df: pd.DataFrame, min_names: int = MIN_NAMES_TO_RANK) -> pd.DataFrame:
    """Score and rank the A and B names, separately for each valuation lens.

    Operating companies (lens "fcff"): score = 100 x average percentile of (a) how far implied
    growth sits below the plausible anchor and (b) how small the growth-dependent share of EV is.
    Financials (lens "pb_roe"): score = 100 x percentile of how far the ROE the price needs sits
    below the median ROE the company has delivered. Higher means the price asks less of the
    company. A names rank above B names. ROUTE, errors and names missing an input stay unranked.
    This is a heuristic, not a validated signal.
    """
    df = df.copy()
    for col, default in (("lens", "fcff"), ("roe_gap", np.nan)):
        if col not in df:
            df[col] = default
    df["score"] = np.nan
    df["rank"] = np.nan
    live = df["fit_grade"].isin(list(GRADE_ORDER)) & df["status"].isin(["ok", "stale"])
    lens = df["lens"].fillna("fcff")
    masks = {
        "fcff": live & (lens == "fcff") & df["gap"].notna() & df["growth_dependence"].notna(),
        "pb_roe": live & (lens == "pb_roe") & df["roe_gap"].notna(),
    }
    for name, ok in masks.items():
        if ok.sum() < min_names:
            continue
        sub = df[ok]
        if name == "fcff":
            score = 100 * (0.5 * (-sub["gap"]).rank(pct=True) + 0.5 * (-sub["growth_dependence"]).rank(pct=True))
        else:
            score = 100 * (-sub["roe_gap"]).rank(pct=True)
        df.loc[ok, "score"] = score
        order = (pd.DataFrame({"g": sub["fit_grade"].map(GRADE_ORDER), "s": score})
                 .sort_values(["g", "s"], ascending=[True, False]).index)
        df.loc[order, "rank"] = np.arange(1, len(order) + 1)
    return df


def write_outputs(df: pd.DataFrame, outdir, as_of: str) -> tuple[Path, Path]:
    outdir = Path(outdir)
    (outdir / "history").mkdir(parents=True, exist_ok=True)
    latest, dated = outdir / "screen.csv", outdir / "history" / f"{as_of}.csv"
    ordered = df.sort_values(["rank", "ticker"], na_position="last")
    for path in (latest, dated):
        ordered.to_csv(path, index=False, float_format="%.6g")
    return latest, dated


def read_screen(path) -> pd.DataFrame:
    text = {c: str for c in ("fit_flags", "route_hint", "error", "s2c_src", "basis", "lens", "confirm_flags",
                             "confirm_text", "q_flags", "q_grade", "source")}
    df = pd.read_csv(path, dtype=text)
    for c in COLUMNS:                          # snapshots written by an older version lack newer columns
        if c not in df.columns:
            df[c] = np.nan
    for c in ("fit_flags", "route_hint", "error", "confirm_flags", "confirm_text", "q_flags"):
        df[c] = df[c].astype(object).fillna("")
    df["lens"] = df["lens"].replace("nan", np.nan).fillna("fcff")
    return df


# ── command line ──────────────────────────────────────────────────────────────

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--universe", default="data/universe/starter.csv")
    ap.add_argument("--tickers", help="Comma separated tickers; overrides --universe.")
    ap.add_argument("--out", default="data")
    ap.add_argument("--horizon", type=int, default=HORIZON, choices=(5, 7, 10))
    ap.add_argument("--margin-basis", default="ttm", choices=("ttm", "normalised"))
    ap.add_argument("--sleep", type=float, default=1.5, help="Seconds between tickers.")
    ap.add_argument("--limit", type=int, help="Only the first N tickers (for a quick test).")
    ap.add_argument("--source", default="auto", choices=("auto", "yahoo", "edgar"),
                    help="auto: EDGAR for US names that have a CIK, Yahoo for the rest.")
    ap.add_argument("--confirm", action="store_true",
                    help="Also gather confirmation signals (revisions, insiders, hiring, alt data). Slower; not in the score.")
    args = ap.parse_args(argv)

    if args.tickers:
        uni = pd.DataFrame({"ticker": [t.strip().upper() for t in args.tickers.split(",") if t.strip()]})
        uni["name"], uni["group"], uni["cik"] = "", "", ""
    else:
        uni = load_universe(args.universe)
    if args.limit:
        uni = uni.head(args.limit)

    out = Path(args.out)
    previous = read_screen(out / "screen.csv") if (out / "screen.csv").exists() else None
    as_of = datetime.now(timezone.utc).date().isoformat()
    if args.tickers:                       # ad-hoc tickers: look up SEC identifiers like a file would
        fill = uni["ticker"].map(market_of).eq("US")
        sp = pd.read_csv(Path(edgar.__file__).parent / "data" / "universe" / "sp500.csv")
        by_symbol = {str(a).replace(".", "-").upper(): str(int(b)) for a, b in sp[["Symbol", "CIK"]].values}
        uni.loc[fill, "cik"] = uni.loc[fill, "ticker"].map(by_symbol).fillna("")
    df = run_screen(uni, fetch=make_fetch(uni, args.source), horizon=args.horizon,
                    margin_basis=args.margin_basis, sleep=args.sleep, previous=previous, as_of=as_of,
                    confirm=make_confirm() if args.confirm else None)
    latest, dated = write_outputs(df, out, as_of)

    counts = df["status"].value_counts().to_dict()
    grades = df.loc[df["status"].isin(["ok", "stale"]), "fit_grade"].value_counts().to_dict()
    print(f"\nWrote {latest} and {dated}\nstatus: {counts}\nfit grades: {grades}")
    top = df[df["rank"].notna()].sort_values("rank").head(10)
    if len(top):
        print(top[["rank", "ticker", "fit_grade", "implied_g", "g_anchor", "growth_dependence", "score"]]
              .to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    return 0 if counts.get("ok", 0) + counts.get("stale", 0) > 0 else 1


if __name__ == "__main__":
    sys.exit(main())
