"""
Reverse DCF / Expectations Investing engine.

fetch_data()    : network layer (Yahoo Finance via yfinance). Cache it in the UI.
compute_model() : pure math. Re-runs instantly when assumptions change.

Conventions
- Every money value is converted into the stock's trading currency.
- Lease liabilities are excluded from debt: operating income is already
  stated after lease expense, so counting leases as debt would double-count.
- Reinvestment = (capex - D&A) + increase in working capital + acquisitions.
  Sales-to-capital (S2C) = change in revenue / reinvestment.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd
import yfinance as yf
from scipy.optimize import brentq

DEFAULT_S2C = 1.5
DEFAULT_RF = 0.0425
DEFAULT_ERP = 0.05
DEFAULT_TAX = 0.21
KD_SPREAD = 0.015            # fallback pre-tax cost of debt = rf + spread
G_MIN, G_MAX = -0.30, 1.50   # solver search range for implied growth
WACC_FLOOR, WACC_CAP = 0.04, 0.25

# FCFF DCF is not meaningful where debt is raw material rather than financing.
UNSUPPORTED_INDUSTRIES = ("Banks", "Insurance", "Mortgage Finance", "Capital Markets")

# Yahoo quotes some listings in minor units (pence, cents).
MINOR_UNITS = {"GBp": ("GBP", 0.01), "GBX": ("GBP", 0.01), "ZAc": ("ZAR", 0.01), "ILA": ("ILS", 0.01)}

REV = ("Total Revenue", "Operating Revenue")
EBIT = ("Operating Income", "Total Operating Income As Reported")


class UnsupportedCompanyError(ValueError):
    """Raised when the reverse DCF framework does not fit the company."""


# ── helpers ──────────────────────────────────────────────────────────────────

def _safe(val, default=np.nan) -> float:
    try:
        v = float(val)
    except (TypeError, ValueError):
        return default
    return v if np.isfinite(v) else default


def _row(df, *labels):
    """Exact, case-insensitive row match tried in the order given.

    Returns a numeric Series sorted oldest -> newest, or None. Exact matching
    matters: a substring search for "EBIT" would return "Normalized EBITDA".
    """
    if df is None or getattr(df, "empty", True):
        return None
    lookup = {str(i).strip().lower(): i for i in df.index}
    for lbl in labels:
        key = lookup.get(lbl.lower())
        if key is None:
            continue
        s = df.loc[key]
        if isinstance(s, pd.DataFrame):
            s = s.iloc[0]
        s = pd.to_numeric(s, errors="coerce")
        s.index = pd.to_datetime(s.index, errors="coerce")
        return s[s.index.notna()].sort_index()
    return None


def _last(series, default=np.nan) -> float:
    if series is None:
        return default
    s = series.dropna()
    return float(s.iloc[-1]) if len(s) else default


def _ttm_sum(series) -> float:
    """Sum of the 4 latest reported quarters, or NaN unless they are consecutive."""
    if series is None:
        return np.nan
    s = series.dropna().sort_index()
    if len(s) < 4:
        return np.nan
    last4 = s.iloc[-4:]
    span = (last4.index[-1] - last4.index[0]).days   # 3 quarter-gaps ~ 273 days
    if not 240 <= span <= 310:
        return np.nan
    return float(last4.sum())


def _cagr(end, start, years) -> float:
    if years <= 0 or start <= 0 or end <= 0:
        return np.nan
    return (end / start) ** (1 / years) - 1


def _get(tk, attr):
    try:
        df = getattr(tk, attr)
        return df if isinstance(df, pd.DataFrame) and not df.empty else None
    except Exception:
        return None


def _last_close(symbol: str) -> float:
    try:
        hist = yf.Ticker(symbol).history(period="5d")
        return _safe(hist["Close"].dropna().iloc[-1])
    except Exception:
        return np.nan


# ── data layer ────────────────────────────────────────────────────────────────

def _is_rate_limit(exc: Exception) -> bool:
    if type(exc).__name__ == "YFRateLimitError":
        return True
    s = str(exc).lower()
    return any(x in s for x in ("too many requests", "rate limit", "429"))


def fetch_data(ticker: str) -> dict:
    """Fetch with up to 3 attempts on rate-limit errors (3 s / 6 s backoff)."""
    ticker = ticker.upper().strip()
    if not ticker:
        raise ValueError("Enter a ticker symbol.")
    for attempt in range(3):
        try:
            return _fetch_data_inner(ticker)
        except Exception as exc:
            if _is_rate_limit(exc) and attempt < 2:
                time.sleep(3 * 2 ** attempt)
                continue
            raise
    raise RuntimeError("unreachable")


def _fx_rate(from_ccy: str, to_ccy: str) -> float:
    """Units of to_ccy per 1 unit of from_ccy."""
    if from_ccy == to_ccy:
        return 1.0
    rate = _last_close(f"{from_ccy}{to_ccy}=X")
    if np.isnan(rate) or rate <= 0:
        raise ValueError(f"Financials are reported in {from_ccy} but the stock trades in "
                         f"{to_ccy}, and no {from_ccy}/{to_ccy} exchange rate was available.")
    return rate


def _risk_free() -> tuple[float, str]:
    tnx = _last_close("^TNX")   # 10Y US Treasury yield, quoted in percent
    if np.isfinite(tnx) and 0 < tnx < 20:
        return tnx / 100, "10Y UST (live)"
    return DEFAULT_RF, "default"


def _period_values(inc_q, inc_a) -> tuple[dict, str]:
    """Revenue, EBIT, tax and pretax income on one consistent basis: TTM, else last FY."""
    rows = {"rev": REV, "ebit": EBIT, "tax": ("Tax Provision",), "pretax": ("Pretax Income",)}
    ttm = {k: _ttm_sum(_row(inc_q, *lbl)) for k, lbl in rows.items()}
    if np.isfinite(ttm["rev"]) and np.isfinite(ttm["ebit"]):
        end = _row(inc_q, *REV).dropna().index[-1]
        return ttm, f"TTM to {end:%b %Y}"
    fy = {k: _last(_row(inc_a, *lbl)) for k, lbl in rows.items()}
    rev_a = _row(inc_a, *REV)
    if rev_a is not None and rev_a.notna().any():
        return fy, f"FY to {rev_a.dropna().index[-1]:%b %Y}"
    return fy, "N/A"


def _compute_s2c(inc_a, cf_a) -> tuple[float, str]:
    """Aggregate sales-to-capital over up to 3 recent fiscal years, aligned by date."""
    rev = _row(inc_a, *REV)
    capex = _row(cf_a, "Capital Expenditure")
    if rev is None or capex is None:
        return DEFAULT_S2C, "default (no capex data)"
    parts = {
        "rev": rev, "capex": capex,
        "da": _row(cf_a, "Depreciation And Amortization", "Depreciation Amortization Depletion"),
        "nwc": _row(cf_a, "Change In Working Capital"),
        "acq": _row(cf_a, "Net Business Purchase And Sale", "Purchase Of Business"),
    }
    df = pd.concat({k: v for k, v in parts.items() if v is not None}, axis=1)
    df = df.reindex(columns=list(parts)).sort_index().dropna(subset=["rev", "capex"])
    df[["da", "nwc", "acq"]] = df[["da", "nwc", "acq"]].fillna(0.0)
    if len(df) < 2:
        return DEFAULT_S2C, "default (too few years)"

    d_rev = df["rev"].diff().iloc[1:].tail(3)
    # Cash-flow signs: capex, NWC build-up and acquisitions are negative outflows.
    reinvest = (df["capex"].abs() - df["da"].abs() - df["nwc"] - df["acq"]).loc[d_rev.index]
    total_drev, total_re = float(d_rev.sum()), float(reinvest.sum())
    if total_drev <= 0 or total_re <= 0:
        return DEFAULT_S2C, "default (revenue or reinvestment not positive)"
    return float(np.clip(total_drev / total_re, 0.5, 5.0)), f"historical ({len(d_rev)}-yr aggregate)"


def _historical_growth(inc_a) -> tuple[float, float, int]:
    """Latest fiscal-year growth and the longest available CAGR (years from dates)."""
    rev = _row(inc_a, *REV)
    if rev is None:
        return np.nan, np.nan, 0
    rev = rev.dropna()
    rev = rev[rev > 0]
    if len(rev) < 2:
        return np.nan, np.nan, 0
    g1 = float(rev.iloc[-1] / rev.iloc[-2] - 1)
    years = int(round((rev.index[-1] - rev.index[0]).days / 365.25))
    g_long = _cagr(float(rev.iloc[-1]), float(rev.iloc[0]), years) if years >= 2 else np.nan
    return g1, g_long, years


def _fetch_data_inner(ticker: str) -> dict:
    tk = yf.Ticker(ticker)
    info = tk.info or {}
    if not info or len(info) < 5:
        raise ValueError(f"No data found for '{ticker}'. Check the symbol.")
    if info.get("quoteType") not in (None, "EQUITY"):
        raise UnsupportedCompanyError(
            f"{ticker} is a {info.get('quoteType')}, not a single company's stock.")

    company = info.get("longName") or info.get("shortName") or ticker
    sector = info.get("sector") or "N/A"
    industry = info.get("industry") or "N/A"
    if industry.startswith(UNSUPPORTED_INDUSTRIES):
        raise UnsupportedCompanyError(
            f"{company} is in {industry}. A free-cash-flow-to-firm DCF is not meaningful for "
            "banks, insurers and brokers, because debt is their raw material rather than "
            "financing. Use a P/B vs ROE or dividend discount framework instead.")

    warn: list[str] = []

    # ── price, currency, market cap ──────────────────────────────────────
    price = _safe(info.get("currentPrice") or info.get("regularMarketPrice"))
    if np.isnan(price) or price <= 0:
        raise ValueError(f"No current price available for {ticker}.")
    price_ccy = info.get("currency") or "USD"
    if price_ccy in MINOR_UNITS:
        price_ccy, unit = MINOR_UNITS[price_ccy]
        price *= unit
        warn.append(f"Price quoted in minor units; converted to {price_ccy}.")
        mkt_cap = price * _safe(info.get("sharesOutstanding"))
    else:
        mkt_cap = _safe(info.get("marketCap"))
        if np.isnan(mkt_cap):
            mkt_cap = price * _safe(info.get("sharesOutstanding"))
    if np.isnan(mkt_cap) or mkt_cap <= 0:
        raise ValueError(f"No market capitalisation available for {ticker}.")
    # All share classes, implied by market cap. sharesOutstanding can cover one class only.
    shares = mkt_cap / price

    fin_ccy = info.get("financialCurrency") or price_ccy
    fx = _fx_rate(fin_ccy, price_ccy)
    if fx != 1.0:
        warn.append(f"Financials reported in {fin_ccy}; converted to {price_ccy} at {fx:.4f}.")

    # ── statements ───────────────────────────────────────────────────────
    inc_q = _get(tk, "quarterly_income_stmt")
    inc_a = _get(tk, "income_stmt")
    cf_a = _get(tk, "cashflow")
    bs_q = _get(tk, "quarterly_balance_sheet")

    pv, basis = _period_values(inc_q, inc_a)
    base_rev, base_ebit = pv["rev"] * fx, pv["ebit"] * fx
    if not (np.isfinite(base_rev) and base_rev > 0):
        raise ValueError(f"No revenue data available for {ticker}.")
    if not np.isfinite(base_ebit):
        raise ValueError(f"No operating income data available for {ticker}.")
    if basis.startswith("FY"):
        warn.append("Quarterly data incomplete; using the last fiscal year instead of TTM.")

    if pv["pretax"] > 0 and pv["tax"] > 0:
        tax_rate = float(np.clip(pv["tax"] / pv["pretax"], 0.05, 0.40))
    else:
        tax_rate = DEFAULT_TAX

    # ── balance sheet / EV bridge ────────────────────────────────────────
    total_debt = _safe(info.get("totalDebt"))
    if np.isnan(total_debt):
        total_debt = _last(_row(bs_q, "Total Debt"), 0.0)
    leases = _last(_row(bs_q, "Capital Lease Obligations"))
    if np.isnan(leases):
        leases = (_last(_row(bs_q, "Long Term Capital Lease Obligation"), 0.0)
                  + _last(_row(bs_q, "Current Capital Lease Obligation"), 0.0))
    leases = min(leases, total_debt)
    debt = (total_debt - leases) * fx
    leases *= fx
    minority = _last(_row(bs_q, "Minority Interest"), 0.0) * fx
    preferred = _last(_row(bs_q, "Preferred Stock"), 0.0) * fx
    cash = _safe(info.get("totalCash"))
    if np.isnan(cash):
        cash = _last(_row(bs_q, "Cash Cash Equivalents And Short Term Investments"), 0.0)
    cash *= fx

    net_claims = debt + minority + preferred - cash
    ev = mkt_cap + net_claims

    # ── cost of capital inputs ───────────────────────────────────────────
    rf, rf_src = _risk_free()
    beta = _safe(info.get("beta"), 1.0)
    interest = abs(_last(_row(inc_a, "Interest Expense", "Interest Expense Non Operating")))
    kd_pre = float(np.clip(interest * fx / debt, 0.02, 0.12)) if (np.isfinite(interest) and debt > 0) else np.nan

    s2c, s2c_src = _compute_s2c(inc_a, cf_a)
    g1, g_long, long_years = _historical_growth(inc_a)

    fcf = _safe(info.get("freeCashflow")) * fx

    return dict(
        ticker=ticker, company=company, sector=sector, industry=industry,
        currency=price_ccy, fin_currency=fin_ccy, fx=fx,
        # market values
        price=price, shares=shares, mkt_cap=mkt_cap, ev=ev,
        debt=debt, leases=leases, minority=minority, preferred=preferred,
        cash=cash, net_claims=net_claims,
        # fundamentals
        basis=basis, base_rev=base_rev, base_ebit=base_ebit,
        op_margin=base_ebit / base_rev, tax_rate=tax_rate,
        gross_margin=_safe(info.get("grossMargins")),
        # model inputs
        beta=beta, rf=rf, rf_src=rf_src, kd_pre=kd_pre, s2c=s2c, s2c_src=s2c_src,
        # market metrics
        pe_fwd=_safe(info.get("forwardPE")), pe_trail=_safe(info.get("trailingPE")),
        ev_ebitda=_safe(info.get("enterpriseToEbitda")),
        fcf=fcf, fcf_yield=fcf / mkt_cap if np.isfinite(fcf) else np.nan,
        rev_growth_q=_safe(info.get("revenueGrowth")),
        analyst_tgt=_safe(info.get("targetMeanPrice")),
        analyst_lo=_safe(info.get("targetLowPrice")),
        analyst_hi=_safe(info.get("targetHighPrice")),
        analyst_n=info.get("numberOfAnalystOpinions"),
        # history
        g1=g1, g_long=g_long, long_years=long_years,
        warnings=warn,
    )


# ── WACC ─────────────────────────────────────────────────────────────────────

def compute_wacc(data: dict, erp: float = DEFAULT_ERP) -> tuple[float, dict]:
    rf = data["rf"]
    beta = max(data["beta"], 0.5)
    ke = rf + beta * erp
    kd_pre = data["kd_pre"] if np.isfinite(data.get("kd_pre", np.nan)) else rf + KD_SPREAD
    kd = kd_pre * (1 - data["tax_rate"])
    e, d = data["mkt_cap"], max(data["debt"] + data["preferred"], 0.0)
    wacc = float(np.clip((ke * e + kd * d) / (e + d), 0.05, 0.20))
    return wacc, dict(rf=rf, erp=erp, beta=beta, ke=ke, kd_pre=kd_pre, we=e / (e + d))


# ── DCF core ─────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class Assumptions:
    wacc: float
    margin: float
    gn: float = 0.025
    horizon: int = 7
    tv_method: str = "perpetuity"   # "perpetuity": RONIC = WACC (Rappaport/Mauboussin)
    mid_year: bool = True           # "growing":    RONIC = S2C-implied incremental ROIC

    @property
    def gn_eff(self) -> float:
        return min(self.gn, self.wacc - 0.005)


def incremental_roic(data: dict, margin: float) -> float:
    """After-tax return on each extra unit of capital: S2C x NOPAT margin."""
    return data["s2c"] * margin * (1 - data["tax_rate"])


def terminal_reinvestment_rate(data: dict, a: Assumptions) -> float:
    """Share of terminal NOPAT reinvested to sustain growth gn: rr = gn / RONIC."""
    ronic = a.wacc if a.tv_method == "perpetuity" else incremental_roic(data, a.margin)
    if ronic <= 0:
        return 1.0
    return float(np.clip(a.gn_eff / ronic, 0.0, 1.0))


def _dcf(g: float, data: dict, a: Assumptions, detail: bool = False):
    rev0, tax, s2c = data["base_rev"], data["tax_rate"], data["s2c"]
    w, m, horizon, gn = a.wacc, a.margin, a.horizon, a.gn_eff
    shift = 0.5 if a.mid_year else 0.0

    rows, pv_sum, rev_prev = [], 0.0, rev0
    for t in range(1, horizon + 1):
        rev_t = rev0 * (1 + g) ** t
        ebit_t = rev_t * m
        nopat_t = ebit_t * (1 - tax)
        reinvest = (rev_t - rev_prev) / s2c
        fcff_t = nopat_t - reinvest
        pv_f = fcff_t / (1 + w) ** (t - shift)
        pv_sum += pv_f
        if detail:
            rows.append(dict(Year=f"Y{t}", Revenue=rev_t, EBIT=ebit_t, NOPAT=nopat_t,
                             Reinvestment=reinvest, FCFF=fcff_t, PV_FCFF=pv_f))
        rev_prev = rev_t

    nopat_next = rev_prev * m * (1 - tax) * (1 + gn)
    tv = nopat_next * (1 - terminal_reinvestment_rate(data, a)) / (w - gn)
    pv_tv = tv / (1 + w) ** (horizon - shift)
    if detail:
        rows.append(dict(Year="Terminal", Revenue=None, EBIT=None, NOPAT=nopat_next,
                         Reinvestment=None, FCFF=tv, PV_FCFF=pv_tv))
        return rows, pv_sum, pv_tv
    return pv_sum + pv_tv


def dcf_value(g: float, data: dict, a: Assumptions) -> float:
    return _dcf(g, data, a)


def build_projections(g: float, data: dict, a: Assumptions):
    return _dcf(g, data, a, detail=True)


_GRID = np.linspace(G_MIN, G_MAX, 37)


def solve_implied_growth(data: dict, a: Assumptions) -> float:
    """Revenue CAGR at which modelled EV equals market EV; NaN if none in range.

    Scans a grid first, so a value-destroying case (EV falling as growth rises)
    is still bracketed correctly instead of returning a range boundary.
    """
    if not np.isfinite(a.margin):
        return np.nan
    target = data["ev"]

    def f(g):
        return _dcf(g, data, a) - target

    vals = [f(g) for g in _GRID]
    for i in range(len(_GRID) - 1):
        if vals[i] == 0:
            return float(_GRID[i])
        if vals[i] * vals[i + 1] < 0:
            return float(brentq(f, _GRID[i], _GRID[i + 1], xtol=1e-7))
    return np.nan


def solve_failure_reason(data: dict, a: Assumptions) -> str:
    lo, hi = _dcf(G_MIN, data, a), _dcf(G_MAX, data, a)
    target = data["ev"]
    if a.margin <= 0:
        return ("Operating margin is zero or negative, so no growth rate justifies the price. "
                "Set a steady-state target margin in the sidebar.")
    if lo > target and hi > target:
        return (f"Market EV is below the model's value even at {G_MIN:.0%} growth. "
                "The market is pricing in shrinkage, margin collapse, or a higher discount rate.")
    if lo < target and hi < target:
        return (f"Market EV exceeds the model's value even at {G_MAX:.0%} growth. "
                "The price implies a margin or capital efficiency the model is not assuming.")
    return "The solver did not converge."


# ── sensitivities (all centred on the live assumptions) ──────────────────────

MARGIN_DELTAS = (-0.04, -0.02, 0.0, 0.02, 0.04)
WACC_DELTAS = (-0.02, -0.01, 0.0, 0.01, 0.02)


def _solve_at(data, a, margin=None, wacc=None) -> float:
    m = a.margin if margin is None else margin
    w = a.wacc if wacc is None else float(np.clip(wacc, WACC_FLOOR, WACC_CAP))
    if m <= 0:
        return np.nan
    return solve_implied_growth(data, replace(a, margin=m, wacc=w))


def sensitivity_margin(data: dict, a: Assumptions):
    margins = [a.margin + d for d in MARGIN_DELTAS]
    return margins, [_solve_at(data, a, margin=m) for m in margins]


def sensitivity_wacc(data: dict, a: Assumptions):
    waccs = [float(np.clip(a.wacc + d, WACC_FLOOR, WACC_CAP)) for d in WACC_DELTAS]
    return waccs, [_solve_at(data, a, wacc=w) for w in waccs]


def sensitivity_2d(data: dict, a: Assumptions):
    """Returns (margins, waccs, matrix) where matrix[i][j] = implied CAGR at waccs[i], margins[j]."""
    margins = [a.margin + d for d in MARGIN_DELTAS]
    waccs = [float(np.clip(a.wacc + d, WACC_FLOOR, WACC_CAP)) for d in WACC_DELTAS]
    matrix = [[_solve_at(data, a, margin=m, wacc=w) for m in margins] for w in waccs]
    return margins, waccs, matrix


# ── fair-value calculator ─────────────────────────────────────────────────────

def fair_value_at_growth(g: float, data: dict, a: Assumptions) -> dict:
    ev_impl = _dcf(g, data, a)
    equity = ev_impl - data["net_claims"]
    price = equity / data["shares"]
    return dict(ev=ev_impl, equity=equity, price=price, upside=price / data["price"] - 1)


# ── main entry ────────────────────────────────────────────────────────────────

def compute_model(data: dict, wacc_adj=0.0, erp=DEFAULT_ERP, gn=0.025, horizon=7,
                  margin_override=None, tv_method="perpetuity", mid_year=True) -> dict:
    base_wacc, wacc_parts = compute_wacc(data, erp)
    wacc = float(np.clip(base_wacc + wacc_adj, WACC_FLOOR, WACC_CAP))
    margin = data["op_margin"] if margin_override is None else margin_override
    a = Assumptions(wacc=wacc, margin=margin, gn=gn, horizon=horizon,
                    tv_method=tv_method, mid_year=mid_year)

    warn = list(data.get("warnings", []))
    if a.gn_eff < gn:
        warn.append(f"Terminal growth capped at {a.gn_eff:.1%} (must stay below WACC).")
    if data["s2c_src"].startswith("default"):
        warn.append(f"Sales-to-capital set to {DEFAULT_S2C:.1f}x ({data['s2c_src']}).")
    if data["rf_src"] == "default":
        warn.append(f"Live 10Y yield unavailable; risk-free rate set to {DEFAULT_RF:.2%}.")

    roic = incremental_roic(data, margin)
    if margin > 0 and roic < wacc:
        warn.append(
            f"Incremental ROIC ({roic:.1%}) is below WACC ({wacc:.1%}): growth destroys value "
            "under these assumptions, so higher growth lowers the model value. Read the implied "
            "growth rate with care.")

    implied_g = solve_implied_growth(data, a)
    solve_note = "" if np.isfinite(implied_g) else solve_failure_reason(data, a)

    if np.isfinite(implied_g):
        projections, pv_fcff_sum, pv_tv = build_projections(implied_g, data, a)
        total_ev = pv_fcff_sum + pv_tv
        tv_pct = pv_tv / total_ev if total_ev > 0 else np.nan
    else:
        projections, pv_fcff_sum, pv_tv, total_ev, tv_pct = None, np.nan, np.nan, np.nan, np.nan

    sens_m_x, sens_m_val = sensitivity_margin(data, a)
    sens_w_x, sens_w_val = sensitivity_wacc(data, a)
    heat_m, heat_w, heat = sensitivity_2d(data, a)

    return {**data, **dict(
        assumptions=a, base_wacc=base_wacc, wacc=wacc, wacc_parts=wacc_parts,
        margin=margin, incr_roic=roic,
        implied_g=implied_g, solve_note=solve_note,
        projections=projections, pv_fcff_sum=pv_fcff_sum, pv_tv=pv_tv,
        total_ev_model=total_ev, tv_pct=tv_pct,
        sens_m_x=sens_m_x, sens_m_val=sens_m_val,
        sens_w_x=sens_w_x, sens_w_val=sens_w_val,
        heat_m=heat_m, heat_w=heat_w, heat=heat,
        warnings=warn,
    )}
