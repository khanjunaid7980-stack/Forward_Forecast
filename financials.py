"""
Valuation lens for banks, insurers and brokers: justified price-to-book from ROE.

A free-cash-flow DCF is not meaningful where debt is raw material, so these companies are
read through the residual income identity instead:

    P/B = (ROE - g) / (Ke - g)        so the ROE the price needs is  ROE* = g + P/B x (Ke - g)

`roe_gap = ROE* - median historical ROE`. Positive means the price asks for more profitability
than the company has delivered; negative means it asks for less. This is the financials
counterpart of "implied growth versus a plausible anchor" and is ranked on its own.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import yfinance as yf

import engine as e
import priors

G_LONG = 0.025                    # long-run growth of book value in the identity
EQUITY_ROWS = ("Common Stock Equity", "Stockholders Equity", "Total Equity Gross Minority Interest")
NI_ROWS = ("Net Income Common Stockholders", "Net Income")

FIN_NOTES = {
    "NEG_EQUITY": "Book equity is zero or negative, so price to book is not meaningful.",
    "NO_ROE": "No usable return on equity history.",
    "ROE_SHORT": "Fewer than 3 years of ROE history; the median is not reliable.",
    "ROE_UNSTABLE": "ROE varies by more than 6 points across years; the median may not describe the next decade.",
    "KE_BELOW_G": "Cost of equity is not above long-run growth; the identity does not hold.",
}
HARD = ("NEG_EQUITY", "NO_ROE", "KE_BELOW_G")


def fetch_financial(ticker: str, fallback: bool = True) -> dict:
    """Market and book data for a financial company: Yahoo, or SEC filings when Yahoo refuses (US large caps)."""
    try:
        return _fetch_financial_yahoo(ticker)
    except Exception:
        if fallback:
            import edgar
            cik = edgar.cik_of(ticker.upper().strip())
            if cik is not None:
                try:
                    return edgar.fetch_financial_us(ticker.upper().strip(), cik)
                except Exception:
                    pass
        raise


def _fetch_financial_yahoo(ticker: str) -> dict:
    ticker = ticker.upper().strip()
    tk = yf.Ticker(ticker)
    info = tk.info or {}
    if not info or len(info) < 5:
        raise ValueError(f"No data found for '{ticker}'. Check the symbol.")
    price = e._safe(info.get("currentPrice") or info.get("regularMarketPrice"))
    mkt_cap = e._safe(info.get("marketCap"))
    if np.isnan(mkt_cap):
        mkt_cap = e._fast_info_value(tk, "marketCap", "market_cap")
    if np.isnan(price) or np.isnan(mkt_cap) or mkt_cap <= 0:
        raise ValueError(f"No price or market capitalisation for {ticker}.")
    ccy = info.get("currency") or "USD"
    fin_ccy = info.get("financialCurrency") or ccy
    fx = e._fx_rate(fin_ccy, ccy)
    bs_a, inc_a = e._get(tk, "balance_sheet"), e._get(tk, "income_stmt")
    bs_q = e._get(tk, "quarterly_balance_sheet")
    equity_a = e._row(bs_a, *EQUITY_ROWS)
    equity_q = e._row(bs_q, *EQUITY_ROWS)
    book = e._last(equity_q if equity_q is not None else equity_a) * fx
    ni = e._row(inc_a, *NI_ROWS)
    roe = np.array([])
    if equity_a is not None and ni is not None:
        both = pd.concat({"ni": ni, "eq": equity_a}, axis=1).dropna()
        both = both[both["eq"] > 0]
        roe = (both["ni"] / both["eq"]).to_numpy()
    usd_rf, usd_src = e._risk_free()
    rates = priors.rate_inputs(ccy, info.get("country") or "", usd_rf)
    industry, sector = info.get("industry") or "N/A", info.get("sector") or "N/A"
    ind = priors.industry_prior(industry, sector)
    return dict(
        ticker=ticker, company=info.get("longName") or info.get("shortName") or ticker,
        sector=sector, industry=industry, currency=ccy, country=info.get("country") or "",
        price=price, mkt_cap=mkt_cap, book=book, pb=mkt_cap / book if np.isfinite(book) and book > 0 else np.nan,
        roe_years=roe.tolist(), beta=e._safe(info.get("beta"), 1.0),
        rf=rates["rf"], rf_src=rates["rf_src"] or usd_src, erp=rates["erp"], erp_src=rates["erp_src"],
        beta_unlev_prior=ind.get("beta_unlevered", np.nan), prior_industry=ind.get("industry", ""),
        prior_flags=rates["flags"],
    )


def cost_of_equity(d: dict) -> tuple[float, float]:
    """CAPM with the industry-blended beta (Blume-adjusted raw beta and industry beta, re-levered at 1.0 D/E)."""
    raw = d["beta"]
    prior = d.get("beta_unlev_prior", np.nan)
    if prior is not None and np.isfinite(prior):
        beta = max(0.5 * (0.67 * raw + 0.33) + 0.5 * prior * 1.5, 0.5)   # banks run roughly 1:1 debt to equity
    else:
        beta = max(raw, 0.5)
    erp = d["erp"] if d.get("erp") is not None and np.isfinite(d["erp"]) else e.DEFAULT_ERP
    return d["rf"] + beta * erp, beta


def compute_financial(d: dict, g: float = G_LONG) -> dict:
    ke, beta = cost_of_equity(d)
    roe = np.array(d["roe_years"], dtype=float)
    roe_med = float(np.median(roe)) if len(roe) else np.nan
    pb = d["pb"]
    flags = []
    if not np.isfinite(pb):
        flags.append("NEG_EQUITY")
    if not len(roe):
        flags.append("NO_ROE")
    elif len(roe) < 3:
        flags.append("ROE_SHORT")
    if len(roe) >= 2 and float(np.max(roe) - np.min(roe)) > 0.06:
        flags.append("ROE_UNSTABLE")
    if ke <= g:
        flags.append("KE_BELOW_G")
    ok = np.isfinite(pb) and ke > g
    implied_roe = g + pb * (ke - g) if ok else np.nan
    fair_pb = (roe_med - g) / (ke - g) if ok and np.isfinite(roe_med) else np.nan
    hard = [f for f in flags if f in HARD]
    return dict(**d, ke=ke, beta_used=beta, g=g, roe_median=roe_med, roe_last=float(roe[-1]) if len(roe) else np.nan,
                implied_roe=implied_roe, roe_gap=implied_roe - roe_med if np.isfinite(implied_roe) and np.isfinite(roe_med) else np.nan,
                fair_pb=fair_pb, pb_upside=fair_pb / pb - 1 if np.isfinite(fair_pb) and np.isfinite(pb) else np.nan,
                flags=flags, notes={f: FIN_NOTES[f] for f in flags},
                grade="ROUTE" if hard else ("B" if flags else "A"))
