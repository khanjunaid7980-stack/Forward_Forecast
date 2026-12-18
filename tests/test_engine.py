"""Offline tests for engine.py: synthetic data only, no network."""
import numpy as np
import pandas as pd
import pytest

import engine as e


# ── fixtures ──────────────────────────────────────────────────────────────────

def make_data(**over):
    d = dict(
        ticker="TEST", company="Test Co", sector="Technology", industry="Software",
        currency="USD", fin_currency="USD", fx=1.0,
        price=140.0, shares=1e9, mkt_cap=140e9,
        debt=20e9, leases=0.0, minority=0.0, preferred=0.0, cash=10e9,
        base_rev=100e9, base_ebit=12e9, op_margin=0.12, tax_rate=0.21,
        beta=1.1, rf=0.04, rf_src="test", kd_pre=0.05, s2c=1.5, s2c_src="historical",
        g1=0.08, g_long=0.09, long_years=3, warnings=[],
        basis="TTM to Sep 2025", gross_margin=0.45, pe_fwd=20.0, pe_trail=24.0,
        ev_ebitda=14.0, fcf=6e9, fcf_yield=6e9 / 140e9, rev_growth_q=0.07,
        analyst_tgt=155.0, analyst_lo=120.0, analyst_hi=190.0, analyst_n=30,
    )
    d.update(over)
    d["net_claims"] = d["debt"] + d["minority"] + d["preferred"] - d["cash"]
    d["ev"] = d["mkt_cap"] + d["net_claims"]
    return d


def yf_frame(rows: dict, dates):
    """Statement frame shaped like yfinance: rows = line items, columns newest first."""
    cols = pd.to_datetime(dates)
    df = pd.DataFrame(rows, index=cols).T
    return df[sorted(df.columns, reverse=True)]


# ── data helpers ──────────────────────────────────────────────────────────────

def test_row_matches_exactly_not_by_substring():
    df = yf_frame({"Normalized EBITDA": [130], "EBITDA": [120], "EBIT": [110],
                   "Operating Income": [100]}, ["2025-12-31"])
    assert e._row(df, *e.EBIT).iloc[-1] == 100


def test_row_returns_oldest_to_newest():
    df = yf_frame({"Total Revenue": [1, 2, 3]}, ["2023-12-31", "2024-12-31", "2025-12-31"])
    assert list(e._row(df, *e.REV)) == [1, 2, 3]


def test_ttm_uses_latest_four_quarters():
    q = ["2024-09-30", "2024-12-31", "2025-03-31", "2025-06-30", "2025-09-30"]
    df = yf_frame({"Total Revenue": [5, 10, 20, 30, 40]}, q)
    assert e._ttm_sum(e._row(df, *e.REV)) == 100


def test_ttm_rejects_gaps_and_short_history():
    gap = ["2024-03-31", "2024-12-31", "2025-03-31", "2025-06-30"]
    assert np.isnan(e._ttm_sum(e._row(yf_frame({"Total Revenue": [1, 1, 1, 1]}, gap), *e.REV)))
    short = ["2025-03-31", "2025-06-30", "2025-09-30"]
    assert np.isnan(e._ttm_sum(e._row(yf_frame({"Total Revenue": [1, 1, 1]}, short), *e.REV)))


def test_s2c_includes_working_capital_and_acquisitions():
    years = ["2022-12-31", "2023-12-31", "2024-12-31", "2025-12-31"]
    inc = yf_frame({"Total Revenue": [100, 110, 120, 130]}, years)
    cf = yf_frame({"Capital Expenditure": [-10, -10, -10, -10],
                   "Depreciation And Amortization": [6, 6, 6, 6],
                   "Change In Working Capital": [-1, -1, -1, -1],
                   "Net Business Purchase And Sale": [0, 0, -3, 0]}, years)
    s2c, src = e._compute_s2c(inc, cf)
    # dRev 30 / reinvestment (4+1)*3 + 3 = 18
    assert s2c == pytest.approx(30 / 18)
    assert src.startswith("historical")


def test_historical_growth_uses_available_years():
    years = ["2022-12-31", "2023-12-31", "2024-12-31", "2025-12-31"]
    inc = yf_frame({"Total Revenue": [100, 110, 121, 133.1]}, years)
    g1, g_long, n = e._historical_growth(inc)
    assert n == 3 and g1 == pytest.approx(0.10) and g_long == pytest.approx(0.10)


# ── model ─────────────────────────────────────────────────────────────────────

def test_fair_value_at_implied_growth_equals_price():
    r = e.compute_model(make_data())
    fv = e.fair_value_at_growth(r["implied_g"], r, r["assumptions"])
    assert fv["price"] == pytest.approx(140.0, rel=1e-6)


def test_projection_total_matches_market_ev():
    r = e.compute_model(make_data(), horizon=10, tv_method="growing", mid_year=False)
    assert r["total_ev_model"] == pytest.approx(r["ev"], rel=1e-6)


@pytest.mark.parametrize("adj", [-0.02, 0.0, 0.015])
def test_sensitivities_centre_on_live_wacc(adj):
    r = e.compute_model(make_data(), wacc_adj=adj)
    assert r["sens_w_x"][2] == pytest.approx(r["wacc"])
    assert r["sens_w_val"][2] == pytest.approx(r["implied_g"], abs=1e-6)
    assert r["sens_m_val"][2] == pytest.approx(r["implied_g"], abs=1e-6)
    assert r["heat"][2][2] == pytest.approx(r["implied_g"], abs=1e-6)


def test_terminal_reinvestment_rate():
    d = make_data()
    a = e.Assumptions(wacc=0.09, margin=0.12, gn=0.025, tv_method="growing")
    assert e.terminal_reinvestment_rate(d, a) == pytest.approx(0.025 / (1.5 * 0.12 * 0.79))
    a = e.Assumptions(wacc=0.09, margin=0.12, gn=0.025, tv_method="perpetuity")
    assert e.terminal_reinvestment_rate(d, a) == pytest.approx(0.025 / 0.09)


def test_perpetuity_terminal_value_is_nopat_over_wacc():
    d = make_data()
    a = e.Assumptions(wacc=0.09, margin=0.12, gn=0.02, horizon=5, mid_year=False)
    rows, _, pv_tv = e.build_projections(0.05, d, a)
    nopat_T = d["base_rev"] * 1.05 ** 5 * 0.12 * 0.79
    assert rows[-1]["FCFF"] == pytest.approx(nopat_T * 1.02 / 0.09)


def test_value_destroying_growth_is_flagged_and_still_solved():
    d = make_data(op_margin=0.03, s2c=0.8, mkt_cap=10e9)
    r = e.compute_model(d)
    assert any("destroys value" in w for w in r["warnings"])
    if np.isfinite(r["implied_g"]):
        assert e.dcf_value(r["implied_g"], r, r["assumptions"]) == pytest.approx(r["ev"], rel=1e-6)


def test_no_solution_returns_nan_with_reason():
    r = e.compute_model(make_data(mkt_cap=50_000e9))
    assert np.isnan(r["implied_g"])
    assert "exceeds" in r["solve_note"]
    assert r["projections"] is None


def test_negative_margin_needs_override():
    r = e.compute_model(make_data(op_margin=-0.05))
    assert np.isnan(r["implied_g"]) and "target margin" in r["solve_note"]
    r = e.compute_model(make_data(op_margin=-0.05), margin_override=0.15)
    assert np.isfinite(r["implied_g"])


# ── fetch layer with a fake yfinance ─────────────────────────────────────────

class FakeTicker:
    Q = ["2024-09-30", "2024-12-31", "2025-03-31", "2025-06-30", "2025-09-30"]
    Y = ["2021-12-31", "2022-12-31", "2023-12-31", "2024-12-31"]

    def __init__(self, info):
        self.info = info
        self.quarterly_income_stmt = yf_frame({
            "Total Revenue": [999, 250, 250, 250, 250],
            "Normalized EBITDA": [999, 80, 80, 80, 80],
            "Operating Income": [999, 50, 50, 50, 50],
            "Tax Provision": [0, 10, 10, 10, 10],
            "Pretax Income": [0, 50, 50, 50, 50],
        }, self.Q)
        self.income_stmt = yf_frame({"Total Revenue": [700, 800, 900, 1000],
                                     "Interest Expense": [5, 5, 5, 5]}, self.Y)
        self.cashflow = yf_frame({"Capital Expenditure": [-80, -80, -80, -80],
                                  "Depreciation And Amortization": [30, 30, 30, 30]}, self.Y)
        self.quarterly_balance_sheet = yf_frame({"Capital Lease Obligations": [20] * 5,
                                                 "Minority Interest": [10] * 5}, self.Q)


@pytest.fixture
def fake_yf(monkeypatch):
    def install(info, fx_rate=np.nan):
        monkeypatch.setattr(e.yf, "Ticker", lambda sym: FakeTicker(info))
        monkeypatch.setattr(e, "_last_close",
                            lambda sym: 4.2 if sym == "^TNX" else fx_rate)
    return install


BASE_INFO = dict(quoteType="EQUITY", longName="Fake Inc", sector="Technology",
                 industry="Software", currentPrice=10.0, marketCap=5000.0,
                 sharesOutstanding=250.0, currency="USD", financialCurrency="USD",
                 totalDebt=120.0, totalCash=40.0, beta=1.2)


def test_fetch_uses_latest_ttm_and_operating_income(fake_yf):
    fake_yf(BASE_INFO)
    d = e.fetch_data("fake")
    assert d["base_rev"] == 1000 and d["base_ebit"] == 200   # 999 oldest quarter ignored
    assert d["op_margin"] == pytest.approx(0.20)
    assert d["shares"] == pytest.approx(500)                 # market cap / price, all classes
    assert d["debt"] == pytest.approx(100) and d["minority"] == 10
    assert d["ev"] == pytest.approx(5000 + 100 + 10 - 40)
    assert d["rf"] == pytest.approx(0.042)


def test_fetch_converts_reporting_currency(fake_yf):
    fake_yf({**BASE_INFO, "financialCurrency": "TWD"}, fx_rate=0.03)
    d = e.fetch_data("fake")
    assert d["base_rev"] == pytest.approx(30.0)
    assert d["mkt_cap"] == 5000.0                          # already in trading currency
    assert any("TWD" in w for w in d["warnings"])


def test_fetch_fails_without_fx_rate(fake_yf):
    fake_yf({**BASE_INFO, "financialCurrency": "TWD"})
    with pytest.raises(ValueError, match="exchange rate"):
        e.fetch_data("fake")


@pytest.mark.parametrize("industry", ["Banks - Regional", "Insurance - Life"])
def test_fetch_rejects_financials(fake_yf, industry):
    fake_yf({**BASE_INFO, "industry": industry})
    with pytest.raises(e.UnsupportedCompanyError):
        e.fetch_data("fake")


def test_terminal_growth_is_nearly_irrelevant_under_perpetuity_but_matters_when_growing():
    """RONIC = WACC makes growth after the horizon value-neutral, so only the (1 + g) factor remains."""
    d = make_data(op_margin=0.12, base_ebit=12e9, s2c=3.0, mkt_cap=150e9)
    g = lambda gn, m: e.compute_model(d, gn=gn, tv_method=m, light=True)["implied_g"]
    perp = abs(g(0.0, "perpetuity") - g(0.05, "perpetuity"))
    grow = abs(g(0.0, "growing") - g(0.05, "growing"))
    assert perp < 0.02 and grow > 3 * perp


def test_fifteen_year_horizon_solves_and_has_fifteen_projection_rows():
    d = make_data(op_margin=0.12, base_ebit=12e9, s2c=3.0, mkt_cap=150e9)
    r = e.compute_model(d, horizon=15)
    assert np.isfinite(r["implied_g"])
    assert sum(1 for row in r["projections"] if str(row["Year"]).startswith("Y")) == 15
