"""Offline tests for priors, local rates, IFRS leases, the S2C prior and the financials lens."""
import numpy as np
import pandas as pd
import pytest
import streamlit as st
from pathlib import Path
from streamlit.testing.v1 import AppTest

import engine as e
import financials as fin
import priors
import screener as sc
from test_engine import BASE_INFO, FakeTicker, make_data, yf_frame
from test_screener import clean, fake_fetch, universe


# ── industry mapping ──────────────────────────────────────────────────────────

@pytest.mark.parametrize("yahoo, expected", [
    ("Consumer Electronics", "Computers/Peripherals"),
    ("Software - Infrastructure", "Software (System & Application)"),
    ("Semiconductors", "Semiconductor"),
    ("Semiconductor Equipment & Materials", "Semiconductor Equip"),
    ("Beverages - Non-Alcoholic", "Beverage (Soft)"),
    ("Beverages - Brewers", "Beverage (Alcoholic)"),
    ("Drug Manufacturers - General", "Drugs (Pharmaceutical)"),
    ("Oil & Gas Integrated", "Oil/Gas (Integrated)"),
    ("Oil & Gas E&P", "Oil/Gas (Production and Exploration)"),
    ("Railroads", "Transportation (Railroads)"),
    ("Utilities - Regulated Electric", "Utility (General)"),
    ("Banks - Diversified", "Bank (Money Center)"),
    ("Banks - Regional", "Banks (Regional)"),
    ("Insurance - Life", "Insurance (Life)"),
    ("Discount Stores", "Retail (General)"),
    ("Restaurants", "Restaurant/Dining"),
    ("Footwear & Accessories", "Shoe"),
    ("Home Improvement Retail", "Retail (Building Supply)"),
    ("Real Estate - Development", "Real Estate (Development)"),
])
def test_yahoo_industries_map_to_damodaran(yahoo, expected):
    assert priors.map_industry(yahoo) == expected


def test_unknown_industry_falls_back_by_sector_then_to_the_market():
    assert priors.map_industry("Something Odd", "Healthcare") == priors.SECTOR_FALLBACK["Healthcare"]
    assert priors.map_industry("Something Odd", "Nope") == priors.FALLBACK_ALL
    assert priors.map_industry(None) == priors.FALLBACK_ALL


def test_every_mapping_target_exists_in_the_shipped_table():
    names = set(pd.read_csv(priors.DIR / "industry.csv")["industry"])
    targets = {n for _, n in priors.INDUSTRY_RULES} | set(priors.SECTOR_FALLBACK.values()) | {priors.FALLBACK_ALL}
    assert targets <= names, targets - names


def test_industry_prior_has_finite_numbers():
    p = priors.industry_prior("Software - Application", "Technology")
    assert p["industry"] == "Software (System & Application)"
    assert all(np.isfinite(p[k]) and p[k] > 0 for k in ("beta_unlevered", "s2c"))


# ── rates and premiums ────────────────────────────────────────────────────────

def test_us_rates_use_the_us_yield_and_implied_erp():
    r = priors.rate_inputs("USD", "United States", 0.0486)
    assert r["rf"] == 0.0486 and r["erp"] == pytest.approx(priors.us_erp()) and r["flags"] == []


def test_local_currency_uses_local_yield_less_country_spread_and_country_erp():
    r = priors.rate_inputs("INR", "India", 0.0486, today="2026-12-17")
    india = priors.country_row("India")
    loc = priors.local_rf("INR", today="2026-12-17")
    assert r["rf"] == pytest.approx(loc["yield_"] - india["default_spread"])
    assert r["erp"] == pytest.approx(india["erp_total"]) and "less" in r["rf_src"]


def test_pegged_currency_uses_us_yield_with_the_country_premium():
    r = priors.rate_inputs("AED", "United Arab Emirates", 0.0486)
    assert r["rf"] == 0.0486 and r["rf_src"] is None
    assert r["erp"] == pytest.approx(priors.country_row("United Arab Emirates")["erp_total"])


def test_stale_or_missing_local_yield_falls_back_and_flags():
    assert priors.rate_inputs("INR", "India", 0.0486, today="2030-01-01")["flags"] == ["RF_FALLBACK"]
    assert "RF_FALLBACK" in priors.rate_inputs("XYZ", "India", 0.0486)["flags"]
    assert "COUNTRY_UNKNOWN" in priors.rate_inputs("USD", "Atlantis", 0.0486)["flags"]


def test_erp_history_lookup_is_by_month():
    tbl = pd.read_csv(priors.DIR / "erp_history.csv", parse_dates=["month"])
    march = tbl[tbl["month"] == "2020-03-01"]["erp"].iloc[0]
    assert priors.erp_at("2020-03-15") == pytest.approx(march)
    assert priors.erp_at("2020-03-01") == pytest.approx(march)
    assert 0.02 < priors.erp_at("2015-06-30") < 0.09
    assert priors.erp_at("2026-12-17") == pytest.approx(tbl["erp"].iloc[-1])


# ── WACC ──────────────────────────────────────────────────────────────────────

def test_wacc_beta_blend_uses_industry_beta_and_reports_the_method():
    d = make_data(beta=0.3, beta_unlev_prior=0.9, prior_industry="Test", debt=20e9, mkt_cap=140e9, tax_rate=0.2)
    _, parts = e.compute_wacc(d, 0.05)
    relevered = 0.9 * (1 + 0.8 * 20 / 140)
    assert parts["beta"] == pytest.approx(0.5 * (0.67 * 0.3 + 0.33) + 0.5 * relevered)
    assert parts["beta_method"].startswith("blend")


def test_wacc_without_a_prior_is_unchanged():
    _, parts = e.compute_wacc(make_data(beta=0.3), 0.05)
    assert parts["beta"] == 0.5 and parts["beta_method"].startswith("raw")


def test_beta_floored_flag_only_applies_without_a_prior():
    base = dict(op_margin=0.08, base_ebit=8e9, s2c=3.0, mkt_cap=120e9, beta=0.3)
    assert "BETA_FLOORED" in e.compute_model(make_data(**base))["fit"]["soft"]
    with_prior = e.compute_model(make_data(**base, beta_unlev_prior=0.9, prior_industry="T"))
    assert "BETA_FLOORED" not in with_prior["fit"]["soft"]


def test_erp_defaults_to_the_country_premium_when_the_data_has_one():
    r = e.compute_model(make_data(erp_prior=0.0707, erp_src="x"))
    assert r["wacc_parts"]["erp"] == pytest.approx(0.0707)
    assert e.compute_model(make_data())["wacc_parts"]["erp"] == e.DEFAULT_ERP
    assert e.compute_model(make_data(erp_prior=0.0707), erp=0.05)["wacc_parts"]["erp"] == 0.05


# ── leases ────────────────────────────────────────────────────────────────────

LEASED = dict(op_margin=0.08, base_ebit=8e9, s2c=3.0, mkt_cap=120e9, leases=9e9)


def test_auto_excludes_leases_for_us_and_includes_for_other_countries():
    us = e.compute_model(make_data(**LEASED, country="United States"))
    assert us["lease_basis"] == "excluded" and us["ev"] == pytest.approx(make_data(**LEASED)["ev"])
    uk = e.compute_model(make_data(**LEASED, country="United Kingdom"))
    assert uk["lease_basis"] == "included" and uk["ev"] == pytest.approx(make_data(**LEASED)["ev"] + 9e9)
    assert uk["debt"] == pytest.approx(make_data(**LEASED)["debt"] + 9e9)
    assert uk["net_claims"] == pytest.approx(make_data(**LEASED)["net_claims"] + 9e9)


def test_lease_switch_overrides_auto_and_changes_implied_growth():
    d = make_data(**LEASED, country="United Kingdom")
    inc, exc = e.compute_model(d, leases="include"), e.compute_model(d, leases="exclude")
    assert inc["ev"] > exc["ev"] and inc["implied_g"] > exc["implied_g"]
    assert e.compute_model(make_data(**LEASED), leases="include")["lease_basis"] == "included"


def test_fair_value_uses_the_lease_adjusted_bridge():
    r = e.compute_model(make_data(**LEASED, country="India"))
    fv = e.fair_value_at_growth(r["implied_g"], r, r["assumptions"])
    assert fv["price"] == pytest.approx(r["mkt_cap"] / r["shares"], rel=1e-6)   # the price the market EV implies


def test_leases_are_applied_once():
    d = e.compute_model(make_data(**LEASED, country="India"))
    again = e._apply_leases(d, "include")
    assert again["ev"] == pytest.approx(d["ev"])


# ── S2C prior ─────────────────────────────────────────────────────────────────

def test_defaulted_s2c_is_replaced_by_the_industry_prior_and_flagged():
    d = make_data(**{**LEASED, "leases": 0.0, "s2c": 1.5}, s2c_src="default (no capex data)", s2c_prior=2.6)
    r = e.compute_model(d)
    assert r["s2c"] == 2.6 and r["s2c_src"].startswith("industry prior")
    assert "S2C_PRIOR" in r["fit"]["soft"] and "S2C_DEFAULT" not in r["fit"]["soft"]


def test_bound_s2c_is_replaced_but_a_measured_one_is_kept_and_override_wins():
    base = dict(op_margin=0.08, base_ebit=8e9, mkt_cap=120e9, s2c_prior=2.6)
    assert e.compute_model(make_data(**base, s2c=e.S2C_MIN))["s2c"] == 2.6
    assert e.compute_model(make_data(**base, s2c=2.0))["s2c"] == 2.0
    assert e.compute_model(make_data(**base, s2c=e.S2C_MIN), s2c_override=4.0)["s2c"] == 4.0


def test_prior_s2c_is_clipped_to_the_model_range():
    r = e.compute_model(make_data(op_margin=0.08, base_ebit=8e9, mkt_cap=120e9, s2c_src="default (x)", s2c_prior=9.0))
    assert r["s2c"] == e.S2C_MAX


# ── fetch attaches the priors ─────────────────────────────────────────────────

class TickerIN(FakeTicker):
    fast_info = {}


def test_fetch_attaches_country_rates_and_industry_prior(monkeypatch):
    info = {**BASE_INFO, "currency": "INR", "financialCurrency": "INR", "country": "India",
            "industry": "Software - Infrastructure", "sector": "Technology"}
    monkeypatch.setattr(e.yf, "Ticker", lambda s: TickerIN(info))
    monkeypatch.setattr(e, "_last_close", lambda s: 4.2 if s == "^TNX" else np.nan)
    d = e.fetch_data("x")
    assert d["country"] == "India" and d["prior_industry"] == "Software (System & Application)"
    assert d["rf"] == pytest.approx(priors.rate_inputs("INR", "India", 0.042)["rf"]) and "less" in d["rf_src"]
    assert d["erp_prior"] == pytest.approx(priors.country_row("India")["erp_total"])
    assert np.isfinite(d["beta_unlev_prior"]) and np.isfinite(d["s2c_prior"])
    assert e.compute_model(d)["lease_basis"] == "included"       # India: IFRS-style, auto includes


# ── financials lens ───────────────────────────────────────────────────────────

def bank(**over):
    d = dict(ticker="BNK", company="Bank", sector="Financial Services", industry="Banks - Regional",
             currency="USD", country="United States", price=50.0, mkt_cap=50e9, book=40e9, pb=1.25,
             roe_years=[0.10, 0.11, 0.12, 0.09], beta=1.1, rf=0.0486, rf_src="x", erp=0.0446, erp_src="d",
             beta_unlev_prior=0.4, prior_industry="Banks (Regional)", prior_flags=[])
    d.update(over)
    return d


def test_justified_pb_identity():
    r = fin.compute_financial(bank())
    g, ke = r["g"], r["ke"]
    assert r["implied_roe"] == pytest.approx(g + 1.25 * (ke - g))
    assert (r["implied_roe"] - g) / (ke - g) == pytest.approx(1.25)           # round trip
    assert r["fair_pb"] == pytest.approx((r["roe_median"] - g) / (ke - g))
    assert r["roe_gap"] == pytest.approx(r["implied_roe"] - r["roe_median"])
    assert r["grade"] == "A" and r["flags"] == []


def test_cheap_bank_has_negative_gap_and_expensive_positive():
    assert fin.compute_financial(bank(pb=0.8))["roe_gap"] < 0 < fin.compute_financial(bank(pb=2.5))["roe_gap"]


def test_financial_flags_and_grades():
    assert fin.compute_financial(bank(roe_years=[0.1, 0.11]))["grade"] == "B"
    assert fin.compute_financial(bank(roe_years=[0.02, 0.15, 0.10, 0.12]))["flags"] == ["ROE_UNSTABLE"]
    neg = fin.compute_financial(bank(pb=np.nan))
    assert neg["grade"] == "ROUTE" and "NEG_EQUITY" in neg["flags"]
    assert fin.compute_financial(bank(roe_years=[]))["grade"] == "ROUTE"


def test_screener_routes_financials_to_the_pb_lens_and_ranks_them_separately():
    table = {"A": clean(), "B": clean(mkt_cap=100e9), "C": clean(mkt_cap=90e9),
             "BK1": e.FinancialCompanyError("bank"), "BK2": e.FinancialCompanyError("bank"),
             "BK3": e.FinancialCompanyError("bank"), "ETF": e.UnsupportedCompanyError("an ETF")}
    banks = {"BK1": bank(pb=0.8), "BK2": bank(pb=1.2), "BK3": bank(pb=2.0)}
    df = sc.run_screen(universe(*table), fetch=fake_fetch(table), fetch_fin=lambda t: banks[t], sleep=0,
                       as_of="d", log=lambda *_: None).set_index("ticker")
    assert (df.loc[["BK1", "BK2", "BK3"], "lens"] == "pb_roe").all() and df.loc["A", "lens"] == "fcff"
    assert df.loc["ETF", "status"] == "unsupported"
    ranks = df.loc[["BK1", "BK2", "BK3"], "rank"]
    assert list(ranks) == [1, 2, 3]                                          # cheapest P/B ranks first
    assert df[df["lens"] == "fcff"]["rank"].notna().sum() == 3               # separate ranking per lens
    assert df.loc["BK1", "roe_gap"] < df.loc["BK3", "roe_gap"]


def test_financial_fetch_failure_is_a_status_row():
    table = {"BK": e.FinancialCompanyError("bank")}

    def boom(t):
        raise ValueError("No data found")
    df = sc.run_screen(universe("BK"), fetch=fake_fetch(table), fetch_fin=boom, sleep=0, as_of="d",
                       log=lambda *_: None)
    assert df.loc[0, "status"] == "error" and "financials" in df.loc[0, "error"]


def test_page_lens_switch_shows_the_bank_table(tmp_path, monkeypatch):
    table = {"A": clean(), "BK1": e.FinancialCompanyError("b"), "BK2": e.FinancialCompanyError("b"),
             "BK3": e.FinancialCompanyError("b")}
    banks = {"BK1": bank(pb=0.8), "BK2": bank(pb=1.2), "BK3": bank(pb=2.0)}
    df = sc.run_screen(universe(*table), fetch=fake_fetch(table), fetch_fin=lambda t: banks[t], sleep=0,
                       as_of="2026-12-17", log=lambda *_: None)
    latest, _ = sc.write_outputs(df, tmp_path, "2026-12-17")
    monkeypatch.setenv("FF_SCREEN_CSV", str(latest))
    st.cache_data.clear()
    page = str(Path(__file__).resolve().parent.parent / "pages" / "1_Screener.py")
    at = AppTest.from_file(page, default_timeout=60).run()
    assert not at.exception
    at.sidebar.radio[0].set_value("Banks and insurers (P/B vs ROE)").run()
    assert not at.exception
    shown = at.dataframe[0].value
    assert list(shown["Ticker"]) == ["BK1", "BK2", "BK3"] and "ROE gap" in shown.columns


@pytest.mark.parametrize("gics, expected", [
    ("Interactive Media & Services", "Software (Internet)"),               # Alphabet and Meta are not telecoms
    ("Technology Hardware, Storage & Peripherals", "Computers/Peripherals"),  # Apple is not software
    ("Consumer Staples Merchandise Retail", "Retail (General)"),          # Walmart and Costco are not food processors
    ("Integrated Oil & Gas", "Oil/Gas (Integrated)"),
    ("Household Products", "Household Products"),
    ("Data Center REITs", "R.E.I.T."),
    ("Broadline Retail", "Retail (General)"),
])
def test_gics_sub_industries_map_to_damodaran(gics, expected):
    assert priors.map_industry(gics, "N/A") == expected


def test_every_gics_rule_names_a_real_damodaran_industry():
    import pandas as pd
    names = set(pd.read_csv(Path(__file__).parent.parent / "data" / "priors" / "industry.csv")["industry"])
    assert {v for v in priors.GICS_SUB.values()} <= names
