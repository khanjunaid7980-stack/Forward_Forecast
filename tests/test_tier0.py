"""Offline tests for the screener-readiness additions to engine.py."""
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

import engine as e
from test_engine import BASE_INFO, FakeTicker, make_data, yf_frame


# ── data layer ────────────────────────────────────────────────────────────────

def test_normalised_margin_is_the_median_of_annual_margins():
    years = ["2022-12-31", "2023-12-31", "2024-12-31", "2025-12-31"]
    inc = yf_frame({"Total Revenue": [100, 100, 100, 100],
                    "Operating Income": [10, 12, 30, 14]}, years)
    m, n = e._normalised_margin(inc)
    assert n == 4 and m == pytest.approx(0.13)       # median of 10, 12, 14, 30 %


def test_normalised_margin_needs_three_years():
    inc = yf_frame({"Total Revenue": [100, 100], "Operating Income": [10, 12]},
                   ["2024-12-31", "2025-12-31"])
    m, n = e._normalised_margin(inc)
    assert np.isnan(m) and n == 2
    assert np.isnan(e._normalised_margin(None)[0])


class TickerWithFastInfo(FakeTicker):
    def __init__(self, info, fast):
        super().__init__(info)
        self.fast_info = fast


@pytest.fixture
def fake_yf(monkeypatch):
    def install(info, fast=None):
        monkeypatch.setattr(e.yf, "Ticker", lambda sym: TickerWithFastInfo(info, fast or {}))
        monkeypatch.setattr(e, "_last_close", lambda sym: 4.2 if sym == "^TNX" else np.nan)
    return install


def test_fetch_falls_back_to_fast_info_for_market_cap(fake_yf):
    info = {k: v for k, v in BASE_INFO.items() if k not in ("marketCap", "sharesOutstanding")}
    fake_yf(info, fast={"marketCap": 5000.0})
    d = e.fetch_data("fake")
    assert d["mkt_cap"] == 5000.0
    assert any("fast_info" in w for w in d["warnings"])


def test_fetch_still_fails_when_no_source_has_market_cap(fake_yf):
    info = {k: v for k, v in BASE_INFO.items() if k not in ("marketCap", "sharesOutstanding")}
    fake_yf(info, fast={})
    with pytest.raises(ValueError, match="market capitalisation"):
        e.fetch_data("fake")


def test_fetch_carries_analyst_growth_and_margin_history(fake_yf, monkeypatch):
    fake_yf(BASE_INFO)
    est = pd.DataFrame({"growth": [0.05, 0.07]}, index=["0y", "+1y"])
    monkeypatch.setattr(TickerWithFastInfo, "revenue_estimate", est, raising=False)
    d = e.fetch_data("fake")
    assert d["g_est"] == pytest.approx(0.07)
    assert "margin_norm" in d and "margin_norm_years" in d     # NaN here: FakeTicker has no EBIT history


def test_fetch_without_estimates_gives_nan_not_error(fake_yf):
    fake_yf(BASE_INFO)
    assert np.isnan(e.fetch_data("fake")["g_est"])


# ── earnings power value ──────────────────────────────────────────────────────

def test_epv_and_growth_dependence():
    d = make_data()
    r = e.compute_model(d)
    nopat = d["base_rev"] * d["op_margin"] * (1 - d["tax_rate"])
    assert r["epv"] == pytest.approx(nopat / r["wacc"])
    assert r["epv_ev"] == pytest.approx(r["epv"] / d["ev"])
    assert r["growth_dependence"] == pytest.approx(1 - r["epv_ev"])
    assert r["nopat_yield"] == pytest.approx(nopat / d["ev"])


def test_growth_dependence_is_negative_when_price_is_below_no_growth_value():
    r = e.compute_model(make_data(mkt_cap=40e9))       # cheap: EV well under NOPAT / WACC
    assert r["growth_dependence"] < 0


def test_epv_is_nan_for_loss_makers():
    r = e.compute_model(make_data(op_margin=-0.05))
    assert np.isnan(r["epv"]) and np.isnan(r["growth_dependence"])


# ── inputs the user can now control ───────────────────────────────────────────

def test_s2c_override_replaces_measured_value():
    base = e.compute_model(make_data())
    over = e.compute_model(make_data(), s2c_override=3.0)
    assert over["s2c"] == 3.0 and over["s2c_src"] == "user override"
    assert over["incr_roic"] == pytest.approx(3.0 * 0.12 * 0.79)
    assert over["implied_g"] != pytest.approx(base["implied_g"])


def test_margin_basis_normalised_and_override_precedence():
    d = make_data(margin_norm=0.20, margin_norm_years=5)
    assert e.compute_model(d)["margin"] == pytest.approx(0.12)
    r = e.compute_model(d, margin_basis="normalised")
    assert r["margin"] == pytest.approx(0.20) and r["margin_src"].startswith("normalised")
    assert e.compute_model(d, margin_basis="normalised", margin_override=0.15)["margin"] == 0.15


def test_normalised_basis_falls_back_to_ttm_without_history():
    r = e.compute_model(make_data(), margin_basis="normalised")
    assert r["margin"] == pytest.approx(0.12)


def test_unstable_margin_is_warned_and_flagged():
    r = e.compute_model(make_data(margin_norm=0.20, margin_norm_years=5))
    assert any("median" in w for w in r["warnings"])
    assert "MARGIN_UNSTABLE" in r["fit"]["flags"]
    r = e.compute_model(make_data(margin_norm=0.20, margin_norm_years=5), margin_override=0.15)
    assert "MARGIN_UNSTABLE" not in r["fit"]["flags"]       # the user chose the margin


# ── mirror question: what margin does the price need? ────────────────────────

def test_anchor_growth_blends_history_and_consensus_and_clips():
    assert e.anchor_growth({"g_long": 0.06, "g_est": 0.10, "g1": 0.5}) == pytest.approx(0.08)
    assert e.anchor_growth({"g_long": np.nan, "g_est": np.nan, "g1": 0.05}) == pytest.approx(0.05)
    assert e.anchor_growth({"g_long": 1.0, "g_est": 1.0}) == e.ANCHOR_MAX
    assert e.anchor_growth({"g_long": -0.03, "g_est": -0.02}) == 0.0
    assert e.anchor_growth({"g_long": 0.05, "g_est": 0.82}) == pytest.approx((0.05 + e.ANCHOR_MAX) / 2)
    assert np.isnan(e.anchor_growth({}))


def test_implied_margin_reproduces_market_ev_at_anchor_growth():
    d = make_data(g_est=0.07)
    r = e.compute_model(d)
    assert np.isfinite(r["implied_margin"])
    a = replace(r["assumptions"], margin=r["implied_margin"])
    assert e.dcf_value(r["g_anchor"], r, a) == pytest.approx(r["ev"], rel=1e-6)


def test_implied_margin_works_for_loss_makers():
    r = e.compute_model(make_data(op_margin=-0.05, g_long=0.10, g_est=0.12))
    assert np.isnan(r["implied_g"]) and np.isfinite(r["implied_margin"]) and r["implied_margin"] > 0


def test_implied_margin_nan_without_growth_history():
    r = e.compute_model(make_data(g1=np.nan, g_long=np.nan))
    assert np.isnan(r["implied_margin"])


# ── terminal value share ──────────────────────────────────────────────────────

def depressed_margin_case():
    return make_data(op_margin=0.06, base_ebit=6e9, s2c=3.0, mkt_cap=180e9)


def test_terminal_value_over_100_percent_is_warned():
    r = e.compute_model(depressed_margin_case())
    assert r["tv_pct"] > 1.0
    assert any("degenerate" in w for w in r["warnings"])


# ── fit gate ─────────────────────────────────────────────────────────────────

def test_clean_company_grades_a():
    r = e.compute_model(make_data(op_margin=0.08, base_ebit=8e9, s2c=3.0, mkt_cap=120e9))
    assert r["fit"]["grade"] == "A" and r["fit"]["flags"] == []


def test_soft_flags_grade_b():
    r = e.compute_model(make_data(op_margin=0.08, base_ebit=8e9, s2c=3.0, mkt_cap=120e9,
                                  s2c_src="default (no capex data)"))
    assert r["fit"]["grade"] == "B" and r["fit"]["soft"] == ["S2C_DEFAULT"]


def test_s2c_on_clip_limit_is_flagged_but_not_a_user_override():
    d = dict(op_margin=0.08, base_ebit=8e9, mkt_cap=120e9)
    assert "S2C_AT_BOUND" in e.compute_model(make_data(s2c=e.S2C_MIN, **d))["fit"]["flags"]
    assert "S2C_AT_BOUND" not in e.compute_model(make_data(**d), s2c_override=e.S2C_MIN)["fit"]["flags"]


def test_hard_flags_route():
    r = e.compute_model(depressed_margin_case())
    f = r["fit"]
    assert f["grade"] == "ROUTE" and "TV_OVER_100" in f["hard"] and f["hint"]
    assert e.compute_model(make_data(op_margin=-0.05))["fit"]["hard"][0] == "LOSS_MAKING"
    assert "NO_SOLUTION" in e.compute_model(make_data(mkt_cap=50_000e9))["fit"]["hard"]
    low_roic = e.compute_model(make_data(op_margin=0.03, s2c=0.8, mkt_cap=10e9))
    assert "ROIC_BELOW_WACC" in low_roic["fit"]["hard"]


def test_every_flag_has_a_note():
    f = e.compute_model(depressed_margin_case())["fit"]
    assert set(f["notes"]) == set(f["flags"])
    assert set(e.FIT_NOTES) >= set(e.HARD_FLAGS)


def test_beta_floor_and_ttm_fallback_flags():
    r = e.compute_model(make_data(op_margin=0.08, base_ebit=8e9, s2c=3.0, mkt_cap=120e9,
                                  beta=0.3, basis="FY to Dec 2025"))
    assert {"BETA_FLOORED", "TTM_FALLBACK"} <= set(r["fit"]["soft"])
