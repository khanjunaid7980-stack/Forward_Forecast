"""Headless run of the Streamlit deep-dive page with fake data."""
from pathlib import Path

import pytest

pytest.importorskip("streamlit.testing.v1")
import streamlit as st
from streamlit.testing.v1 import AppTest

import engine as e
from test_engine import make_data

APP = str(Path(__file__).resolve().parent.parent / "app.py")


def run_app(monkeypatch, data, ticker="TEST"):
    st.cache_data.clear()          # the page caches fetches by ticker for 30 minutes
    monkeypatch.setattr(e, "fetch_data", lambda t: {**data, "ticker": t})
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.text_input[0].set_value(ticker).run()
    at.button[0].click().run()
    return at


def text_of(at):
    parts = [m.value for m in at.markdown]
    for group in (at.success, at.info, at.error):
        parts += [x.value for x in group]
    return " ".join(parts)


def test_deep_dive_renders_with_fit_and_epv(monkeypatch):
    at = run_app(monkeypatch, make_data(op_margin=0.08, base_ebit=8e9, s2c=3.0, mkt_cap=120e9))
    assert not at.exception
    t = text_of(at)
    assert "Model fit: A" in t and "No-Growth Value / EV" in t and "Margin Needed at Anchor" in t


def test_deep_dive_routes_a_misfit(monkeypatch):
    at = run_app(monkeypatch, make_data(op_margin=0.06, base_ebit=6e9, s2c=3.0, mkt_cap=180e9))
    assert not at.exception
    t = text_of(at)
    assert "ROUTE" in t and "diagnostic" in t


def test_margin_basis_and_s2c_controls(monkeypatch):
    data = make_data(margin_norm=0.20, margin_norm_years=5)
    at = run_app(monkeypatch, data)
    assert not at.exception
    labels = [w.label for w in at.sidebar.radio]
    assert any(l == "Margin basis" for l in labels)
    box = next(c for c in at.sidebar.checkbox if c.label == "Override sales-to-capital")
    box.check().run()
    assert not at.exception
    assert any("Sales-to-capital" in s.label for s in at.sidebar.slider)


def test_pending_ticker_from_screener_loads_the_name(monkeypatch):
    monkeypatch.setattr(e, "fetch_data", lambda t: {**make_data(), "ticker": t})
    st.cache_data.clear()
    at = AppTest.from_file(APP, default_timeout=60)
    at.session_state["pending_ticker"] = "pend"
    at.run()
    assert not at.exception
    assert "PEND" in text_of(at)


def _slider(at, label):
    return next(s for s in at.sidebar.slider if s.label == label)


def test_terminal_growth_runs_from_zero_to_five_percent(monkeypatch):
    at = run_app(monkeypatch, make_data(op_margin=0.08, base_ebit=8e9, s2c=3.0, mkt_cap=120e9))
    sl = _slider(at, "Terminal Growth Rate (%)")
    assert (sl.min, sl.max) == (0.0, 5.0)
    for v in (0.0, 5.0):
        _slider(at, "Terminal Growth Rate (%)").set_value(v).run()      # widgets are rebuilt on every run
        assert not at.exception


def test_forecast_horizon_offers_fifteen_years(monkeypatch):
    at = run_app(monkeypatch, make_data(op_margin=0.08, base_ebit=8e9, s2c=3.0, mkt_cap=120e9))
    box = next(b for b in at.sidebar.selectbox if b.label == "Forecast Horizon (years)")
    assert list(box.options) == ["5", "7", "10", "15"]
    box.select(15).run()
    assert not at.exception
    assert "15-Year Horizon" in text_of(at)


def _in_page_order(node):
    """Text of every element on the main page, top to bottom."""
    out = []
    for child in node.children.values():
        if hasattr(child, "children") and child.children:
            out += _in_page_order(child)
        else:
            v = getattr(child, "value", None)
            if isinstance(v, str):
                out.append(v)
    return out


def test_the_answer_and_model_fit_come_before_the_metric_tables(monkeypatch):
    at = run_app(monkeypatch, make_data(op_margin=0.08, base_ebit=8e9, s2c=3.0, mkt_cap=120e9))
    t = " ".join(_in_page_order(at.main))
    assert t.index("Core Market Verdict") < t.index("Model fit: A") < t.index("Fair Value Calculator")
    assert t.index("Fair Value Calculator") < t.index("Market Snapshot")
    assert not any("Growth Assumption" in s.label for s in at.sidebar.slider)     # moved out of the sidebar
    assert any(s.label == "Your Growth Assumption (%)" for s in at.main.slider)


def test_perpetuity_note_explains_why_terminal_growth_barely_matters(monkeypatch):
    at = run_app(monkeypatch, make_data(op_margin=0.08, base_ebit=8e9, s2c=3.0, mkt_cap=120e9))
    assert any("only slightly" in c.value for c in at.sidebar.caption)
    next(r for r in at.sidebar.radio if r.label == "Terminal Value Method").set_value("Growing (RONIC from S2C)").run()
    assert any("far more sensitive" in c.value for c in at.sidebar.caption)
