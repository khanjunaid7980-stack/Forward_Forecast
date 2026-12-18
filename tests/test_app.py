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
