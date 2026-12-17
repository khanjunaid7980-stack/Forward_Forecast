"""Headless run of the Streamlit Screener page against a synthetic snapshot."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("streamlit.testing.v1")
import streamlit as st
from streamlit.testing.v1 import AppTest

import engine as e
import screener as sc
from test_engine import make_data
from test_screener import clean, fake_fetch, universe

PAGE = str(Path(__file__).resolve().parent.parent / "pages" / "1_Screener.py")


@pytest.fixture
def snapshot(tmp_path, monkeypatch):
    table = {"CHEAP": clean(mkt_cap=60e9), "MID": clean(mkt_cap=100e9), "RICH": clean(mkt_cap=140e9),
             "LOSS": clean(op_margin=-0.05), "FAIL": ValueError("No data found"),
             "BANK": e.UnsupportedCompanyError("Banks"), "RELI.NS": clean(mkt_cap=90e9)}
    df = sc.run_screen(universe(*table), fetch=fake_fetch(table), sleep=0, as_of="2026-12-17",
                       log=lambda *_: None)
    latest, _ = sc.write_outputs(df, tmp_path, "2026-12-17")
    monkeypatch.setenv("FF_SCREEN_CSV", str(latest))
    st.cache_data.clear()
    return latest


def page():
    return AppTest.from_file(PAGE, default_timeout=60).run()


def text(at):
    parts = [m.value for m in at.markdown] + [c.value for c in at.caption]
    for group in (at.success, at.info, at.error, at.warning):
        parts += [x.value for x in group]
    return " ".join(parts)


def test_page_renders_ranked_table_and_counts(snapshot):
    at = page()
    assert not at.exception
    df = at.dataframe[0].value
    assert list(df["Ticker"])[0] == "CHEAP"                     # best rank first
    assert set(df["Grade"]) <= {"A", "B"}                       # ROUTE hidden by default
    assert "LOSS" not in set(df["Ticker"])
    counts = {m.label: m.value for m in at.metric}
    assert counts["Names in universe"] == "7"
    assert "not a validated signal" in text(at)


def test_filters_change_the_table(snapshot):
    at = page()
    at.sidebar.multiselect[0].set_value(["A", "B", "ROUTE"]).run()
    assert "LOSS" in set(at.dataframe[0].value["Ticker"])
    at.sidebar.multiselect[1].set_value(["India"]).run()        # market filter
    assert list(at.dataframe[0].value["Ticker"]) == ["RELI.NS"]
    at.sidebar.text_input[0].set_value("zzz").run()
    assert len(at.dataframe[0].value) == 0


def test_inspect_panel_explains_a_route(snapshot):
    at = page()
    at.sidebar.multiselect[0].set_value(["ROUTE"]).run()
    at.selectbox[0].select("LOSS").run()
    assert not at.exception
    t = text(at)
    assert "ROUTE" in t and e.FIT_NOTES["LOSS_MAKING"] in t and "Suggested lens" in t


def test_open_button_hands_the_ticker_to_the_deep_dive(snapshot):
    at = page()
    at.selectbox[0].select("MID").run()
    try:
        at.button[0].click().run()
    except Exception:
        pass                                                   # switch_page is not supported headless
    assert at.session_state["pending_ticker"] == "MID"


def test_missing_snapshot_shows_instructions(tmp_path, monkeypatch):
    monkeypatch.setenv("FF_SCREEN_CSV", str(tmp_path / "nope.csv"))
    st.cache_data.clear()
    at = page()
    assert not at.exception and "No screen has been run yet" in text(at)
