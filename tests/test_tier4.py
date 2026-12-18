"""Offline tests for the confirmation signals and how the screener carries them."""
import numpy as np
import pandas as pd
import pytest

import screener as sc
import signals as sg
from test_engine import make_data


def test_dilution_signal_reads_the_quality_block_and_labels_its_evidence():
    s = sg.dilution({"quality": {"dilution_3y": -0.03}, "buyback_yield": 0.04})
    assert s.direction == "supportive" and "buybacks of 4.0%" in s.text and "Exploratory" in s.tested
    assert sg.dilution({"quality": {"dilution_3y": 0.06}}).direction == "cautionary"
    assert sg.dilution({"quality": {"dilution_3y": 0.0}}).direction == "neutral"
    assert sg.dilution({"quality": {}}) is None and sg.dilution({}) is None


def rev_frame(up30, down30):
    return pd.DataFrame({"upLast7days": [0, 1, 0, 0], "upLast30days": [1, 2, up30, 1], "downLast30days": [0, 0, down30, 0],
                         "downLast7Days": [0, 0, 0, 0]}, index=["0q", "+1q", "0y", "+1y"])


def test_revisions_need_enough_analysts_and_use_the_current_year_row():
    assert sg.revisions(rev_frame(9, 1)).direction == "supportive"
    assert sg.revisions(rev_frame(1, 9)).direction == "cautionary"
    assert sg.revisions(rev_frame(4, 4)).direction == "neutral"
    assert sg.revisions(rev_frame(1, 1)) is None            # two moves say nothing
    assert sg.revisions(None) is None and sg.revisions(pd.DataFrame()) is None


def tx_frame():
    return pd.DataFrame({
        "Insider": ["A. Smith", "B. Jones", "A. Smith", "C. Wu", "D. Lee"],
        "Text": ["Purchase at price 10.00 per share.", "Purchase at price 10.50 per share.", "Sale at price 12 per share.",
                 "Stock Award(Grant) at price 0", "Purchase at price 9 per share."],
        "Value": [150_000, 350_000, 900_000, 0, 50_000],
        "Start Date": ["2026-11-01", "2026-10-15", "2026-11-20", "2026-11-20", "2025-01-10"]})   # last one is old


def test_insider_buys_count_distinct_buyers_in_the_window_and_ignore_sales_and_grants():
    s = sg.insiders(tx_frame(), today="2026-12-17")
    assert s.value == 2 and s.direction == "supportive" and "0.5 million" in s.text
    assert sg.insiders(tx_frame().iloc[[2, 3]], today="2026-12-17") is None
    assert sg.insiders(tx_frame().iloc[[0]], today="2026-12-17").direction == "neutral"


def test_hiring_averages_the_matching_categories_and_skips_other_markets():
    table = pd.DataFrame({"category": ["Software Development", "IT Systems & Solutions", "Retail"],
                          "yoy": [0.20, 0.10, -0.30], "as_of": "2026-12-04"})
    s = sg.hiring("Technology", table)                      # a Yahoo sector name maps to GICS
    assert s.value == pytest.approx(0.15) and s.direction == "supportive" and "2026-12-04" in s.text
    assert sg.hiring("Consumer Discretionary", table).direction == "cautionary"
    assert sg.hiring("Unknown sector", table) is None and sg.hiring("Energy", table) is None


def test_alt_series_compares_the_series_with_reported_growth(tmp_path):
    idx = pd.date_range("2025-01-31", periods=24, freq="ME")
    vals = np.r_[np.full(12, 100.0), np.full(12, 110.0)]
    pd.DataFrame({"date": idx, "value": vals, "name": "Toll trips nowcast"}).to_csv(tmp_path / "SALIK_AE.csv", index=False)
    s = sg.alt_series("SALIK.AE", reported_growth=0.02, folder=tmp_path)
    assert s.value == pytest.approx(0.10, abs=1e-6) and s.direction == "supportive"
    assert "Toll trips nowcast" in s.text and "+2.0%" in s.text
    assert sg.alt_series("SALIK.AE", 0.12, folder=tmp_path).direction == "neutral"
    assert sg.alt_series("NOPE", 0.0, folder=tmp_path) is None


def test_alt_series_ignores_a_short_or_malformed_file(tmp_path):
    pd.DataFrame({"date": ["2026-01-31"], "value": [1.0]}).to_csv(tmp_path / "X.csv", index=False)
    assert sg.alt_series("X", folder=tmp_path) is None
    pd.DataFrame({"a": [1]}).to_csv(tmp_path / "Y.csv", index=False)
    assert sg.alt_series("Y", folder=tmp_path) is None


def test_collect_survives_every_source_failing():
    class Broken:
        @property
        def eps_revisions(self):
            raise RuntimeError("blocked")

        @property
        def insider_transactions(self):
            raise RuntimeError("blocked")

    out = sg.collect({"quality": {"dilution_3y": -0.02}, "country": "India", "sector": "Technology"}, "X", Broken())
    assert [s.kind for s in out] == ["dilution"]            # hiring is US only; the broken Yahoo calls are skipped


def test_flattened_columns_carry_codes_text_and_numbers():
    sigs = [sg.Signal("dilution", "supportive", "Shrinking.", -0.03, "t1"), sg.Signal("hiring", "cautionary", "Down.", -0.2, "t2")]
    c = sg.as_columns(sigs)
    assert c["confirm_flags"] == "dilution:s;hiring:c" and "Shrinking. [t1]" in c["confirm_text"]
    assert c["sector_postings_yoy"] == -0.2 and np.isnan(c["alt_yoy"]) and np.isnan(c["rev_net_30d"])


def test_signals_never_change_the_rank():
    d = make_data()
    d.update(currency="USD", rev_usd=d["base_rev"])
    plain = sc.screen_one("AAA", lambda t: d, as_of="2026-12-17")
    withc = sc.screen_one("AAA", lambda t: d, as_of="2026-12-17",
                          confirm=lambda dd, t: [sg.Signal("alt", "cautionary", "x", -1.0, "t")])
    assert withc["confirm_flags"] == "alt:c" and withc["alt_yoy"] == -1.0
    for col in ("implied_g", "gap", "growth_dependence", "fit_grade"):
        assert plain[col] == withc[col] or (np.isnan(plain[col]) and np.isnan(withc[col]))


def test_a_failing_confirm_callback_does_not_lose_the_row():
    d = make_data()
    d.update(currency="USD", rev_usd=d["base_rev"])
    row = sc.screen_one("AAA", lambda t: d, as_of="2026-12-17", confirm=lambda dd, t: 1 / 0)
    assert row["status"] == "ok" and row["fit_grade"] in ("A", "B", "ROUTE")


def test_old_snapshots_without_the_new_columns_still_load(tmp_path):
    df = pd.DataFrame({"ticker": ["A"], "company": ["A Co"], "status": ["ok"], "lens": ["fcff"], "fit_grade": ["B"],
                       "fit_flags": ["S2C_DEFAULT"], "route_hint": [""], "error": [""]})
    p = tmp_path / "old.csv"
    df.to_csv(p, index=False)
    out = sc.read_screen(p)
    assert out.loc[0, "confirm_text"] == "" and np.isnan(out.loc[0, "base_rate"]) and set(sc.COLUMNS) <= set(out.columns)


def test_macro_context_lines_read_from_the_refreshed_file(tmp_path):
    pd.DataFrame({"series": ["X"], "label": ["High-yield spread"], "value": [3.9], "as_of": ["2026-12-16"],
                  "percentile": [0.98]}).to_csv(tmp_path / "macro.csv", index=False)
    lines = sg.macro_context(tmp_path / "macro.csv")
    assert "High-yield spread: 3.90" in lines[0] and "98%" in lines[0]
    assert sg.macro_context(tmp_path / "missing.csv") == []


def test_the_committed_hiring_file_covers_every_mapped_category():
    t = pd.read_csv(sg.ALT / "hiring_lab.csv")
    assert {"category", "yoy", "as_of"} <= set(t.columns)
    for sector, cats in sg.SECTOR_POSTINGS.items():
        assert set(cats) <= set(t["category"]), sector
