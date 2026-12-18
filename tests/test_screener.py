"""Offline tests for the batch screener. No network: fetch is always a fake."""
import numpy as np
import pandas as pd
import pytest

import engine as e
import screener as sc
from test_engine import make_data


def clean(**over):
    """A company that grades A or B: depressed-margin-free, decent ROIC, solvable."""
    base = dict(op_margin=0.08, base_ebit=8e9, s2c=3.0, mkt_cap=120e9, g_long=0.08, margin_norm=np.nan)
    base.update(over)
    return make_data(**base)


def fake_fetch(table):
    def fetch(ticker, **_):
        item = table[ticker]
        if isinstance(item, Exception):
            raise item
        return {**item, "ticker": ticker}
    return fetch


def universe(*tickers):
    return pd.DataFrame({"ticker": list(tickers), "name": [t.title() for t in tickers], "group": ""})


def run(table, **kw):
    kw.setdefault("sleep", 0)
    kw.setdefault("log", lambda *_: None)
    kw.setdefault("as_of", "2026-12-17")
    return sc.run_screen(universe(*table), fetch=fake_fetch(table), **kw)


def by(df):
    return df.set_index("ticker")


# ── universe ──────────────────────────────────────────────────────────────────

def test_load_universe_cleans_and_dedupes(tmp_path):
    p = tmp_path / "u.csv"
    p.write_text("Ticker,Name\n aapl ,Apple\nMSFT,Microsoft\nAAPL,dup\n,blank\n")
    u = sc.load_universe(p)
    assert list(u["ticker"]) == ["AAPL", "MSFT"] and list(u.columns) == ["ticker", "name", "group", "cik"]


def test_load_universe_requires_ticker_column(tmp_path):
    p = tmp_path / "u.csv"
    p.write_text("symbol\nAAPL\n")
    with pytest.raises(ValueError, match="ticker"):
        sc.load_universe(p)


def test_the_shipped_starter_universe_is_valid():
    u = sc.load_universe("data/universe/starter.csv")
    assert len(u) >= 50 and u["ticker"].is_unique


# ── one run ───────────────────────────────────────────────────────────────────

def test_rows_carry_model_outputs_and_flags():
    df = by(run({"AAA": clean()}))
    r = df.loc["AAA"]
    assert r["status"] == "ok" and r["fit_grade"] in ("A", "B")
    assert r["implied_g"] == pytest.approx(e.compute_model(clean(), horizon=sc.HORIZON)["implied_g"])
    assert r["gap"] == pytest.approx(r["implied_g"] - r["g_anchor"])
    assert 0 < r["epv_ev"] < 1 and r["growth_dependence"] == pytest.approx(1 - r["epv_ev"])
    assert list(df.reset_index().columns) == sc.COLUMNS


def test_failures_become_status_rows_and_never_raise():
    table = {"OK": clean(), "BAD": ValueError("No data found"),
             "BANK": e.UnsupportedCompanyError("is in Banks - Diversified"),
             "LOSS": clean(op_margin=-0.05)}
    df = by(run(table))
    assert df.loc["BAD", "status"] == "error" and "ValueError" in df.loc["BAD", "error"]
    assert df.loc["BANK", "status"] == "unsupported"
    assert df.loc["LOSS", "fit_grade"] == "ROUTE" and "LOSS_MAKING" in df.loc["LOSS", "fit_flags"]
    assert df.loc["LOSS", "route_hint"]
    assert df.loc["OK", "status"] == "ok"


def test_normalised_implied_growth_is_recorded_when_history_exists():
    df = by(run({"N": clean(margin_norm=0.12, margin_norm_years=4)}))
    assert np.isfinite(df.loc["N", "implied_g_norm"])
    assert df.loc["N", "implied_g_norm"] != pytest.approx(df.loc["N", "implied_g"])


def test_universe_names_fill_missing_company():
    df = by(run({"BAD": ValueError("x")}))
    assert df.loc["BAD", "company"] == "Bad"


# ── resilience ────────────────────────────────────────────────────────────────

def test_failed_fetch_carries_forward_the_previous_good_row():
    first = run({"AAA": clean()}, as_of="2026-12-16")
    second = by(run({"AAA": TimeoutError("boom")}, previous=first, as_of="2026-12-17"))
    r = second.loc["AAA"]
    assert r["status"] == "stale" and r["as_of"] == "2026-12-16" and "boom" in r["error"]
    assert r["implied_g"] == pytest.approx(first.iloc[0]["implied_g"])


def test_no_carry_forward_without_a_previous_good_row():
    prev = by(run({"AAA": ValueError("x")})).reset_index()
    out = by(run({"AAA": ValueError("y")}, previous=prev))
    assert out.loc["AAA", "status"] == "error"


def test_repeated_rate_limits_stop_the_run_early():
    calls = []

    def fetch(t):
        calls.append(t)
        raise RuntimeError("Too Many Requests. Rate limited. Try after a while.")

    tickers = [f"T{i}" for i in range(12)]
    df = sc.run_screen(universe(*tickers), fetch=fetch, sleep=0, as_of="d", max_rate_limits=3,
                       log=lambda *_: None)
    assert len(calls) == 3
    assert (df["status"] == "skipped").sum() == 9 and (df["status"] == "error").sum() == 3


def test_empty_records_from_a_blocked_yahoo_also_stop_the_run():
    calls = []

    def fetch(t):
        calls.append(t)
        raise ValueError(f"No data found for '{t}'. Check the symbol.")   # what a blocked request looks like

    df = sc.run_screen(universe(*[f"T{i}" for i in range(10)]), fetch=fetch, sleep=0, as_of="d",
                       max_rate_limits=4, log=lambda *_: None)
    assert len(calls) == 4 and (df["status"] == "skipped").sum() == 6


def test_a_few_genuinely_bad_tickers_do_not_stop_the_run():
    table = {f"BAD{i}": ValueError("No data found") for i in range(3)}
    table.update({"OK1": clean(), "OK2": clean(mkt_cap=100e9)})
    assert (by(run(table, max_rate_limits=4))["status"] == "skipped").sum() == 0


def test_rate_limit_counter_resets_after_a_success():
    table = {"A": RuntimeError("429 too many requests"), "B": RuntimeError("429 too many requests"),
             "C": clean(), "D": RuntimeError("429 too many requests"), "E": clean()}
    df = by(run(table, max_rate_limits=3))
    assert df.loc["E", "status"] == "ok"            # the run was not stopped


# ── scoring ──────────────────────────────────────────────────────────────────

def scored_frame():
    # cheaper company = larger share of EV explained by no-growth value and lower implied growth
    return by(run({"CHEAP": clean(mkt_cap=60e9), "MID": clean(mkt_cap=100e9),
                   "RICH": clean(mkt_cap=140e9), "LOSS": clean(op_margin=-0.05)}))


def test_cheaper_name_ranks_first_and_route_is_unranked():
    df = scored_frame()
    ranked = df[df["rank"].notna()].sort_values("rank")
    assert ranked.index[0] == "CHEAP"
    assert ranked.loc["CHEAP", "score"] > ranked.loc["RICH", "score"]
    assert np.isnan(df.loc["LOSS", "rank"]) and np.isnan(df.loc["LOSS", "score"])


def test_grade_a_ranks_above_grade_b_even_with_a_lower_score():
    df = sc.add_scores(pd.DataFrame({
        "ticker": ["A1", "B1", "A2", "B2"], "status": "ok", "fit_grade": ["A", "B", "A", "B"],
        "gap": [0.10, -0.10, 0.12, -0.12], "growth_dependence": [0.9, 0.1, 0.8, 0.2]}))
    order = list(df.sort_values("rank")["ticker"])
    assert order[:2] == ["A2", "A1"] or order[:2] == ["A1", "A2"]
    assert set(order[:2]) == {"A1", "A2"} and set(order[2:]) == {"B1", "B2"}


def test_too_few_names_to_rank():
    df = by(run({"A": clean(), "B": clean(mkt_cap=100e9)}))
    assert df["rank"].isna().all() and df["score"].isna().all()


def test_names_without_growth_history_are_not_ranked():
    df = by(run({"A": clean(), "B": clean(mkt_cap=100e9), "C": clean(mkt_cap=90e9),
                 "NOHIST": clean(g1=np.nan, g_long=np.nan, g_est=np.nan)}))
    assert np.isnan(df.loc["NOHIST", "rank"]) and df["rank"].notna().sum() == 3


# ── files ─────────────────────────────────────────────────────────────────────

def test_write_and_read_round_trip(tmp_path):
    df = scored_frame().reset_index()
    latest, dated = sc.write_outputs(df, tmp_path, "2026-12-17")
    assert latest.name == "screen.csv" and dated.parent.name == "history" and dated.name == "2026-12-17.csv"
    back = sc.read_screen(latest)
    assert list(back["ticker"])[0] == "CHEAP"                       # ranked first, unranked last
    assert set(back["ticker"]) == set(df["ticker"])
    assert back["fit_flags"].map(lambda s: isinstance(s, str)).all()
    assert pd.read_csv(dated).equals(pd.read_csv(latest))


def test_main_writes_files_and_returns_zero(tmp_path, monkeypatch):
    table = {"AAA": clean(), "BBB": clean(mkt_cap=100e9), "CCC": clean(mkt_cap=80e9)}
    monkeypatch.setattr(e, "fetch_data", fake_fetch(table))
    rc = sc.main(["--tickers", "aaa,bbb,ccc", "--out", str(tmp_path), "--sleep", "0"])
    assert rc == 0 and (tmp_path / "screen.csv").exists()
    assert len(sc.read_screen(tmp_path / "screen.csv")) == 3


def test_main_fails_when_nothing_could_be_fetched(tmp_path, monkeypatch):
    monkeypatch.setattr(e, "fetch_data", fake_fetch({"AAA": ValueError("x")}))
    assert sc.main(["--tickers", "AAA", "--out", str(tmp_path), "--sleep", "0"]) == 1
    assert (tmp_path / "screen.csv").exists()          # still written, so the failure is visible


def test_main_reuses_the_previous_snapshot_for_carry_forward(tmp_path, monkeypatch):
    monkeypatch.setattr(e, "fetch_data", fake_fetch({"AAA": clean()}))
    sc.main(["--tickers", "AAA", "--out", str(tmp_path), "--sleep", "0"])
    monkeypatch.setattr(e, "fetch_data", fake_fetch({"AAA": ConnectionError("offline")}))
    rc = sc.main(["--tickers", "AAA", "--out", str(tmp_path), "--sleep", "0"])
    assert rc == 0 and sc.read_screen(tmp_path / "screen.csv").loc[0, "status"] == "stale"
