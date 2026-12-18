"""Offline tests for the EDGAR point-in-time layer, quality gates, base rates and the screener wiring."""
import numpy as np
import pandas as pd
import pytest

import baserates
import edgar
import engine as e
import pricedata
import priors
import quality
import screener as sc
from test_screener import clean, fake_fetch, universe  # noqa: F401  (fixtures reused)

M = 1e7   # scale: revenue 146.41 -> 1.4641e9 dollars


def rec(start, end, val, filed, form="10-K"):
    r = {"end": end, "val": val, "filed": filed, "form": form}
    if start:
        r["start"] = start
    return r


def js_of(tags: dict, name="Synth Co") -> dict:
    """companyfacts-shaped JSON from {tag: (unit, [records])}."""
    return {"entityName": name, "facts": {"us-gaap": {t: {"units": {u: rows}} for t, (u, rows) in tags.items()}}}


def synth(ebit_tag=True, shares_scale=1.0) -> edgar.Facts:
    """A December year-end company. Revenue changes tag in 2021, FY2023 is restated in the FY2024 10-K."""
    fy = {2019: 100, 2020: 110, 2021: 121, 2022: 133.1, 2023: 146.41}
    old, new, ebit, pretax, tax, ni, eps, dil = [], [], [], [], [], [], [], []

    def add(y, start, end, rev, filed, form):
        tgt = old if y <= 2020 else new
        tgt.append(rec(start, end, rev * M, filed, form))
        op = 0.2 * rev * M
        pre = op - 0.2 * M                                        # interest is a flat 0.2 M per period
        ebit.append(rec(start, end, op, filed, form))
        pretax.append(rec(start, end, pre, filed, form))
        tax.append(rec(start, end, 0.25 * pre, filed, form))
        ni.append(rec(start, end, 0.75 * pre, filed, form))
        eps.append(rec(start, end, 0.75 * pre / (10 * M), filed, form))
        dil.append(rec(start, end, 10 * M if shares_scale == 1.0 else 100.0, filed, form))   # 100.0 = "in millions"

    for y, rev in fy.items():
        add(y, f"{y}-01-01", f"{y}-12-31", rev, f"{y + 1}-02-28", "10-K")
    add(2023, "2023-01-01", "2023-03-31", 35, "2023-05-05", "10-Q")
    add(2024, "2024-01-01", "2024-03-31", 40, "2024-05-05", "10-Q")
    add(2023, "2023-01-01", "2023-06-30", 72, "2023-08-05", "10-Q")
    add(2024, "2024-01-01", "2024-06-30", 85, "2024-08-05", "10-Q")
    # FY2023 restated upwards in the FY2024 10-K, which also adds FY2024
    new.append(rec("2023-01-01", "2023-12-31", 150 * M, "2025-02-28"))
    new.append(rec("2024-01-01", "2024-12-31", 160 * M, "2025-02-28"))

    def inst(tag_vals):
        return {t: ("USD", [rec(None, d, v * M, f, form) for d, v, f, form in rows]) for t, rows in tag_vals.items()}

    bal = inst({
        "Assets": [("2023-12-31", 200, "2024-02-28", "10-K"), ("2024-03-31", 210, "2024-05-05", "10-Q")],
        "LongTermDebt": [("2023-12-31", 50, "2024-02-28", "10-K"), ("2024-03-31", 52, "2024-05-05", "10-Q")],
        "CommercialPaper": [("2023-12-31", 5, "2024-02-28", "10-K"), ("2024-03-31", 5, "2024-05-05", "10-Q")],
        "CashCashEquivalentsAndShortTermInvestments": [("2023-12-31", 30, "2024-02-28", "10-K"),
                                                       ("2024-03-31", 32, "2024-05-05", "10-Q")],
        "OperatingLeaseLiability": [("2023-12-31", 8, "2024-02-28", "10-K"), ("2024-03-31", 8, "2024-05-05", "10-Q")],
        "MinorityInterest": [("2023-12-31", 1, "2024-02-28", "10-K"), ("2024-03-31", 1, "2024-05-05", "10-Q")],
    })
    tags = {"SalesRevenueNet": ("USD", old),
            "RevenueFromContractWithCustomerExcludingAssessedTax": ("USD", new),
            "IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest": ("USD", pretax),
            "InterestExpense": ("USD", [rec(r["start"], r["end"], 0.2 * M, r["filed"], r["form"]) for r in pretax]),
            "IncomeTaxExpenseBenefit": ("USD", tax), "NetIncomeLoss": ("USD", ni),
            "EarningsPerShareDiluted": ("USD/shares", eps),
            "WeightedAverageNumberOfDilutedSharesOutstanding": ("shares", dil), **bal}
    if ebit_tag:
        tags["OperatingIncomeLoss"] = ("USD", ebit)
    return edgar.Facts(edgar.compact(js_of(tags)), cik=1, name="Synth Co")


@pytest.fixture(scope="module")
def sy():
    return synth()


# ── point-in-time mechanics ───────────────────────────────────────────────────

def test_ttm_adds_the_latest_quarters(sy):
    val, end, basis = sy.view("2024-06-01").ttm("rev")
    assert basis == "TTM" and end == pd.Timestamp("2024-03-31")
    assert val == pytest.approx((146.41 + 40 - 35) * M)


def test_ttm_uses_the_half_year_once_it_is_filed(sy):
    val, end, _ = sy.view("2024-09-01").ttm("rev")
    assert end == pd.Timestamp("2024-06-30") and val == pytest.approx((146.41 + 85 - 72) * M)


def test_before_the_quarter_is_filed_the_year_is_the_ttm(sy):
    val, end, basis = sy.view("2024-04-15").ttm("rev")
    assert basis == "TTM" and end == pd.Timestamp("2023-12-31") and val == pytest.approx(146.41 * M)


def test_filings_after_the_date_are_invisible(sy):
    v = sy.view("2024-03-01")                      # FY2023 10-K filed 28 Feb; Q1 not yet
    assert v.annual("rev").iloc[-1] == pytest.approx(146.41 * M)
    assert v.ttm("rev")[1] == pd.Timestamp("2023-12-31")
    assert len(sy.view("2024-02-27").annual("rev")) == 4          # FY2023 not yet filed


def test_a_restatement_applies_only_from_its_filing_date(sy):
    assert sy.view("2024-09-01").annual("rev").loc["2023-12-31"] == pytest.approx(146.41 * M)
    assert sy.view("2025-03-15").annual("rev").loc["2023-12-31"] == pytest.approx(150 * M)


def test_a_tag_change_still_gives_one_series(sy):
    a = sy.view("2024-06-01").annual("rev")
    assert list(a.round(-5) / M) == pytest.approx([100, 110, 121, 133.1, 146.41], abs=0.01)


def test_missing_prior_year_quarter_falls_back_on_the_fiscal_year(sy):
    val, end, basis = sy.view("2023-06-01").ttm("rev")         # Q1 2023 exists, Q1 2022 does not
    assert basis == "FY" and val == pytest.approx(133.1 * M)


def test_a_company_that_stopped_filing_is_not_valued(sy):
    assert np.isnan(sy.view("2026-12-01").ttm("rev")[0])
    with pytest.raises(ValueError):
        edgar.build_data(sy, "2026-12-01", 100.0, mkt_cap=1e9)


# ── balance sheet and the data dict ───────────────────────────────────────────

def test_balance_items_aggregate_debt_cash_and_leases(sy):
    v = sy.view("2024-06-01")
    b = edgar.balance_items(v, v.balance_end())
    assert b["debt"] == pytest.approx((52 + 5) * M) and b["cash"] == pytest.approx(32 * M)
    assert b["leases"] == pytest.approx(8 * M) and b["minority"] == pytest.approx(1 * M)


def test_build_data_has_everything_the_engine_reads(sy):
    d = edgar.build_data(sy, "2024-06-01", 100.0, ticker="SYN", beta=1.1, usd_rf=0.04)
    assert d["shares"] == pytest.approx(10 * M) and d["mkt_cap"] == pytest.approx(1000 * M)
    assert d["ev"] == pytest.approx(1000 * M + (57 + 1 - 32) * M)
    assert d["base_rev"] == pytest.approx(151.41 * M) and d["op_margin"] == pytest.approx(0.2, abs=1e-6)
    assert d["tax_rate"] == pytest.approx(0.25) and d["source"] == "edgar" and d["basis"].startswith("TTM to Mar 2024")
    r = e.compute_model(d, horizon=10, light=True)
    assert np.isfinite(r["implied_g"]) and r["fit"]["grade"] in ("A", "B", "ROUTE")
    assert r["sens_m_x"] is None                                   # light skips the sensitivity tables


def test_split_factor_puts_filed_shares_on_the_price_basis(sy):
    d = edgar.build_data(sy, "2024-06-01", 100.0, beta=1.0, usd_rf=0.04, split_factor=4.0)
    assert d["mkt_cap"] == pytest.approx(100 * 10 * M * 4)


def test_rates_come_from_the_date_not_from_today(sy):
    d = edgar.build_data(sy, "2024-06-01", 100.0, beta=1.0, usd_rf=0.04)
    assert d["erp_prior"] == pytest.approx(priors.erp_at("2024-06-01"))


def test_missing_operating_income_is_approximated_and_flagged():
    f = synth(ebit_tag=False)
    d = edgar.build_data(f, "2024-06-01", 100.0, beta=1.0, usd_rf=0.04)
    assert any("not tagged" in w for w in d["warnings"])
    assert d["base_ebit"] == pytest.approx(0.2 * 151.41 * M)      # pretax plus the interest that was deducted


def test_share_counts_tagged_in_millions_are_rescaled_with_eps():
    f = synth(shares_scale=0.0)                                    # tagged 100.0 (millions) instead of 1e8
    sh, _ = f.view("2024-06-01").shares()
    assert sh == pytest.approx(10 * M, rel=0.05)


# ── quality gates ─────────────────────────────────────────────────────────────

def company(rows: dict, name="Q Co") -> edgar.Facts:
    """rows: item -> {year: value}; flows span the calendar year, instants end 31 Dec."""
    tags = {}
    for item, by_year in rows.items():
        kind = "flow" if item in edgar.FLOW else "instant"
        tag = (edgar.FLOW if kind == "flow" else edgar.INSTANT)[item][0]
        unit = "shares" if item == "dil" else "USD"
        recs = [rec(f"{y}-01-01" if kind == "flow" else None, f"{y}-12-31", v, f"{y + 1}-02-28") for y, v in by_year.items()]
        tags[tag] = (unit, recs)
    return edgar.Facts(edgar.compact(js_of(tags, name)), cik=2, name=name)


def healthy_rows():
    yrs = range(2020, 2025)
    g = lambda base, r: {y: base * r ** (y - 2020) for y in yrs}  # noqa: E731
    return dict(rev=g(1000, 1.10), cogs=g(600, 1.08), gross=g(400, 1.13), sga=g(150, 1.08), da=g(40, 1.05),
                ebit=g(200, 1.15), ni=g(150, 1.15), cfo=g(190, 1.16), capex=g(50, 1.05),
                assets=g(1000, 1.05), cur_assets=g(400, 1.08), cur_liab=g(200, 1.05), liab=g(400, 1.0),
                equity=g(600, 1.1), re=g(300, 1.2), recv=g(100, 1.10), ppe=g(300, 1.05),
                ltd_total=g(200, 0.9), dil=g(100e6, 0.99), interest=g(10, 1.0))


def test_a_healthy_company_scores_well_and_raises_no_flag():
    q = quality.quality(company(healthy_rows()).view("2025-06-01"))
    assert q["piotroski"] >= 7 and q["altman_z"] > 2.6 and q["beneish_m"] < -1.78
    assert q["q_flags"] == [] and q["q_grade"] == "OK"
    assert q["dilution_3y"] < 0 and q["interest_cover"] > 10


def test_a_stressed_company_trips_distress_accruals_and_dilution():
    r = healthy_rows()
    r["ni"] = {y: 80.0 + 40 * (y - 2020) for y in range(2020, 2025)}           # profit up on paper
    r["cfo"] = {y: 20.0 for y in range(2020, 2025)}                            # but cash is not
    r["assets"] = {y: 300.0 for y in range(2020, 2025)}
    r["cur_assets"] = {y: 100.0 for y in range(2020, 2025)}
    r["cur_liab"] = {y: 250.0 for y in range(2020, 2025)}
    r["ebit"] = {y: 15.0 for y in range(2020, 2025)}                           # 1.5x interest cover
    r["re"] = {y: -400.0 for y in range(2020, 2025)}
    r["equity"] = {y: -50.0 for y in range(2020, 2025)}
    r["liab"] = {y: 350.0 for y in range(2020, 2025)}
    r["dil"] = {y: 100e6 * 1.08 ** (y - 2020) for y in range(2020, 2025)}
    q = quality.quality(company(r).view("2025-06-01"))
    assert {"DISTRESS", "HIGH_ACCRUALS", "DILUTION", "THIN_COVER"} <= set(q["q_flags"]) and q["q_grade"] == "RED"


def test_distress_needs_weak_cover_so_buyback_heavy_companies_are_not_flagged():
    r = healthy_rows()
    r["re"] = {y: -1500.0 for y in range(2020, 2025)}
    r["equity"] = {y: -100.0 for y in range(2020, 2025)}
    q = quality.quality(company(r).view("2025-06-01"))
    assert q["altman_z"] < 1.1 and "DISTRESS" not in q["q_flags"]


def test_too_little_history_gives_not_available():
    f = company({"rev": {2024: 100.0}, "ebit": {2024: 10.0}})
    assert quality.quality(f.view("2025-06-01"))["q_grade"] == "N/A"


# ── base rates ────────────────────────────────────────────────────────────────

def test_forward_cagr_windows_are_measured_in_fiscal_years():
    rev = pd.Series([100.0 * 1.1 ** i for i in range(12)], index=pd.date_range("2010-12-31", periods=12, freq="YE"))
    o = baserates.observations(rev, 10)
    assert len(o) == 2 and o["cagr"].tolist() == pytest.approx([0.10, 0.10], rel=1e-3)


def test_a_gap_in_the_filings_is_skipped_not_misscaled():
    idx = list(pd.date_range("2010-12-31", periods=6, freq="YE")) + list(pd.date_range("2018-12-31", periods=6, freq="YE"))
    o = baserates.observations(pd.Series(np.arange(12) + 100.0, index=pd.DatetimeIndex(idx)), 10)
    assert o.empty


def test_share_above_falls_as_the_bar_rises_and_is_a_probability():
    ps = [baserates.share_above(g, 60e9, 10) for g in (-0.05, 0.0, 0.03, 0.06, 0.10, 0.15, 0.30)]
    assert all(0 < p <= 1 for p in ps) and ps == sorted(ps, reverse=True)
    assert baserates.share_above(0.15, 60e9, 10) < baserates.share_above(0.15, 1e9, 10)   # small firms grow faster


def test_share_above_is_nan_without_inputs():
    assert np.isnan(baserates.share_above(np.nan, 1e9)) and np.isnan(baserates.share_above(0.1, np.nan))
    assert np.isnan(baserates.share_above(0.1, -5))


def test_the_engine_reports_the_base_rate():
    from test_engine import make_data
    d = make_data()
    d["currency"], d["rev_usd"] = "USD", d["base_rev"]
    r = e.compute_model(d, horizon=10)
    assert np.isfinite(r["base_rate"]) and 0 < r["base_rate"] <= 1


# ── price helpers ─────────────────────────────────────────────────────────────

def test_beta_recovers_the_slope():
    idx = pd.date_range("2018-01-31", periods=84, freq="ME")
    rng = np.random.default_rng(1)
    mret = pd.Series(rng.normal(0.01, 0.04, len(idx)), index=idx)
    mkt = 100 * (1 + mret).cumprod()
    stock = 50 * (1 + 1.5 * mret + rng.normal(0, 0.002, len(idx))).cumprod()
    assert pricedata.beta(stock, mkt) == pytest.approx(1.5, abs=0.05)


def test_beta_uses_prices_up_to_the_date_only():
    idx = pd.date_range("2018-01-31", periods=84, freq="ME")
    mkt = pd.Series(np.linspace(100, 200, 84), index=idx)
    stock = mkt.copy()
    stock.iloc[-12:] = stock.iloc[-12:] * np.linspace(1, 5, 12)                # wild last year
    early = pricedata.beta(stock, mkt, asof="2023-12-31")
    assert early == pytest.approx(1.0, abs=0.1)


def test_split_factor_covers_only_splits_after_the_share_date():
    sp = pd.Series([2.0, 0.0, 3.0], index=pd.to_datetime(["2020-06-01", "2021-01-04", "2022-08-01"]))
    assert pricedata.split_factor(sp, "2020-01-01") == 6.0
    assert pricedata.split_factor(sp, "2021-01-01") == 3.0
    assert pricedata.split_factor(sp, "2020-01-01", "2021-12-31") == 2.0
    assert pricedata.split_factor(None, "2020-01-01") == 1.0


# ── live path and screener wiring ─────────────────────────────────────────────

def test_fetch_us_uses_cache_and_yahoo_prices_only(tmp_path, monkeypatch, sy):
    edgar.CACHE = tmp_path
    sy.df.to_csv(tmp_path / "1.csv.gz", index=False, compression="gzip")
    monkeypatch.setattr(pricedata, "live_inputs", lambda t: dict(
        price=100.0, beta=1.2, splits=pd.Series([2.0], index=pd.to_datetime(["2024-05-01"])), asof=pd.Timestamp("2024-06-03")))
    monkeypatch.setattr(e, "_risk_free", lambda: (0.041, "10Y UST (live)"))
    d = edgar.fetch_us("SYN", 1)
    assert d["source"] == "edgar" and d["beta"] == 1.2 and d["rf"] == 0.041
    assert d["mkt_cap"] == pytest.approx(100 * 10 * M * 2)          # the May split doubles the filed share count
    assert d["quality"]["q_grade"] in ("OK", "CAUTION", "RED", "N/A") and d["rev_usd"] == d["base_rev"]


def test_universe_gets_sec_identifiers_for_sp500_names(tmp_path):
    p = tmp_path / "u.csv"
    p.write_text("ticker,name\nAAPL,Apple\nRELIANCE.NS,Reliance\nBRK-B,Berkshire\n")
    u = sc.load_universe(p).set_index("ticker")
    assert u.loc["AAPL", "cik"] == "320193" and u.loc["RELIANCE.NS", "cik"] == "" and u.loc["BRK-B", "cik"] != ""


def test_make_fetch_prefers_edgar_and_falls_back_to_yahoo(monkeypatch):
    uni = pd.DataFrame({"ticker": ["AAA", "BBB", "CCC"], "name": "", "group": "", "cik": ["1", "2", ""]})
    calls = []

    def fake_us(t, cik):
        calls.append(("edgar", t))
        if t == "BBB":
            raise ValueError("no revenue filed")
        return {"source": "edgar", "t": t}

    monkeypatch.setattr(edgar, "fetch_us", fake_us)
    monkeypatch.setattr(e, "fetch_data", lambda t, **_: (calls.append(("yahoo", t)), {"source": "yahoo", "t": t})[1])
    monkeypatch.setattr(edgar, "fetch_facts", lambda cik: (_ for _ in ()).throw(RuntimeError("offline")))
    f = sc.make_fetch(uni, "auto", log=lambda *_: None)
    assert f("AAA")["source"] == "edgar"
    assert f("BBB")["source"] == "yahoo"          # EDGAR failed: Yahoo used, quality skipped quietly
    assert f("CCC")["source"] == "yahoo"
    assert [c for c in calls if c[1] == "CCC"] == [("yahoo", "CCC")]
    with pytest.raises(ValueError):
        sc.make_fetch(uni, "edgar", log=lambda *_: None)("BBB")


def test_screen_rows_carry_quality_and_base_rate(monkeypatch):
    from test_engine import make_data
    d = make_data()
    d.update(currency="USD", rev_usd=d["base_rev"], source="edgar",
             quality=dict(q_grade="CAUTION", q_flags=["DILUTION"], piotroski=6.0, altman_z=3.1, beneish_m=-2.4,
                          accruals=0.01, dilution_3y=0.05, interest_cover=9.0))
    row = sc.screen_one("SYN", lambda t: d, as_of="2026-12-17")
    assert row["source"] == "edgar" and row["q_grade"] == "CAUTION" and row["q_flags"] == "DILUTION"
    assert row["piotroski"] == 6.0 and np.isfinite(row["base_rate"])
    assert list(row.keys()) == sc.COLUMNS


# ── routing financials and chained registrants ────────────────────────────────

def test_banks_are_routed_to_the_financials_lens_but_payment_networks_are_not(monkeypatch):
    assert edgar.is_financial(19617)               # JPMorgan, Diversified Banks
    assert not edgar.is_financial(1403161)         # Visa, Transaction & Payment Processing Services
    assert not edgar.is_financial(320193)          # Apple
    assert not edgar.is_financial(999999999)       # unknown identifier
    with pytest.raises(e.FinancialCompanyError):
        edgar.fetch_us("JPM", 19617)
    row = sc.screen_one("JPM", lambda t: edgar.fetch_us(t, 19617),
                        fetch_fin=lambda t: (_ for _ in ()).throw(RuntimeError("blocked")))
    assert row["lens"] == "pb_roe"                 # routed to the bank lens, whatever the fetch then does


def test_a_new_holding_company_inherits_the_old_registrants_history(monkeypatch):
    new = edgar.Facts(pd.DataFrame({"item": ["rev"], "prio": [0], "tag": ["Revenues"], "start": [pd.Timestamp("2025-01-01")],
                                    "end": [pd.Timestamp("2025-12-31")], "val": [10.0], "filed": [pd.Timestamp("2026-02-01")],
                                    "form": ["10-K"]}), cik=2115436, name="New Co")
    old = edgar.Facts(new.df.assign(start=pd.Timestamp("2024-01-01"), end=pd.Timestamp("2024-12-31"), val=8.0,
                                    filed=pd.Timestamp("2025-02-01")), cik=34088, name="Old Co")
    monkeypatch.setattr(edgar, "_fetch_one", lambda cik, r, c: {2115436: new, 34088: old}[cik])
    f = edgar.fetch_facts(2115436)
    assert list(f.view("2026-06-01").annual("rev")) == [8.0, 10.0] and f.name == "New Co"


def test_make_fetch_lets_a_bank_reach_the_router_instead_of_retrying_on_yahoo(monkeypatch):
    uni = pd.DataFrame({"ticker": ["JPM"], "name": "", "group": "", "cik": ["19617"]})
    monkeypatch.setattr(e, "fetch_data", lambda t, **_: pytest.fail("Yahoo must not be tried for a bank"))
    with pytest.raises(e.FinancialCompanyError):
        sc.make_fetch(uni, "auto", log=lambda *_: None)("JPM")


# ── the app falls back on SEC filings when Yahoo's company record is refused ──

def test_fetch_data_falls_back_to_sec_filings_for_a_us_large_cap(monkeypatch):
    def refused(t):
        raise ValueError(f"No data found for '{t}'. Check the symbol.")

    monkeypatch.setattr(e, "_fetch_data_inner", refused)
    monkeypatch.setattr(edgar, "fetch_us", lambda t, cik: {"source": "edgar", "ticker": t, "cik": cik, "warnings": []})
    d = e.fetch_data("nke")
    assert d["source"] == "edgar" and d["cik"] == edgar.cik_of("NKE") and "SEC filings" in d["warnings"][0]
    with pytest.raises(ValueError, match="No data found"):
        e.fetch_data("RELIANCE.NS")                    # not an S&P 500 name: the original error stands
    with pytest.raises(ValueError, match="No data found"):
        e.fetch_data("NKE", fallback=False)            # Yahoo only, when asked


def test_a_failing_fallback_reports_the_original_yahoo_error(monkeypatch):
    monkeypatch.setattr(e, "_fetch_data_inner", lambda t: (_ for _ in ()).throw(ValueError("No data found for 'KO'.")))
    monkeypatch.setattr(edgar, "fetch_us", lambda t, cik: (_ for _ in ()).throw(RuntimeError("sec down")))
    with pytest.raises(ValueError, match="No data found"):
        e.fetch_data("KO")


def test_a_bank_in_fallback_surfaces_as_a_financial_company(monkeypatch):
    monkeypatch.setattr(e, "_fetch_data_inner", lambda t: (_ for _ in ()).throw(ValueError("No data found")))
    with pytest.raises(e.FinancialCompanyError):
        e.fetch_data("JPM")


def test_us_bank_inputs_from_filings_feed_the_pb_roe_lens(tmp_path, monkeypatch):
    import financials as fin
    yrs = range(2020, 2025)
    rows = dict(ni={y: 10.0 + y - 2020 for y in yrs}, equity={y: 100.0 for y in yrs}, dil={y: 1e6 for y in yrs},
                assets={y: 1000.0 for y in yrs})
    f = company(rows, "Bank Co")
    monkeypatch.setattr(pricedata, "live_inputs", lambda t: dict(
        price=50.0, beta=1.0, splits=pd.Series(dtype=float), asof=pd.Timestamp("2025-06-02")))
    monkeypatch.setattr(e, "_risk_free", lambda: (0.04, "10Y UST (live)"))
    d = edgar.fetch_financial_us("BNK", 19617, facts=f)
    assert d["mkt_cap"] == pytest.approx(50 * 1e6) and d["book"] == 100.0 and d["pb"] == pytest.approx(d["mkt_cap"] / d["book"])
    assert len(d["roe_years"]) >= 4 and d["roe_years"][-1] == pytest.approx(0.14)
    r = fin.compute_financial(d)
    assert r["grade"] in ("A", "B", "ROUTE") and np.isfinite(r["ke"])


def test_cash_includes_short_term_investments_under_the_current_asc_326_tag():
    """Nike-style balance sheet: the securities line moved to a newer tag after 2022."""
    tags = {
        "CashAndCashEquivalentsAtCarryingValue": ("USD", [rec(None, "2026-08-31", 6.9e9, "2026-10-02", "10-Q")]),
        "ShortTermInvestments": ("USD", [rec(None, "2011-05-31", 2.58e9, "2011-07-15")]),
        "DebtSecuritiesAvailableForSaleExcludingAccruedInterestCurrent":
            ("USD", [rec(None, "2026-08-31", 1.465e9, "2026-10-02", "10-Q")]),
    }
    f = edgar.Facts(edgar.compact(js_of(tags, "Nikeish")), cik=3, name="Nikeish")
    v = f.view("2026-11-01")
    b = edgar.balance_items(v, pd.Timestamp("2026-08-31"))
    assert b["cash"] == pytest.approx(6.9e9 + 1.465e9)           # the 2011 tag must not shadow the newer one


def _recast_company(prior_ytd_now: float) -> edgar.Facts:
    """FY2025 10-K filed Feb 2026; Q3 2026 10-Q restates 9M 2025 (a spin-off moved to discontinued operations)."""
    tag = "RevenueFromContractWithCustomerExcludingAssessedTax"
    recs = [
        rec("2024-01-01", "2024-12-31", 100.0, "2025-02-20"),
        rec("2025-01-01", "2025-09-30", 76.0, "2025-10-23", "10-Q"),            # 9M 2025 as first filed
        rec("2025-01-01", "2025-12-31", 100.0, "2026-02-20"),                  # FY2025
        rec("2026-01-01", "2026-09-30", 78.0, "2026-10-22", "10-Q"),           # 9M 2026
        rec("2025-01-01", "2025-09-30", prior_ytd_now, "2026-10-22", "10-Q"),  # 9M 2025 comparative, maybe recast
    ]
    return edgar.Facts(edgar.compact(js_of({tag: ("USD", recs)})), cik=4, name="Spin Co")


def test_a_restated_comparative_blocks_a_mixed_basis_ttm():
    plain = _recast_company(76.0).view("2026-12-01").ttm("rev")
    assert plain[2] == "TTM" and plain[0] == pytest.approx(100 + 78 - 76)      # nothing restated: normal TTM
    small = _recast_company(76.5).view("2026-12-01").ttm("rev")
    assert small[2] == "TTM"                                                  # a 0.7% tweak is not a recast
    recast = _recast_company(40.0).view("2026-12-01").ttm("rev")
    assert recast[2] == "RECAST" and np.isnan(recast[0])
    with pytest.raises(ValueError, match="restated"):
        edgar.build_data(_recast_company(40.0), "2026-12-01", 100.0, mkt_cap=1e9)
