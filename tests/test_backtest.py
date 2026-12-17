"""Offline tests for the backtest statistics. They use made-up panels where the right answer is known."""
import numpy as np
import pandas as pd
import pytest

import backtest as bt


def make_panel(n_dates=24, n_names=60, strength=0.0, seed=0) -> pd.DataFrame:
    """Each quarter: random scores, returns = strength * score + noise."""
    rng = np.random.default_rng(seed)
    rows = []
    for d in pd.date_range("2013-03-31", periods=n_dates, freq="QE"):
        score = rng.normal(size=n_names)
        noise = rng.normal(size=n_names)
        ret = strength * score + noise
        rows.append(pd.DataFrame({
            "date": d, "variant": "priors", "ticker": [f"T{i}" for i in range(n_names)],
            "sector": rng.choice(["A", "B", "C"], n_names), "score": score, "gap": -score, "growth_dependence": -score,
            "nopat_yield": rng.normal(size=n_names), "fcf_yield": rng.normal(size=n_names),
            "momentum": rng.normal(size=n_names), "piotroski": rng.integers(0, 10, n_names).astype(float),
            "log_mcap": rng.normal(size=n_names), "q_grade": "OK", "fit_grade": "B",
            "wacc": rng.uniform(0.06, 0.1, n_names), "beta": rng.uniform(0.5, 1.5, n_names),
            "altman_z": rng.normal(3, 1, n_names), "beneish_m": rng.normal(-2.5, 0.5, n_names),
            "accruals": rng.normal(0, 0.05, n_names), "dilution_3y": rng.normal(0, 0.02, n_names),
            "interest_cover": rng.uniform(1, 20, n_names),
            "fwd_3m": ret, "fwd_6m": ret, "fwd_12m": ret, "fwd_24m": ret, "fwd_36m": ret}))
    return pd.concat(rows, ignore_index=True)


def test_ic_is_one_when_the_signal_perfectly_ranks_returns():
    p = make_panel(strength=1000.0)
    ic = bt.ic_by_date(p, "score", "fwd_3m")
    assert len(ic) == 24 and ic.min() > 0.99


def test_ic_is_near_zero_for_noise_and_flips_sign_with_direction():
    p = make_panel(strength=0.0, seed=3)
    ic = bt.ic_by_date(p, "score", "fwd_3m")
    assert abs(ic.mean()) < 0.1
    p2 = make_panel(strength=1.0, seed=3)
    assert bt.ic_by_date(p2, "gap", "fwd_3m", direction=-1).mean() == pytest.approx(
        bt.ic_by_date(p2, "score", "fwd_3m").mean())


def test_quarters_with_too_few_names_are_skipped():
    p = make_panel(n_names=10)
    assert bt.ic_by_date(p, "score", "fwd_3m").empty


def test_newey_west_matches_the_plain_t_without_autocorrelation_and_is_larger_se_with_it():
    rng = np.random.default_rng(1)
    x = pd.Series(rng.normal(0.1, 1.0, 400))
    m, t = bt.nw_mean_t(x, lags=0)
    plain = x.mean() / (x.std(ddof=0) / np.sqrt(len(x)))
    assert m == pytest.approx(x.mean()) and t == pytest.approx(plain)
    _, t3 = bt.nw_mean_t(x, lags=3)                              # white noise: lags barely matter
    assert t3 == pytest.approx(plain, rel=0.4)
    # strongly autocorrelated series: the corrected t must be much smaller than the naive one
    ar = pd.Series(np.cumsum(rng.normal(size=400)) * 0.0 + np.convolve(rng.normal(size=420), np.ones(20) / 20, "valid")[:400] + 0.05)
    _, t_nw = bt.nw_mean_t(ar, lags=20)
    naive = ar.mean() / (ar.std(ddof=0) / np.sqrt(len(ar)))
    assert abs(t_nw) < abs(naive)


def test_bootstrap_interval_contains_the_mean_and_shrinks_with_more_data():
    rng = np.random.default_rng(2)
    small, big = pd.Series(rng.normal(0.05, 0.1, 30)), pd.Series(rng.normal(0.05, 0.1, 300))
    lo_s, hi_s = bt.block_bootstrap_ci(small)
    lo_b, hi_b = bt.block_bootstrap_ci(big)
    assert lo_s < small.mean() < hi_s and (hi_b - lo_b) < (hi_s - lo_s)


def test_quintiles_order_returns_when_the_signal_works():
    q = bt.quintiles(make_panel(strength=2.0), "score", "fwd_12m")
    m = q[["Q1", "Q2", "Q3", "Q4", "Q5"]].mean()
    assert list(m) == sorted(m) and q["spread"].mean() > 0 and (q["spread"] > 0).mean() > 0.9


def test_quintile_direction_flips_the_best_group():
    p = make_panel(strength=2.0)
    q = bt.quintiles(p, "gap", "fwd_12m", direction=-1)         # gap = -score, so -gap is the working signal
    assert q["spread"].mean() > 0


def test_sector_neutral_ic_ignores_a_sector_wide_return_shift():
    p = make_panel(strength=0.0, seed=5)
    shift = p["sector"].map({"A": 0.5, "B": 0.0, "C": -0.5})
    p["score"] = p["score"] + 3 * shift                          # score is just a sector label
    p["fwd_12m"] = p["fwd_12m"] + shift                          # and returns carry the same sector shift
    raw = bt.ic_by_date(p, "score", "fwd_12m").mean()
    neutral = bt.sector_neutral_ic(p, "score", "fwd_12m").mean()
    assert raw > 0.1 and abs(neutral) < 0.06


def test_fama_macbeth_recovers_the_slope_and_drops_a_redundant_control():
    p = make_panel(strength=0.0, seed=7, n_dates=40)
    rng = np.random.default_rng(7)
    p["nopat_yield"] = p["score"] + rng.normal(0, 0.3, len(p))   # control is a noisy copy of the score
    p["fwd_12m"] = 2.0 * p["nopat_yield"] + rng.normal(0, 1, len(p))   # returns come from the control only
    fm = bt.fama_macbeth(p, "fwd_12m", ["score", "nopat_yield"], lags=3)
    assert fm.loc["nopat_yield", "t"] > 5 and fm.loc["nopat_yield", "mean"] > fm.loc["score", "mean"]
    alone = bt.fama_macbeth(p, "fwd_12m", ["score"], lags=3)
    assert alone.loc["score", "t"] > fm.loc["score", "t"]


def test_permutation_p_is_small_for_a_working_signal_and_large_for_noise():
    good = make_panel(strength=1.0, n_dates=12)
    obs = bt.ic_by_date(good, "score", "fwd_3m").mean()
    assert bt.permutation_p(good, "score", "fwd_3m", obs, n=100) < 0.05
    noise = make_panel(strength=0.0, n_dates=12, seed=9)
    obs = bt.ic_by_date(noise, "score", "fwd_3m").mean()
    assert bt.permutation_p(noise, "score", "fwd_3m", obs, n=100) > 0.05


def test_evaluate_reports_every_signal_horizon_and_sample():
    res = bt.evaluate(make_panel(strength=1.0, n_dates=30))
    for name in bt.BASE_SIGNALS:
        for h in bt.HORIZONS:
            for label in ("all", "development", "holdout"):
                assert (name, h, label) in res
    assert res[("score", "3m", "all")]["mean_ic"] > 0.2


def test_report_builds_from_a_panel_and_states_its_limits():
    p = make_panel(strength=0.5, n_dates=30)
    p["fit_grade"] = "B"
    noprior = p.assign(variant="noprior")
    text = bt.build_report(pd.concat([p, noprior], ignore_index=True), reading="Reading goes here.")
    assert "Reading goes here." in text and "Survivorship" in text and "Fama-MacBeth" in text
    assert "Quintile returns" in text and "Permutation" in text


def test_the_panel_builder_only_sees_filings_made_by_the_date():
    """The lookahead guard: a number filed after the date must not change the signals on that date."""
    import edgar
    from test_tier3 import synth
    f = synth()
    d1 = edgar.build_data(f, "2024-03-01", 100.0, beta=1.0, usd_rf=0.04)      # FY2023 10-K is out, Q1 10-Q is not
    d2 = edgar.build_data(f, "2024-05-04", 100.0, beta=1.0, usd_rf=0.04)      # the day before the 10-Q
    d3 = edgar.build_data(f, "2024-05-05", 100.0, beta=1.0, usd_rf=0.04)      # the filing day itself
    assert d1["base_rev"] == d2["base_rev"] != d3["base_rev"]
