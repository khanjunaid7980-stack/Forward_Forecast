"""
Balance-sheet and earnings-quality gates, computed from EDGAR filings as of a date.

A cheap-looking reverse DCF can still be a trap: the margin may be propped up by accruals,
the balance sheet may be one bad year from distress, or the share count may be quietly
inflating. These checks do not change the valuation. They sit beside it as flags, so a name
that looks undervalued AND trips two of them gets a harder look before you spend time on it.

Every score is a published, public formula. Thresholds are the authors' own, not tuned here.
Whether a flag actually helps is tested in backtest.py rather than assumed.

  Piotroski F-score   0-9 (Piotroski 2000). 8-9 strong, 0-3 weak.
  Altman Z''          non-manufacturer version (Altman 1995), no sales term so it travels across
                      industries. Below 1.1 is the distress zone, above 2.6 safe. The flag also
                      requires interest cover under 3 or an operating loss (see quality()).
  Beneish M-score     8 variable (Beneish 1999). Above -1.78 flags likely earnings manipulation.
  Sloan accruals      (net income - operating cash flow) / total assets. Above 10% flags low
                      earnings quality (Sloan 1996).
  Dilution            three-year change in diluted share count, annualised.
  Interest cover      TTM operating income / TTM interest expense.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import edgar

THRESH = dict(piotroski_weak=3, altman_distress=1.1, beneish=-1.78, accruals=0.10,
              dilution=0.03, cover=2.0)
FLAG_TEXT = {
    "WEAK_FUNDAMENTALS": "Piotroski F-score is 3 or below: profitability and balance sheet are deteriorating.",
    "DISTRESS": "Altman Z'' is in the distress zone (below 1.1) and interest cover is thin or operations are loss-making.",
    "EARNINGS_QUALITY": "Beneish M-score is above -1.78: the pattern resembles past earnings manipulators.",
    "HIGH_ACCRUALS": "Accruals exceed 10% of assets: reported profit is running ahead of cash.",
    "DILUTION": "Diluted share count is growing more than 3% a year.",
    "THIN_COVER": "Operating income covers interest less than twice.",
}


def _div(a, b):
    return a / b if (b is not None and np.isfinite(b) and b != 0 and np.isfinite(a)) else np.nan


def _pair(v: edgar.View, item: str, ends) -> tuple[float, float]:
    """Annual flow values for the two latest fiscal years (t, t-1)."""
    s = v.annual(item)
    return tuple(float(s.get(e, np.nan)) for e in ends)


def _inst(v: edgar.View, item: str, ends) -> tuple[float, float]:
    return tuple(v.instant(item, e, tol_days=14) for e in ends)


def _debt(v: edgar.View, end) -> float:
    d = v.instant("ltd_total", end, 14)
    return d if np.isfinite(d) else v.instant("ltd_nc", end, 14)


def piotroski(f: dict) -> tuple[float, int]:
    """Score and number of the nine tests that could be evaluated."""
    tests = []

    def add(cond):
        tests.append(np.nan if cond is None else float(cond))

    roa_t = _div(f["ni"][0], f["assets"][1])
    roa_p = _div(f["ni"][1], f["assets"][2]) if len(f["assets"]) > 2 else np.nan
    add(roa_t > 0 if np.isfinite(roa_t) else None)
    add(f["cfo"][0] > 0 if np.isfinite(f["cfo"][0]) else None)
    add(roa_t > roa_p if np.isfinite(roa_t) and np.isfinite(roa_p) else None)
    add(f["cfo"][0] > f["ni"][0] if np.isfinite(f["cfo"][0]) and np.isfinite(f["ni"][0]) else None)
    lev_t, lev_p = _div(f["debt"][0], f["assets"][0]), _div(f["debt"][1], f["assets"][1])
    add(lev_t <= lev_p if np.isfinite(lev_t) and np.isfinite(lev_p) else None)
    cr_t, cr_p = _div(f["ca"][0], f["cl"][0]), _div(f["ca"][1], f["cl"][1])
    add(cr_t > cr_p if np.isfinite(cr_t) and np.isfinite(cr_p) else None)
    sh_t, sh_p = f["sh"]
    add(sh_t <= sh_p * 1.01 if np.isfinite(sh_t) and np.isfinite(sh_p) else None)
    gm_t, gm_p = _div(f["gross"][0], f["rev"][0]), _div(f["gross"][1], f["rev"][1])
    add(gm_t > gm_p if np.isfinite(gm_t) and np.isfinite(gm_p) else None)
    at_t, at_p = _div(f["rev"][0], f["assets"][1]), _div(f["rev"][1], f["assets"][2]) if len(f["assets"]) > 2 else np.nan
    add(at_t > at_p if np.isfinite(at_t) and np.isfinite(at_p) else None)
    arr = np.array(tests, dtype=float)
    n = int(np.isfinite(arr).sum())
    return (float(np.nansum(arr)), n) if n >= 6 else (np.nan, n)


def altman_z2(f: dict) -> float:
    ta = f["assets"][0]
    if not (np.isfinite(ta) and ta > 0 and np.isfinite(f["liab"][0]) and f["liab"][0] > 0):
        return np.nan
    x1 = _div(f["ca"][0] - f["cl"][0], ta)
    x2 = _div(f["re"][0], ta)
    x3 = _div(f["ebit"][0], ta)
    x4 = _div(f["equity"][0], f["liab"][0])
    parts = [x1, x2, x3, x4]
    if not all(np.isfinite(p) for p in parts):
        return np.nan
    return float(6.56 * x1 + 3.26 * x2 + 6.72 * x3 + 1.05 * x4)


def beneish_m(f: dict) -> tuple[float, int]:
    """Eight-variable M-score. A missing index is set to its neutral value; fewer than 5 of 8 gives NaN."""
    rev_t, rev_p = f["rev"]
    idx = {}
    idx["DSRI"] = _div(_div(f["recv"][0], rev_t), _div(f["recv"][1], rev_p))
    gm_t, gm_p = _div(f["gross"][0], rev_t), _div(f["gross"][1], rev_p)
    idx["GMI"] = _div(gm_p, gm_t) if gm_t > 0 else np.nan
    aq = lambda i: 1 - _div(f["ca"][i] + f["ppe"][i], f["assets"][i])  # noqa: E731
    idx["AQI"] = _div(aq(0), aq(1))
    idx["SGI"] = _div(rev_t, rev_p)
    dep = lambda i: _div(abs(f["da"][i]), abs(f["da"][i]) + f["ppe"][i])  # noqa: E731
    idx["DEPI"] = _div(dep(1), dep(0))
    idx["SGAI"] = _div(_div(f["sga"][0], rev_t), _div(f["sga"][1], rev_p))
    lv = lambda i: _div(f["cl"][i] + (f["debt"][i] if np.isfinite(f["debt"][i]) else 0.0), f["assets"][i])  # noqa: E731
    idx["LVGI"] = _div(lv(0), lv(1))
    tata = _div(f["ni"][0] - f["cfo"][0], f["assets"][0])
    n = sum(np.isfinite(x) for x in idx.values()) + int(np.isfinite(tata))
    if n < 6:
        return np.nan, n
    g = lambda k: idx[k] if np.isfinite(idx[k]) else 1.0  # noqa: E731
    m = (-4.84 + 0.920 * g("DSRI") + 0.528 * g("GMI") + 0.404 * g("AQI") + 0.892 * g("SGI")
         + 0.115 * g("DEPI") - 0.172 * g("SGAI") + 4.679 * (tata if np.isfinite(tata) else 0.0)
         - 0.327 * g("LVGI"))
    return float(m), int(n)


def _inputs(v: edgar.View) -> dict | None:
    rev = v.annual("rev")
    if len(rev) < 2:
        return None
    ends = list(rev.index[-3:][::-1])            # t, t-1, t-2 (as available)
    e2 = ends[:2]
    if (v.asof - ends[0]).days > edgar.STALE_DAYS:
        return None
    f = dict(ends=ends)
    for k in ("rev", "ni", "cfo", "ebit", "gross", "sga", "da", "cogs"):
        f[k] = _pair(v, k, e2)
    # gross profit falls back on revenue less cost of revenue
    gp = list(f["gross"])
    for i in range(2):
        if not np.isfinite(gp[i]) and np.isfinite(f["cogs"][i]) and np.isfinite(f["rev"][i]):
            gp[i] = f["rev"][i] - f["cogs"][i]
    f["gross"] = tuple(gp)
    for k, item in (("ca", "cur_assets"), ("cl", "cur_liab"), ("recv", "recv"), ("ppe", "ppe"),
                    ("re", "re"), ("equity", "equity"), ("liab", "liab")):
        f[k] = _inst(v, item, e2)
    f["assets"] = _inst(v, "assets", ends)
    f["debt"] = tuple(_debt(v, e) for e in e2)
    sh = v.annual("dil")
    f["sh"] = tuple(float(sh.get(e, np.nan)) for e in e2)
    if not np.isfinite(f["liab"][0]) and np.isfinite(f["assets"][0]) and np.isfinite(f["equity"][0]):
        f["liab"] = (f["assets"][0] - f["equity"][0], f["liab"][1])
    return f


def quality(v: edgar.View) -> dict:
    """Quality scores and flags for one point-in-time view. NaN where the filings do not allow it."""
    out = dict(piotroski=np.nan, piotroski_n=0, altman_z=np.nan, beneish_m=np.nan, beneish_n=0,
               accruals=np.nan, dilution_3y=np.nan, sbc_pct_rev=np.nan, interest_cover=np.nan,
               q_flags=[], q_grade="N/A")
    f = _inputs(v)
    if f is not None:
        out["piotroski"], out["piotroski_n"] = piotroski(f)
        out["altman_z"] = altman_z2(f)
        out["beneish_m"], out["beneish_n"] = beneish_m(f)
        out["accruals"] = _div(f["ni"][0] - f["cfo"][0], f["assets"][0])
        sh = v.annual("dil")
        if len(sh) >= 4 and sh.iloc[-4] > 0 and sh.iloc[-1] > 0:
            out["dilution_3y"] = float((sh.iloc[-1] / sh.iloc[-4]) ** (1 / 3) - 1)
        sbc = v.annual("sbc")
        if len(sbc) and np.isfinite(f["rev"][0]) and f["rev"][0] > 0 and sbc.index[-1] == f["ends"][0]:
            out["sbc_pct_rev"] = float(sbc.iloc[-1] / f["rev"][0])
    ebit, _, _ = v.ttm("ebit")
    intr, _, _ = v.ttm("interest")
    if np.isfinite(ebit) and np.isfinite(intr) and intr > 0:
        out["interest_cover"] = float(ebit / intr)

    fl = []
    if np.isfinite(out["piotroski"]) and out["piotroski"] <= THRESH["piotroski_weak"]:
        fl.append("WEAK_FUNDAMENTALS")
    # Z'' leans on retained earnings and book equity, which buyback-heavy companies such as
    # AbbVie or McDonald's show as negative while being healthy. So the distress flag also needs
    # a weak interest cover or a loss at the operating line. This is a deliberate narrowing of
    # the published rule; backtest.py reports how it performs.
    weak_cover = (np.isfinite(out["interest_cover"]) and out["interest_cover"] < 3.0) or \
                 (np.isfinite(f["ebit"][0]) if f is not None else False) and f["ebit"][0] < 0
    if np.isfinite(out["altman_z"]) and out["altman_z"] < THRESH["altman_distress"] and weak_cover:
        fl.append("DISTRESS")
    if np.isfinite(out["beneish_m"]) and out["beneish_m"] > THRESH["beneish"]:
        fl.append("EARNINGS_QUALITY")
    if np.isfinite(out["accruals"]) and out["accruals"] > THRESH["accruals"]:
        fl.append("HIGH_ACCRUALS")
    if np.isfinite(out["dilution_3y"]) and out["dilution_3y"] > THRESH["dilution"]:
        fl.append("DILUTION")
    if np.isfinite(out["interest_cover"]) and out["interest_cover"] < THRESH["cover"]:
        fl.append("THIN_COVER")
    out["q_flags"] = fl
    have = any(np.isfinite(out[k]) for k in ("piotroski", "altman_z", "beneish_m", "accruals"))
    out["q_grade"] = "N/A" if not have else ("RED" if ("DISTRESS" in fl or len(fl) >= 2) else
                                             ("CAUTION" if fl else "OK"))
    return out
