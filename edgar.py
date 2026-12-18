"""
SEC EDGAR fundamentals, point in time.

Why this exists
- Yahoo's statements are not dated: you cannot ask what was known on 2016-03-31, which makes
  an honest backtest impossible. EDGAR "companyfacts" records every number with the date it
  was filed, so the same function can rebuild what an investor could see on any past day.
- It also makes the screener independent of Yahoo's `info` endpoint for US names, and gives
  the quality gates in quality.py a clean, long history.

How it works
- `fetch_facts(cik)` downloads one company's companyfacts JSON, keeps only the tags this
  project uses, and caches a compact CSV under data/edgar/ (git-ignored).
- `Facts.view(asof)` keeps rows filed on or before `asof` and the latest filing per period.
- `build_data(...)` turns a view into the same `data` dict that engine.compute_model reads.

Conventions
- TTM = latest fiscal year + current year-to-date - prior-year year-to-date (flows only).
- Balance sheet values come from the latest balance sheet date that was filed by `asof`.
- Several XBRL tags can carry one concept (revenue has seven). Tags are ranked by how recent
  their latest period is, so a company that switched tags in 2018 still gets one clean series.
- Shares are the latest diluted weighted average; EDGAR reports them as filed, so a split
  after that date is applied through `split_factor` (see build_data).
- Nothing here needs an API key. The SEC asks for at most 10 requests per second.
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

import engine
import priors

FACTS_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json"
UA = "research-script/1.0"
CACHE = Path(__file__).parent / "data" / "edgar"
STALE_DAYS = 480            # a fiscal year older than this at `asof` means the company stopped filing
RECAST_TOL = 0.08           # prior-year comparative restated by more than this: FY and YTD are on different bases

# item -> candidate us-gaap tags, most preferred first
FLOW = {
    "rev": ["Revenues", "RevenueFromContractWithCustomerIncludingAssessedTax",
            "RevenueFromContractWithCustomerExcludingAssessedTax", "SalesRevenueNet",
            "SalesRevenueGoodsNet", "SalesRevenueServicesNet", "RegulatedAndUnregulatedOperatingRevenue",
            "SalesAndOtherOperatingRevenueIncludingSalesBasedTaxes", "OilAndGasRevenue",
            "RealEstateRevenueNet", "OperatingLeasesIncomeStatementLeaseRevenue", "ElectricUtilityRevenue"],
    "ebit": ["OperatingIncomeLoss"],
    "pretax": ["IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest",
               "IncomeLossFromContinuingOperationsBeforeIncomeTaxesMinorityInterestAndIncomeLossFromEquityMethodInvestments"],
    "tax": ["IncomeTaxExpenseBenefit"],
    "interest": ["InterestExpense", "InterestExpenseDebt", "InterestAndDebtExpense", "InterestExpenseNonoperating"],
    "ni": ["NetIncomeLoss", "ProfitLoss"],
    "cfo": ["NetCashProvidedByUsedInOperatingActivities",
            "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations"],
    "capex": ["PaymentsToAcquirePropertyPlantAndEquipment", "PaymentsToAcquireProductiveAssets",
              "PaymentsForCapitalImprovements"],
    "da": ["DepreciationDepletionAndAmortization", "DepreciationAndAmortization",
           "DepreciationAmortizationAndAccretionNet", "DepreciationAmortizationAndOther", "Depreciation"],
    "nwc": ["IncreaseDecreaseInOperatingCapital"],
    "d_ar": ["IncreaseDecreaseInAccountsReceivable"],
    "d_inv": ["IncreaseDecreaseInInventories"],
    "d_ap": ["IncreaseDecreaseInAccountsPayable"],
    "acq": ["PaymentsToAcquireBusinessesNetOfCashAcquired"],
    "sbc": ["ShareBasedCompensation"],
    "cogs": ["CostOfRevenue", "CostOfGoodsAndServicesSold", "CostOfGoodsSold", "CostOfServices"],
    "gross": ["GrossProfit"],
    "sga": ["SellingGeneralAndAdministrativeExpense"],
    "buyback": ["PaymentsForRepurchaseOfCommonStock"],
    "dil": ["WeightedAverageNumberOfDilutedSharesOutstanding", "WeightedAverageNumberOfSharesOutstandingBasic"],
    "eps": ["EarningsPerShareDiluted", "EarningsPerShareBasic"],
}
INSTANT = {
    "assets": ["Assets"],
    "cur_assets": ["AssetsCurrent"],
    "cur_liab": ["LiabilitiesCurrent"],
    "liab": ["Liabilities"],
    "equity": ["StockholdersEquity", "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"],
    "re": ["RetainedEarningsAccumulatedDeficit"],
    "cash_sti": ["CashCashEquivalentsAndShortTermInvestments"],
    "cash_only": ["CashAndCashEquivalentsAtCarryingValue",
                  "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents"],
    "sti": ["ShortTermInvestments", "MarketableSecuritiesCurrent", "AvailableForSaleSecuritiesDebtSecuritiesCurrent",
            "AvailableForSaleSecuritiesCurrent", "DebtSecuritiesAvailableForSaleExcludingAccruedInterestCurrent"],
    "ltd_total": ["LongTermDebt"],
    "ltd_nc": ["LongTermDebtNoncurrent", "LongTermDebtAndCapitalLeaseObligations"],
    "debt_cur": ["DebtCurrent"],
    "ltd_cur": ["LongTermDebtCurrent"],
    "stb": ["ShortTermBorrowings"],
    "cp": ["CommercialPaper"],
    "oplease": ["OperatingLeaseLiability"],
    "oplease_c": ["OperatingLeaseLiabilityCurrent"],
    "oplease_nc": ["OperatingLeaseLiabilityNoncurrent"],
    "finlease": ["FinanceLeaseLiability"],
    "finlease_c": ["FinanceLeaseLiabilityCurrent"],
    "finlease_nc": ["FinanceLeaseLiabilityNoncurrent"],
    "minority": ["MinorityInterest"],
    "preferred": ["PreferredStockValue"],
    "recv": ["AccountsReceivableNetCurrent", "ReceivablesNetCurrent"],
    "ppe": ["PropertyPlantAndEquipmentNet"],
}
_TAG_INFO = {}
for _kind, _map in (("flow", FLOW), ("instant", INSTANT)):
    for _item, _tags in _map.items():
        for _i, _t in enumerate(_tags):
            _TAG_INFO.setdefault(_t, []).append((_item, _i, _kind))

GICS_TO_YAHOO = {
    "Information Technology": "Technology", "Health Care": "Healthcare",
    "Financials": "Financial Services", "Consumer Discretionary": "Consumer Cyclical",
    "Consumer Staples": "Consumer Defensive", "Communication Services": "Communication Services",
    "Industrials": "Industrials", "Materials": "Basic Materials", "Energy": "Energy",
    "Utilities": "Utilities", "Real Estate": "Real Estate",
}
COLUMNS = ["item", "prio", "tag", "start", "end", "val", "filed", "form"]


# ── download and compaction ───────────────────────────────────────────────────

def _http_get(url: str, tries: int = 4) -> bytes:
    import requests
    last = None
    for attempt in range(tries):
        try:
            r = requests.get(url, timeout=60, headers={"User-Agent": UA, "Accept-Encoding": "gzip"})
            if r.status_code == 404:
                raise FileNotFoundError(url)
            r.raise_for_status()
            return r.content
        except FileNotFoundError:
            raise
        except Exception as ex:      # noqa: BLE001 - network layer; retry then fall back to curl
            last = ex
            if shutil.which("curl"):
                out = subprocess.run(["curl", "-sSf", "--compressed", "-m", "90", "-A", UA, url],
                                     capture_output=True, timeout=100)
                if out.returncode == 0 and out.stdout:
                    return out.stdout
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"SEC request failed: {last}")


def compact(js: dict) -> pd.DataFrame:
    """Keep only the tags this project reads, in one long table."""
    rows = []
    gaap = js.get("facts", {}).get("us-gaap", {})
    for tag, body in gaap.items():
        info = _TAG_INFO.get(tag)
        if not info:
            continue
        units = body.get("units", {})
        unit = next((u for u in ("USD", "shares", "USD/shares") if u in units), None)
        if unit is None:
            continue
        for rec in units[unit]:
            if "val" not in rec or "end" not in rec or "filed" not in rec:
                continue
            for item, prio, kind in info:
                if kind == "instant" and rec.get("start"):
                    continue
                if kind == "flow" and not rec.get("start"):
                    continue
                rows.append((item, prio, tag, rec.get("start"), rec["end"], rec["val"], rec["filed"],
                             rec.get("form", "")))
    df = pd.DataFrame(rows, columns=COLUMNS)
    for c in ("start", "end", "filed"):
        df[c] = pd.to_datetime(df[c])
    return df


PREDECESSOR = {2115436: 34088}      # Exxon Mobil's new holding company continues the old registrant's history


def fetch_facts(cik: int, refresh_days: float = 3.0, cache: Path | None = None) -> "Facts":
    """Company facts for one CIK, from the local cache when fresh, else from the SEC."""
    old = PREDECESSOR.get(int(cik))
    if old:
        new, prev = _fetch_one(int(cik), refresh_days, cache), _fetch_one(old, refresh_days, cache)
        return Facts(pd.concat([prev.df, new.df], ignore_index=True), cik=int(cik), name=new.name or prev.name)
    return _fetch_one(int(cik), refresh_days, cache)


def _fetch_one(cik: int, refresh_days: float, cache: Path | None) -> "Facts":
    cache = cache or CACHE
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / f"{int(cik)}.csv.gz"
    if path.exists() and (time.time() - path.stat().st_mtime) < refresh_days * 86400:
        return Facts.from_csv(path)
    js = json.loads(_http_get(FACTS_URL.format(cik=int(cik))))
    df = compact(js)
    df.to_csv(path, index=False, compression="gzip")
    return Facts(df, cik=int(cik), name=js.get("entityName", ""))


# ── point-in-time views ───────────────────────────────────────────────────────

DAY = 86_400 * 10**9          # nanoseconds
_NAT = np.iinfo("int64").min  # how pandas stores NaT as an integer
_EMPTY = dict(start=np.array([], dtype="int64"), end=np.array([], dtype="int64"),
              val=np.array([], dtype=float), dur=np.array([], dtype=float))


def _ns(col: pd.Series) -> np.ndarray:
    """Dates as int64 nanoseconds. pandas 3 may hold microseconds, so convert explicitly."""
    return col.astype("datetime64[ns]").astype("int64").to_numpy()


class Facts:
    """One company's compact facts, indexed for fast point-in-time queries."""

    def __init__(self, df: pd.DataFrame, cik: int | None = None, name: str = ""):
        self.df, self.cik, self.name = df, cik, name
        self._rec: dict[str, dict] = {}
        for item, g in df.groupby("item"):
            g = g.sort_values("filed", kind="stable")
            self._rec[item] = dict(
                tag=g["tag"].tolist(), prio=g["prio"].tolist(),
                start=_ns(g["start"]).tolist(), end=_ns(g["end"]).tolist(),
                val=g["val"].astype(float).tolist(), filed=_ns(g["filed"]))

    @classmethod
    def from_csv(cls, path: Path) -> "Facts":
        df = pd.read_csv(path, parse_dates=["start", "end", "filed"])
        return cls(df, cik=int(Path(path).name.split(".")[0]))

    def view(self, asof=None) -> "View":
        asof = pd.Timestamp(asof) if asof is not None else pd.Timestamp.today().normalize()
        return View(self, asof)


class View:
    """What was public on `asof`."""

    def __init__(self, facts: Facts, asof: pd.Timestamp):
        self.facts, self.asof = facts, asof
        self._ns = int(asof.value) + DAY - 1          # a filing on `asof` itself counts
        self._cache: dict[str, dict] = {}

    def periods(self, item: str) -> dict:
        """One value per period for `item`, oldest first, as arrays (ns timestamps).

        The latest filing wins for each (tag, period). Across tags, the tag whose data runs
        furthest forward is preferred and older tags only fill earlier periods, so a company
        that switched revenue tags in 2018 still gets one series.
        """
        if item in self._cache:
            return self._cache[item]
        out = self._raw_periods(item)
        if item == "ebit":
            out = self._ebit_fallback(out)
        self._cache[item] = out
        return out

    def _raw_periods(self, item: str) -> dict:
        a = self.facts._rec.get(item)
        if a is None:
            return _EMPTY
        n = int(np.searchsorted(a["filed"], self._ns, side="right"))
        tag, prio, start, end, val = a["tag"], a["prio"], a["start"], a["end"], a["val"]
        latest: dict = {}
        for i in range(n):                      # rows are in filing order: later overrides earlier
            latest[(tag[i], start[i], end[i])] = i
        if not latest:
            return _EMPTY
        idx = list(latest.values())
        reach: dict = {}
        for i in idx:
            t = tag[i]
            if t not in reach or end[i] > reach[t][0]:
                reach[t] = (end[i], prio[i])
        order = {t: k for k, t in enumerate(sorted(reach, key=lambda t: (-reach[t][0], reach[t][1])))}
        best: dict = {}
        for i in sorted(idx, key=lambda i: (order[tag[i]], end[i])):
            best.setdefault((start[i], end[i]), i)
        sel = sorted(best.values(), key=lambda i: end[i])
        st = np.array([start[i] for i in sel], dtype="int64")
        en = np.array([end[i] for i in sel], dtype="int64")
        dur = np.where(st == _NAT, np.nan, (en - st) / DAY)
        return dict(start=st, end=en, val=np.array([val[i] for i in sel], dtype=float), dur=dur)

    def _ebit_fallback(self, own: dict) -> dict:
        """Many large filers (JNJ, MRK, IBM, Nike, utilities) never tag an operating income line.
        For the periods where it is missing, approximate EBIT as pretax income plus interest
        expense. That keeps non-operating income inside EBIT, so it is flagged by the caller."""
        pre = self.periods("pretax")
        if not len(pre["val"]):
            return own
        have = set(zip(own["start"].tolist(), own["end"].tolist()))
        intr = self.periods("interest")
        ints = {(s_, e_): v_ for s_, e_, v_ in zip(intr["start"].tolist(), intr["end"].tolist(), intr["val"])}
        add = [(s_, e_, v_ + abs(ints.get((s_, e_), 0.0))) for s_, e_, v_ in
               zip(pre["start"].tolist(), pre["end"].tolist(), pre["val"]) if (s_, e_) not in have]
        if not add:
            return own
        st = np.concatenate([own["start"], np.array([a[0] for a in add], dtype="int64")])
        en = np.concatenate([own["end"], np.array([a[1] for a in add], dtype="int64")])
        vl = np.concatenate([own["val"], np.array([a[2] for a in add], dtype=float)])
        o = np.argsort(en, kind="stable")
        st, en, vl = st[o], en[o], vl[o]
        return dict(start=st, end=en, val=vl, dur=np.where(st == _NAT, np.nan, (en - st) / DAY))

    def ebit_is_approx(self) -> bool:
        """True when the latest fiscal year's operating income is the pretax-plus-interest stand-in."""
        ann = self.annual("ebit")
        if not len(ann):
            return False
        own = self.facts._rec.get("ebit")
        if own is None:
            return True
        n = int(np.searchsorted(own["filed"], self._ns, side="right"))
        last_end = ann.index[-1].value
        return not any(own["end"][i] == last_end for i in range(n))

    # flows ------------------------------------------------------------------
    def annual(self, item: str) -> pd.Series:
        p = self.periods(item)
        m = (p["dur"] >= 340) & (p["dur"] <= 395)
        s = pd.Series(p["val"][m], index=pd.to_datetime(p["end"][m]), dtype=float)
        return s[~s.index.duplicated(keep="last")]

    def ttm(self, item: str) -> tuple[float, pd.Timestamp | None, str]:
        """(value, period end, basis). Basis is 'TTM', or 'FY' when the quarters could not be added."""
        p = self.periods(item)
        if not len(p["val"]):
            return np.nan, None, ""
        ann = np.flatnonzero((p["dur"] >= 340) & (p["dur"] <= 395))
        if not len(ann):
            return np.nan, None, ""
        k = ann[-1]
        fy_end, fy_val = p["end"][k], p["val"][k]
        fy_ts = pd.Timestamp(fy_end)
        if (self.asof - fy_ts).days > STALE_DAYS:
            return np.nan, None, ""
        ytd = np.flatnonzero((p["end"] > fy_end + 20 * DAY) & (p["dur"] >= 60) & (p["dur"] <= 290)
                             & (np.abs(p["start"] - fy_end) <= 12 * DAY))
        if len(ytd):
            c = ytd[-1]
            prior = np.flatnonzero((np.abs(p["start"] - (p["start"][c] - 365 * DAY)) <= 14 * DAY)
                                   & (np.abs(p["end"] - (p["end"][c] - 365 * DAY)) <= 14 * DAY))
            if len(prior):
                if self._recast(item, p, k, prior[-1]):
                    return np.nan, None, "RECAST"
                return float(fy_val + p["val"][c] - p["val"][prior[-1]]), pd.Timestamp(p["end"][c]), "TTM"
        # No year-to-date row at all: the fiscal year is the TTM while no 10-Q is due yet.
        # Otherwise a 10-Q exists but the prior-year comparison is missing: a genuine fallback.
        late = (self.asof - fy_ts).days > 130 or len(ytd) > 0
        return float(fy_val), fy_ts, ("FY" if late else "TTM")

    def _recast(self, item: str, p: dict, k: int, j: int) -> bool:
        """True when the prior-year year-to-date figure was restated after the annual report that the
        TTM starts from. Then FY + YTD - prior YTD adds two bases (a spin-off or a segment moved to
        discontinued operations): Honeywell's 2026 filings are the live example. Same tag, as filed
        with the annual report versus as filed now."""
        a = self.facts._rec.get(item)
        if a is None:
            return False
        n = int(np.searchsorted(a["filed"], self._ns, side="right"))
        filed = np.asarray(a["filed"][:n])
        st, en = np.asarray(a["start"][:n], dtype="int64"), np.asarray(a["end"][:n], dtype="int64")
        tag, val = np.asarray(a["tag"][:n], dtype=object), np.asarray(a["val"][:n], dtype=float)
        fy = (st == p["start"][k]) & (en == p["end"][k])
        if not fy.any():
            return False
        fy_filed = filed[fy].min()
        same = (st == p["start"][j]) & (en == p["end"][j])
        later = same & (filed > fy_filed)
        if not later.any():
            return False
        then = np.flatnonzero(same & (filed <= fy_filed) & np.isin(tag, list(set(tag[later]))))
        if not len(then):
            return False
        before, now = float(val[then[-1]]), float(p["val"][j])
        return before != 0 and abs(now / before - 1.0) > RECAST_TOL

    # instants ---------------------------------------------------------------
    def instant(self, item: str, end=None, tol_days: int = 10) -> float:
        p = self.periods(item)
        if not len(p["val"]):
            return np.nan
        if end is None:
            return float(p["val"][-1])
        near = np.flatnonzero(np.abs(p["end"] - pd.Timestamp(end).value) <= tol_days * DAY)
        return float(p["val"][near[-1]]) if len(near) else np.nan

    def balance_end(self) -> pd.Timestamp | None:
        for item in ("assets", "cash_only", "cash_sti"):
            p = self.periods(item)
            if len(p["end"]):
                return pd.Timestamp(p["end"][-1])
        return None

    def shares(self) -> tuple[float, pd.Timestamp | None]:
        """Latest diluted weighted-average share count: the latest period, shortest duration."""
        p = self.periods("dil")
        if not len(p["val"]):
            return np.nan, None
        last = p["end"].max()
        idx = np.flatnonzero(p["end"] == last)
        k = idx[np.argmin(p["dur"][idx])]
        return self._scaled(float(p["val"][k]), int(p["start"][k]), int(p["end"][k])), pd.Timestamp(p["end"][k])

    def _scaled(self, shares: float, start: int, end: int) -> float:
        """Some filers (McDonald's) tag share counts in millions. Net income / diluted EPS for the
        same period recovers the true count; if it differs by a power of ten, rescale."""
        ni, eps = self.periods("ni"), self.periods("eps")
        a = np.flatnonzero((ni["start"] == start) & (ni["end"] == end))
        b = np.flatnonzero((eps["start"] == start) & (eps["end"] == end))
        if not len(a) or not len(b) or eps["val"][b[-1]] == 0 or ni["val"][a[-1]] == 0:
            return shares
        implied = ni["val"][a[-1]] / eps["val"][b[-1]]
        if not np.isfinite(implied) or implied <= 0 or shares <= 0:
            return shares
        k = 10.0 ** round(np.log10(implied / shares))
        if k != 1.0 and 0.7 < shares * k / implied < 1.43:
            return shares * k
        return shares


# ── balance sheet aggregates ──────────────────────────────────────────────────

def _val(x, default=0.0) -> float:
    return default if x is None or not np.isfinite(x) else float(x)


def balance_items(v: View, end) -> dict:
    """Debt, leases, cash and other claims at balance date `end`. Missing optional items are 0."""
    g = lambda k: v.instant(k, end)  # noqa: E731
    ltd_total = g("ltd_total")
    if np.isfinite(ltd_total):
        debt = ltd_total + _val(g("stb")) + _val(g("cp"))
    else:
        short = g("debt_cur")
        if not np.isfinite(short):
            short = _val(g("ltd_cur")) + _val(g("stb")) + _val(g("cp"))
        debt = _val(g("ltd_nc")) + short

    fin = g("finlease")
    if not np.isfinite(fin):
        fin = _val(g("finlease_c")) + _val(g("finlease_nc"))
    op = g("oplease")
    if not np.isfinite(op):
        op = _val(g("oplease_c")) + _val(g("oplease_nc"))

    cash = g("cash_sti")
    if not np.isfinite(cash):
        cash = _val(g("cash_only")) + _val(g("sti"))
    return dict(debt=debt + _val(fin), leases=op, cash=cash,
                minority=_val(g("minority")), preferred=_val(g("preferred")))


# ── the data dict ─────────────────────────────────────────────────────────────

def _annual_frames(v: View, years: int = 5) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Last `years` fiscal years in the layout engine's helpers expect (rows = items)."""
    rev, ebit = v.annual("rev"), v.annual("ebit")
    inc = pd.DataFrame({"Total Revenue": rev, "Operating Income": ebit}).sort_index().tail(years).T

    capex, da, acq = v.annual("capex"), v.annual("da"), v.annual("acq")
    nwc = v.annual("nwc")
    if nwc.empty:   # fall back on the three biggest components when the total is not tagged
        parts = [v.annual(k) for k in ("d_ar", "d_inv")] + [-v.annual("d_ap")]
        parts = [p for p in parts if not p.empty]
        nwc = pd.concat(parts, axis=1).fillna(0.0).sum(axis=1) if parts else pd.Series(dtype=float)
    # engine uses cash-flow signs: outflows negative
    cf = pd.DataFrame({
        "Capital Expenditure": -capex.abs(),
        "Depreciation And Amortization": da.abs(),
        "Change In Working Capital": -nwc,
        "Net Business Purchase And Sale": -acq.abs(),
    }).sort_index().tail(years + 1).T
    return inc, cf


def build_data(facts: Facts, asof, price: float, *, ticker: str = "", company: str = "",
               sector: str = "N/A", industry: str = "N/A", beta: float | None = None,
               usd_rf: float | None = None, erp: float | None = None, split_factor: float = 1.0,
               mkt_cap: float | None = None, use_priors: bool = True) -> dict:
    """The `data` dict engine.compute_model reads, as an investor could have built it on `asof`.

    price         Yahoo's (split-adjusted) close on `asof`, or today's price when live.
    split_factor  product of stock-split ratios after the share count's period end, so the
                  as-filed share count is put on the same basis as `price`.
    mkt_cap       overrides price x shares when the caller knows it better.
    """
    asof = pd.Timestamp(asof)
    v = facts.view(asof)
    warn: list[str] = []

    rev, rev_end, basis = v.ttm("rev")
    ebit, ebit_end, ebit_basis = v.ttm("ebit")
    if "RECAST" in (basis, ebit_basis):
        raise ValueError(f"Prior-year figures for {ticker or facts.cik} were restated after the last annual report "
                         "(a spin-off or discontinued operations), so a trailing-twelve-month figure would mix two bases.")
    if not (np.isfinite(rev) and rev > 0):
        raise ValueError(f"No revenue filed on EDGAR before {asof:%Y-%m-%d} for {ticker or facts.cik}.")
    if not np.isfinite(ebit):
        raise ValueError(f"No operating income filed on EDGAR before {asof:%Y-%m-%d} for {ticker or facts.cik}.")
    force_fy = False
    if ebit_end is not None and abs((ebit_end - rev_end).days) > 10:
        # The quarters could not be added for one of them: fall back on the fiscal year for both.
        ra, ea = v.annual("rev"), v.annual("ebit")
        common = ra.index.intersection(ea.index)
        if not len(common) or (v.asof - common[-1]).days > STALE_DAYS:
            raise ValueError("Revenue and operating income cover different periods.")
        rev, ebit, rev_end, basis, force_fy = float(ra[common[-1]]), float(ea[common[-1]]), common[-1], "FY", True
        warn.append("Revenue and operating income quarters did not line up; used the last fiscal year.")
    if v.ebit_is_approx():
        warn.append("Operating income is not tagged by this filer; approximated as pretax income plus interest expense.")
    if basis == "FY" and not force_fy:
        warn.append("Quarterly data incomplete; using the last fiscal year instead of TTM.")

    def aligned(item):
        if force_fy:
            a = v.annual(item)
            return float(a[rev_end]) if rev_end in a.index else np.nan
        val, end, _b = v.ttm(item)
        return val if (end is not None and abs((end - rev_end).days) <= 10) else np.nan

    pretax, tax, interest = aligned("pretax"), aligned("tax"), aligned("interest")
    tax_rate = float(np.clip(tax / pretax, 0.05, 0.40)) if (pretax > 0 and tax > 0) else engine.DEFAULT_TAX

    bal_end = v.balance_end()
    if bal_end is None:
        raise ValueError(f"No balance sheet filed on EDGAR before {asof:%Y-%m-%d} for {ticker or facts.cik}.")
    bal = balance_items(v, bal_end)
    if not np.isfinite(bal["cash"]):
        warn.append("Cash not found on EDGAR; treated as zero.")
        bal["cash"] = 0.0

    sh, sh_end = v.shares()
    if mkt_cap is None:
        if not np.isfinite(sh):
            raise ValueError("No share count on EDGAR and no market cap given.")
        mkt_cap = price * sh * split_factor
    shares = mkt_cap / price

    net_claims = bal["debt"] + bal["minority"] + bal["preferred"] - bal["cash"]
    ev = mkt_cap + net_claims

    inc_a, cf_a = _annual_frames(v)
    s2c, s2c_src = engine._compute_s2c(inc_a, cf_a)
    g1, g_long, long_years = engine._historical_growth(inc_a)
    margin_norm, margin_norm_years = engine._normalised_margin(inc_a)

    # rates: rf and ERP as of the date, US dollars
    if usd_rf is None:
        usd_rf = engine.DEFAULT_RF
        rf_src = "default"
    else:
        rf_src = None
    rates = priors.rate_inputs("USD", "United States", usd_rf, today=asof)
    if erp is None and asof.normalize() < pd.Timestamp.today().normalize() - pd.Timedelta(days=45):
        e = priors.erp_at(asof)
        erp = e if np.isfinite(e) else None
    erp_val = erp if erp is not None else rates["erp"]
    ind = priors.industry_prior(industry, sector) if use_priors else {}
    if beta is None or not np.isfinite(beta):
        beta = 1.0
        warn.append("No price history for beta; assumed 1.0.")
    kd_pre = float(np.clip(interest / bal["debt"], 0.02, 0.12)) if (np.isfinite(interest) and bal["debt"] > 0) else np.nan

    gross, cogs = aligned("gross"), aligned("cogs")
    gm = gross / rev if np.isfinite(gross) else ((rev - cogs) / rev if np.isfinite(cogs) else np.nan)
    ni, cfo, capex, da = aligned("ni"), aligned("cfo"), aligned("capex"), aligned("da")
    buyback = aligned("buyback")
    fcf = cfo - abs(capex) if (np.isfinite(cfo) and np.isfinite(capex)) else np.nan
    ebitda = ebit + abs(da) if np.isfinite(da) else np.nan

    return dict(
        ticker=ticker, company=company or facts.name, sector=sector, industry=industry,
        currency="USD", fin_currency="USD", fx=1.0,
        price=price, shares=shares, mkt_cap=mkt_cap, ev=ev,
        debt=bal["debt"], leases=bal["leases"], minority=bal["minority"], preferred=bal["preferred"],
        cash=bal["cash"], net_claims=net_claims,
        basis=(f"TTM to {rev_end:%b %Y}" if basis == "TTM" else f"FY to {rev_end:%b %Y}") + " (EDGAR)",
        base_rev=rev, base_ebit=ebit, op_margin=ebit / rev, tax_rate=tax_rate,
        margin_norm=margin_norm, margin_norm_years=margin_norm_years, gross_margin=gm,
        beta=beta, rf=usd_rf, rf_src=rf_src or "default", kd_pre=kd_pre, s2c=s2c, s2c_src=s2c_src,
        country="United States", erp_prior=erp_val, erp_src="Damodaran implied ERP" if np.isfinite(erp_val) else "",
        prior_flags=list(rates["flags"]),
        prior_industry=ind.get("industry", ""), beta_unlev_prior=ind.get("beta_unlevered", np.nan),
        s2c_prior=ind.get("s2c", np.nan), margin_prior=ind.get("op_margin", np.nan),
        pe_fwd=np.nan, pe_trail=mkt_cap / ni if (np.isfinite(ni) and ni > 0) else np.nan,
        ev_ebitda=ev / ebitda if (np.isfinite(ebitda) and ebitda > 0) else np.nan,
        fcf=fcf, fcf_yield=fcf / mkt_cap if np.isfinite(fcf) else np.nan,
        buyback_yield=abs(buyback) / mkt_cap if np.isfinite(buyback) else np.nan,
        rev_growth_q=np.nan, analyst_tgt=np.nan, analyst_lo=np.nan, analyst_hi=np.nan, analyst_n=None,
        g1=g1, g_long=g_long, long_years=long_years, g_est=np.nan,
        warnings=warn, source="edgar", asof=str(asof.date()),
    )


# ── live US path ──────────────────────────────────────────────────────────────

@lru_cache(maxsize=1)
def _gics() -> pd.DataFrame:
    path = Path(__file__).parent / "data" / "universe" / "sp500.csv"
    if not path.exists():
        return pd.DataFrame(columns=["CIK"]).set_index("CIK")
    return pd.read_csv(path).drop_duplicates("CIK").set_index("CIK")


def cik_of(ticker: str) -> int | None:
    """SEC identifier for an S&P 500 ticker (Yahoo style, so BRK-B), else None."""
    g = _gics_by_symbol()
    return g.get(str(ticker).upper().replace(".", "-"))


@lru_cache(maxsize=1)
def _gics_by_symbol() -> dict:
    path = Path(__file__).parent / "data" / "universe" / "sp500.csv"
    if not path.exists():
        return {}
    sp = pd.read_csv(path)
    return {str(a).replace(".", "-").upper(): int(b) for a, b in sp[["Symbol", "CIK"]].values}


def gics_meta(cik: int) -> tuple[str, str]:
    """(Yahoo-style sector, GICS sub-industry) for an S&P 500 member, else ('N/A', 'N/A')."""
    g = _gics()
    if int(cik) not in g.index:
        return "N/A", "N/A"
    row = g.loc[int(cik)]
    return GICS_TO_YAHOO.get(row["GICS Sector"], "N/A"), str(row["GICS Sub-Industry"])


FINANCIAL_SUB = (r"bank|insurance|reinsurance|mortgage|capital markets|investment banking|brokerage|asset management|"
                 r"custody|thrifts|consumer finance|diversified financial|multi-sector holdings")


def is_financial(cik: int) -> bool:
    """Banks, insurers, brokers and asset managers: debt is raw material, so the FCFF model does not apply.
    Payment networks and exchanges are in GICS Financials but are ordinary operating companies."""
    g = _gics()
    if int(cik) not in g.index:
        return False
    row = g.loc[int(cik)]
    return row["GICS Sector"] == "Financials" and bool(re.search(FINANCIAL_SUB, str(row["GICS Sub-Industry"]).lower()))


def _gics_sector(cik: int) -> str:
    g = _gics()
    return str(g.loc[int(cik), "GICS Sector"]) if int(cik) in g.index else ""


def fetch_us(ticker: str, cik: int, *, facts: "Facts | None" = None) -> dict:
    """Live `data` dict for a US company from EDGAR fundamentals plus Yahoo's price endpoint.

    Works while Yahoo's `info` endpoint is blocked, because it only needs price history.
    Analyst growth and forward P/E are not available this way, so `g_est` is NaN.
    """
    import pricedata
    if is_financial(cik):
        raise engine.FinancialCompanyError(f"{ticker} is a bank, insurer or broker: use the P/B vs ROE lens.")
    facts = facts or fetch_facts(cik)
    px = pricedata.live_inputs(ticker)
    v = facts.view(px["asof"])
    _sh, sh_end = v.shares()
    sf = pricedata.split_factor(px["splits"], sh_end) if sh_end is not None else 1.0
    rf, rf_src = engine._risk_free()
    sector, industry = gics_meta(cik)
    d = build_data(facts, px["asof"], px["price"], ticker=ticker, sector=sector, industry=industry,
                   beta=px["beta"], usd_rf=rf, split_factor=sf)
    d["rev_usd"] = d["base_rev"]
    d["gics_sector"] = _gics_sector(cik)
    if rf_src:
        d["rf_src"] = rf_src
    import quality
    d["quality"] = quality.quality(v)
    return d


def fetch_financial_us(ticker: str, cik: int, *, facts: "Facts | None" = None) -> dict:
    """Inputs for the P/B vs ROE lens (financials.compute_financial) from SEC filings and Yahoo prices."""
    import pricedata
    facts = facts or fetch_facts(cik)
    px = pricedata.live_inputs(ticker)
    v = facts.view(px["asof"])
    sh, sh_end = v.shares()
    if not np.isfinite(sh):
        raise ValueError(f"No share count on EDGAR for {ticker}.")
    mkt_cap = px["price"] * sh * pricedata.split_factor(px["splits"], sh_end)
    bal_end = v.balance_end()
    eq_s = v.annual("ni")
    equity = v.instant("equity", bal_end) if bal_end is not None else np.nan
    roe = []
    for end, ni in eq_s.tail(6).items():
        eq = v.instant("equity", end, tol_days=14)
        if np.isfinite(eq) and eq > 0:
            roe.append(float(ni / eq))
    usd_rf, usd_src = engine._risk_free()
    rates = priors.rate_inputs("USD", "United States", usd_rf)
    sector, sub = gics_meta(cik)
    ind = priors.industry_prior(sub, sector if sector != "N/A" else "Financial Services")
    return dict(
        ticker=ticker, company=facts.name or ticker, sector=sector, industry=sub, currency="USD", country="United States",
        price=px["price"], mkt_cap=mkt_cap, book=equity,
        pb=mkt_cap / equity if np.isfinite(equity) and equity > 0 else np.nan, roe_years=roe,
        beta=px["beta"] if np.isfinite(px["beta"]) else 1.0, rf=rates["rf"], rf_src=rates["rf_src"] or usd_src,
        erp=rates["erp"], erp_src=rates["erp_src"], beta_unlev_prior=ind.get("beta_unlevered", np.nan),
        prior_industry=ind.get("industry", ""), prior_flags=rates["flags"], source="edgar")


# ── bulk download and CLI ─────────────────────────────────────────────────────

def fetch_many(ciks, workers: int = 4, pause: float = 0.12, refresh_days: float = 30.0,
               cache: Path | None = None, log=print) -> dict:
    """Download many companies politely (the SEC allows 10 requests a second). Returns cik -> status."""
    from concurrent.futures import ThreadPoolExecutor

    def one(cik):
        time.sleep(pause)
        try:
            f = fetch_facts(int(cik), refresh_days=refresh_days, cache=cache)
            return int(cik), f"ok {len(f.df)}"
        except FileNotFoundError:
            return int(cik), "not found"
        except Exception as ex:      # noqa: BLE001
            return int(cik), f"error {type(ex).__name__}: {str(ex)[:80]}"

    out, done = {}, 0
    with ThreadPoolExecutor(workers) as pool:
        for cik, status in pool.map(one, list(ciks)):
            out[cik] = status
            done += 1
            if done % 50 == 0:
                log(f"  {done}/{len(out) + (len(list(ciks)) - done)} downloaded")
    return out


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Download EDGAR company facts into data/edgar/.")
    ap.add_argument("--universe", default=str(Path(__file__).parent / "data" / "universe" / "sp500.csv"),
                    help="CSV with a CIK column")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--force", action="store_true", help="Download again even if the cache is fresh.")
    args = ap.parse_args()
    uni = pd.read_csv(args.universe)
    res = fetch_many(uni["CIK"].dropna().astype(int).unique(), workers=args.workers,
                     refresh_days=0.0 if args.force else 30.0)
    bad = {k: v for k, v in res.items() if not v.startswith("ok")}
    print(f"{len(res) - len(bad)} ok, {len(bad)} failed")
    for k, v in list(bad.items())[:20]:
        print(" ", k, v)
