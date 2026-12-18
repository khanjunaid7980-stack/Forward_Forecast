"""
Priors for the reverse DCF: Damodaran industry data, country risk premiums, and local
risk-free rates. Free sources, refreshed rarely.

    python priors.py --refresh        # download and rewrite data/priors/*.csv (needs network)

At run time everything is read from the committed CSVs in data/priors/, so the app and
the batch job never need these hosts.

Sources
- Damodaran (NYU Stern): industry betas, margins, sales / invested capital, implied ERP,
  country equity risk premiums. Updated once a year (January) with a few mid-year refreshes.
- FRED (St. Louis Fed): OECD 10 year government bond yields by currency, monthly.
"""
from __future__ import annotations

import argparse
import io
import warnings
import json
import re
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=UserWarning, module="openpyxl")
DIR = Path(__file__).resolve().parent / "data" / "priors"
BASE = "https://pages.stern.nyu.edu/~adamodar/pc/datasets/"
FRED = "https://fred.stlouisfed.org/graph/fredgraph.csv?id="

# OECD long-term (10y) government bond yields, monthly, percent.
FRED_RF = {
    "GBP": "IRLTLT01GBM156N", "EUR": "IRLTLT01DEM156N", "JPY": "IRLTLT01JPM156N",
    "INR": "INDIRLTLT01STM", "CAD": "IRLTLT01CAM156N", "AUD": "IRLTLT01AUM156N",
    "CHF": "IRLTLT01CHM156N", "KRW": "IRLTLT01KRM156N", "MXN": "IRLTLT01MXM156N",
    "SEK": "IRLTLT01SEM156N", "NOK": "IRLTLT01NOM156N", "DKK": "IRLTLT01DKM156N",
    "PLN": "IRLTLT01PLM156N", "ZAR": "IRLTLT01ZAM156N", "BRL": "IRLTLT01BRM156N",
}
# Currencies pegged to the dollar: discount with the US yield and the country's equity premium.
PEGGED_USD = {"USD", "AED", "SAR", "QAR", "BHD", "OMR", "HKD", "JOD"}
RF_MAX_AGE_DAYS = 400            # ignore a local yield series that stopped updating


# ── industry mapping: Yahoo industry strings to Damodaran industry names ──────
# Ordered: the first matching pattern wins. Patterns are lower-case regexes on the Yahoo industry.
INDUSTRY_RULES = [
    (r"banks - diversified", "Bank (Money Center)"),
    (r"banks", "Banks (Regional)"),
    (r"insurance - life", "Insurance (Life)"),
    (r"insurance - (property|specialty)", "Insurance (Prop/Cas.)"),
    (r"insurance - reinsurance", "Reinsurance"),
    (r"insurance", "Insurance (General)"),
    (r"capital markets|financial exchanges|financial data", "Brokerage & Investment Banking"),
    (r"asset management", "Investments & Asset Management"),
    (r"mortgage finance|credit services|financial conglomerates|shell companies", "Financial Svcs. (Non-bank & Insurance)"),
    (r"software.*(application|infrastructure)|information technology services", "Software (System & Application)"),
    (r"internet retail", "Retail (General)"),
    (r"software.*(internet)|internet content|electronic gaming", "Software (Internet)"),
    (r"semiconductor equipment", "Semiconductor Equip"),
    (r"semiconductor", "Semiconductor"),
    (r"consumer electronics|computer hardware", "Computers/Peripherals"),
    (r"communication equipment", "Telecom. Equipment"),
    (r"electronic components|scientific & technical|electronics & computer", "Electronics (General)"),
    (r"telecom services", "Telecom. Services"),
    (r"advertising", "Advertising"),
    (r"broadcasting", "Broadcasting"),
    (r"publishing", "Publishing & Newspapers"),
    (r"entertainment|movies", "Entertainment"),
    (r"beverages.*(brewers|wineries|distillers)", "Beverage (Alcoholic)"),
    (r"beverages", "Beverage (Soft)"),
    (r"tobacco", "Tobacco"),
    (r"household|personal products", "Household Products"),
    (r"packaged foods|confectioners|farm products", "Food Processing"),
    (r"grocery|food distribution", "Retail (Grocery and Food)"),
    (r"discount stores|department stores", "Retail (General)"),
    (r"home improvement", "Retail (Building Supply)"),
    (r"specialty retail|apparel retail|luxury goods", "Retail (Special Lines)"),
    (r"restaurants", "Restaurant/Dining"),
    (r"footwear", "Shoe"),
    (r"apparel|textile", "Apparel"),
    (r"auto manufacturers", "Auto & Truck"),
    (r"auto parts", "Auto Parts"),
    (r"auto & truck dealerships", "Retail (Automotive)"),
    (r"drug manufacturers.*specialty|biotechnology", "Drugs (Biotechnology)"),
    (r"drug manufacturers|pharmaceutical", "Drugs (Pharmaceutical)"),
    (r"medical (devices|instruments)|diagnostics|health information", "Healthcare Products"),
    (r"healthcare plans|medical care facilities", "Hospitals/Healthcare Facilities"),
    (r"medical distribution|pharmaceutical retailers|health.*services", "Healthcare Support Services"),
    (r"oil & gas integrated", "Oil/Gas (Integrated)"),
    (r"oil & gas (e&p|exploration)", "Oil/Gas (Production and Exploration)"),
    (r"oil & gas (equipment|drilling)", "Oilfield Svcs/Equip."),
    (r"oil & gas", "Oil/Gas Distribution"),
    (r"coal|uranium", "Coal & Related Energy"),
    (r"solar|renewable", "Green & Renewable Energy"),
    (r"utilities.*(water)", "Utility (Water)"),
    (r"utilities.*(independent|renewable)", "Power"),
    (r"utilities", "Utility (General)"),
    (r"aerospace", "Aerospace/Defense"),
    (r"railroads", "Transportation (Railroads)"),
    (r"trucking", "Trucking"),
    (r"airlines|airports", "Air Transport"),
    (r"integrated freight|marine shipping|logistics", "Transportation"),
    (r"farm & heavy|specialty industrial machinery|industrial machinery|tools & accessories", "Machinery"),
    (r"electrical equipment", "Electrical Equipment"),
    (r"engineering & construction|infrastructure operations", "Engineering/Construction"),
    (r"building products|building materials|construction materials", "Building Materials"),
    (r"residential construction", "Homebuilding"),
    (r"specialty chemicals", "Chemical (Specialty)"),
    (r"agricultural inputs|chemicals", "Chemical (Basic)"),
    (r"steel", "Steel"),
    (r"gold|silver", "Precious Metals"),
    (r"copper|aluminum|other industrial metals|metals", "Metals & Mining"),
    (r"packaging", "Packaging & Container"),
    (r"paper|lumber", "Paper/Forest Products"),
    (r"waste management|pollution", "Environmental & Waste Services"),
    (r"staffing|consulting|specialty business services|security & protection|rental & leasing", "Business & Consumer Services"),
    (r"education", "Education"),
    (r"lodging|resorts|casinos|gambling|leisure|travel services", "Hotel/Gaming"),
    (r"reit", "R.E.I.T."),
    (r"real estate.*development", "Real Estate (Development)"),
    (r"real estate", "Real Estate (General/Diversified)"),
    (r"conglomerates", "Diversified"),
]
SECTOR_FALLBACK = {
    "Technology": "Software (System & Application)", "Communication Services": "Telecom. Services",
    "Consumer Cyclical": "Retail (General)", "Consumer Defensive": "Food Processing",
    "Healthcare": "Healthcare Products", "Energy": "Oil/Gas (Integrated)", "Utilities": "Utility (General)",
    "Industrials": "Machinery", "Basic Materials": "Chemical (Basic)", "Real Estate": "Real Estate (General/Diversified)",
}
FALLBACK_ALL = "Total Market (without financials)"


# GICS sub-industry (S&P 500 constituents list) to Damodaran industry. Exact, lower-case. The regexes above were
# written for Yahoo's labels and misplace many GICS names (Alphabet as a telecom, Apple as software, Walmart as food).
GICS_SUB = {
    "advertising": "Advertising", "broadcasting": "Broadcasting", "cable & satellite": "Cable TV",
    "integrated telecommunication services": "Telecom. Services", "interactive home entertainment": "Software (Entertainment)",
    "interactive media & services": "Software (Internet)", "movies & entertainment": "Entertainment",
    "publishing": "Publishing & Newspapers", "wireless telecommunication services": "Telecom (Wireless)",
    "apparel retail": "Retail (Special Lines)", "apparel, accessories & luxury goods": "Apparel",
    "automobile manufacturers": "Auto & Truck", "automotive parts & equipment": "Auto Parts",
    "automotive retail": "Retail (Automotive)", "broadline retail": "Retail (General)",
    "casinos & gaming": "Hotel/Gaming", "computer & electronics retail": "Retail (Special Lines)",
    "distributors": "Retail (Distributors)",
    "footwear": "Shoe", "home improvement retail": "Retail (Building Supply)", "homebuilding": "Homebuilding",
    "homefurnishing retail": "Retail (Special Lines)", "hotels, resorts & cruise lines": "Hotel/Gaming",
    "household appliances": "Furn/Home Furnishings", "leisure products": "Recreation",
    "other specialty retail": "Retail (Special Lines)", "restaurants": "Restaurant/Dining",
    "specialized consumer services": "Business & Consumer Services",
    "agricultural products & services": "Farming/Agriculture", "consumer staples merchandise retail": "Retail (General)",
    "distillers & vintners": "Beverage (Alcoholic)", "brewers": "Beverage (Alcoholic)",
    "food distributors": "Food Wholesalers", "food retail": "Retail (Grocery and Food)",
    "household products": "Household Products", "packaged foods & meats": "Food Processing",
    "personal care products": "Household Products", "soft drinks & non-alcoholic beverages": "Beverage (Soft)",
    "tobacco": "Tobacco",
    "integrated oil & gas": "Oil/Gas (Integrated)", "oil & gas equipment & services": "Oilfield Svcs/Equip.",
    "oil & gas exploration & production": "Oil/Gas (Production and Exploration)",
    "oil & gas refining & marketing": "Oil/Gas Distribution", "oil & gas storage & transportation": "Oil/Gas Distribution",
    "coal & consumable fuels": "Coal & Related Energy",
    "asset management & custody banks": "Investments & Asset Management",
    "commercial & residential mortgage finance": "Financial Svcs. (Non-bank & Insurance)",
    "consumer finance": "Financial Svcs. (Non-bank & Insurance)", "diversified banks": "Bank (Money Center)",
    "financial exchanges & data": "Brokerage & Investment Banking", "insurance brokers": "Insurance (General)",
    "investment banking & brokerage": "Brokerage & Investment Banking", "life & health insurance": "Insurance (Life)",
    "multi-sector holdings": "Financial Svcs. (Non-bank & Insurance)", "multi-line insurance": "Insurance (General)",
    "property & casualty insurance": "Insurance (Prop/Cas.)", "regional banks": "Banks (Regional)",
    "reinsurance": "Reinsurance", "transaction & payment processing services": "Financial Svcs. (Non-bank & Insurance)",
    "biotechnology": "Drugs (Biotechnology)", "health care distributors": "Healthcare Support Services",
    "health care equipment": "Healthcare Products", "health care facilities": "Hospitals/Healthcare Facilities",
    "health care services": "Healthcare Support Services", "health care supplies": "Healthcare Products",
    "health care technology": "Heathcare Information and Technology", "life sciences tools & services": "Healthcare Products",
    "managed health care": "Healthcare Support Services", "pharmaceuticals": "Drugs (Pharmaceutical)",
    "aerospace & defense": "Aerospace/Defense", "agricultural & farm machinery": "Machinery",
    "air freight & logistics": "Transportation", "building products": "Building Materials",
    "cargo ground transportation": "Trucking", "construction & engineering": "Engineering/Construction",
    "construction machinery & heavy transportation equipment": "Machinery",
    "data processing & outsourced services": "Business & Consumer Services",
    "diversified support services": "Business & Consumer Services", "electrical components & equipment": "Electrical Equipment",
    "environmental & facilities services": "Environmental & Waste Services", "heavy electrical equipment": "Electrical Equipment",
    "human resource & employment services": "Business & Consumer Services", "industrial conglomerates": "Diversified",
    "industrial machinery & supplies & components": "Machinery", "passenger airlines": "Air Transport",
    "passenger ground transportation": "Transportation", "rail transportation": "Transportation (Railroads)",
    "research & consulting services": "Business & Consumer Services", "trading companies & distributors": "Retail (Distributors)",
    "application software": "Software (System & Application)", "communications equipment": "Telecom. Equipment",
    "electronic components": "Electronics (General)", "electronic equipment & instruments": "Electronics (General)",
    "electronic manufacturing services": "Electronics (General)", "it consulting & other services": "Computer Services",
    "internet services & infrastructure": "Software (Internet)", "semiconductor materials & equipment": "Semiconductor Equip",
    "semiconductors": "Semiconductor", "systems software": "Software (System & Application)",
    "technology distributors": "Retail (Distributors)", "technology hardware, storage & peripherals": "Computers/Peripherals",
    "commodity chemicals": "Chemical (Basic)", "construction materials": "Construction Supplies", "copper": "Metals & Mining",
    "diversified metals & mining": "Metals & Mining", "fertilizers & agricultural chemicals": "Chemical (Basic)",
    "gold": "Precious Metals", "industrial gases": "Chemical (Diversified)",
    "metal, glass & plastic containers": "Packaging & Container",
    "paper & plastic packaging products & materials": "Packaging & Container", "paper products": "Paper/Forest Products",
    "specialty chemicals": "Chemical (Specialty)", "steel": "Steel",
    "real estate services": "Real Estate (Operations & Services)",
    "electric utilities": "Utility (General)", "gas utilities": "Utility (General)", "multi-utilities": "Utility (General)",
    "independent power producers & energy traders": "Power", "renewable electricity": "Green & Renewable Energy",
    "water utilities": "Utility (Water)",
}


def map_industry(yahoo_industry: str | None, sector: str | None = None) -> str:
    text = (yahoo_industry or "").lower().strip()
    if text in GICS_SUB:
        return GICS_SUB[text]
    if text.endswith("reits"):
        return "R.E.I.T."
    for pattern, name in INDUSTRY_RULES:
        if re.search(pattern, text):
            return name
    return SECTOR_FALLBACK.get(sector or "", FALLBACK_ALL)


# ── refresh (network) ─────────────────────────────────────────────────────────

def _get(url: str, tries: int = 4) -> bytes:
    """GET with retries: FRED answers slowly and the odd connection is dropped."""
    import time
    import requests
    last = None
    for attempt in range(tries):
        try:
            r = requests.get(url, timeout=90,
                             headers={"User-Agent": "Mozilla/5.0 (compatible; research-script)"})
            r.raise_for_status()
            return r.content
        except requests.RequestException as ex:
            last = ex
            data = _curl(url)                      # some proxies and firewalls only let curl through
            if data:
                return data
            time.sleep(2 * (attempt + 1))
    raise last


def _curl(url: str) -> bytes:
    import shutil
    import subprocess
    if not shutil.which("curl"):
        return b""
    try:
        out = subprocess.run(["curl", "-sSf", "-m", "90", url], capture_output=True, timeout=100)
        return out.stdout if out.returncode == 0 else b""
    except Exception:
        return b""


def _industry_sheet(content: bytes, sheet: str, header_key: str = "Industry Name") -> pd.DataFrame:
    raw = pd.read_excel(io.BytesIO(content), sheet_name=sheet, header=None)
    hdr = raw.index[raw.iloc[:, 0].astype(str).str.strip().eq(header_key)][0]
    df = raw.iloc[hdr + 1:].copy()
    df.columns = [str(c).strip() for c in raw.iloc[hdr]]
    df = df[df[header_key].notna()]
    df[header_key] = df[header_key].astype(str).str.strip()
    return df


def parse_industry(betas: bytes, margins: bytes, capex: bytes) -> pd.DataFrame:
    b = _industry_sheet(betas, "Industry Averages")
    m = _industry_sheet(margins, "Industry Averages")
    c = _industry_sheet(capex, "Industry Averages")
    out = pd.DataFrame({
        "industry": b["Industry Name"],
        "n_firms": pd.to_numeric(b["Number of firms"], errors="coerce"),
        "beta_levered": pd.to_numeric(b["Beta"], errors="coerce"),
        "de_ratio": pd.to_numeric(b["D/E Ratio"], errors="coerce"),
        "tax_rate": pd.to_numeric(b["Effective Tax rate"], errors="coerce"),
        "beta_unlevered": pd.to_numeric(b["Unlevered beta corrected for cash"], errors="coerce"),
    }).set_index("industry")
    out["op_margin"] = pd.to_numeric(m.set_index("Industry Name")["Pre-tax Unadjusted Operating Margin"], errors="coerce")
    out["s2c"] = pd.to_numeric(c.set_index("Industry Name")["Sales/ Invested Capital (LTM)"], errors="coerce")
    return out.reset_index()


def parse_erp_history(content: bytes) -> pd.DataFrame:
    raw = pd.read_excel(io.BytesIO(content), sheet_name="Historical ERP", header=None)
    hdr = raw.index[raw.iloc[:, 0].astype(str).str.contains("Start of month", na=False)][0]
    df = raw.iloc[hdr + 1:, [0, 9]].copy()
    df.columns = ["month", "erp"]
    df["month"] = pd.to_datetime(df["month"], errors="coerce")
    df["erp"] = pd.to_numeric(df["erp"], errors="coerce")        # a few cells use a decimal comma
    return df.dropna().reset_index(drop=True)


def parse_country(content: bytes) -> tuple[pd.DataFrame, float]:
    raw = pd.read_excel(io.BytesIO(content), sheet_name="ERPs by country", header=None)
    us_erp = float(raw[raw.iloc[:, 0].astype(str).str.contains("current risk premium for the US", na=False)].iloc[0, 4])
    hdr = raw.index[raw.iloc[:, 0].astype(str).str.strip().eq("Country")][0]
    df = raw.iloc[hdr + 1:, :6].copy()
    df.columns = ["country", "region", "rating", "default_spread", "erp_total", "crp"]
    df = df[df["country"].notna() & pd.to_numeric(df["erp_total"], errors="coerce").notna()]
    for col in ("default_spread", "erp_total", "crp"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["country"] = df["country"].astype(str).str.strip()
    return df.reset_index(drop=True), us_erp


def fetch_fred(series: str) -> pd.DataFrame:
    df = pd.read_csv(io.BytesIO(_get(FRED + series)))
    df.columns = ["date", "value"]
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    return df.dropna()


def refresh(outdir: Path = DIR, log=print) -> None:
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    industry = parse_industry(_get(BASE + "betas.xls"), _get(BASE + "margin.xls"), _get(BASE + "capex.xls"))
    industry.to_csv(outdir / "industry.csv", index=False)
    log(f"industry.csv: {len(industry)} industries")
    erp = parse_erp_history(_get("https://pages.stern.nyu.edu/~adamodar/pc/implprem/ERPbymonth.xlsx"))
    erp.to_csv(outdir / "erp_history.csv", index=False)
    country, us_erp = parse_country(_get(BASE + "ctryprem.xlsx"))
    country.to_csv(outdir / "country.csv", index=False)
    log(f"country.csv: {len(country)} countries; US ERP {us_erp:.2%}")

    from concurrent.futures import ThreadPoolExecutor

    def one(item):
        ccy, series = item
        try:
            s = fetch_fred(series)
            return dict(currency=ccy, series=series, date=s["date"].iloc[-1].date().isoformat(),
                        yield_pct=float(s["value"].iloc[-1]))
        except Exception as ex:
            log(f"  {ccy}: FRED {series} failed ({type(ex).__name__})")
            return None

    with ThreadPoolExecutor(max_workers=4) as pool:        # FRED answers slowly, so fetch in parallel
        rows = [r for r in pool.map(one, FRED_RF.items()) if r]
    pd.DataFrame(rows).to_csv(outdir / "rf.csv", index=False)
    log(f"rf.csv: {len(rows)} currencies")
    (outdir / "meta.json").write_text(json.dumps(dict(
        refreshed=date.today().isoformat(), us_erp=us_erp,
        sources=["Damodaran betas.xls, margin.xls, capex.xls, ERPbymonth.xlsx, ctryprem.xlsx", "FRED OECD 10y yields"]),
        indent=2))


# ── run-time access ───────────────────────────────────────────────────────────

_cache: dict = {}


def _load(name: str) -> pd.DataFrame:
    if name not in _cache:
        path = DIR / name
        _cache[name] = pd.read_csv(path) if path.exists() else pd.DataFrame()
    return _cache[name]


def available() -> bool:
    return not _load("industry.csv").empty


def industry_prior(yahoo_industry: str | None, sector: str | None = None) -> dict:
    """Damodaran industry row for a Yahoo industry, or {} if the tables are absent."""
    tbl = _load("industry.csv")
    if tbl.empty:
        return {}
    name = map_industry(yahoo_industry, sector)
    row = tbl[tbl["industry"] == name]
    if row.empty:
        row = tbl[tbl["industry"] == FALLBACK_ALL]
        if row.empty:
            return {}
    r = row.iloc[0]
    return dict(industry=str(r["industry"]), beta_unlevered=float(r["beta_unlevered"]),
                s2c=float(r["s2c"]), op_margin=float(r["op_margin"]))


def us_erp() -> float:
    path = DIR / "meta.json"
    return float(json.loads(path.read_text())["us_erp"]) if path.exists() else np.nan


def erp_at(when) -> float:
    """Damodaran trailing-12-month implied ERP for the month containing `when` (2008 onwards)."""
    tbl = _load("erp_history.csv")
    if tbl.empty:
        return np.nan
    months = pd.to_datetime(tbl["month"])
    idx = months.searchsorted(pd.Timestamp(when), side="right") - 1
    return float(tbl["erp"].iloc[max(idx, 0)])


def country_row(country: str | None) -> dict:
    tbl = _load("country.csv")
    if tbl.empty or not country:
        return {}
    row = tbl[tbl["country"].str.lower() == country.strip().lower()]
    return {} if row.empty else row.iloc[0].to_dict()


def local_rf(currency: str, today=None) -> dict:
    """Local 10y government yield for a currency, or {} if unavailable or stale."""
    tbl = _load("rf.csv")
    if tbl.empty:
        return {}
    row = tbl[tbl["currency"] == currency]
    if row.empty:
        return {}
    r = row.iloc[0]
    age = (pd.Timestamp(today or date.today()) - pd.Timestamp(r["date"])).days
    if age > RF_MAX_AGE_DAYS:
        return {}
    return dict(yield_=float(r["yield_pct"]) / 100, date=str(r["date"]), series=str(r["series"]))


def rate_inputs(currency: str, country: str | None, usd_rf: float, today=None) -> dict:
    """Risk-free rate and equity risk premium consistent with the currency of the cash flows.

    - US (or country unknown and USD): US 10y yield and the US implied ERP.
    - Currency with a local 10y yield: local yield less the country's default spread, and the
      country's total equity risk premium. Damodaran's local-currency treatment.
    - Pegged or no local yield: US 10y yield and the country's total ERP.
    Returns dict(rf, rf_src, erp, erp_src, flags).
    """
    flags = []
    us = us_erp()
    c = country_row(country)
    if not c and country and country.strip().lower() != "united states" and not np.isnan(us):
        flags.append("COUNTRY_UNKNOWN")
    erp = float(c["erp_total"]) if c and np.isfinite(c.get("erp_total", np.nan)) else us
    erp_src = f"Damodaran, {country}" if c else ("Damodaran, US" if np.isfinite(us) else "")
    if currency in PEGGED_USD or currency == "USD":
        return dict(rf=usd_rf, rf_src=None, erp=erp, erp_src=erp_src, flags=flags)
    loc = local_rf(currency, today)
    if loc:
        spread = float(c.get("default_spread", 0.0)) if c else 0.0
        spread = 0.0 if not np.isfinite(spread) else spread
        return dict(rf=max(loc["yield_"] - spread, 0.005),
                    rf_src=f"10Y {currency} ({loc['date'][:7]}) less {spread:.2%} country spread",
                    erp=erp, erp_src=erp_src, flags=flags)
    flags.append("RF_FALLBACK")
    return dict(rf=usd_rf, rf_src=None, erp=erp, erp_src=erp_src, flags=flags)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--refresh", action="store_true", help="Download and rewrite data/priors/*.csv")
    args = ap.parse_args()
    if args.refresh:
        refresh()
    else:
        ap.print_help()
