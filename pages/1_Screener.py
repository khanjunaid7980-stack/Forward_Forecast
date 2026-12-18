"""
Screener page: ranked output of the batch run (screener.py).

Reads data/screen.csv. Never calls Yahoo, so it loads instantly and cannot be rate limited.
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

import baserates
import engine as e
import financials as fin
import quality
import screener as sc
import signals

st.set_page_config(page_title="Screener | Forward Forecast", page_icon="📈", layout="wide")

SCREEN_CSV = Path(os.environ.get("FF_SCREEN_CSV")
                  or Path(__file__).resolve().parent.parent / "data" / "screen.csv")

GRADE_HELP = {
    "A": "No flags. The implied growth is a fair reading of the price.",
    "B": "Usable with soft flags. Read the flags before trusting the rank.",
    "ROUTE": "The growth-solving model does not fit. Use another lens (see the hint).",
}


@st.cache_data(show_spinner=False)
def load(path: str, mtime: float) -> pd.DataFrame:
    df = sc.read_screen(path)
    df["market"] = df["ticker"].map(sc.market_of)
    return df


def pct(v, d=1):
    return "N/A" if v is None or pd.isna(v) else f"{v * 100:.{d}f}%"


st.markdown("## Screener")
st.caption("Forward Forecast · reverse DCF run over a universe. Ranks names by how little "
           "today's price asks of the company.")

if not SCREEN_CSV.exists():
    st.info("No screen has been run yet. Run `python screener.py` (or the weekly workflow) "
            "to create `data/screen.csv`, then reload this page.")
    st.stop()

df = load(str(SCREEN_CSV), SCREEN_CSV.stat().st_mtime)
live = df[df["status"].isin(["ok", "stale"])]
as_of = pd.to_datetime(df["as_of"], errors="coerce").max()

st.warning("**The rank is a heuristic, not a validated signal.** It orders names by how far "
           "implied growth sits below a plausible anchor and by how little of the price depends "
           "on growth. A walk-forward test on the S&P 500 from 2013 to 2026 (`docs/BACKTEST.md`) found "
           "no evidence that it predicts returns. Use it to see what a price assumes and to choose what "
           "to research next, not what to buy. Not investment advice.", icon="⚠️")

c = st.columns(5)
c[0].metric("Names in universe", len(df))
c[1].metric("Grade A", int((live["fit_grade"] == "A").sum()), help=GRADE_HELP["A"])
c[2].metric("Grade B", int((live["fit_grade"] == "B").sum()), help=GRADE_HELP["B"])
c[3].metric("Routed", int((live["fit_grade"] == "ROUTE").sum()), help=GRADE_HELP["ROUTE"])
c[4].metric("No data", int((~df["status"].isin(["ok", "stale"])).sum()),
            help="Fetch failed, unsupported company type (banks, insurers), or run stopped early.")
if pd.notna(as_of):
    st.caption(f"Latest data: {as_of:%d %b %Y}.")
n_stale = int((df["status"] == "stale").sum())
if n_stale:
    st.info(f"{n_stale} names kept their previous values because today's fetch failed. "
            "Their 'as of' date shows how old the figures are.")

# ── filters ───────────────────────────────────────────────────────────────────
sb = st.sidebar
sb.markdown("## Filters")
lens_label = sb.radio("Valuation lens", ["Operating companies (reverse DCF)", "Banks and insurers (P/B vs ROE)"],
                      help="Banks, insurers and brokers cannot be read with a free-cash-flow DCF, so "
                           "they are ranked on the ROE their price needs instead.")
LENS = "pb_roe" if lens_label.startswith("Banks") else "fcff"
grades = sb.multiselect("Fit grade", ["A", "B", "ROUTE"], default=["A", "B"],
                        help="A and B are ranked. ROUTE names are listed without a rank.")
markets = sb.multiselect("Market", sorted(df["market"].unique()), default=sorted(df["market"].unique()))
sectors = sb.multiselect("Sector", sorted(live["sector"].dropna().unique()))
max_dep = sb.slider("Max share of EV that needs growth (%)", 0, 150, 150, 5,
                    help="Lower means more of the price is covered by no-growth value (EPV).")
query = sb.text_input("Ticker or company contains")

view = live[(live["lens"] == LENS) & live["fit_grade"].isin(grades) & live["market"].isin(markets)]
if sectors:
    view = view[view["sector"].isin(sectors)]
if LENS == "fcff":
    view = view[view["growth_dependence"].isna() | (view["growth_dependence"] * 100 <= max_dep)]
if query.strip():
    q = query.strip().lower()
    view = view[view["ticker"].str.lower().str.contains(q, regex=False)
                | view["company"].fillna("").str.lower().str.contains(q, regex=False)]
view = view.sort_values(["rank", "ticker"], na_position="last")

# ── table ─────────────────────────────────────────────────────────────────────
pct_col = lambda label: st.column_config.NumberColumn(label, format="%.1f%%")
if LENS == "fcff":
    show = pd.DataFrame({
        "Rank": view["rank"], "Ticker": view["ticker"], "Company": view["company"], "Grade": view["fit_grade"],
        "Flags": view["fit_flags"].str.replace(sc.FLAG_SEP, ", ", regex=False),
        "Implied growth": view["implied_g"] * 100, "Plausible anchor": view["g_anchor"] * 100,
        "Gap": view["gap"] * 100, "No-growth value / EV": view["epv_ev"] * 100,
        "Needs growth": view["growth_dependence"] * 100, "Margin needed": view["implied_margin"] * 100,
        "Margin used": view["margin_used"] * 100, "Base rate": view["base_rate"] * 100,
        "Quality": view["q_grade"].fillna("N/A"), "Score": view["score"],
    })
    cfg = {c: pct_col(c) for c in ("Implied growth", "Plausible anchor", "Gap", "No-growth value / EV",
                                   "Needs growth", "Margin needed", "Margin used", "Base rate")}
else:
    show = pd.DataFrame({
        "Rank": view["rank"], "Ticker": view["ticker"], "Company": view["company"], "Grade": view["fit_grade"],
        "Flags": view["fit_flags"].str.replace(sc.FLAG_SEP, ", ", regex=False),
        "ROE the price needs": view["implied_roe"] * 100, "Median ROE delivered": view["roe_median"] * 100,
        "ROE gap": view["roe_gap"] * 100, "P/B": view["pb"], "Fair P/B at median ROE": view["fair_pb"],
        "Score": view["score"],
    })
    cfg = {c: pct_col(c) for c in ("ROE the price needs", "Median ROE delivered", "ROE gap")}
    cfg["P/B"] = st.column_config.NumberColumn("P/B", format="%.2f")
    cfg["Fair P/B at median ROE"] = st.column_config.NumberColumn("Fair P/B at median ROE", format="%.2f")
cfg["Rank"] = st.column_config.NumberColumn("Rank", format="%d")
cfg["Ticker"] = st.column_config.TextColumn("Ticker", width="medium")
cfg["Flags"] = st.column_config.TextColumn("Flags", width="large")
cfg["Score"] = st.column_config.NumberColumn("Score", format="%.0f")
st.dataframe(show, hide_index=True, width="stretch", height=min(40 + 35 * max(len(show), 1), 640),
             column_config=cfg)
st.caption(f"{len(show)} names shown. Sorted by rank: grade A before B, then score.")
st.download_button("Download this view (CSV)", view.to_csv(index=False).encode(),
                   file_name="forward_forecast_screen.csv", mime="text/csv")

# ── inspect one name ──────────────────────────────────────────────────────────
st.markdown("### Inspect a name")
options = list(view["ticker"]) or list(live[live["lens"] == LENS]["ticker"])
if not options:
    st.info("Nothing to inspect with the current filters.")
    st.stop()
pick = st.selectbox("Ticker", options, label_visibility="collapsed")
row = df[df["ticker"] == pick].iloc[0]

left, right = st.columns([3, 2])
with left:
    st.markdown(f"**{row['company'] if isinstance(row['company'], str) else pick}** · {pick} · "
                f"{row['sector'] if isinstance(row['sector'], str) else 'N/A'} · "
                f"{row['industry'] if isinstance(row['industry'], str) else ''}")
    grade = row["fit_grade"]
    flags = [f for f in row["fit_flags"].split(sc.FLAG_SEP) if f]
    notes = {**e.FIT_NOTES, **fin.FIN_NOTES}
    if grade == "A":
        st.success(f"**Grade A.** {GRADE_HELP['A']}")
    elif grade == "B":
        st.info("**Grade B.**  \n" + "  \n".join(f"- {notes.get(f, f)}" for f in flags))
    elif grade == "ROUTE":
        st.error("**ROUTE.**  \n" + "  \n".join(f"- {notes.get(f, f)}" for f in flags)
                 + (f"  \n**Suggested lens:** {row['route_hint']}" if row["route_hint"] else ""))
    if row["status"] == "stale":
        st.warning(f"Today's fetch failed ({row['error']}). Showing values from {row['as_of']}.")
with right:
    if row["lens"] == "pb_roe":
        m = st.columns(2)
        m[0].metric("ROE the price needs", pct(row["implied_roe"]),
                    help="g + P/B x (Ke - g): the ROE that justifies today's price to book.")
        m[1].metric("Median ROE delivered", pct(row["roe_median"]))
        m = st.columns(2)
        m[0].metric("P/B", "N/A" if pd.isna(row["pb"]) else f"{row['pb']:.2f}")
        m[1].metric("Fair P/B at median ROE", "N/A" if pd.isna(row["fair_pb"]) else f"{row['fair_pb']:.2f}")
    else:
        m = st.columns(2)
        m[0].metric("Implied growth", pct(row["implied_g"]),
                    help="Revenue CAGR the price needs over the horizon (10 years in the batch run).")
        m[1].metric("Plausible anchor", pct(row["g_anchor"]),
                    help="Mean of long history and consensus, clipped to 0 to 20%.")
        m = st.columns(2)
        m[0].metric("No-growth value / EV", pct(row["epv_ev"], 0), help="EPV = NOPAT / WACC, over market EV.")
        m[1].metric("Margin needed", pct(row["implied_margin"]),
                    delta=(f"vs {pct(row['margin_used'])} used" if pd.notna(row["margin_used"]) else None),
                    delta_color="off", help="Operating margin the price implies at the anchor growth rate.")
        if pd.notna(row["implied_g_norm"]):
            st.caption(f"With the multi-year median margin ({pct(row['margin_norm'])}) the implied "
                       f"growth would be {pct(row['implied_g_norm'])}.")
        if pd.notna(row["base_rate"]):
            st.caption(f"Base rate: {baserates.label(row['base_rate'])} of S&P 500 companies of similar size "
                       "sustained at least this growth for 10 years (an upper bound: only survivors are in the sample).")
    q_flags = [f for f in str(row["q_flags"]).split(sc.FLAG_SEP) if f and f != "nan"]
    if isinstance(row["q_grade"], str) and row["q_grade"] != "N/A":
        line = (f"**Quality {row['q_grade']}.** Piotroski {row['piotroski']:.0f}/9"
                + (f", Altman Z'' {row['altman_z']:.1f}" if pd.notna(row["altman_z"]) else "")
                + (f", Beneish M {row['beneish_m']:.2f}" if pd.notna(row["beneish_m"]) else "")
                + (f", accruals {row['accruals']:.1%} of assets" if pd.notna(row["accruals"]) else "") + ".")
        if q_flags:
            st.warning(line + "  \n" + "  \n".join(f"- {quality.FLAG_TEXT.get(f, f)}" for f in q_flags))
        else:
            st.caption(line)

conf = [t for t in str(row["confirm_text"]).split(signals.SEP) if t and t != "nan"]
if conf:
    st.markdown("**Confirmation signals** (context for your research, not part of the rank)")
    for t in conf:
        st.caption("- " + t)
if pd.notna(row.get("buyback_yield")) and not conf:
    st.caption(f"Buybacks in the last twelve months: {row['buyback_yield']:.1%} of market value.")

if st.button("Open the full deep dive", key="open_deep_dive"):
    st.session_state["pending_ticker"] = pick
    st.switch_page("app.py")

macro = signals.macro_context()
if macro:
    with st.expander("Market context (not per company)"):
        st.markdown("\n".join(f"- {m}" for m in macro))

with st.expander("How to read this table"):
    st.markdown("""
- **Implied growth**: the revenue CAGR over the next 10 years that makes the model's enterprise value equal the market's.
- **Plausible anchor**: a yardstick for what the company might deliver. Average of its long historical CAGR and next-year consensus growth, each clipped, result between 0% and 20%.
- **Gap**: implied growth minus the anchor. Negative means the price asks for less than the anchor.
- **No-growth value / EV**: earnings power value (NOPAT ÷ WACC) over market EV. Above 100% means the price is below what the business is worth if it never grew.
- **Needs growth**: one minus the line above. The share of today's price that depends on growth.
- **Margin needed**: the operating margin that reproduces the price at the anchor growth rate. Far above the margin used means the price is a bet on margin expansion.
- **Base rate**: the share of S&P 500 companies of similar revenue size that sustained at least the implied growth for 10 years. Survivors only, so read it as a ceiling.
- **Quality**: Piotroski, Altman, Beneish and accrual checks from SEC filings. OK, CAUTION (one flag) or RED (two flags or distress). Not part of the score.
- **Confirmation signals**: dilution and buybacks (SEC filings), analyst revisions and insider buying (Yahoo), US sector job postings (Indeed Hiring Lab), and any series you add under `data/alt/`. They are context for your own research. The backtest found no evidence that the rank predicts returns, and only dilution has any test behind it, so none of them feed the score.
- **Score**: average percentile of (smaller gap) and (smaller growth dependence) within this universe. Relative, not absolute.
- **Banks and insurers**: ranked on the ROE their price needs (g + P/B x (Ke - g)) against the median ROE they have delivered. Negative gap means the price asks for less than the track record.
- **Grades**: A no flags, B soft flags, ROUTE the growth-solving model does not fit (no solution, loss-making, returns below cost of capital, terminal value over 100%).
""")
