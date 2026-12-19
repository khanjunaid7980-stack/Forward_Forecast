"""
Forward Forecast: Expectations Investing engine (Streamlit UI).
"""
from html import escape

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from engine import (DEFAULT_ERP, compute_model, fair_value_at_growth, fetch_data,
                    UnsupportedCompanyError)

# ── page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Forward Forecast | Reverse DCF",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS ───────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');
html,body,[class*="css"]{font-family:'Inter',sans-serif;}
.main{background:#0a0a0f;}
.block-container{padding:1.4rem 2rem 3rem 2rem;max-width:1440px;}
.hero-title{font-size:2.4rem;font-weight:800;letter-spacing:-1px;
  background:linear-gradient(135deg,#e2e8f0 0%,#94a3b8 100%);
  -webkit-background-clip:text;-webkit-text-fill-color:transparent;margin-bottom:.15rem;}
.hero-sub{color:#8492a6;font-size:.92rem;margin-bottom:1.5rem;}
.kpi-card{background:#111118;border:1px solid #1e1e2e;border-radius:10px;
  padding:.9rem 1.1rem;height:100%;}
.kpi-label{color:#8492a6;font-size:.7rem;font-weight:700;
  letter-spacing:.1em;text-transform:uppercase;}
.kpi-value{color:#e2e8f0;font-size:1.45rem;font-weight:700;margin-top:.1rem;line-height:1.2;}
.kpi-sub{color:#7b8794;font-size:.78rem;margin-top:.15rem;}
.kpi-good{color:#34d399;}
.kpi-warn{color:#fbbf24;}
.kpi-bad{color:#f87171;}
.verdict-box{background:linear-gradient(135deg,#0f172a 0%,#1e1b4b 100%);
  border:1px solid #3730a3;border-radius:14px;padding:1.6rem 2rem;margin:.8rem 0;}
.verdict-label{color:#818cf8;font-size:.7rem;font-weight:700;
  letter-spacing:.12em;text-transform:uppercase;}
.verdict-val{font-size:3.2rem;font-weight:800;letter-spacing:-2px;
  background:linear-gradient(90deg,#818cf8,#c084fc);
  -webkit-background-clip:text;-webkit-text-fill-color:transparent;}
.verdict-desc{color:#94a3b8;font-size:.85rem;margin-top:.4rem;line-height:1.6;}
.section-title{color:#8492a6;font-size:.72rem;font-weight:700;
  letter-spacing:.12em;text-transform:uppercase;
  border-bottom:1px solid #1a1a2e;padding-bottom:.4rem;margin:1.6rem 0 .8rem 0;}
.tag{display:inline-block;background:#1a1a2a;color:#8492a6;border-radius:5px;
  padding:.12rem .55rem;font-size:.68rem;font-weight:600;margin-right:.35rem;}
.fv-box{background:#0f1729;border:1px solid #1e3a5f;border-radius:10px;padding:1rem 1.2rem;}
.fv-price{font-size:1.8rem;font-weight:700;color:#38bdf8;}
.fv-upside-pos{color:#34d399;font-size:1.1rem;font-weight:700;}
.fv-upside-neg{color:#f87171;font-size:1.1rem;font-weight:700;}
.stSlider>div>div>div{background:#818cf8;}
div[data-testid="stSidebarContent"]{background:#0c0c14;border-right:1px solid #1e1e2e;}
.stButton>button{background:linear-gradient(135deg,#4f46e5,#7c3aed);
  color:white;border:none;border-radius:8px;padding:.5rem 1.6rem;
  font-weight:600;font-size:.95rem;width:100%;transition:opacity .2s;}
.stButton>button:hover{opacity:.85;}
.stTextInput>div>div>input{background:#111118;border:1px solid #1e1e2e;
  color:#e2e8f0;border-radius:8px;font-size:1rem;font-weight:600;
  text-transform:uppercase;padding:.5rem .9rem;}
footer{visibility:hidden;}
</style>
""", unsafe_allow_html=True)

# ── formatters ────────────────────────────────────────────────────────────────

CCY = "$"   # replaced with the stock's currency once data is loaded


def _v(v):
    return v is not None and not (isinstance(v, float) and np.isnan(v))


def pct(v, d=1, sign=True):
    if not _v(v): return "N/A"
    return f"{'+' if (sign and v > 0) else ''}{v*100:.{d}f}%"


def pct0(v, d=1):
    return f"{v*100:.{d}f}%" if _v(v) else "N/A"


def bn(v):
    if not _v(v): return "N/A"
    sign = "-" if v < 0 else ""
    a = abs(v)
    if a >= 1e12: return f"{sign}{CCY}{a/1e12:.2f}T"
    if a >= 1e9:  return f"{sign}{CCY}{a/1e9:.2f}B"
    if a >= 1e6:  return f"{sign}{CCY}{a/1e6:.2f}M"
    return f"{sign}{CCY}{a:,.0f}"


def px(v):
    return f"{CCY}{v:,.2f}" if _v(v) else "N/A"


def fx(v, d=1):
    return f"{v:.{d}f}x" if _v(v) else "N/A"


def kpi(col, label, value, sub=""):
    col.markdown(f"""
    <div class='kpi-card'>
      <div class='kpi-label'>{label}</div>
      <div class='kpi-value'>{value}</div>
      <div class='kpi-sub'>{sub}</div>
    </div>""", unsafe_allow_html=True)


def chart_title(text):
    st.markdown("<div style='color:#8492a6;font-size:.72rem;font-weight:700;letter-spacing:.1em;"
                f"text-transform:uppercase;margin-bottom:.4rem'>{text}</div>", unsafe_allow_html=True)


# ── chart builders ────────────────────────────────────────────────────────────

_CHART_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    font=dict(family="Inter", color="#94a3b8", size=11),
    margin=dict(l=8, r=8, t=8, b=8),
)
_PCT_AXIS = dict(gridcolor="#1a1a2e", zeroline=True, zerolinecolor="#374151", ticksuffix="%")


def chart_sensitivity(labels, values, base_idx=2):
    colors = []
    for i, v in enumerate(values):
        if not _v(v):       colors.append("#374151")
        elif i == base_idx: colors.append("#818cf8")
        elif v > 0.25:      colors.append("#f87171")
        elif v < 0:         colors.append("#94a3b8")
        else:               colors.append("#34d399")
    fig = go.Figure(go.Bar(x=labels, y=[v * 100 if _v(v) else 0 for v in values],
                           text=[pct(v) for v in values], textposition="outside",
                           marker_color=colors, marker_line_width=0))
    fig.update_layout(**_CHART_LAYOUT, height=280, yaxis=_PCT_AXIS,
                      xaxis=dict(gridcolor="rgba(0,0,0,0)", type="category"))
    return fig


def chart_cagr_compare(items):
    fig = go.Figure()
    for (cat, v), col in zip(items, ["#818cf8", "#34d399", "#22d3ee"]):
        if _v(v):
            fig.add_trace(go.Bar(x=[cat], y=[v * 100], text=[pct(v)], textposition="outside",
                                 marker_color=col, marker_line_width=0, showlegend=False))
    fig.update_layout(**_CHART_LAYOUT, height=280, yaxis=_PCT_AXIS,
                      xaxis=dict(gridcolor="rgba(0,0,0,0)"))
    return fig


def chart_projections(projections):
    years = [r["Year"] for r in projections]
    fcff = [r["FCFF"] / 1e9 for r in projections]
    pv = [r["PV_FCFF"] / 1e9 for r in projections]
    fig = go.Figure()
    fig.add_trace(go.Bar(name="FCFF", x=years, y=fcff, marker_line_width=0,
                         marker_color=["#c084fc" if y == "Terminal" else "#818cf8" for y in years],
                         text=[f"{v:.1f}B" for v in fcff], textposition="outside"))
    fig.add_trace(go.Bar(name="PV of FCFF", x=years, y=pv, marker_line_width=0,
                         marker_color=["#7c3aed" if y == "Terminal" else "#4338ca" for y in years],
                         text=[f"{v:.1f}B" for v in pv], textposition="outside"))
    fig.update_layout(**_CHART_LAYOUT, height=310, barmode="group",
                      legend=dict(orientation="h", y=1.08, x=0, font=dict(size=10),
                                  bgcolor="rgba(0,0,0,0)"),
                      yaxis=dict(gridcolor="#1a1a2e", zeroline=True, zerolinecolor="#374151",
                                 tickprefix=CCY, ticksuffix="B"),
                      xaxis=dict(gridcolor="rgba(0,0,0,0)"))
    return fig


def chart_heatmap(m_labels, w_labels, matrix, anchor):
    """Diverging around `anchor` (historical growth): green below it, red above it."""
    z = [[round(v * 100, 1) if _v(v) else None for v in row] for row in matrix]
    txt = [[f"{v:.1f}%" if v is not None else "N/A" for v in row] for row in z]
    fig = go.Figure(go.Heatmap(
        z=z, x=m_labels, y=w_labels, text=txt, texttemplate="%{text}",
        zmid=anchor * 100 if _v(anchor) else None,
        colorscale=[[0.0, "#166534"], [0.3, "#15803d"], [0.5, "#eab308"],
                    [0.7, "#dc2626"], [1.0, "#7f1d1d"]],
        colorbar=dict(title=dict(text="Implied CAGR %", font=dict(size=10, color="#94a3b8")),
                      tickfont=dict(size=9, color="#94a3b8"), thickness=12, len=0.8),
    ))
    fig.update_layout(**_CHART_LAYOUT, height=340,
                      xaxis=dict(title=dict(text="Operating Margin", font=dict(size=10)), type="category"),
                      yaxis=dict(title=dict(text="WACC", font=dict(size=10)), type="category"))
    return fig


# ── data cache ────────────────────────────────────────────────────────────────

@st.cache_data(ttl=1800, show_spinner=False)
def _fetch(ticker):
    return fetch_data(ticker)


# ── sidebar: assumptions ──────────────────────────────────────────────────────

def render_assumptions(raw):
    sb = st.sidebar
    sb.markdown("## ⚙️ Model Parameters")
    wacc_adj = sb.slider("WACC Adjustment (bps)", -200, 200, 0, 10,
                         help="Shift the computed WACC up or down.") / 10000
    erp_default = float(np.clip(raw["erp_prior"], 3.0 / 100, 12.0 / 100)) if (
        raw is not None and _v(raw.get("erp_prior"))) else DEFAULT_ERP
    erp = sb.slider("Equity Risk Premium (%)", 3.0, 12.0, round(erp_default * 100, 2), 0.25,
                    help="Expected return of equities over the risk-free rate. Default: Damodaran's "
                         f"implied premium for the company's country ({raw.get('erp_src') if raw else 'US'}).") / 100
    gn = sb.slider("Terminal Growth Rate (%)", 0.0, 5.0, 2.5, 0.1,
                   help="Long-run growth after the forecast horizon. Keep it at or below long-run nominal "
                        "growth of the economy (about 2 to 4%). Under the Perpetuity method it moves the "
                        "result only slightly: see the note under Terminal Value Method.") / 100
    horizon = sb.selectbox("Forecast Horizon (years)", [5, 7, 10, 15], index=1,
                           help="Number of explicit FCFF projection years (the competitive advantage period).")
    tv_label = sb.radio(
        "Terminal Value Method",
        ["Perpetuity (RONIC = WACC)", "Growing (RONIC from S2C)"],
        help="Perpetuity: growth after the horizon adds no value, as in Rappaport and "
             "Mauboussin's Expectations Investing. Growing: new capital keeps earning the "
             "company's incremental ROIC, so terminal growth adds value when ROIC > WACC.")
    if tv_label.startswith("Perpetuity"):
        sb.caption("Terminal growth moves the result only slightly under this method. Growth after the "
                   "horizon earns just the cost of capital, so it adds no value (only the extra year of "
                   "cash flow counts). Choose Growing to see its full effect.")
    else:
        sb.caption("Terminal growth now adds value in proportion to how far incremental ROIC sits above "
                   "WACC, so this method is far more sensitive to the rate. Use a modest rate.")
    mid_year = sb.checkbox("Mid-year discounting", value=True,
                           help="Cash flows arrive through the year, not all at year end.")

    margin_override = None
    if raw is not None:
        ttm_m = raw["op_margin"]
        need = ttm_m <= 0
        use = sb.checkbox("Override operating margin", value=need,
                          help="Use a steady-state target margin instead of today's. "
                               "Required when the current margin is negative.")
        if need and not use:
            sb.caption("⚠️ Current margin is negative; the model needs a target margin.")
        if use:
            default = float(np.clip(round(ttm_m * 100), 1, 60)) if ttm_m > 0 else 15.0
            margin_override = sb.slider("Target Operating Margin (%)", 1.0, 60.0, default, 0.5) / 100

    lease_lbl = sb.selectbox(
        "Lease liabilities in EV", ["Auto", "Include", "Exclude"],
        help="US GAAP operating income is after the full lease cost, so leases stay out of EV. "
             "Under IFRS 16 (UK, India, UAE, most of the world) operating income is before lease "
             "interest, so leases belong in EV. Auto chooses by the company's country.")
    margin_basis, s2c_override = "ttm", None
    if raw is not None:
        norm = raw.get("margin_norm", np.nan)
        if _v(norm) and margin_override is None:
            basis_lbl = sb.radio(
                "Margin basis",
                ["Today (TTM)", f"Normalised ({raw.get('margin_norm_years', 0)}-yr median: {norm*100:.1f}%)"],
                help="Today's margin can sit far from its usual level (cyclical peak, investment "
                     "phase, one-offs). The implied growth rate depends heavily on this choice.")
            margin_basis = "normalised" if basis_lbl.startswith("Normalised") else "ttm"
        use_s2c = sb.checkbox(
            "Override sales-to-capital", value=False,
            help=f"Measured: {raw['s2c']:.2f}x ({raw['s2c_src']}). Revenue added per unit of net "
                 "reinvestment. Noisy for firms with lumpy capex or acquisitions.")
        if use_s2c:
            s2c_override = sb.slider("Sales-to-capital (x)", 0.3, 6.0,
                                     float(np.clip(raw["s2c"], 0.3, 6.0)), 0.1)

    return dict(wacc_adj=wacc_adj, erp=erp, gn=gn, horizon=horizon, mid_year=mid_year,
                tv_method="perpetuity" if tv_label.startswith("Perpetuity") else "growing",
                margin_override=margin_override, margin_basis=margin_basis,
                s2c_override=s2c_override, leases=lease_lbl.lower())


def render_fair_value(r):
    """Fair value at the reader's own growth view, and the market cap to EV bridge, side by side."""
    left, right = st.columns([1, 1])
    with left:
        st.markdown("<div class='section-title' style='margin-top:.4rem'>Fair Value Calculator</div>",
                    unsafe_allow_html=True)
        g_user = st.slider("Your Growth Assumption (%)", -5.0, 50.0, 10.0, 0.5,
                           help="Your own revenue CAGR thesis. At the market-implied rate "
                                f"({pct(r['implied_g'])}), fair value equals today's price.") / 100
        fv = fair_value_at_growth(g_user, r, r["assumptions"])
        up = fv["upside"]
        cls = "fv-upside-pos" if (_v(up) and up >= 0) else "fv-upside-neg"
        st.markdown(f"""
        <div class='fv-box'>
          <div style='color:#8492a6;font-size:.72rem;font-weight:700;
               letter-spacing:.1em;text-transform:uppercase;margin-bottom:.4rem'>
            Implied Fair Value · {g_user*100:.1f}% Growth
          </div>
          <div class='fv-price'>{px(fv['price'])}</div>
          <div class='{cls}'>{pct(up)} vs current price</div>
          <div style='color:#7b8794;font-size:.78rem;margin-top:.4rem'>Implied EV: {bn(fv['ev'])}</div>
        </div>""", unsafe_allow_html=True)
    with right:
        st.markdown("<div class='section-title' style='margin-top:.4rem'>EV Bridge</div>",
                    unsafe_allow_html=True)
        line = "<div style='display:flex;justify-content:space-between'><span>{}</span><b style='color:{}'>{}</b></div>"
        inc_leases = r.get("lease_basis") == "included"
        rows = [("Market Cap", "#e2e8f0", bn(r["mkt_cap"])),
                ("+ Debt (incl. leases)" if inc_leases else "+ Debt (ex leases)", "#f87171", bn(r["debt"]))]
        if r["minority"]:
            rows.append(("+ Minority Interest", "#f87171", bn(r["minority"])))
        if r["preferred"]:
            rows.append(("+ Preferred", "#f87171", bn(r["preferred"])))
        rows.append(("− Cash & ST Investments", "#34d399", bn(r["cash"])))
        body = "".join(line.format(*x) for x in rows)
        st.markdown(f"""
        <div style='font-size:.85rem;color:#94a3b8;line-height:2'>
          {body}
          <hr style='border-color:#1e1e2e;margin:.3rem 0'>
          {line.format("<b>Enterprise Value</b>", "#818cf8", bn(r["ev"]))}
          <div style='color:#7b8794;font-size:.75rem;line-height:1.4;margin-top:.3rem'>
            {"Lease liabilities (" + bn(r["leases"]) + ") are included because operating income is before lease interest (IFRS 16)."
             if inc_leases else
             "Lease liabilities (" + bn(r["leases"]) + ") are excluded because operating income is already after lease expense."}
          </div>
        </div>""", unsafe_allow_html=True)


# ── main ──────────────────────────────────────────────────────────────────────

st.markdown('<div class="hero-title">Forward Forecast</div>', unsafe_allow_html=True)
st.markdown('<div class="hero-sub">Expectations Investing · Reverse DCF Engine</div>',
            unsafe_allow_html=True)

c1, c2, _ = st.columns([2.2, 1, 4])
with c1:
    ticker_in = st.text_input("Ticker", placeholder="Ticker  (e.g. AAPL, NVDA, MSFT)",
                              label_visibility="collapsed", key="ticker_input")
with c2:
    st.markdown("<div style='margin-top:.12rem'></div>", unsafe_allow_html=True)
    go_btn = st.button("Analyze")

if "raw_data" not in st.session_state:
    st.session_state.raw_data = None

to_fetch = None
if go_btn and ticker_in.strip():
    to_fetch = ticker_in.strip().upper()
elif st.session_state.get("pending_ticker"):          # set by the Screener page
    to_fetch = st.session_state.pop("pending_ticker").strip().upper()

if to_fetch:
    with st.spinner(f"Fetching live data for **{to_fetch}** …"):
        try:
            st.session_state.raw_data = _fetch(to_fetch)
        except UnsupportedCompanyError as e:
            st.error(f"**Not a fit for this model.** {e}")
            st.stop()
        except Exception as e:
            err = str(e)
            if type(e).__name__ == "YFRateLimitError" or any(
                    x in err.lower() for x in ["too many requests", "rate limit", "429"]):
                st.error("**Yahoo Finance is temporarily rate-limiting this server.** "
                         "This is common on shared cloud IPs. Wait 30 to 60 seconds and "
                         "click **Analyze** again.")
            else:
                st.error(f"**Data error:** {err}")
            st.stop()

raw = st.session_state.raw_data
params = render_assumptions(raw)

if raw is None:
    st.markdown("""
    <div style='margin:5rem auto;max-width:560px;text-align:center'>
      <div style='font-size:3rem;margin-bottom:1rem'>📈</div>
      <div style='color:#e2e8f0;font-size:1.1rem;font-weight:600;margin-bottom:.6rem'>
        Enter a ticker to decode market expectations
      </div>
      <div style='color:#7b8794;font-size:.9rem;line-height:1.8'>
        Solves the <b style='color:#818cf8'>Reverse DCF</b>: the revenue CAGR the market
        is pricing into today's stock price. Live data, FCFF model,
        margin × WACC sensitivity heatmap, and fair-value calculator.
      </div>
    </div>""", unsafe_allow_html=True)
    st.stop()

CCY = "$" if raw["currency"] == "USD" else f"{raw['currency']} "

try:
    r = compute_model(raw, **params)
except Exception as e:
    st.error(f"**Model error:** {e}")
    st.stop()

ig, horizon, gn_eff = r["implied_g"], r["assumptions"].horizon, r["assumptions"].gn_eff
# ── company header ─────────────────────────────────────────────────────────
st.markdown(f"""
<div style='margin:.6rem 0 .4rem 0'>
  <span style='color:#e2e8f0;font-size:1.25rem;font-weight:700'>{escape(r['company'])}</span>
  &nbsp;
  <span class='tag'>{escape(r['ticker'])}</span>
  <span class='tag'>{escape(r['sector'])}</span>
  <span class='tag'>{escape(r['industry'])}</span>
</div>""", unsafe_allow_html=True)

fit = r["fit"]
# ── verdict: the answer comes first ────────────────────────────────────────
long_lbl = f"{r['long_years']}-Yr Actual" if r["long_years"] >= 2 else "Multi-Yr Actual"
hist_anchor = r["g_long"] if _v(r["g_long"]) else r["g1"]
gap = (ig - hist_anchor) if (_v(ig) and _v(hist_anchor)) else None

if not _v(ig):
    narrative = r["solve_note"]
elif gap is None:
    narrative = "Insufficient historical data to benchmark against."
elif gap > 0.08:
    narrative = "High expectations embedded: the market demands a significant acceleration vs history."
elif gap > 0.03:
    narrative = "The market prices in moderate growth improvement over the historical trajectory."
elif gap < -0.08:
    narrative = "The market prices in material deceleration vs history: a potential value or distress signal."
elif gap < -0.03:
    narrative = "Implied growth trails the historical pace: cautious pricing relative to track record."
else:
    narrative = "Implied growth is broadly in line with the company's historical trajectory."

if fit["grade"] == "ROUTE" and _v(ig):
    narrative = ("Model fit is ROUTE: read this number as a diagnostic, not as what the market "
                 "expects. " + fit["hint"])

tv_str = f"&nbsp;·&nbsp; Terminal value =<b>{pct0(r['tv_pct'])}</b> of modelled EV" if _v(r["tv_pct"]) else ""
st.markdown(f"""
<div class='verdict-box'>
  <div class='verdict-label'>Core Market Verdict · Implied Revenue CAGR ({horizon}-Year Horizon)</div>
  <div class='verdict-val'>{pct(ig) if _v(ig) else "No solution"}</div>
  <div class='verdict-desc'>
    {f"The market prices <b>{pct(ig)}</b> annualised revenue growth into <b>{escape(r['company'])}</b> at a <b>{pct0(r['wacc'])}</b> WACC and <b>{pct0(r['margin'])}</b> operating margin." if _v(ig) else ""}
    &nbsp;·&nbsp; S2C: <b>{r['s2c']:.2f}x</b>
    &nbsp;·&nbsp; Terminal g: <b>{pct0(gn_eff)}</b>
    &nbsp;·&nbsp; Tax: <b>{pct0(r['tax_rate'])}</b>
    {tv_str}
    <br><br>📌 {escape(narrative)}
  </div>
</div>""", unsafe_allow_html=True)

if fit["grade"] == "A":
    st.success("**Model fit: A.** No warning flags. The implied growth rate is a fair reading "
               "of this price under the assumptions shown.")
elif fit["grade"] == "B":
    st.info("**Model fit: B (usable, read with care).**  \n" +
            "  \n".join(f"- {n}" for n in fit["notes"].values()))
else:
    st.error("**Model fit: ROUTE (do not rely on the implied growth rate).**  \n" +
             "  \n".join(f"- {n}" for n in fit["notes"].values()) +
             (f"  \n**Suggested lens:** {fit['hint']}" if fit["hint"] else ""))


# ── model valuation: your own growth view and the EV bridge ─────────────────────────────
render_fair_value(r)

st.markdown("<div style='height:.7rem'></div>", unsafe_allow_html=True)

# data and model caveats sit under the answer they qualify
for w in r["warnings"]:
    st.warning(w, icon="⚠️")

# ── KPI rows ───────────────────────────────────────────────────────────────
st.markdown("<div class='section-title'>Market Snapshot</div>", unsafe_allow_html=True)
cols = st.columns(6)
kpi(cols[0], "Stock Price", px(r["price"]), "Current")
kpi(cols[1], "Market Cap", bn(r["mkt_cap"]), "All share classes")
kpi(cols[2], "Enterprise Value", bn(r["ev"]), "Model target")
kpi(cols[3], "Revenue", bn(r["base_rev"]), r["basis"])
kpi(cols[4], "Operating Margin", pct0(r["op_margin"]),
    f"Model uses {pct0(r['margin'])} ({r['margin_src']})" if r["margin_src"] not in ("TTM", "last FY")
    else "EBIT / Revenue")
kpi(cols[5], "WACC", pct0(r["wacc"]), f"Beta {r['beta']:.2f}")

st.markdown("<div class='section-title'>Valuation & Quality Metrics</div>", unsafe_allow_html=True)
cols2 = st.columns(6)
kpi(cols2[0], "Trailing P/E", fx(r["pe_trail"]))
kpi(cols2[1], "Forward P/E", fx(r["pe_fwd"]))
kpi(cols2[2], "EV / EBITDA", fx(r["ev_ebitda"]), "Yahoo basis")
kpi(cols2[3], "FCF Yield", pct0(r["fcf_yield"]), f"FCF {bn(r['fcf'])}")
kpi(cols2[4], "Incremental ROIC", pct0(r["incr_roic"]), f"S2C {r['s2c']:.2f}x × NOPAT margin")
kpi(cols2[5], "Revenue Growth", pct(r["rev_growth_q"]), "Latest qtr, YoY")

st.markdown("<div class='section-title'>Expectations Check</div>", unsafe_allow_html=True)
cols3 = st.columns(4)
kpi(cols3[0], "No-Growth Value / EV", pct0(r["epv_ev"], 0),
    f"EPV = NOPAT ÷ WACC = {bn(r['epv'])}")
kpi(cols3[1], "Price Needs Growth For", pct0(r["growth_dependence"], 0),
    "Share of EV above no-growth value" if (_v(r["growth_dependence"]) and r["growth_dependence"] >= 0)
    else "Negative: price is below no-growth value")
kpi(cols3[2], "Plausible Growth Anchor", pct0(r["g_anchor"]),
    "Mean of long history and consensus, 0 to 20%")
kpi(cols3[3], "Margin Needed at Anchor", pct0(r["implied_margin"]),
    f"vs {pct0(r['margin'])} used in the model")

if _v(r["analyst_tgt"]):
    at, al, ah = r["analyst_tgt"], r["analyst_lo"], r["analyst_hi"]
    up_t = at / r["price"] - 1
    n_an = r.get("analyst_n")
    st.markdown(f"""
    <div style='background:#0f1a0f;border:1px solid #14532d;border-radius:8px;
         padding:.6rem 1rem;margin:.2rem 0 0 0;font-size:.8rem;color:#94a3b8'>
      🔍 &nbsp;<b style='color:#e2e8f0'>Analyst Consensus</b>
      &nbsp;·&nbsp; Target: <b style='color:#34d399'>{px(at)}</b>
      &nbsp;·&nbsp; Range: {px(al)} to {px(ah)}
      &nbsp;·&nbsp; Upside to Target: <b style='color:{"#34d399" if up_t >= 0 else "#f87171"}'>{pct(up_t)}</b>
      {f"&nbsp;·&nbsp; {n_an} analysts" if n_an else ""}
    </div>""", unsafe_allow_html=True)


# ── charts ─────────────────────────────────────────────────────────────────
m_lbls = [pct0(m) for m in r["sens_m_x"]]
w_lbls = [pct0(w) for w in r["sens_w_x"]]

st.markdown("<div class='section-title'>Sensitivity Analysis</div>", unsafe_allow_html=True)
ch1, ch2 = st.columns([3, 2])
with ch1:
    chart_title("Operating margin → required revenue CAGR")
    st.plotly_chart(chart_sensitivity(m_lbls, r["sens_m_val"]), width="stretch")
with ch2:
    chart_title("Implied vs historical revenue growth")
    st.plotly_chart(chart_cagr_compare([(f"Implied ({horizon}yr)", ig),
                                        ("Last FY", r["g1"]), (long_lbl, r["g_long"])]),
                    width="stretch")

ch3, ch4 = st.columns(2)
with ch3:
    chart_title("WACC → required revenue CAGR")
    st.plotly_chart(chart_sensitivity(w_lbls, r["sens_w_val"]), width="stretch")
with ch4:
    chart_title("Year-by-year FCFF projection (implied growth)")
    if r["projections"]:
        st.plotly_chart(chart_projections(r["projections"]), width="stretch")
    else:
        st.info("No projection: the model found no growth rate that matches the market price.")

st.markdown("<div class='section-title'>2D Sensitivity Heatmap: Implied Revenue CAGR (%) by Margin × WACC</div>",
            unsafe_allow_html=True)
anchor_txt = (f"Colours are centred on historical growth ({pct(hist_anchor)}). "
              "Green = the market asks for less growth than the company has delivered. "
              "Red = it asks for more." if _v(hist_anchor)
              else "Green = lower implied growth · Red = higher implied growth (relative to this table).")
st.markdown(f"<div style='color:#7b8794;font-size:.8rem;margin-bottom:.5rem'>{anchor_txt}</div>",
            unsafe_allow_html=True)
st.plotly_chart(chart_heatmap([pct0(m) for m in r["heat_m"]], [pct0(w) for w in r["heat_w"]],
                              r["heat"], hist_anchor), width="stretch")

# ── detailed tables ────────────────────────────────────────────────────────
st.markdown("<div class='section-title'>Detailed Output</div>", unsafe_allow_html=True)
tab1, tab2, tab3 = st.tabs(["📊 Sensitivity Matrix", "📋 DCF Projections", "📈 Historical Reality Check"])
req = f"Required {horizon}-Yr CAGR"
scen = ["-2 steps", "-1 step", "Base", "+1 step", "+2 steps"]

with tab1:
    tc1, tc2 = st.columns(2)
    with tc1:
        st.caption("Margin sensitivity (±200bps steps)")
        st.dataframe(pd.DataFrame({"Scenario": scen, "Operating Margin": m_lbls,
                                   req: [pct(v) for v in r["sens_m_val"]]}),
                     width="stretch", hide_index=True)
    with tc2:
        st.caption("WACC sensitivity (±100bps steps)")
        st.dataframe(pd.DataFrame({"Scenario": scen, "WACC": w_lbls,
                                   req: [pct(v) for v in r["sens_w_val"]]}),
                     width="stretch", hide_index=True)

with tab2:
    if r["projections"]:
        cols_ = ["Revenue", "EBIT", "NOPAT", "Reinvestment", "FCFF", "PV_FCFF"]
        st.dataframe(pd.DataFrame([{"Year": row["Year"],
                                    **{c.replace("_", " of "): bn(row[c]) if row[c] is not None else "-"
                                       for c in cols_}} for row in r["projections"]]),
                     width="stretch", hide_index=True)
        st.markdown(f"""
        <div style='font-size:.78rem;color:#8492a6;margin-top:.4rem'>
          PV of explicit FCFFs: <b style='color:#818cf8'>{bn(r['pv_fcff_sum'])}</b>
          &nbsp;·&nbsp; PV of Terminal Value: <b style='color:#c084fc'>{bn(r['pv_tv'])}</b>
          &nbsp;·&nbsp; Total Modelled EV: <b style='color:#e2e8f0'>{bn(r['total_ev_model'])}</b>
          &nbsp;·&nbsp; Terminal Value Weight: <b>{pct0(r['tv_pct'])}</b>
          <br>Terminal row: NOPAT is year {horizon + 1}; FCFF is the terminal value at year {horizon}.
        </div>""", unsafe_allow_html=True)
    else:
        st.info(r["solve_note"])

with tab3:
    def signal(h):
        if not (_v(h) and _v(ig)): return "N/A"
        return "History above implied → deceleration priced in" if h > ig \
            else "History below implied → acceleration priced in"

    st.dataframe(pd.DataFrame({
        "Metric": ["Implied Revenue CAGR (Market)", "Last FY Growth", f"{long_lbl} CAGR"],
        "Value": [pct(ig), pct(r["g1"]), pct(r["g_long"])],
        "Delta vs Implied": ["-"] + [pct(h - ig) if (_v(h) and _v(ig)) else "N/A"
                                     for h in (r["g1"], r["g_long"])],
        "Signal": ["-", signal(r["g1"]), signal(r["g_long"])],
    }), width="stretch", hide_index=True)

# ── model assumptions ──────────────────────────────────────────────────────
wp = r["wacc_parts"]
st.markdown("<div class='section-title'>Model Assumptions</div>", unsafe_allow_html=True)
items = [
    ("Horizon", f"{horizon} Years"),
    ("Terminal Growth", pct0(gn_eff)),
    ("Terminal Method", "RONIC = WACC" if params["tv_method"] == "perpetuity" else "RONIC from S2C"),
    ("Risk-Free Rate", f"{pct0(wp['rf'], 2)} · {r['rf_src']}"),
    ("ERP", f"{pct0(wp['erp'], 2)} · {r.get('erp_src') or 'user'}"),
    ("Cost of Equity", f"{pct0(wp['ke'])} · beta {wp['beta']:.2f}"),
    ("Pre-tax Kd", pct0(wp["kd_pre"])),
    ("Equity Weight", pct0(wp["we"])),
    ("Sales-to-Capital", f"{r['s2c']:.2f}x · {r['s2c_src']}"),
    ("Discounting", "Mid-year" if params["mid_year"] else "Year-end"),
]
for chunk in (items[:5], items[5:]):
    for col, (lbl, val) in zip(st.columns(5), chunk):
        col.markdown(f"""<div class='kpi-card'><div class='kpi-label'>{lbl}</div>
        <div style='color:#c084fc;font-size:.95rem;font-weight:700;margin-top:.1rem'>{val}</div>
        </div>""", unsafe_allow_html=True)

st.markdown(f"""
<div style='color:#7b8794;font-size:.75rem;text-align:center;margin-top:1.5rem'>
  For informational purposes only. Not investment advice.
  Data via Yahoo Finance / yfinance. {horizon}-year FCFF reverse DCF solved with Brent's method.
</div>""", unsafe_allow_html=True)
