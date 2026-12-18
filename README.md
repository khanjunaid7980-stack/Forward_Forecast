# Forward Forecast

A reverse DCF in the style of Rappaport and Mauboussin's *Expectations Investing*.
Instead of forecasting cash flows to get a price, it starts from today's price and
solves for the revenue CAGR the market is already pricing in.

## Run

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Test

```bash
pip install -r requirements-dev.txt
pytest
```

Tests run offline on synthetic data and a fake yfinance.

## How the model works

| Step | Method |
|---|---|
| Target | Market EV = market cap + debt (ex leases) + minority interest + preferred - cash |
| Base year | TTM revenue and operating income (last fiscal year if quarters are incomplete) |
| Cash flow | FCFF = NOPAT - reinvestment, where reinvestment = change in revenue / sales-to-capital |
| Sales-to-capital | Change in revenue / (capex - D&A + working capital build + acquisitions), last 3 fiscal years |
| WACC | CAPM cost of equity (live 10Y Treasury, adjustable ERP) and cost of debt from interest expense / debt |
| Terminal value | Default: NOPAT(T+1) / WACC (growth after the horizon adds no value). Option: growing perpetuity with reinvestment = g / incremental ROIC |
| Solve | Grid scan, then Brent's method, for the growth rate where modelled EV = market EV |
| Earnings power value | EPV = NOPAT / WACC: what the business is worth if it never grows. `1 - EPV / EV` is the share of today's price that depends on growth |
| Margin needed | The mirror solve: the operating margin that reproduces the price at a plausible growth rate (mean of long history and consensus, 0 to 20%) |
| Fit gate | Grades each result A, B or ROUTE with reason codes (see below) |

## Fit gate

A growth-solving reverse DCF only makes sense for some companies. After every run the
model grades itself:

| Grade | Meaning |
|---|---|
| A | No flags. The implied growth rate is a fair reading of the price under the stated assumptions. |
| B | Usable, with soft flags: terminal value over 90% of EV, sales-to-capital defaulted or on its clip limit, margin far from its multi-year median, beta floored, WACC clamped, quarterly data incomplete. |
| ROUTE | Do not read the growth number as a forecast. Hard flags: no solution, loss-making, incremental ROIC below WACC, terminal value over 100% of EV. The app suggests another lens (for example solve for the margin instead). |

The sidebar lets you switch the margin basis (today versus multi-year median) and
override sales-to-capital, which are the two inputs the answer is most sensitive to.

## Known limits

- Not suitable for banks, insurers or brokers; the app refuses them.
- Loss-making companies need a target operating margin (sidebar override).
- When incremental ROIC is below WACC, growth destroys value and the implied
  growth rate reads backwards. The app warns when this happens.
- Data comes from Yahoo Finance and inherits its gaps and errors.
- Leases are excluded from debt (a US GAAP convention). For IFRS filers (UK, India,
  UAE, most of the world) this understates EV. A switch is planned.
- The risk-free rate is the US 10Y yield for every currency. Non-USD names are
  discounted with a USD rate until currency-matched rates are added.
