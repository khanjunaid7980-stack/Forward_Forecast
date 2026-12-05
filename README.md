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

## Known limits

- Not suitable for banks, insurers or brokers; the app refuses them.
- Loss-making companies need a target operating margin (sidebar override).
- When incremental ROIC is below WACC, growth destroys value and the implied
  growth rate reads backwards. The app warns when this happens.
- Data comes from Yahoo Finance and inherits its gaps and errors.
