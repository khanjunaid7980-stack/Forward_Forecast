# Forward Forecast

A reverse DCF in the style of Rappaport and Mauboussin's *Expectations Investing*.
Instead of forecasting cash flows to get a price, it starts from today's price and
solves for the revenue CAGR the market is already pricing in.

## Run

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Screener

The deep-dive page analyses one ticker live. The **Screener** page (sidebar) shows a
ranked table for a whole universe. It reads `data/screen.csv`, which a batch job writes,
so it never calls Yahoo and cannot be rate limited.

```bash
python screener.py                                   # data/universe/starter.csv -> data/screen.csv
python screener.py --tickers AAPL,KO,NKE --out /tmp/x    # a quick custom run
```

| Piece | What it does |
|---|---|
| `data/universe/starter.csv` | Tickers to screen (US, India, UAE, UK starter set). Edit freely; only a `ticker` column is required. |
| `screener.py` | Runs the model per ticker, grades the fit, scores and ranks, writes `data/screen.csv` and a dated copy in `data/history/`. |
| `pages/1_Screener.py` | Filters, ranked table, per-name explanation, and a button that opens the deep dive. |
| `.github/workflows/weekly.yml` | Runs the batch every Saturday and commits the output. Start it by hand from the Actions tab the first time. |

How the rank works: for every A and B name, `score` is the average percentile of
(1) a small gap between implied growth and the plausible anchor and (2) a small share of
EV that depends on growth. A names rank above B names. ROUTE names, failures and names
without a growth history are listed but not ranked. **The score is a heuristic. A
walk-forward test (see below and `docs/BACKTEST.md`) found no evidence that it predicts
returns.** Use the table to see what each price assumes and to decide what to research,
not what to buy.

Behaviour you should know about:
- A failed fetch keeps the previous values and marks the row `stale`, with its old date.
- After 8 refused requests in a row the run stops early (Yahoo often blocks shared cloud
  IPs, and a blocked request surfaces as "No data found"). If the weekly job keeps
  failing, run `python screener.py` on your own computer and commit `data/`.
- GitHub pauses scheduled workflows on a public repository after 60 days without
  repository activity. Re-enable it from the Actions tab if that happens.

## Priors, local rates and leases (Tier 2)

`priors.py` holds free reference data, committed as CSVs in `data/priors/` so the app and
batch job need no extra network access. Refresh them yearly (Damodaran updates in January)
with `python priors.py --refresh`.

| Input | Source | Used for |
|---|---|---|
| Industry unlevered beta | Damodaran `betas.xls` | Beta = average of the Blume-adjusted raw beta and the industry beta re-levered at the company's own debt to equity |
| Industry sales / invested capital | Damodaran `capex.xls` | Replaces the measured sales-to-capital when it is defaulted or on its clip limit (flag `S2C_PRIOR`) |
| Implied ERP and country premiums | Damodaran `ERPbymonth.xlsx`, `ctryprem.xlsx` | Equity risk premium by company country; US 4.46% (Jan 2026 update) |
| Local 10y yields | FRED (OECD), 14 currencies | Risk-free rate for INR, GBP, EUR and others: local yield less the country's default spread |

Pegged currencies (AED, SAR, HKD and others) use the US yield with the country premium.
A currency with no fresh local yield falls back to the US yield and is flagged `RF_FALLBACK`.

**Leases.** US GAAP operating income is after the full lease cost, so leases stay out of EV.
IFRS 16 operating income is before lease interest, so leases belong in EV. The sidebar
switch defaults to Auto: include for any company whose country is not the United States.

**Banks and insurers** are no longer refused. `financials.py` reads them through the
justified price to book identity, `P/B = (ROE - g) / (Ke - g)`, and reports the ROE the
price needs against the median ROE delivered. They are ranked separately in the screener.

## SEC filings, quality gates and base rates (Tier 3)

- `edgar.py` rebuilds what an investor could see on any past date from SEC company facts
  (free, no key). Each number carries its filing date, so `build_data(facts, asof, price)`
  returns the same `data` dict the Yahoo path does, with nothing from the future in it.
  TTM is fiscal year plus year to date minus prior year to date. Banks and filers that never
  tag operating income are handled (pretax plus interest is the stand-in, flagged).
  `python edgar.py` downloads the S&P 500 into `data/edgar/` (git-ignored, about 20 MB).
- The screener now uses EDGAR for US names that have an SEC identifier (all S&P 500 names are
  matched automatically) and Yahoo for the rest. `--source yahoo` restores the old path.
  Yahoo's price endpoint is still needed for price and beta, but not its `info` endpoint,
  which is the one that has been blocking cloud IPs.
- `quality.py`: Piotroski F, Altman Z'', Beneish M, Sloan accruals, share dilution and
  interest cover, as flags beside the valuation, not inside the score.
- `baserates.py`: of S&P 500 companies of similar size, what share sustained the growth the
  price needs for 10 years. A ceiling, because only survivors are in the sample.

## Confirmation signals (Tier 4)

`signals.py` gathers context to read beside the valuation. None of it enters the rank, because
the backtest found no evidence that the rank predicts returns, and only share dilution has any
test behind it (exploratory).

| Signal | Source | Tested |
|---|---|---|
| Share dilution, buyback yield | SEC filings | Exploratory backtest, IC +0.065 (t 2.6) |
| Analyst EPS revisions, 30 days | Yahoo | No |
| Insider open-market purchases, 180 days | Yahoo | No |
| US sector job postings, year on year | Indeed Hiring Lab (GitHub) | No |
| Your own series | `data/alt/<TICKER>.csv` | No |
| Yield curve, high-yield spread, unemployment | FRED | Market context only |

**Your own series.** Drop a CSV with columns `date,value` (and optionally `name`) at
`data/alt/<TICKER>.csv`, with a dot in the ticker written as an underscore (`SALIK_AE.csv`).
The screener compares the last three months with the same months a year earlier and sets that
against reported revenue growth. This is the hook for a toll-trip or card-spend nowcast.

`python screener.py --confirm` adds the signals to a run; `python signals.py --refresh`
updates the job postings and market context (the weekly workflow does both).

## Does the rank predict returns? (Tier 5)

Short answer: no evidence that it does. `backtest.py` re-ran the shipped screener at 55
quarter-ends (2013 to 2026) on what had been filed by each date, for the non-financial S&P 500,
and compared the rank with the next 3, 6 and 12 months. Mean rank IC was 0.000, -0.008 and
-0.012; a random ranking matched it 92% of the time. Full tables, caveats and the plain-English
reading are in `docs/BACKTEST.md`. Treat the screener as an expectations diagnostic and a
research-prioritisation funnel, not a return forecast.

    python backtest.py download   # prices (Yahoo) and filings (SEC), about 2 minutes
    python backtest.py run        # builds data/backtest/panel.csv.gz, about 3 minutes
    python backtest.py report     # writes docs/BACKTEST.md

## Test

```bash
pip install -r requirements-dev.txt
pytest
```

Tests run offline on synthetic data, a fake yfinance, and the Streamlit pages headless.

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
- The Damodaran priors are a January 2026 snapshot and US centred. Industry mapping from
  Yahoo's industry names is rule based; an unmapped name falls back to its sector.
- Lease treatment is chosen by country, not by the filer's accounting standard. A
  Canadian company reporting under US GAAP is treated as IFRS unless you switch it.
