# Does the Forward Forecast rank predict returns?

**Short answer: no. In this test the rank did not predict returns.**

Across 55 quarter-ends (March 2013 to September 2026) and about 200 ranked names per quarter, the average rank IC of the score against the next 12 months was -0.005 (t -0.2). Against the next 3 and 6 months it was 0.001 and -0.005. A random re-ranking did at least as well 70% of the time. The best fifth by score returned 14.8% over 12 months against 16.6% for the worst fifth (Q5 minus Q1 of -1.9%, t -1.1). Neither half of the score works on its own. The 2013 to 2020 sample and the 2021 onwards sample each show nothing significant, and the sign flips between them, which is what noise looks like.

**Why, as far as the data can say**
- The score is a cheapness signal, and in US large caps between 2013 and 2026 cheap did not clearly beat expensive. A plain earnings yield (NOPAT over EV) scored an IC of +0.042 (t 1.2), which is positive but not significant.
- The score divides earnings by a beta-based cost of capital. Doing that to the plain earnings yield removes almost all of its IC (0.042 becomes 0.007), because high-beta names did better in this period. That is a hypothesis for the next version, not a fix: it must be tested on data this run did not use before anyone trusts it.
- The score penalises names whose price depends on growth, and those were the best group. The worst-ranked fifth earned the highest return (16.6%).

**What looked better, as exploratory checks only**
- Smaller companies (IC +0.073 at 12 months, t 3.8). Survivorship bias flatters small members of an index that only contains survivors, so do not lean on this.
- Lower share dilution (IC +0.069, t 2.8): companies that shrank their share count did better. Roughly twenty exploratory measures were looked at, so one or two clearing t of 2.5 is within what chance produces. It is a hypothesis to test next, not a finding.

**The quality flags did not help.** Names the quality gate marked RED returned 18.2% over 12 months against 14.8% for OK. Survivorship probably explains much of that, since the companies that failed are not in the sample, so it does not show they are safe. The Beneish flag pointed the wrong way (flagged names did better, likely because it picks up fast growth).

**What this means for using the tool**
- Treat it as an expectations diagnostic and a way to decide what to research first: what the price assumes, how much of the value needs growth, whether the model fits the business. Do not treat the rank as a return forecast or buy from the top of it.
- The fit grades measure how well the model suits a company, not how good the stock is. Names routed away did not underperform either.
- Nothing here tests India, the UAE, the UK, small caps, a consensus-based anchor, or 10-year outcomes.

**Sample.** 55 quarter-ends from 2013-03-31 to 2026-09-30; 16163 company-quarters could be built from filings and 10983 were ranked (fit grade A or B), about 200 names per quarter. Universe: non-financial S&P 500 members from the date they joined the index. Development sample: 2013 to 2020. Holdout: 2021 onwards.

## Rank IC against the 3m forward return

IC is the Spearman correlation between a signal and the next return across names, computed each quarter and averaged. A positive number means the names the signal likes did better. About 0.02 is a useful signal in practice and 0.05 a strong one. The t-statistic uses Newey-West errors because 6 and 12 month returns overlap between quarters.

| Signal | Mean IC | t | 95% bootstrap CI | Quarters positive | Development | Holdout |
|---|---|---|---|---|---|---|
| score | 0.001 | 0.07 | -0.028 to 0.035 | 48% | 0.008 (t 0.3) | -0.009 (t -0.3) |
| gap only | -0.000 | -0.01 | -0.029 to 0.031 | 48% | 0.004 (t 0.2) | -0.007 (t -0.3) |
| growth dependence only | 0.000 | 0.02 | -0.031 to 0.034 | 44% | 0.010 (t 0.4) | -0.013 (t -0.3) |
| earnings yield (NOPAT/EV) | 0.025 | 1.15 | -0.023 to 0.064 | 61% | 0.037 (t 1.1) | 0.008 (t 0.3) |
| FCF yield | 0.018 | 1.01 | -0.020 to 0.044 | 57% | 0.035 (t 1.4) | -0.007 (t -0.3) |
| momentum 12-1 | -0.000 | -0.02 | -0.041 to 0.037 | 54% | -0.020 (t -0.7) | 0.028 (t 0.7) |
| Piotroski F | -0.002 | -0.19 | -0.025 to 0.015 | 48% | -0.012 (t -0.8) | 0.011 (t 0.6) |
| small size | 0.039 | 3.02 | 0.020 to 0.067 | 63% | 0.060 (t 3.3) | 0.009 (t 0.7) |

## Rank IC against the 6m forward return

IC is the Spearman correlation between a signal and the next return across names, computed each quarter and averaged. A positive number means the names the signal likes did better. About 0.02 is a useful signal in practice and 0.05 a strong one. The t-statistic uses Newey-West errors because 6 and 12 month returns overlap between quarters.

| Signal | Mean IC | t | 95% bootstrap CI | Quarters positive | Development | Holdout |
|---|---|---|---|---|---|---|
| score | -0.005 | -0.21 | -0.041 to 0.040 | 45% | 0.000 (t 0.0) | -0.012 (t -0.3) |
| gap only | -0.010 | -0.50 | -0.049 to 0.036 | 42% | -0.006 (t -0.2) | -0.017 (t -0.6) |
| growth dependence only | 0.000 | 0.01 | -0.039 to 0.045 | 49% | 0.006 (t 0.2) | -0.009 (t -0.2) |
| earnings yield (NOPAT/EV) | 0.032 | 1.04 | -0.036 to 0.091 | 57% | 0.042 (t 0.9) | 0.017 (t 0.5) |
| FCF yield | 0.024 | 1.07 | -0.023 to 0.066 | 57% | 0.041 (t 1.1) | -0.002 (t -0.1) |
| momentum 12-1 | -0.006 | -0.17 | -0.071 to 0.047 | 53% | -0.022 (t -0.6) | 0.020 (t 0.4) |
| Piotroski F | -0.006 | -0.43 | -0.034 to 0.016 | 49% | -0.015 (t -0.9) | 0.007 (t 0.3) |
| small size | 0.051 | 2.98 | 0.024 to 0.089 | 70% | 0.074 (t 3.1) | 0.015 (t 1.0) |

## Rank IC against the 12m forward return

IC is the Spearman correlation between a signal and the next return across names, computed each quarter and averaged. A positive number means the names the signal likes did better. About 0.02 is a useful signal in practice and 0.05 a strong one. The t-statistic uses Newey-West errors because 6 and 12 month returns overlap between quarters.

| Signal | Mean IC | t | 95% bootstrap CI | Quarters positive | Development | Holdout |
|---|---|---|---|---|---|---|
| score | -0.005 | -0.23 | -0.053 to 0.039 | 35% | -0.022 (t -0.9) | 0.022 (t 0.5) |
| gap only | -0.018 | -0.66 | -0.070 to 0.030 | 39% | -0.029 (t -0.8) | 0.002 (t 0.1) |
| growth dependence only | 0.007 | 0.26 | -0.045 to 0.054 | 51% | -0.011 (t -0.4) | 0.036 (t 0.7) |
| earnings yield (NOPAT/EV) | 0.042 | 1.16 | -0.036 to 0.102 | 53% | 0.030 (t 0.6) | 0.061 (t 1.7) |
| FCF yield | 0.026 | 0.92 | -0.036 to 0.075 | 53% | 0.028 (t 0.6) | 0.023 (t 1.4) |
| momentum 12-1 | -0.033 | -0.92 | -0.110 to 0.036 | 47% | -0.021 (t -0.5) | -0.054 (t -0.8) |
| Piotroski F | -0.011 | -0.77 | -0.036 to 0.015 | 43% | -0.004 (t -0.2) | -0.022 (t -0.9) |
| small size | 0.073 | 3.78 | 0.039 to 0.117 | 82% | 0.102 (t 4.0) | 0.023 (t 2.0) |

## Quintile returns

Each quarter the ranked names are split into five equal groups by score. Q5 is the group the score likes best. Returns are equal-weighted averages of the following 3, 6 or 12 months, before costs.

| Horizon | Q1 (worst) | Q2 | Q3 | Q4 | Q5 (best) | Q5 minus Q1 | t (NW) | Quarters Q5 > Q1 |
|---|---|---|---|---|---|---|---|---|
| 3m | 3.7% | 3.1% | 3.7% | 3.7% | 3.6% | -0.1% | -0.22 | 48% |
| 6m | 7.9% | 6.4% | 7.2% | 7.3% | 7.0% | -0.8% | -0.75 | 40% |
| 12m | 16.6% | 13.1% | 14.0% | 14.7% | 14.8% | -1.9% | -1.09 | 39% |

## Is it just a value factor? Fama-MacBeth with controls (12m)

Each quarter the 12 month return is regressed on percentile ranks of the listed signals. The slope is the return gap between the lowest and highest ranked name for that signal, holding the others equal. If the score is only repackaged cheapness or momentum, its slope falls to zero once those are included.

| Specification | Regressor | Slope | t (NW) |
|---|---|---|---|
| Score alone | score | -1.4% | -0.61 |
| Score + earnings yield + FCF yield | score | -19.4% | -1.70 |
| Score + earnings yield + FCF yield | nopat_yield | 23.7% | 1.71 |
| Score + earnings yield + FCF yield | fcf_yield | -3.9% | -1.02 |
| Score + all controls | score | -17.7% | -1.57 |
| Score + all controls | nopat_yield | 21.6% | 1.55 |
| Score + all controls | fcf_yield | -3.1% | -0.79 |
| Score + all controls | momentum | -0.4% | -0.13 |
| Score + all controls | piotroski | -0.7% | -0.70 |
| Score + all controls | small | 5.1% | 2.23 |

## Robustness

| Check | Mean IC (12m) | t | Note |
|---|---|---|---|
| Shipped score | -0.005 | -0.23 | baseline |
| Sector-neutral (rank within sector) | 0.006 | 0.22 | removes sector bets |
| Damodaran priors off | 0.016 | 0.81 | priors are a 2026 snapshot |
| Quality RED names removed | -0.003 | -0.12 | does the quality gate help? |
| Permutation p-value | | | share of 300 random rankings with a mean IC at least as high: 0.701 |

### By fit grade and quality (12m forward return, equal-weighted)

| Group | Company-quarters | Mean 12m return | Median |
|---|---|---|---|
| All built names | 14598 | 15.5% | 11.8% |
| Grade A | 2259 | 15.2% | 11.3% |
| Grade B | 7706 | 14.5% | 11.8% |
| Grade ROUTE (unranked) | 4633 | 17.2% | 12.2% |
| Quality OK | 10583 | 14.8% | 11.8% |
| Quality CAUTION | 2209 | 16.4% | 11.0% |
| Quality RED | 1804 | 18.2% | 13.0% |

### Score IC by calendar year (12m)

| Year of rebalance | Quarters | Score IC | Earnings yield IC |
|---|---|---|---|
| 2013 | 4 | 0.097 | 0.164 |
| 2014 | 4 | -0.034 | -0.103 |
| 2015 | 4 | -0.068 | -0.050 |
| 2016 | 4 | -0.089 | 0.282 |
| 2017 | 4 | -0.067 | 0.008 |
| 2018 | 4 | -0.029 | -0.118 |
| 2019 | 4 | -0.132 | -0.108 |
| 2020 | 4 | 0.146 | 0.165 |
| 2021 | 4 | 0.178 | 0.138 |
| 2022 | 4 | -0.065 | 0.065 |
| 2023 | 4 | -0.094 | -0.045 |
| 2024 | 4 | 0.011 | -0.000 |
| 2025 | 3 | 0.102 | 0.175 |

## Exploratory, added after seeing the results above

These were not specified in advance, so they are explanations to test next, not findings. Longer horizons are included because an intrinsic-value signal may need more than a year to pay.

| Signal | Horizon | Mean IC | t (NW) |
|---|---|---|---|
| score | 24m | 0.003 | 0.08 |
| growth dependence only | 24m | 0.007 | 0.18 |
| earnings yield (NOPAT/EV) | 24m | 0.047 | 1.44 |
| small size | 24m | 0.083 | 3.25 |
| score | 36m | -0.014 | -0.33 |
| growth dependence only | 36m | -0.023 | -0.53 |
| earnings yield (NOPAT/EV) | 36m | 0.045 | 1.71 |
| small size | 36m | 0.073 | 2.80 |

| Variant of the earnings yield | Mean IC (12m) | t (NW) |
|---|---|---|
| NOPAT / EV | 0.042 | 1.16 |
| NOPAT / EV / WACC (what the score uses) | 0.007 | 0.26 |
| Low WACC | -0.092 | -1.35 |
| High beta | 0.064 | 0.87 |

| Score quintile (5 = best) | Mean 12m | Median 12m | Lost more than 30% | Gained more than 30% | Average beta |
|---|---|---|---|---|---|
| 1 | 16.4% | 13.0% | 4.7% | 25.3% | 1.07 |
| 2 | 13.1% | 9.9% | 4.0% | 20.6% | 0.99 |
| 3 | 13.8% | 11.3% | 4.3% | 22.4% | 0.91 |
| 4 | 14.6% | 11.5% | 4.2% | 25.5% | 0.91 |
| 5 | 14.6% | 12.0% | 5.3% | 26.2% | 0.96 |

| Quality and dilution measure | Direction | Mean IC (12m) | t (NW) |
|---|---|---|---|
| Piotroski F | + | -0.011 | -0.77 |
| Altman Z'' (higher is safer) | + | 0.014 | 0.38 |
| Beneish M (lower is cleaner) | - | -0.029 | -2.45 |
| Accruals (lower is better) | - | -0.011 | -0.83 |
| Share dilution, 3 years (lower is better) | - | 0.069 | 2.82 |
| Interest cover (higher is better) | + | -0.013 | -0.34 |

## What this does and does not show

- **Survivorship bias.** The sample is today's S&P 500. Companies that failed or were bought and left the index are missing, which flatters anything that buys cheap or troubled names. Names are only included from the date they joined the index, which removes the opposite problem (buying names because they were later added).
- **No point-in-time analyst estimates.** The plausible-growth anchor here uses reported history only. The live app can also use consensus, which this test did not evaluate.
- **The base rate column is not tested.** It is computed from full-history windows that include the future, so using it here would leak.
- **Prices and costs.** Yahoo adjusted closes, equal weights, no trading costs or taxes. Quintile spreads that look large may not survive turnover.
- **Few independent observations.** About 50 quarters. Overlapping 6 and 12 month returns are corrected with Newey-West errors, but the effective sample is small, so treat a t-statistic near 2 as suggestive rather than settled.
- **Large-cap US only.** Nothing here speaks to India, the UAE or small caps, where the same code runs but has not been tested.
- **Not advice.** This is a test of a screening heuristic, not a recommendation to buy anything.
