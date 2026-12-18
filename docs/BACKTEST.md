# Does the Forward Forecast rank predict returns?

**Short answer: no. In this test the rank did not predict returns.**

Across 55 quarter-ends (March 2013 to September 2026) and about 208 ranked names per quarter, the average rank IC of the score against the next 12 months was -0.012 (t -0.5). Against the next 3 and 6 months it was 0.000 and -0.008. A random re-ranking did at least as well 92% of the time. The best fifth by score returned 14.7% over 12 months against 16.6% for the worst fifth (Q5 minus Q1 of -1.8%, t -1.1). Neither half of the score works on its own. The 2013 to 2020 sample and the 2021 onwards sample each show nothing significant, and the sign flips between them, which is what noise looks like.

**Why, as far as the data can say**
- The score is a cheapness signal, and in US large caps between 2013 and 2026 cheap did not clearly beat expensive. A plain earnings yield (NOPAT over EV) scored an IC of +0.036 (t 1.1), which is positive but not significant.
- The score divides earnings by a beta-based cost of capital. Doing that to the plain earnings yield removes all of its IC (0.036 becomes -0.001), because high-beta names did better in this period. That is a hypothesis for the next version, not a fix: it must be tested on data this run did not use before anyone trusts it.
- The score penalises names whose price depends on growth, and those were the best group. The worst-ranked fifth earned the highest return (16.3%).

**What looked better, as exploratory checks only**
- Smaller companies (IC +0.066 at 12 months, t 3.5). Survivorship bias flatters small members of an index that only contains survivors, so do not lean on this.
- Lower share dilution (IC +0.065, t 2.6): companies that shrank their share count did better. Roughly twenty exploratory measures were looked at, so one or two clearing t of 2.5 is within what chance produces. It is a hypothesis to test next, not a finding.

**The quality flags did not help.** Names the quality gate marked RED returned 18.0% over 12 months against 14.9% for OK. Survivorship probably explains much of that, since the companies that failed are not in the sample, so it does not show they are safe. The Beneish flag pointed the wrong way (flagged names did better, likely because it picks up fast growth).

**What this means for using the tool**
- Treat it as an expectations diagnostic and a way to decide what to research first: what the price assumes, how much of the value needs growth, whether the model fits the business. Do not treat the rank as a return forecast or buy from the top of it.
- The fit grades measure how well the model suits a company, not how good the stock is. Names routed away did not underperform either.
- Nothing here tests India, the UAE, the UK, small caps, a consensus-based anchor, or 10-year outcomes.

**Sample.** 55 quarter-ends from 2013-03-31 to 2026-09-30; 17223 company-quarters could be built from filings and 11427 were ranked (fit grade A or B), about 208 names per quarter. Universe: non-financial S&P 500 members from the date they joined the index. Development sample: 2013 to 2020. Holdout: 2021 onwards.

## Rank IC against the 3m forward return

IC is the Spearman correlation between a signal and the next return across names, computed each quarter and averaged. A positive number means the names the signal likes did better. About 0.02 is a useful signal in practice and 0.05 a strong one. The t-statistic uses Newey-West errors because 6 and 12 month returns overlap between quarters.

| Signal | Mean IC | t | 95% bootstrap CI | Quarters positive | Development | Holdout |
|---|---|---|---|---|---|---|
| score | -0.000 | -0.02 | -0.031 to 0.032 | 48% | 0.002 (t 0.1) | -0.004 (t -0.1) |
| gap only | -0.002 | -0.10 | -0.031 to 0.031 | 48% | -0.002 (t -0.1) | -0.000 (t -0.0) |
| growth dependence only | 0.001 | 0.06 | -0.030 to 0.034 | 44% | 0.009 (t 0.4) | -0.010 (t -0.3) |
| earnings yield (NOPAT/EV) | 0.027 | 1.28 | -0.018 to 0.064 | 59% | 0.037 (t 1.2) | 0.012 (t 0.4) |
| FCF yield | 0.019 | 1.01 | -0.019 to 0.046 | 54% | 0.038 (t 1.4) | -0.009 (t -0.4) |
| momentum 12-1 | 0.002 | 0.07 | -0.043 to 0.043 | 56% | -0.017 (t -0.6) | 0.029 (t 0.7) |
| Piotroski F | -0.003 | -0.25 | -0.030 to 0.015 | 52% | -0.013 (t -0.8) | 0.011 (t 0.5) |
| small size | 0.037 | 2.84 | 0.017 to 0.068 | 61% | 0.058 (t 3.1) | 0.007 (t 0.6) |

## Rank IC against the 6m forward return

IC is the Spearman correlation between a signal and the next return across names, computed each quarter and averaged. A positive number means the names the signal likes did better. About 0.02 is a useful signal in practice and 0.05 a strong one. The t-statistic uses Newey-West errors because 6 and 12 month returns overlap between quarters.

| Signal | Mean IC | t | 95% bootstrap CI | Quarters positive | Development | Holdout |
|---|---|---|---|---|---|---|
| score | -0.008 | -0.35 | -0.045 to 0.037 | 49% | -0.011 (t -0.4) | -0.003 (t -0.1) |
| gap only | -0.011 | -0.54 | -0.052 to 0.035 | 40% | -0.015 (t -0.5) | -0.006 (t -0.2) |
| growth dependence only | -0.002 | -0.10 | -0.039 to 0.041 | 47% | -0.002 (t -0.1) | -0.002 (t -0.0) |
| earnings yield (NOPAT/EV) | 0.031 | 1.09 | -0.032 to 0.086 | 58% | 0.035 (t 0.8) | 0.025 (t 0.7) |
| FCF yield | 0.021 | 0.90 | -0.028 to 0.063 | 60% | 0.037 (t 1.0) | -0.004 (t -0.2) |
| momentum 12-1 | -0.002 | -0.07 | -0.069 to 0.054 | 51% | -0.016 (t -0.4) | 0.018 (t 0.3) |
| Piotroski F | -0.006 | -0.42 | -0.035 to 0.016 | 49% | -0.014 (t -0.8) | 0.006 (t 0.2) |
| small size | 0.046 | 2.72 | 0.019 to 0.085 | 74% | 0.069 (t 2.8) | 0.012 (t 0.7) |

## Rank IC against the 12m forward return

IC is the Spearman correlation between a signal and the next return across names, computed each quarter and averaged. A positive number means the names the signal likes did better. About 0.02 is a useful signal in practice and 0.05 a strong one. The t-statistic uses Newey-West errors because 6 and 12 month returns overlap between quarters.

| Signal | Mean IC | t | 95% bootstrap CI | Quarters positive | Development | Holdout |
|---|---|---|---|---|---|---|
| score | -0.012 | -0.50 | -0.060 to 0.032 | 31% | -0.035 (t -1.3) | 0.027 (t 0.7) |
| gap only | -0.021 | -0.73 | -0.076 to 0.028 | 37% | -0.038 (t -0.9) | 0.008 (t 0.3) |
| growth dependence only | -0.001 | -0.05 | -0.050 to 0.044 | 45% | -0.025 (t -1.1) | 0.039 (t 0.9) |
| earnings yield (NOPAT/EV) | 0.036 | 1.09 | -0.038 to 0.094 | 51% | 0.018 (t 0.4) | 0.067 (t 2.0) |
| FCF yield | 0.020 | 0.79 | -0.037 to 0.063 | 57% | 0.024 (t 0.6) | 0.015 (t 1.1) |
| momentum 12-1 | -0.023 | -0.66 | -0.099 to 0.046 | 49% | -0.008 (t -0.2) | -0.050 (t -0.7) |
| Piotroski F | -0.011 | -0.89 | -0.034 to 0.012 | 45% | -0.003 (t -0.2) | -0.025 (t -1.0) |
| small size | 0.066 | 3.46 | 0.032 to 0.109 | 78% | 0.092 (t 3.5) | 0.023 (t 2.0) |

## Quintile returns

Each quarter the ranked names are split into five equal groups by score. Q5 is the group the score likes best. Returns are equal-weighted averages of the following 3, 6 or 12 months, before costs.

| Horizon | Q1 (worst) | Q2 | Q3 | Q4 | Q5 (best) | Q5 minus Q1 | t (NW) | Quarters Q5 > Q1 |
|---|---|---|---|---|---|---|---|---|
| 3m | 3.6% | 3.4% | 3.4% | 3.7% | 3.7% | 0.1% | 0.08 | 50% |
| 6m | 7.7% | 6.9% | 6.9% | 7.0% | 7.2% | -0.5% | -0.45 | 42% |
| 12m | 16.6% | 13.4% | 13.9% | 14.6% | 14.7% | -1.8% | -1.07 | 29% |

## Is it just a value factor? Fama-MacBeth with controls (12m)

Each quarter the 12 month return is regressed on percentile ranks of the listed signals. The slope is the return gap between the lowest and highest ranked name for that signal, holding the others equal. If the score is only repackaged cheapness or momentum, its slope falls to zero once those are included.

| Specification | Regressor | Slope | t (NW) |
|---|---|---|---|
| Score alone | score | -1.6% | -0.70 |
| Score + earnings yield + FCF yield | score | -17.8% | -1.70 |
| Score + earnings yield + FCF yield | nopat_yield | 21.9% | 1.67 |
| Score + earnings yield + FCF yield | fcf_yield | -4.3% | -1.12 |
| Score + all controls | score | -16.1% | -1.55 |
| Score + all controls | nopat_yield | 20.1% | 1.51 |
| Score + all controls | fcf_yield | -3.4% | -0.86 |
| Score + all controls | momentum | 0.5% | 0.16 |
| Score + all controls | piotroski | -0.7% | -0.76 |
| Score + all controls | small | 4.3% | 1.80 |

## Robustness

| Check | Mean IC (12m) | t | Note |
|---|---|---|---|
| Shipped score | -0.012 | -0.50 | baseline |
| Sector-neutral (rank within sector) | -0.002 | -0.08 | removes sector bets |
| Damodaran priors off | 0.016 | 0.88 | priors are a 2026 snapshot |
| Quality RED names removed | -0.011 | -0.44 | does the quality gate help? |
| Permutation p-value | | | share of 300 random rankings with a mean IC at least as high: 0.917 |

### By fit grade and quality (12m forward return, equal-weighted)

| Group | Company-quarters | Mean 12m return | Median |
|---|---|---|---|
| All built names | 15625 | 15.5% | 12.0% |
| Grade A | 2405 | 15.3% | 11.7% |
| Grade B | 8026 | 14.5% | 11.9% |
| Grade ROUTE (unranked) | 5194 | 17.2% | 12.3% |
| Quality OK | 11297 | 14.9% | 12.0% |
| Quality CAUTION | 2339 | 16.1% | 10.9% |
| Quality RED | 1987 | 18.0% | 13.0% |

### Score IC by calendar year (12m)

| Year of rebalance | Quarters | Score IC | Earnings yield IC |
|---|---|---|---|
| 2013 | 4 | 0.066 | 0.128 |
| 2014 | 4 | -0.063 | -0.109 |
| 2015 | 4 | -0.062 | -0.044 |
| 2016 | 4 | -0.118 | 0.243 |
| 2017 | 4 | -0.134 | -0.049 |
| 2018 | 4 | -0.028 | -0.099 |
| 2019 | 4 | -0.096 | -0.095 |
| 2020 | 4 | 0.153 | 0.170 |
| 2021 | 4 | 0.148 | 0.117 |
| 2022 | 4 | -0.046 | 0.084 |
| 2023 | 4 | -0.082 | -0.034 |
| 2024 | 4 | 0.018 | 0.006 |
| 2025 | 3 | 0.117 | 0.193 |

## Exploratory, added after seeing the results above

These were not specified in advance, so they are explanations to test next, not findings. Longer horizons are included because an intrinsic-value signal may need more than a year to pay.

| Signal | Horizon | Mean IC | t (NW) |
|---|---|---|---|
| score | 24m | -0.011 | -0.29 |
| growth dependence only | 24m | -0.006 | -0.16 |
| earnings yield (NOPAT/EV) | 24m | 0.041 | 1.16 |
| small size | 24m | 0.078 | 2.87 |
| score | 36m | -0.027 | -0.55 |
| growth dependence only | 36m | -0.036 | -0.74 |
| earnings yield (NOPAT/EV) | 36m | 0.037 | 1.06 |
| small size | 36m | 0.078 | 2.63 |

| Variant of the earnings yield | Mean IC (12m) | t (NW) |
|---|---|---|
| NOPAT / EV | 0.036 | 1.09 |
| NOPAT / EV / WACC (what the score uses) | -0.001 | -0.05 |
| Low WACC | -0.085 | -1.31 |
| High beta | 0.058 | 0.79 |

| Score quintile (5 = best) | Mean 12m | Median 12m | Lost more than 30% | Gained more than 30% | Average beta |
|---|---|---|---|---|---|
| 1 | 16.3% | 13.4% | 5.1% | 25.4% | 1.07 |
| 2 | 13.2% | 10.8% | 3.6% | 21.0% | 1.00 |
| 3 | 13.7% | 11.3% | 4.2% | 22.1% | 0.92 |
| 4 | 14.5% | 11.7% | 4.0% | 25.0% | 0.90 |
| 5 | 14.6% | 11.9% | 5.4% | 26.7% | 0.97 |

| Quality and dilution measure | Direction | Mean IC (12m) | t (NW) |
|---|---|---|---|
| Piotroski F | + | -0.011 | -0.89 |
| Altman Z'' (higher is safer) | + | 0.019 | 0.49 |
| Beneish M (lower is cleaner) | - | -0.026 | -2.11 |
| Accruals (lower is better) | - | -0.009 | -0.64 |
| Share dilution, 3 years (lower is better) | - | 0.065 | 2.61 |
| Interest cover (higher is better) | + | -0.003 | -0.07 |

## What this does and does not show

- **Survivorship bias.** The sample is today's S&P 500. Companies that failed or were bought and left the index are missing, which flatters anything that buys cheap or troubled names. Names are only included from the date they joined the index, which removes the opposite problem (buying names because they were later added).
- **No point-in-time analyst estimates.** The plausible-growth anchor here uses reported history only. The live app can also use consensus, which this test did not evaluate.
- **The base rate column is not tested.** It is computed from full-history windows that include the future, so using it here would leak.
- **Prices and costs.** Yahoo adjusted closes, equal weights, no trading costs or taxes. Quintile spreads that look large may not survive turnover.
- **Few independent observations.** About 50 quarters. Overlapping 6 and 12 month returns are corrected with Newey-West errors, but the effective sample is small, so treat a t-statistic near 2 as suggestive rather than settled.
- **Large-cap US only.** Nothing here speaks to India, the UAE or small caps, where the same code runs but has not been tested.
- **Not advice.** This is a test of a screening heuristic, not a recommendation to buy anything.
