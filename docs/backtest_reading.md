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
