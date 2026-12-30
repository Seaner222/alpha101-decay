# Headline chart, drawn on 30 December 2026

Phase 3, task 3.8: the study's results in one picture. `scripts/build_chart.py` draws it in a few seconds, from the tables that `scripts/build_ic.py`, `scripts/build_portfolios.py` and `scripts/check_survivorship.py` save.

![The average daily IC of 100 alphas in three windows, a row per alpha, with the study's table above](headline.png)

## How to read it

Each row is one alpha, and each dot its average daily IC in one window, over the index's members with prices. The table on top gives the windows' colours, and a filled dot has a t above 3. The rows are sorted by the IC in 2010-13, so the black dots run from the best alpha there to the worst. The last table of `reports/significance.md` has the numbers behind the dots.

The sorting sets a trap. An alpha ranks first in 2010-13 partly on merit and partly on luck, and luck does not last. So the top rows' later dots fall back, and the bottom rows' rise, even if no alpha changes. The grey band allows for that. It comes from 4,000 shuffled calendars (`evaluate.shuffled_calendars`). Each cuts the 4,179 days that have ICs into blocks of 20, puts the blocks in a random order, deals the days out into three windows of the real lengths, and sorts the alphas again. Every alpha keeps all its daily ICs, so nothing about it has changed. In each row, the band holds about 95% of the dots that the shuffles give for 2016-26 (`evaluate.shuffled_band`). Luck alone puts about 5 dots in 100 outside it, so one dot out there says little about its alpha.

## The three windows

| Window | Universe | Alphas with t > 3 | Median IC | Median break-even cost, bps |
|---|---|---:|---:|---:|
| 2010-13 | Full | 5 | +0.0023 | +0.49 |
| 2010-13 | Constant | 6 | +0.0026 | +0.77 |
| 2014-15 | Full | 3 | +0.0016 | −0.10 |
| 2014-15 | Constant | 1 | +0.0021 | +0.18 |
| 2016-26 | Full | 26 | +0.0036 | +0.97 |
| 2016-26 | Constant | 24 | +0.0044 | +0.89 |

The full universe is each day's members with prices. The constant one, "Same 271" in the chart, is the 271 companies in the index throughout (`reports/survivorship.md`). The counts cannot be compared across the windows as they stand: 2016-26 has 2.7 times as many days as 2010-13, so the same IC gives a t 1.6 times as large. With as few days as 2010-13 has, the same ICs would put none of 2016-26's 26 alphas above 3.

## Did the order change, or is it luck?

| What the chart shows | Universe | Real | Typical shuffle | 95% of the shuffles | Shuffles that go as far |
|---|---|---:|---:|---:|---:|
| Dots for 2016-26 outside the band | Full | 26 | 4 | 0 to 15 | 0.05% |
| Dots for 2016-26 outside the band | Constant | 22 | 4 | 0 to 15 | 0.25% |
| Correlation of the ICs in 2010-13 and 2016-26, across the alphas | Full | −0.38 | +0.51 | −0.05 to +0.73 | 0.12% |
| Correlation of the ICs in 2010-13 and 2016-26, across the alphas | Constant | −0.22 | +0.50 | −0.07 to +0.71 | 0.75% |
| The bottom 10 rows' average change in IC | Full | +0.0122 | +0.0037 | +0.0013 to +0.0091 | 0.73% |
| The bottom 10 rows' average change in IC | Constant | +0.0112 | +0.0040 | +0.0014 to +0.0098 | 1.5% |
| The top 10 rows' average change in IC | Full | −0.0056 | −0.0040 | −0.0109 to +0.0005 | 29.8% |
| The top 10 rows' average change in IC | Constant | −0.0035 | −0.0041 | −0.0116 to +0.0005 | 57.7% |
| How many of the top 10 are in 2016-26's top 10 | Full | 0 | 3 | 0 to 6 | 4.5% |
| How many of the top 10 are in 2016-26's top 10 | Constant | 0 | 3 | 0 to 6 | 3.0% |

The typical shuffle is the median one. The last column counts the shuffles with as many dots outside or more, a correlation as low or lower, a rise of the bottom rows or a fall of the top ones as large or larger, and as few of the top 10 or fewer.

**The average alpha held up.** Its IC was +0.0018 (t +1.41) in 2010-13 and +0.0042 (t +4.18) in 2016-26, a change of +0.0024 (t +1.50), as in `reports/decay.md`. On the constant universe it changed by +0.0021 (t +1.20), as in `reports/survivorship.md`.

**The best alphas are no longer the same.** Had no alpha changed, the ICs of 2010-13 and 2016-26 would correlate about +0.51 across the alphas. They correlate −0.38, and only 0.12% of the shuffles go as low (0.75% on the constant universe). `reports/decay.md` left this correlation as a pattern, not proof, because the alphas move together. The shuffles allow for that, since each day keeps all the alphas' ICs. Of the 10 best alphas of 2010-13, none is among the 10 best of 2016-26, and of the 5 with t > 3 in 2010-13, none is among the 26 in 2016-26.

Of the 26 dots outside the band, 8 lie to its left and 18 to its right, and 17 are filled. A rise that all the alphas shared would push dots out on the right too, but it would leave the correlation alone.

The two claims in bold are the chart's title. `scripts/build_chart.py` checks them in both universes each time it draws the chart, and writes nothing if one fails.

**The best alphas' fall is no evidence of decay by itself.** The top 10 of 2010-13 lose 0.0056 of IC on average, but 29.8% of the shuffles show as large a fall. What stands out is the bottom 10's rise, by 0.0122: only 0.73% of the shuffles show as large a one.

The blocks of 20 days keep how a day's IC follows the days before it. Other lengths give much the same shares of shuffles that go as far:

| Days in a block | Dots outside, full | Dots outside, constant | Correlation, full | Correlation, constant |
|---|---:|---:|---:|---:|
| 1 | 0.03% | 0.35% | 0.07% | 0.50% |
| 20, about a month | 0.05% | 0.25% | 0.12% | 0.75% |
| 63, about a quarter | 0.27% | 0.80% | 0.27% | 1.5% |
| 252, about a year | 0.03% | 0.50% | 0.07% | 0.68% |

## Limits

1. **The pattern came before the test.** `reports/decay.md` had shown the correlation before the shuffles were made to test it, so a small share of the shuffles means less than it would for a guess fixed in advance.
2. **The shuffles show that the order changed, not why.** They cannot tell publication from anything else that changed between the windows. And the alphas move together (`reports/decay.md`), so the 26 dots outside the band are far from 26 separate findings: one bet that many alphas share can move them all at once. Whether one does needs a test of its own.
3. **Members without prices are left out**, in both universes (`reports/coverage.md`, `reports/survivorship.md`).
