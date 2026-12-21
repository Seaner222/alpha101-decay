# The alphas, built on 21 December 2026

`scripts/build_alphas.py` computed 100 of the paper's 101 alphas on each of the 4,181 study days, 4 January 2010 to 18 August 2026, and saved one table per alpha in `data/processed/alphas/`, with the study days as rows and the price files as columns. It took 43 minutes. A day has 316 to 462 members, and an alpha has a value only on a member's days.

Not computed: Alpha 56, which uses the market cap (see `reference/alpha_tags.csv`).

## How each value is computed

- The formulas come from the paper's text in `data/paper/`, which git ignores, since WorldQuant keeps the copyright in them. Each matched its fingerprint in `reference/formula_hashes.csv` and its tags in `reference/alpha_tags.csv` before it was used.
- Each day's value comes from `Inputs.as_of(day)`: the trading days up to that day, with prices and volume adjusted for the dividends and splits up to it and none after. So no value sees a later day, and the alphas trade at the next open.
- The prices as they stood matter. Computed from the stored prices instead, which are adjusted for later dividends and splits, 83 of the 100 alphas change on at least one of 10 sample days (a rank correlation below 0.9999 with the values built), and 54 fall below 0.9.
- Every sum over a window comes from that window's own days, so a day's value is the same whatever history precedes it. A correlation over a window in which either series is flat is 0, and correlations are rounded to 12 decimal places, so that correlations equal in exact arithmetic tie (`operators.py`).
- Alphas 7 and 21 set volume against adv20, which the paper defines in dollars; they are computed with the dollar volume there: set against shares, adv20 is larger on almost every day, so the comparison would almost always come out the same way.
- A value that is not a finite number, such as a division by zero, is missing.
- The 18 alphas that neutralize against IndClass take each file's group from its SIC code at SEC (`reports/industry.md`): the code's first 2 digits for the sector, 3 for the industry and 4 for the subindustry. A file without a code has no value in them.

## Coverage

The share of study member-days on which each alpha has a value, how many trading days before today its formula reads, and the lowest rank correlation over the sample days with the alpha computed from the stored prices.

| Alpha | Status | Days read before today | Member-days with a value | Against stored prices |
|---:|---|---:|---:|---:|
| 1 | exact | 23 | 99.97% | 1.0000 |
| 2 | exact | 7 | 99.96% | 1.0000 |
| 3 | exact | 9 | 99.97% | 0.5939 |
| 4 | exact | 8 | 99.97% | 0.5767 |
| 5 | proxy | 9 | 99.99% | 0.9107 |
| 6 | exact | 9 | 100.00% | 1.0000 |
| 7 | proxy | 66 | 99.98% | 1.0000 |
| 8 | exact | 14 | 99.95% | 0.9302 |
| 9 | exact | 5 | 99.97% | 0.8747 |
| 10 | exact | 4 | 99.97% | 0.8833 |
| 11 | proxy | 3 | 99.97% | 0.8874 |
| 12 | exact | 1 | 99.99% | 0.8994 |
| 13 | exact | 4 | 99.99% | 0.5734 |
| 14 | exact | 9 | 99.97% | 1.0000 |
| 15 | exact | 4 | 99.95% | 0.3516 |
| 16 | exact | 4 | 99.99% | 0.4816 |
| 17 | exact | 9 | 99.97% | 0.9186 |
| 18 | exact | 9 | 99.99% | 0.9025 |
| 19 | exact | 249 | 99.85% | 1.0000 |
| 20 | exact | 1 | 99.99% | 0.8324 |
| 21 | proxy | 7 | 99.98% | 1.0000 |
| 22 | exact | 19 | 99.99% | 0.8534 |
| 23 | exact | 19 | 99.98% | 0.9043 |
| 24 | exact | 199 | 99.86% | 0.8637 |
| 25 | proxy | 0 | 99.98% | 0.8957 |
| 26 | exact | 10 | 100.00% | 1.0000 |
| 27 | proxy | 6 | 99.98% | 0.3047 |
| 28 | exact | 4 | 99.99% | 0.9133 |
| 29 | exact | 10 | 99.35% | 0.9014 |
| 30 | exact | 19 | 99.97% | 1.0000 |
| 31 | exact | 19 | 99.95% | 0.9338 |
| 32 | proxy | 234 | 99.87% | 0.8944 |
| 33 | exact | 0 | 99.99% | 1.0000 |
| 34 | exact | 4 | 99.97% | 0.8887 |
| 35 | exact | 31 | 99.98% | 0.9941 |
| 36 | proxy | 199 | 99.86% | 0.9824 |
| 37 | exact | 200 | 99.89% | 0.9537 |
| 38 | exact | 9 | 99.99% | 1.0000 |
| 39 | exact | 249 | 99.85% | 0.8905 |
| 40 | exact | 9 | 100.00% | 0.9034 |
| 41 | proxy | 0 | 99.99% | 0.9156 |
| 42 | proxy | 0 | 99.74% | 0.7269 |
| 43 | exact | 19 | 99.97% | 0.9996 |
| 44 | exact | 4 | 99.99% | 0.9684 |
| 45 | exact | 24 | 99.98% | 0.8763 |
| 46 | exact | 20 | 99.97% | 0.7990 |
| 47 | proxy | 5 | 99.98% | 0.8987 |
| 48 | proxy | 251 | 99.65% | 1.0000 |
| 49 | exact | 20 | 99.97% | 0.8448 |
| 50 | proxy | 8 | 99.97% | 0.3682 |
| 51 | exact | 20 | 99.97% | 0.8446 |
| 52 | exact | 239 | 99.87% | 0.8935 |
| 53 | exact | 9 | 98.38% | 1.0000 |
| 54 | exact | 0 | 99.99% | 1.0000 |
| 55 | exact | 16 | 99.98% | 0.9629 |
| 57 | proxy | 30 | 99.98% | 0.9219 |
| 58 | proxy | 12 | 99.70% | 0.6356 |
| 59 | proxy | 25 | 99.73% | 0.6936 |
| 60 | exact | 9 | 99.99% | 0.9401 |
| 61 | proxy | 16 | 99.89% | 0.7365 |
| 62 | proxy | 29 | 99.97% | 0.6834 |
| 63 | proxy | 59 | 99.65% | 0.8609 |
| 64 | proxy | 26 | 99.92% | 0.8024 |
| 65 | proxy | 12 | 99.96% | 0.7538 |
| 66 | proxy | 15 | 99.96% | 0.9403 |
| 67 | proxy | 5 | 99.77% | 0.8348 |
| 68 | exact | 19 | 99.92% | 0.4640 |
| 69 | proxy | 11 | 99.76% | 0.8530 |
| 70 | proxy | 32 | 99.67% | 0.8125 |
| 71 | proxy | 45 | 99.84% | 0.9206 |
| 72 | proxy | 23 | 99.68% | 1.0000 |
| 73 | proxy | 19 | 99.90% | 0.9415 |
| 74 | proxy | 50 | 99.94% | 0.5539 |
| 75 | proxy | 11 | 99.94% | 0.6658 |
| 76 | proxy | 59 | 99.58% | 0.7070 |
| 77 | proxy | 19 | 99.95% | 0.9602 |
| 78 | proxy | 23 | 99.96% | 0.7657 |
| 79 | proxy | 21 | 99.70% | 0.6922 |
| 80 | proxy | 8 | 99.77% | 0.7324 |
| 81 | proxy | 68 | 97.38% | 0.4973 |
| 82 | proxy | 33 | 99.70% | 0.7352 |
| 83 | proxy | 6 | 99.65% | 0.9720 |
| 84 | proxy | 33 | 88.75% | 0.9689 |
| 85 | exact | 15 | 99.94% | 0.9998 |
| 86 | proxy | 37 | 99.97% | 0.8616 |
| 87 | proxy | 28 | 99.66% | 0.9386 |
| 88 | exact | 32 | 99.94% | 0.7804 |
| 89 | proxy | 26 | 99.71% | 0.8939 |
| 90 | proxy | 6 | 99.76% | 0.9710 |
| 91 | proxy | 28 | 99.71% | 0.7237 |
| 92 | exact | 30 | 99.93% | 0.5748 |
| 93 | proxy | 40 | 99.38% | 0.7444 |
| 94 | proxy | 36 | 99.96% | 0.9665 |
| 95 | exact | 39 | 99.93% | 0.8576 |
| 96 | proxy | 44 | 99.87% | 0.6484 |
| 97 | proxy | 55 | 99.69% | 0.8581 |
| 98 | proxy | 38 | 99.88% | 0.7910 |
| 99 | exact | 25 | 99.96% | 1.0000 |
| 100 | proxy | 29 | 99.77% | 0.9160 |
| 101 | exact | 0 | 99.99% | 1.0000 |

Below 97% of member-days: Alpha 84 (88.8%).

Alpha 84: it raises a ts_rank, which is 0 when today's value is the lowest in its window, to a power that is negative when the close has fallen, and 0 to a negative power is missing.
