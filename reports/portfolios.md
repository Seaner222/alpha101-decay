# Portfolios and trading costs, built on 30 December 2026

Phase 3, task 3.6. An alpha's IC (`reports/ic.md`) says how well it orders the next day's returns; this report asks what a portfolio that follows it keeps once its trades are paid for. Each study day, `evaluate.rank_weights` ranks the day's members that have an alpha value, tied values sharing their average rank, and weights each stock by how far its rank is from the middle one, long above it and short below it. The absolute weights add up to 1, half of them long and half short; in the paper's operators, the weights are scale(rank(alpha) − ½). `evaluate.portfolio_returns` buys day t's book at day t+1's open and holds it to day t+2's, so the book's gross return is the sum of its weights times the forward returns (`reports/forward_returns.md`). The fraction it trades, Σ|w(t) − w(t−1)|, is everything it buys and sells to turn yesterday's book into today's: 0 if nothing changes, 2 if every position flips. The paper measures turnover the same way, dollars bought and sold over dollars held, long plus short.

Trading has a cost of c for each dollar bought or sold, so each day costs c times the traded fraction, and a window's mean net return is its mean gross return less c times its mean traded fraction (`evaluate.window_costs`). The break-even cost is the c that leaves nothing, the mean gross return over the mean traded fraction. It does not depend on the size of the book, since a book twice as large earns and trades twice as much. Costs are one-way, paid on each purchase and each sale, in basis points (bps), hundredths of a percent. Each alpha keeps the sign the paper gives it, as its IC does, so a negative break-even cost means that the book loses money before any cost.

`scripts/build_portfolios.py` builds the portfolios of the 100 alphas in about a minute and saves each day's gross return to `data/processed/portfolio_gross.parquet` and the fraction it trades to `data/processed/portfolio_traded.parquet`, the study days as rows and the alphas as columns. The means leave out the first study day, which has no book before it to trade from, and the last two, 17 and 18 August 2026, which have no forward return.

## What is left after costs

| Window | Days | Gross return a day | Traded a day | Break-even cost | Middle half of the break-even costs | Highest break-even cost |
|---|---:|---:|---:|---:|---:|---:|
| 2010-13 | 1,005 | +0.36 bps | 0.70 | +0.49 bps | +0.18 to +0.98 bps | +2.93 bps, Alpha 19 |
| 2014-15 | 504 | −0.04 bps | 0.70 | −0.10 bps | −0.54 to +0.44 bps | +1.92 bps, Alpha 79 |
| 2016-26 | 2,669 | +0.67 bps | 0.70 | +0.97 bps | +0.35 to +1.72 bps | +5.71 bps, Alpha 32 |

The gross return, the fraction traded and the break-even cost are medians across the alphas, each taken on its own. Below, each cell gives how many of the 100 alphas earn anything after that cost, and the median alpha's net return a year, its mean daily net return times 252:

| Window | At 0 bps | At 2 bps | At 5 bps | At 10 bps |
|---|---:|---:|---:|---:|
| 2010-13 | 82, +0.9% | 4, −2.5% | 0, −8.0% | 0, −17.0% |
| 2014-15 | 47, −0.1% | 0, −3.3% | 0, −8.2% | 0, −17.3% |
| 2016-26 | 89, +1.7% | 13, −1.6% | 1, −7.1% | 0, −15.4% |

The median alpha trades 0.70 of its book a day, so even at 2 bps its trades cost 1.4 bps a day, more than it earns in any window.

At 5 bps, only Alpha 32 in 2016-26 earns anything. Even that is not certain: its 95% interval runs from +2.07 to +9.34 bps, and the highest of 100 break-even costs is partly luck.

The books trade about as fast as the paper's. One over the fraction traded, which the paper calls the average holding period, runs from 0.74 to 4.53 days, against the paper's 0.6 to 6.4 days.

## How sure the break-even costs are

A mean gross return is uncertain, as a mean IC is, and its Newey-West standard error (`evaluate.window_tests`) gives it a 95% interval. The mean traded fraction is far steadier: for the median alpha its own standard error is at most 0.7% of it. So the interval over the mean traded fraction is the break-even cost's.

| Window | Half-width, median alpha | Highest upper end | Intervals that reach 2 bps | Intervals that reach 5 bps | Intervals that reach 10 bps |
|---|---:|---:|---:|---:|---:|
| 2010-13 | ±1.14 bps | +5.41 bps, Alpha 19 | 40 | 2 | 0 |
| 2014-15 | ±1.65 bps | +4.66 bps, Alpha 24 | 42 | 0 | 0 |
| 2016-26 | ±1.13 bps | +9.34 bps, Alpha 32 | 54 | 6 | 0 |

An interval that reaches a cost does not mean that the alpha earns that much, only that the data cannot rule it out. None reaches 10 bps: at that cost, even the top of every alpha's interval loses money.

## Smaller t-statistics than the ICs'

A book's gross return is close to the day's IC times how widely the day's returns spread across stocks, their standard deviation: across the days, the correlation of the two is 0.95 for the median alpha and at least 0.86 (Alpha 7). The IC counts every day alike, but the book gains or loses more on the days when returns spread widely, as they do in volatile markets, so those days weigh most in its mean and make it less certain. With the books' gross returns, 4, 0 and 15 alphas clear t > 3 in the three windows, against 5, 3 and 26 with their ICs (`reports/significance.md`).

## Each alpha

Break-even costs in bps, and the fraction of its book each alpha trades a day. An alpha's gross return a day, in bps, is its break-even cost times the fraction it trades.

| Alpha | Break-even, 2010-13 | Break-even, 2014-15 | Break-even, 2016-26 | Traded a day, 2010-13 | Traded a day, 2014-15 | Traded a day, 2016-26 |
|---|---:|---:|---:|---:|---:|---:|
| 1 | +0.62 | +0.47 | +1.12 | 0.91 | 0.92 | 0.90 |
| 2 | +1.98 | +0.07 | +1.14 | 0.55 | 0.55 | 0.56 |
| 3 | +0.31 | −0.51 | +0.47 | 0.45 | 0.45 | 0.45 |
| 4 | +0.64 | +0.42 | +1.90 | 0.68 | 0.68 | 0.68 |
| 5 | +0.55 | +0.29 | +2.50 | 0.79 | 0.79 | 0.80 |
| 6 | +0.50 | +0.31 | +0.24 | 0.46 | 0.45 | 0.45 |
| 7 | +0.51 | +0.85 | +0.45 | 0.90 | 0.87 | 0.88 |
| 8 | +0.29 | −0.69 | +1.76 | 0.55 | 0.55 | 0.55 |
| 9 | −0.20 | −0.15 | +1.34 | 1.29 | 1.30 | 1.28 |
| 10 | −0.42 | −0.40 | +0.90 | 1.29 | 1.30 | 1.28 |
| 11 | +0.10 | +1.27 | +0.59 | 0.98 | 0.98 | 0.99 |
| 12 | +0.18 | +0.28 | +0.53 | 1.24 | 1.24 | 1.23 |
| 13 | +0.81 | +0.69 | +0.33 | 0.62 | 0.62 | 0.62 |
| 14 | +0.44 | +0.16 | +0.05 | 0.70 | 0.69 | 0.69 |
| 15 | +0.63 | −0.35 | −0.29 | 0.61 | 0.61 | 0.60 |
| 16 | +0.83 | +0.78 | +0.38 | 0.63 | 0.63 | 0.64 |
| 17 | −0.35 | −0.16 | +1.08 | 1.31 | 1.32 | 1.31 |
| 18 | −0.48 | −0.67 | +1.58 | 1.06 | 1.09 | 1.12 |
| 19 | +2.93 | +0.84 | +3.42 | 0.50 | 0.52 | 0.48 |
| 20 | +0.93 | +1.17 | +0.36 | 1.30 | 1.30 | 1.30 |
| 21 | +1.60 | +1.42 | +1.80 | 0.87 | 0.85 | 0.83 |
| 22 | +0.30 | +0.80 | +0.27 | 0.71 | 0.71 | 0.71 |
| 23 | +0.98 | −0.29 | +1.87 | 0.95 | 0.95 | 0.92 |
| 24 | +0.99 | +0.07 | +2.87 | 0.40 | 0.36 | 0.34 |
| 25 | +0.21 | −0.21 | +2.15 | 1.26 | 1.27 | 1.24 |
| 26 | +1.02 | +0.36 | +1.82 | 0.45 | 0.44 | 0.44 |
| 27 | +0.17 | −1.02 | +0.40 | 0.37 | 0.38 | 0.37 |
| 28 | +0.07 | −0.21 | +1.38 | 0.83 | 0.88 | 1.02 |
| 29 | +0.98 | +0.20 | +0.64 | 0.98 | 1.00 | 1.03 |
| 30 | +0.86 | −0.18 | +2.28 | 0.69 | 0.70 | 0.70 |
| 31 | +1.32 | +0.04 | +1.80 | 0.46 | 0.47 | 0.46 |
| 32 | +1.16 | −2.96 | +5.71 | 0.34 | 0.32 | 0.32 |
| 33 | −0.04 | −1.14 | +1.66 | 1.30 | 1.30 | 1.32 |
| 34 | +0.35 | +0.43 | +1.67 | 1.26 | 1.27 | 1.28 |
| 35 | +0.72 | +0.06 | +1.61 | 0.99 | 0.99 | 0.99 |
| 36 | +0.41 | +0.65 | +0.78 | 0.74 | 0.73 | 0.73 |
| 37 | +0.36 | −1.72 | +1.71 | 0.88 | 0.89 | 0.89 |
| 38 | +0.01 | −1.05 | +2.16 | 1.05 | 1.05 | 1.06 |
| 39 | +0.70 | −0.01 | +3.35 | 0.44 | 0.46 | 0.43 |
| 40 | +1.28 | +0.00 | +0.85 | 0.40 | 0.39 | 0.40 |
| 41 | −0.25 | −0.34 | +1.38 | 1.27 | 1.28 | 1.27 |
| 42 | +0.22 | −2.14 | +1.81 | 0.76 | 0.78 | 0.76 |
| 43 | +0.41 | +0.60 | +1.08 | 0.91 | 0.90 | 0.89 |
| 44 | +0.60 | +0.49 | +0.85 | 0.73 | 0.72 | 0.73 |
| 45 | +0.31 | +0.27 | +0.25 | 1.16 | 1.14 | 1.15 |
| 46 | +0.05 | −1.23 | +2.21 | 0.70 | 0.69 | 0.67 |
| 47 | +1.83 | +0.29 | +3.24 | 0.48 | 0.48 | 0.47 |
| 48 | +0.33 | +0.38 | −0.12 | 1.18 | 1.20 | 1.18 |
| 49 | −0.53 | −0.57 | +1.82 | 0.98 | 0.98 | 1.03 |
| 50 | +1.76 | −2.01 | +0.15 | 0.34 | 0.34 | 0.34 |
| 51 | −0.81 | −0.76 | +1.80 | 0.94 | 0.95 | 1.02 |
| 52 | +0.92 | +0.09 | +2.20 | 0.81 | 0.79 | 0.78 |
| 53 | −0.24 | −0.13 | +0.16 | 1.33 | 1.35 | 1.34 |
| 54 | −0.60 | −0.59 | +0.88 | 1.30 | 1.32 | 1.33 |
| 55 | +1.30 | +0.43 | +0.56 | 0.60 | 0.60 | 0.61 |
| 57 | −0.33 | −0.19 | +1.01 | 1.25 | 1.25 | 1.25 |
| 58 | +0.45 | +0.42 | +0.00 | 0.73 | 0.73 | 0.73 |
| 59 | +0.90 | +1.17 | +0.05 | 0.47 | 0.47 | 0.47 |
| 60 | +0.39 | −0.35 | +1.70 | 1.15 | 1.15 | 1.16 |
| 61 | +2.43 | −0.67 | +1.31 | 0.23 | 0.25 | 0.24 |
| 62 | −0.13 | −0.40 | +0.48 | 0.56 | 0.55 | 0.54 |
| 63 | +0.64 | +1.32 | +0.55 | 0.30 | 0.31 | 0.30 |
| 64 | −0.33 | −0.43 | +2.03 | 0.35 | 0.35 | 0.35 |
| 65 | +2.36 | +1.34 | +0.25 | 0.39 | 0.42 | 0.40 |
| 66 | +1.34 | −0.02 | +1.93 | 0.58 | 0.58 | 0.58 |
| 67 | +0.73 | −0.27 | +0.85 | 0.98 | 0.99 | 0.97 |
| 68 | −0.21 | −1.32 | +1.61 | 0.61 | 0.61 | 0.62 |
| 69 | +0.48 | −0.28 | −0.22 | 0.71 | 0.72 | 0.71 |
| 70 | +0.34 | −0.83 | +0.81 | 0.77 | 0.77 | 0.77 |
| 71 | +0.43 | −0.74 | +1.50 | 0.74 | 0.73 | 0.74 |
| 72 | +1.41 | +0.73 | +0.95 | 0.40 | 0.40 | 0.40 |
| 73 | +2.01 | −0.22 | +0.78 | 0.76 | 0.77 | 0.75 |
| 74 | +0.36 | −1.85 | −0.01 | 0.25 | 0.25 | 0.26 |
| 75 | −0.12 | +1.42 | +1.81 | 0.49 | 0.49 | 0.49 |
| 76 | +0.21 | −1.14 | +3.05 | 0.35 | 0.35 | 0.35 |
| 77 | +0.63 | −1.16 | +1.36 | 0.50 | 0.51 | 0.51 |
| 78 | +1.54 | −1.32 | +0.53 | 0.49 | 0.49 | 0.49 |
| 79 | +0.52 | +1.92 | +0.98 | 0.60 | 0.60 | 0.59 |
| 80 | +0.48 | +1.56 | −0.03 | 0.86 | 0.86 | 0.86 |
| 81 | +1.17 | −0.20 | −0.50 | 0.39 | 0.39 | 0.39 |
| 82 | +1.72 | −0.33 | +1.77 | 0.38 | 0.38 | 0.38 |
| 83 | +0.28 | −0.52 | +1.63 | 1.27 | 1.27 | 1.28 |
| 84 | +0.98 | +0.53 | +1.16 | 0.91 | 0.91 | 0.88 |
| 85 | +0.72 | +0.57 | +0.77 | 0.48 | 0.48 | 0.48 |
| 86 | −0.53 | −0.24 | +1.31 | 0.74 | 0.74 | 0.74 |
| 87 | −0.04 | +0.07 | +1.39 | 0.68 | 0.68 | 0.67 |
| 88 | −0.40 | +0.40 | −0.43 | 0.55 | 0.56 | 0.55 |
| 89 | +1.56 | +1.16 | +0.37 | 0.62 | 0.63 | 0.62 |
| 90 | +0.23 | −0.09 | +1.03 | 0.90 | 0.90 | 0.89 |
| 91 | +0.21 | +1.71 | +0.09 | 0.51 | 0.51 | 0.51 |
| 92 | +0.33 | −1.33 | +1.43 | 0.50 | 0.50 | 0.50 |
| 93 | +1.84 | −3.93 | +0.74 | 0.22 | 0.22 | 0.22 |
| 94 | +0.94 | −0.64 | −0.17 | 0.81 | 0.80 | 0.80 |
| 95 | +1.93 | −1.49 | −0.04 | 0.26 | 0.26 | 0.26 |
| 96 | +0.04 | +0.48 | −0.33 | 0.58 | 0.58 | 0.58 |
| 97 | +1.29 | +0.33 | +0.04 | 0.46 | 0.45 | 0.46 |
| 98 | +1.57 | −0.11 | +0.12 | 0.37 | 0.37 | 0.37 |
| 99 | +1.74 | −0.11 | +0.32 | 0.36 | 0.36 | 0.36 |
| 100 | +0.14 | −0.53 | +0.61 | 1.01 | 1.01 | 1.00 |
| 101 | +0.66 | +1.43 | −1.10 | 1.32 | 1.32 | 1.33 |

## Checks of the rules

1. **Weights from day t's close alone.** Across the 100 alphas, 34,490 of the 163,874,110 stock-days held (0.02%) have no forward return: the stock stopped trading, or an open is missing. Day t's close cannot know that, so the stock keeps its weight and earns 0. Giving weights only to stocks with a forward return, as the IC does, would move no window's mean gross return by more than 0.043 bps a day (Alpha 7 in 2014-15).
2. **No drift.** Before today's trade, yesterday's positions have moved with their stocks' returns, which the traded fraction leaves out. Counting that moves a window's mean traded fraction by +0.15% for the median alpha and by at most 2.1% for any.
3. **No floor of 100 stocks.** The IC leaves out days with fewer than 100 stocks, for its precision; the book trades whatever stocks have a value. 13 of Alpha 84's days (16 to 99 stocks) have fewer. An empty book on those days instead would move its break-even costs by at most 0.10 bps.
4. **Empty books.** On 7 alpha-days every value ties, and the book is empty: Alpha 7 on 3 days and Alpha 21 on 4 days. It earns 0, and the trades out of the book and back into it count.

## Limits

1. **One cost for every trade.** The cost is the same for every stock on every day. Real costs rise with the size of the trade and in volatile markets, and short positions pay a fee to borrow their shares, so a large fund would keep less.
2. **One rule for the weights.** Every small move in the ranking is traded. A rule that waited for larger moves would trade less, and could break even at a higher cost if it kept most of the return.
3. **The paper's signs.** An alpha that loses money before costs would gain if it were traded the other way round, but only a sign chosen from earlier data could be used, not one chosen from the window itself.
4. **Every order fills at the opening price**, and none of them moves it.
5. **2016-26 rests on fewer stocks** until January's download (`reports/ic.md`).
