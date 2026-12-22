# Daily IC, built on 22 December 2026

Phase 3, task 3.2. Each study day, `evaluate.daily_ic` ranks the day's members that have both an alpha value and a forward return (`reports/forward_returns.md`) twice, once by each, and takes the correlation of the two rankings: Spearman's rank correlation, the alpha's IC that day, from −1 to +1. Tied values share their average rank. Ranks are used rather than the values, so that one stock's extreme return counts for no more than any other stock's. A day needs at least 100 such stocks (`evaluate.MIN_STOCKS`): below that, chance alone moves a day's IC by about 0.1, as much as the daily ICs' whole spread. A day on which the stocks all share one alpha value or one return has no IC either. The paper's four delay-0 alphas, 42, 48, 53 and 54, are traded at the next open like the rest, and each alpha keeps the sign the paper gives it: one whose IC is negative is not flipped.

`scripts/build_ic.py` computes the daily ICs of the 100 alphas in about a minute and saves them to `data/processed/ic.parquet`, with the number of stocks behind each in `data/processed/ic_stocks.parquet`, the study days as rows and the alphas as columns. A window's IC is the mean of its daily ICs. Whether a mean differs from zero is the question of task 3.3.

## How many stocks a day

| Window | Days | Members in the index | With a forward return | In the median alpha's IC |
|---|---:|---:|---:|---:|
| 2010-13 | 1,006 | 500 | 450 | 450 |
| 2014-15 | 504 | 502 | 443 | 443 |
| 2016-26 | 2,669 | 504 | 363 | 363 |

The members in the index are the master list's (`reports/coverage.md`), and those with a forward return are the ones whose company's prices are in the tables. The days are those with a forward return, so the last two, 17 and 18 August 2026, have no IC. In 2016-26, 28% of the members have no forward return, nearly all of them companies whose labels are still to download in January (`reports/coverage.md`), so that window's ICs rest on 363 stocks a day until then, against 450 in 2010-13. Alpha 84 has the fewest: 401, 393 and 323 a day in the three windows.

## Days without an IC

**Under 100 stocks.** 13 alpha-days have fewer than 100 stocks with both values, though at least as many members have a forward return, all of them Alpha 84's:

| Alpha | Day | Stocks | Members with a forward return | Members' return over the 5 days to that day |
|---|---|---:|---:|---:|
| 84 | 6 May 2010 | 65 | 438 | −6.8% |
| 84 | 4 Aug 2011 | 70 | 448 | −8.7% |
| 84 | 5 Aug 2011 | 91 | 448 | −8.5% |
| 84 | 8 Aug 2011 | 16 | 448 | −14.7% |
| 84 | 24 Aug 2015 | 51 | 431 | −9.5% |
| 84 | 5 Feb 2018 | 71 | 396 | −7.0% |
| 84 | 20 Dec 2018 | 91 | 382 | −6.6% |
| 84 | 24 Dec 2018 | 42 | 382 | −7.6% |
| 84 | 27 Feb 2020 | 59 | 371 | −11.6% |
| 84 | 28 Feb 2020 | 48 | 371 | −12.1% |
| 84 | 9 Mar 2020 | 99 | 371 | −13.0% |
| 84 | 12 Mar 2020 | 34 | 371 | −21.1% |
| 84 | 28 Oct 2020 | 87 | 362 | −4.9% |

Alpha 84 raises a ts_rank, which is 0 when today's value is the lowest of its window, to a power that is negative when the close has fallen, and 0 to a negative power is missing (`reports/alphas.md`). So after a sharp fall most members have no value: on each of these days the members' mean return over the last 5 days was between −21.1% and −4.9%.

The floor moves Alpha 84's window means by at most 0.0003: they are +0.0035, +0.0058 and +0.0040 with it, and +0.0032, +0.0059 and +0.0042 with every day of 2 stocks or more.

The floor is a number of stocks rather than a share of the members, because the noise in a day's IC depends on how many stocks it rests on. A floor of half the members with a forward return would instead drop 100 of Alpha 84's days, 87 of them with at least 100 stocks, and move Alpha 84's 2010-13 mean from +0.0035 to +0.0016.

**Values all tied.** On 7 alpha-days the stocks all share one alpha value, so there is no IC: Alpha 7 on 3 and Alpha 21 on 4 days.

## The means

| Window | Days with an IC, median alpha | Median alpha's mean IC | Positive of 100 | Above +0.01 | Below −0.01 | A day's IC, standard deviation |
|---|---:|---:|---:|---:|---:|---:|
| 2010-13 | 1,006 | +0.0023 | 76 | 0 | 0 | 0.077 |
| 2014-15 | 504 | +0.0016 | 74 | 2 | 0 | 0.083 |
| 2016-26 | 2,669 | +0.0036 | 82 | 13 | 1 | 0.105 |

The standard deviation is that of an alpha's daily ICs in the window, for the median alpha. The means are small next to it, as daily ICs are for any signal: what counts is whether a mean stays above zero over hundreds of days, which its standard error measures. Task 3.3 computes that with Newey and West's correction for autocorrelation; the median alpha's daily ICs have a correlation with the day before's of +0.022, +0.051 and +0.004 in the three windows.

## Each alpha's mean IC

Inputs: exact, or with stand-ins (`reference/alpha_tags.csv`). Alpha 56 is skipped.

| Alpha | Inputs | 2010-13 | 2014-15 | 2016-26 |
|---|---|---:|---:|---:|
| 1 | exact | +0.0025 | +0.0074 | +0.0060 |
| 2 | exact | +0.0081 | +0.0016 | +0.0034 |
| 3 | exact | +0.0029 | −0.0003 | −0.0004 |
| 4 | exact | +0.0010 | +0.0029 | +0.0072 |
| 5 | proxy | −0.0000 | +0.0039 | +0.0102 |
| 6 | exact | +0.0025 | +0.0009 | −0.0002 |
| 7 | proxy | +0.0034 | +0.0051 | +0.0029 |
| 8 | exact | +0.0017 | +0.0011 | +0.0064 |
| 9 | exact | +0.0001 | +0.0056 | +0.0113 |
| 10 | exact | −0.0019 | +0.0032 | +0.0089 |
| 11 | proxy | +0.0034 | +0.0105 | +0.0038 |
| 12 | exact | +0.0045 | +0.0041 | +0.0059 |
| 13 | exact | +0.0057 | +0.0067 | +0.0023 |
| 14 | exact | +0.0022 | +0.0004 | −0.0007 |
| 15 | exact | +0.0044 | +0.0014 | −0.0010 |
| 16 | exact | +0.0068 | +0.0066 | +0.0012 |
| 17 | exact | −0.0046 | +0.0015 | +0.0098 |
| 18 | exact | −0.0043 | +0.0015 | +0.0103 |
| 19 | exact | +0.0074 | +0.0057 | +0.0093 |
| 20 | exact | +0.0082 | +0.0161 | +0.0014 |
| 21 | proxy | +0.0036 | +0.0061 | +0.0062 |
| 22 | exact | +0.0030 | +0.0059 | +0.0009 |
| 23 | exact | +0.0054 | +0.0024 | +0.0067 |
| 24 | exact | +0.0038 | +0.0059 | +0.0087 |
| 25 | proxy | +0.0026 | +0.0058 | +0.0143 |
| 26 | exact | +0.0039 | +0.0035 | +0.0053 |
| 27 | proxy | +0.0024 | −0.0011 | +0.0007 |
| 28 | exact | −0.0009 | +0.0028 | +0.0074 |
| 29 | exact | +0.0027 | +0.0009 | +0.0024 |
| 30 | exact | +0.0017 | +0.0012 | +0.0075 |
| 31 | exact | +0.0003 | +0.0012 | +0.0023 |
| 32 | proxy | +0.0036 | +0.0008 | +0.0101 |
| 33 | exact | −0.0015 | −0.0042 | +0.0134 |
| 34 | exact | +0.0032 | +0.0088 | +0.0108 |
| 35 | exact | +0.0032 | +0.0066 | +0.0096 |
| 36 | proxy | +0.0018 | +0.0046 | +0.0044 |
| 37 | exact | +0.0011 | −0.0042 | +0.0119 |
| 38 | exact | −0.0023 | −0.0019 | +0.0135 |
| 39 | exact | −0.0029 | +0.0005 | +0.0044 |
| 40 | exact | +0.0051 | +0.0007 | +0.0021 |
| 41 | proxy | −0.0028 | +0.0006 | +0.0104 |
| 42 | proxy | −0.0058 | −0.0088 | +0.0026 |
| 43 | exact | +0.0044 | +0.0079 | +0.0064 |
| 44 | exact | +0.0060 | +0.0064 | +0.0029 |
| 45 | exact | +0.0040 | +0.0030 | +0.0033 |
| 46 | exact | −0.0030 | +0.0022 | +0.0075 |
| 47 | proxy | +0.0033 | +0.0038 | +0.0062 |
| 48 | proxy | +0.0031 | +0.0046 | −0.0006 |
| 49 | exact | −0.0038 | +0.0010 | +0.0115 |
| 50 | proxy | +0.0052 | −0.0027 | +0.0012 |
| 51 | exact | −0.0055 | +0.0005 | +0.0107 |
| 52 | exact | +0.0016 | −0.0014 | +0.0083 |
| 53 | exact | −0.0009 | −0.0014 | +0.0024 |
| 54 | exact | −0.0075 | −0.0047 | +0.0061 |
| 55 | exact | +0.0071 | +0.0042 | +0.0024 |
| 57 | proxy | −0.0039 | +0.0000 | +0.0084 |
| 58 | proxy | +0.0026 | +0.0029 | −0.0005 |
| 59 | proxy | +0.0030 | +0.0055 | +0.0006 |
| 60 | exact | +0.0011 | +0.0003 | +0.0097 |
| 61 | proxy | +0.0006 | +0.0028 | +0.0008 |
| 62 | proxy | −0.0010 | −0.0005 | +0.0034 |
| 63 | proxy | +0.0006 | +0.0015 | +0.0007 |
| 64 | proxy | −0.0034 | +0.0010 | +0.0043 |
| 65 | proxy | +0.0026 | +0.0068 | −0.0009 |
| 66 | proxy | +0.0028 | +0.0013 | +0.0055 |
| 67 | proxy | +0.0041 | +0.0031 | +0.0041 |
| 68 | exact | −0.0005 | −0.0004 | +0.0063 |
| 69 | proxy | +0.0015 | −0.0011 | −0.0025 |
| 70 | proxy | +0.0012 | +0.0002 | +0.0048 |
| 71 | proxy | +0.0014 | −0.0012 | +0.0067 |
| 72 | proxy | +0.0048 | +0.0025 | +0.0033 |
| 73 | proxy | +0.0054 | −0.0012 | −0.0001 |
| 74 | proxy | +0.0027 | −0.0020 | +0.0003 |
| 75 | proxy | +0.0004 | +0.0084 | +0.0057 |
| 76 | proxy | −0.0006 | +0.0030 | +0.0045 |
| 77 | proxy | −0.0016 | −0.0013 | +0.0009 |
| 78 | proxy | +0.0053 | −0.0017 | +0.0014 |
| 79 | proxy | +0.0041 | +0.0096 | +0.0024 |
| 80 | proxy | +0.0025 | +0.0076 | −0.0007 |
| 81 | proxy | +0.0051 | −0.0005 | −0.0002 |
| 82 | proxy | +0.0019 | +0.0021 | +0.0032 |
| 83 | proxy | +0.0024 | −0.0000 | +0.0106 |
| 84 | proxy | +0.0035 | +0.0058 | +0.0040 |
| 85 | exact | +0.0022 | +0.0028 | +0.0026 |
| 86 | proxy | −0.0034 | +0.0003 | +0.0060 |
| 87 | proxy | −0.0003 | +0.0048 | +0.0052 |
| 88 | exact | +0.0002 | +0.0032 | −0.0009 |
| 89 | proxy | +0.0063 | +0.0062 | −0.0002 |
| 90 | proxy | +0.0006 | +0.0009 | +0.0062 |
| 91 | proxy | −0.0001 | +0.0064 | +0.0003 |
| 92 | exact | +0.0008 | −0.0059 | +0.0041 |
| 93 | proxy | +0.0012 | −0.0056 | +0.0004 |
| 94 | proxy | +0.0027 | −0.0037 | −0.0023 |
| 95 | exact | +0.0020 | −0.0036 | −0.0010 |
| 96 | proxy | +0.0007 | +0.0038 | −0.0022 |
| 97 | proxy | +0.0011 | +0.0006 | −0.0012 |
| 98 | proxy | +0.0033 | +0.0023 | +0.0007 |
| 99 | exact | +0.0044 | −0.0003 | +0.0020 |
| 100 | proxy | +0.0005 | −0.0018 | +0.0024 |
| 101 | exact | +0.0074 | +0.0088 | −0.0101 |

## The paper's timing for its delay-0 alphas

The paper trades its four delay-0 alphas at the close that computes them, which this project does not: an alpha computed from day t's close is known only once that close is past. For comparison, here are their mean ICs against the return from day t's close to day t+1's as well (`evaluate.same_close_returns`):

| Alpha | Traded at | 2010-13 | 2014-15 | 2016-26 |
|---|---|---:|---:|---:|
| 42 | the next open | −0.0058 | −0.0088 | +0.0026 |
| 42 | the same close | +0.0038 | −0.0005 | +0.0047 |
| 48 | the next open | +0.0031 | +0.0046 | −0.0006 |
| 48 | the same close | +0.0060 | +0.0045 | +0.0013 |
| 53 | the next open | −0.0009 | −0.0014 | +0.0024 |
| 53 | the same close | +0.0107 | +0.0057 | +0.0095 |
| 54 | the next open | −0.0075 | −0.0047 | +0.0061 |
| 54 | the same close | +0.0113 | +0.0102 | +0.0139 |

In 2010-13 the same close gives the higher mean for all 4. Part of what the paper's timing adds is the move from day t's close to day t+1's open, which a trade at the next open cannot earn.

## Ties decided by rounding

Task 3.1 found that when two members' prices are equal, rounding decides whether they tie in a rank (`reports/clean_prices.md`). To see whether such ties move the ICs, each alpha's values are rounded to 10 significant digits before ranking, so that values equal but for rounding tie. The daily ICs then change on 94,796 of the 417,880 alpha-days with an IC, by at most 0.0068, and no window mean moves by more than 0.000034 (Alpha 89 in 2010-13), 1.8% of that mean's standard error, the daily ICs' standard deviation over the square root of their number. So the ICs do not turn on ties.

## Limits

1. **Significance comes next.** A mean IC of a few thousandths against a daily spread of about 0.1 cannot be judged without its standard error, which task 3.3 computes.
2. **2016-26 rests on fewer stocks** until January's download, as above.
3. **The forward returns' own limits** carry over (`reports/forward_returns.md`): the one-price bars, whose opens some forward returns use, and the member-days lost where a file ends or a fix blanks the next day.
