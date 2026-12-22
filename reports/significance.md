# Significance, checked on 22 December 2026

Phase 3, task 3.3. Each alpha's mean IC in each window (`reports/ic.md`) is tested against zero: `evaluate.window_tests` regresses the window's daily ICs on a constant, whose estimate is their mean, with Newey and West's standard error (statsmodels' `cov_type="HAC"`), and the t-statistic is the mean over its standard error. A plain standard error assumes that each day's IC has nothing to do with the day before's. A persistent signal holds much the same positions for days, so its good and bad days come in streaks, which carry less information than as many separate days, and a plain standard error would make its t too large. Newey and West's adds the covariances of ICs up to a number of days apart, the lags, weighted down with the distance, so that streaks widen it. The lags follow Newey and West's rule of thumb, floor(4 (T/100)^(2/9)) for T days (`evaluate.newey_west_lags`). Days without an IC are left out, and the p-values, which task 3.5 uses, come from the normal distribution. `scripts/check_significance.py` reads `data/processed/ic.parquet` and writes this report in a few seconds, so no table of the tests is stored.

## How much the correction matters

| Window | Days | Lags | A day's IC against the day before's, median alpha | Standard error over the plain one, median alpha | Largest |
|---|---:|---:|---:|---:|---|
| 2010-13 | 1,006 | 6 | +0.023 | 1.005 | 1.132 (Alpha 45) |
| 2014-15 | 504 | 5 | +0.051 | 1.055 | 1.197 (Alpha 43) |
| 2016-26 | 2,669 | 8 | +0.004 | 0.988 | 1.065 (Alpha 10) |

A day's IC against the day before's is the correlation of an alpha's daily ICs with those of the day before, and the plain standard error is Newey and West's with no lags. A day's IC barely moves with the day before's, since each day's forward return runs from one open to the next, so no two overlap, and only signals that change slowly link them. So the correction moves the median alpha's standard error by at most 5.5%, and widens the most persistent alpha's by 20%.

## How many alphas clear t > 3

| Window | Days | t > 3 | t < −3 | \|t\| > 2 | Mean IC that t = 3 needs |
|---|---:|---:|---:|---:|---:|
| 2010-13 | 1,006 | 5 | 0 | 17 | 0.0073 |
| 2014-15 | 504 | 3 | 0 | 12 | 0.0120 |
| 2016-26 | 2,669 | 26 | 1 | 51 | 0.0060 |

The last column is 3 times the median alpha's standard error. A t-statistic grows with the square root of the days: with the same mean IC and the same daily spread, an alpha's t over the 2,669 days of 2016-26 is 1.63 times its t over the 1,006 of 2010-13. The windows' spreads differ too, so t = 3 needs a mean IC of 0.0073 in 2010-13, 0.0120 in 2014-15 and 0.0060 in 2016-26. The counts cannot be compared as they stand, then: the decay regression of task 3.4 compares the mean ICs themselves.

The alphas that clear it change from window to window. The 5 that clear t > 3 in 2010-13, Alphas 2, 55, 16, 89 and 13, clear it in neither later window. Of the 26 that clear it in 2016-26, none had a t above 2 in 2010-13, and 12 had a negative mean there. One alpha falls below t = −3: Alpha 101 in 2016-26 (−3.01), which predicts returns in reverse there; each alpha keeps the sign the paper gives it.

## Other lags

Alphas with t > 3, and in brackets any with t < −3:

| Lags | 2010-13 | 2014-15 | 2016-26 |
|---|---:|---:|---:|
| None: the plain standard error | 7 | 3 | 27 (1) |
| The rule's 6, 5 and 8 | 5 | 3 | 26 (1) |
| 21, about a month | 7 | 2 | 24 |
| 63, about a quarter | 7 | 2 (1) | 26 |

No count moves by more than 2 from the rule's, so the counts do not turn on the lags. Longer lags would catch slower streaks, but each covariance they add is itself an estimate, so they add noise. With each alpha's 2010-13 ICs shuffled into a random order, which leaves no streaks at all, the standard error with 63 lags still ranges from 0.74 to 1.14 times the plain one across the alphas, from the 5th percentile to the 95th, against 0.94 to 1.05 with the rule's 6.

## Each alpha's mean IC and t

With the rule's lags; a t beyond ±3 is in bold.

| Alpha | 2010-13 mean | t | 2014-15 mean | t | 2016-26 mean | t |
|---|---:|---:|---:|---:|---:|---:|
| 1 | +0.0025 | +0.79 | +0.0074 | +1.51 | +0.0060 | +2.17 |
| 2 | +0.0081 | **+4.50** | +0.0016 | +0.53 | +0.0034 | +2.68 |
| 3 | +0.0029 | +1.80 | −0.0003 | −0.11 | −0.0004 | −0.33 |
| 4 | +0.0010 | +0.30 | +0.0029 | +0.47 | +0.0072 | +2.45 |
| 5 | −0.0000 | −0.00 | +0.0039 | +0.63 | +0.0102 | **+3.69** |
| 6 | +0.0025 | +1.11 | +0.0009 | +0.22 | −0.0002 | −0.12 |
| 7 | +0.0034 | +1.64 | +0.0051 | +1.23 | +0.0029 | +1.63 |
| 8 | +0.0017 | +0.47 | +0.0011 | +0.19 | +0.0064 | +2.12 |
| 9 | +0.0001 | +0.02 | +0.0056 | +0.96 | +0.0113 | **+3.64** |
| 10 | −0.0019 | −0.55 | +0.0032 | +0.58 | +0.0089 | +2.995 |
| 11 | +0.0034 | +1.39 | +0.0105 | +2.49 | +0.0038 | +1.96 |
| 12 | +0.0045 | +1.78 | +0.0041 | +1.12 | +0.0059 | **+3.32** |
| 13 | +0.0057 | **+3.30** | +0.0067 | +2.20 | +0.0023 | +1.75 |
| 14 | +0.0022 | +0.93 | +0.0004 | +0.10 | −0.0007 | −0.35 |
| 15 | +0.0044 | +2.64 | +0.0014 | +0.56 | −0.0010 | −0.77 |
| 16 | +0.0068 | **+3.78** | +0.0066 | +2.41 | +0.0012 | +0.92 |
| 17 | −0.0046 | −1.33 | +0.0015 | +0.29 | +0.0098 | **+3.45** |
| 18 | −0.0043 | −1.30 | +0.0015 | +0.29 | +0.0103 | **+3.49** |
| 19 | +0.0074 | +1.96 | +0.0057 | +0.93 | +0.0093 | +2.97 |
| 20 | +0.0082 | +2.77 | +0.0161 | **+3.12** | +0.0014 | +0.42 |
| 21 | +0.0036 | +1.61 | +0.0061 | +1.43 | +0.0062 | +2.88 |
| 22 | +0.0030 | +1.38 | +0.0059 | +1.88 | +0.0009 | +0.49 |
| 23 | +0.0054 | +1.66 | +0.0024 | +0.52 | +0.0067 | +2.60 |
| 24 | +0.0038 | +1.15 | +0.0059 | +1.05 | +0.0087 | **+3.46** |
| 25 | +0.0026 | +0.72 | +0.0058 | +1.01 | +0.0143 | **+4.81** |
| 26 | +0.0039 | +1.84 | +0.0035 | +0.98 | +0.0053 | +2.95 |
| 27 | +0.0024 | +1.40 | −0.0011 | −0.41 | +0.0007 | +0.59 |
| 28 | −0.0009 | −0.35 | +0.0028 | +0.65 | +0.0074 | **+3.13** |
| 29 | +0.0027 | +0.85 | +0.0009 | +0.16 | +0.0024 | +0.83 |
| 30 | +0.0017 | +0.59 | +0.0012 | +0.27 | +0.0075 | +2.77 |
| 31 | +0.0003 | +0.13 | +0.0012 | +0.33 | +0.0023 | +1.10 |
| 32 | +0.0036 | +1.07 | +0.0008 | +0.15 | +0.0101 | **+3.93** |
| 33 | −0.0015 | −0.35 | −0.0042 | −0.64 | +0.0134 | **+3.67** |
| 34 | +0.0032 | +1.06 | +0.0088 | +1.80 | +0.0108 | **+4.22** |
| 35 | +0.0032 | +0.95 | +0.0066 | +1.05 | +0.0096 | **+3.30** |
| 36 | +0.0018 | +0.75 | +0.0046 | +1.43 | +0.0044 | +2.18 |
| 37 | +0.0011 | +0.33 | −0.0042 | −0.81 | +0.0119 | **+4.42** |
| 38 | −0.0023 | −0.54 | −0.0019 | −0.28 | +0.0135 | **+3.91** |
| 39 | −0.0029 | −0.85 | +0.0005 | +0.08 | +0.0044 | +1.43 |
| 40 | +0.0051 | +2.18 | +0.0007 | +0.15 | +0.0021 | +1.02 |
| 41 | −0.0028 | −0.81 | +0.0006 | +0.11 | +0.0104 | **+3.74** |
| 42 | −0.0058 | −1.46 | −0.0088 | −1.69 | +0.0026 | +0.86 |
| 43 | +0.0044 | +1.57 | +0.0079 | +1.52 | +0.0064 | +2.49 |
| 44 | +0.0060 | +2.99 | +0.0064 | +2.04 | +0.0029 | +1.98 |
| 45 | +0.0040 | +1.80 | +0.0030 | +1.01 | +0.0033 | +2.17 |
| 46 | −0.0030 | −0.99 | +0.0022 | +0.41 | +0.0075 | +2.89 |
| 47 | +0.0033 | +0.96 | +0.0038 | +0.55 | +0.0062 | +2.01 |
| 48 | +0.0031 | +2.23 | +0.0046 | +2.45 | −0.0006 | −0.53 |
| 49 | −0.0038 | −1.09 | +0.0010 | +0.18 | +0.0115 | **+4.36** |
| 50 | +0.0052 | +2.90 | −0.0027 | −0.98 | +0.0012 | +0.94 |
| 51 | −0.0055 | −1.64 | +0.0005 | +0.09 | +0.0107 | **+4.07** |
| 52 | +0.0016 | +0.54 | −0.0014 | −0.28 | +0.0083 | **+3.41** |
| 53 | −0.0009 | −0.27 | −0.0014 | −0.28 | +0.0024 | +0.88 |
| 54 | −0.0075 | −2.50 | −0.0047 | −0.89 | +0.0061 | +2.13 |
| 55 | +0.0071 | **+4.16** | +0.0042 | +1.56 | +0.0024 | +1.96 |
| 57 | −0.0039 | −1.28 | +0.0000 | +0.01 | +0.0084 | **+3.05** |
| 58 | +0.0026 | +1.62 | +0.0029 | +1.22 | −0.0005 | −0.39 |
| 59 | +0.0030 | +1.97 | +0.0055 | +2.31 | +0.0006 | +0.49 |
| 60 | +0.0011 | +0.33 | +0.0003 | +0.06 | +0.0097 | **+3.42** |
| 61 | +0.0006 | +0.24 | +0.0028 | +0.68 | +0.0008 | +0.41 |
| 62 | −0.0010 | −0.44 | −0.0005 | −0.15 | +0.0034 | +1.93 |
| 63 | +0.0006 | +0.30 | +0.0015 | +0.50 | +0.0007 | +0.44 |
| 64 | −0.0034 | −1.31 | +0.0010 | +0.21 | +0.0043 | +2.03 |
| 65 | +0.0026 | +1.10 | +0.0068 | +1.73 | −0.0009 | −0.49 |
| 66 | +0.0028 | +1.11 | +0.0013 | +0.28 | +0.0055 | +2.61 |
| 67 | +0.0041 | +1.60 | +0.0031 | +0.79 | +0.0041 | +1.75 |
| 68 | −0.0005 | −0.26 | −0.0004 | −0.12 | +0.0063 | **+3.53** |
| 69 | +0.0015 | +0.78 | −0.0011 | −0.36 | −0.0025 | −1.44 |
| 70 | +0.0012 | +0.46 | +0.0002 | +0.05 | +0.0048 | +2.22 |
| 71 | +0.0014 | +0.59 | −0.0012 | −0.30 | +0.0067 | **+3.18** |
| 72 | +0.0048 | +2.34 | +0.0025 | +0.78 | +0.0033 | +1.82 |
| 73 | +0.0054 | +1.82 | −0.0012 | −0.28 | −0.0001 | −0.03 |
| 74 | +0.0027 | +1.35 | −0.0020 | −0.71 | +0.0003 | +0.21 |
| 75 | +0.0004 | +0.24 | +0.0084 | **+3.07** | +0.0057 | **+3.83** |
| 76 | −0.0006 | −0.29 | +0.0030 | +0.73 | +0.0045 | +2.35 |
| 77 | −0.0016 | −0.64 | −0.0013 | −0.37 | +0.0009 | +0.43 |
| 78 | +0.0053 | +2.70 | −0.0017 | −0.50 | +0.0014 | +0.93 |
| 79 | +0.0041 | +2.15 | +0.0096 | **+3.40** | +0.0024 | +1.68 |
| 80 | +0.0025 | +1.20 | +0.0076 | +2.45 | −0.0007 | −0.47 |
| 81 | +0.0051 | +2.81 | −0.0005 | −0.17 | −0.0002 | −0.10 |
| 82 | +0.0019 | +0.92 | +0.0021 | +0.55 | +0.0032 | +1.69 |
| 83 | +0.0024 | +0.60 | −0.0000 | −0.01 | +0.0106 | **+3.79** |
| 84 | +0.0035 | +0.99 | +0.0058 | +0.99 | +0.0040 | +1.41 |
| 85 | +0.0022 | +1.02 | +0.0028 | +0.84 | +0.0026 | +1.49 |
| 86 | −0.0034 | −1.42 | +0.0003 | +0.08 | +0.0060 | **+3.01** |
| 87 | −0.0003 | −0.11 | +0.0048 | +1.20 | +0.0052 | +2.36 |
| 88 | +0.0002 | +0.07 | +0.0032 | +1.14 | −0.0009 | −0.61 |
| 89 | +0.0063 | **+3.37** | +0.0062 | +2.21 | −0.0002 | −0.16 |
| 90 | +0.0006 | +0.27 | +0.0009 | +0.27 | +0.0062 | **+3.67** |
| 91 | −0.0001 | −0.06 | +0.0064 | +2.46 | +0.0003 | +0.22 |
| 92 | +0.0008 | +0.44 | −0.0059 | −1.94 | +0.0041 | +2.89 |
| 93 | +0.0012 | +0.67 | −0.0056 | −1.80 | +0.0004 | +0.27 |
| 94 | +0.0027 | +1.29 | −0.0037 | −1.40 | −0.0023 | −1.41 |
| 95 | +0.0020 | +1.03 | −0.0036 | −1.02 | −0.0010 | −0.61 |
| 96 | +0.0007 | +0.40 | +0.0038 | +1.79 | −0.0022 | −2.03 |
| 97 | +0.0011 | +0.56 | +0.0006 | +0.20 | −0.0012 | −0.81 |
| 98 | +0.0033 | +1.70 | +0.0023 | +0.69 | +0.0007 | +0.49 |
| 99 | +0.0044 | +2.10 | −0.0003 | −0.10 | +0.0020 | +1.12 |
| 100 | +0.0005 | +0.28 | −0.0018 | −0.81 | +0.0024 | +2.06 |
| 101 | +0.0074 | +1.97 | +0.0088 | +1.40 | −0.0101 | **−3.01** |

## Limits

1. **Luck.** With 100 alphas tested in each window, a few clear any bar by chance. Task 3.5 counts them against Harvey, Liu and Zhu's hurdle and with Benjamini and Hochberg's method.
2. **The windows' lengths**, as above: compare their mean ICs, not their counts.
3. **2016-26 rests on fewer stocks** until January's download (`reports/ic.md`).
