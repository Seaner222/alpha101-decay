# Decay regression, checked on 22 December 2026

Phase 3, tasks 3.4 and 3.5: does an alpha's IC fall after 2013? The decay regression, IC_t = a + b OOS_t + c POST_t + e_t with OOS = 1 in 2014-15 and POST = 1 in 2016-26, is fitted to each alpha's daily ICs (`evaluate.decay_regression`). With only these two switches, its estimates are the window means of `reports/ic.md`: a is the 2010-13 mean IC, and b and c are the changes from it to the 2014-15 mean and to the 2016-26 mean. What the regression adds is a standard error for each change: Newey and West's, as in `reports/significance.md`, from one fit to all of an alpha's days, with 9 lags by their rule of thumb. The tables add c − b, the change from 2014-15 to 2016-26. 2014-15 is already out of sample, so c − b separates the effect of publication from the fall that an alpha picked for its 2010-13 results would show afterwards anyway, the comparison McLean and Pontiff make. `evaluate.pooled_decay` fits the regression to all the alphas at once, each with its own a (alpha fixed effects) and b and c shared, so that b and c are the average alpha's changes. `scripts/check_decay.py` writes this report in a few seconds, so no table of the regressions is stored.

## The average alpha

| Change | Estimate | Standard error | t |
|---|---:|---:|---:|
| b, 2014-15 against 2010-13 | +0.0004 | 0.0025 | +0.17 |
| c, 2016-26 against 2010-13 | +0.0024 | 0.0016 | +1.50 |
| c − b, 2016-26 against 2014-15 | +0.0020 | 0.0024 | +0.83 |

The 100 alphas' 2010-13 means average +0.0018; adding b and c gives +0.0022 for 2014-15 and +0.0042 for 2016-26. So the average alpha's IC is 25% higher out of sample and 137% higher after publication, where McLean and Pontiff found the returns of 97 published predictors 26% lower out of sample and 58% lower after publication. No change clears t = 2: across the alphas, the IC has not fallen.

## Alphas that move together

| Window | Correlation of two alphas' daily ICs, on average | Independent alphas it amounts to |
|---|---:|---:|
| 2010-13 | +0.185 | 5.2 |
| 2014-15 | +0.206 | 4.7 |
| 2016-26 | +0.208 | 4.6 |

On any day the alphas' ICs rise and fall together, since many of them hold much the same positions. Two alphas' daily ICs correlate +0.19 to +0.21 on average, so the 100 alphas carry about as much independent information as 5 would, by the usual count, N / (1 + (N − 1) ρ) for N alphas whose ICs correlate ρ. Taken as independent, the 417,880 alpha-days would give c a standard error of 0.00035 and a t of +6.97 (`evaluate.pooled_decay` with `independent=True`, White's standard error). Driscoll and Kraay's standard error, which the pooled regression uses, applies Newey and West's to the sum of each day's contributions across the alphas, so that a day counts once however many alphas it holds: 0.00162 for c, whose t is then +1.50. In effect, the pooled regression is the regression of the average alpha's daily IC.

With other lags, the pooled t-statistics are:

| Lags | t of b | t of c | t of c − b |
|---|---:|---:|---:|
| None | +0.19 | +1.49 | +0.89 |
| The rule's 9 | +0.17 | +1.50 | +0.83 |
| 21, about a month | +0.17 | +1.50 | +0.80 |
| 63, about a quarter | +0.17 | +1.47 | +0.82 |

No t moves by more than 0.06 from the rule's: daily ICs barely depend on the day before's (`reports/significance.md`).

## Each alpha

| Change | Below 0 | t < −3 | t < −2 | t > 2 | t > 3 | Benjamini-Hochberg at 5% |
|---|---:|---:|---:|---:|---:|---:|
| b, 2014-15 against 2010-13 | 45 | 0 | 1 | 2 | 0 | 0 |
| c, 2016-26 against 2010-13 | 39 | 1 | 8 | 21 | 5 | 10 |
| c − b, 2016-26 against 2014-15 | 34 | 0 | 7 | 3 | 1 | 0 |

Beyond t = ±3, c falls below −3 for Alpha 101 and rises above 3 for Alphas 17, 18, 49, 51 and 54; c − b rises above 3 for Alpha 92. With 100 alphas tested, a few clear any bar by chance. Benjamini and Hochberg's method keeps the expected share of false finds among the changes it accepts at 5% (`reports/significance.md`). It accepts c for Alphas 17, 18, 38, 41, 49, 51, 54, 57 and 86, which rose, and Alpha 101, which fell; no alpha's b or c − b passes.

## Groups of alphas

The pooled regression on groups of alphas, with t in brackets:

| Group | Alphas | 2010-13 mean, average | b | c | c − b |
|---|---:|---:|---:|---:|---:|
| All | 100 | +0.0018 | +0.0004 (+0.17) | +0.0024 (+1.50) | +0.0020 (+0.83) |
| Exact | 50 | +0.0019 | +0.0005 (+0.17) | +0.0034 (+1.77) | +0.0029 (+1.01) |
| Proxy | 50 | +0.0017 | +0.0004 (+0.16) | +0.0015 (+1.05) | +0.0011 (+0.55) |
| 2010-13 mean above 0 | 76 | +0.0032 | −0.0004 (−0.17) | +0.0002 (+0.12) | +0.0005 (+0.25) |
| 2010-13 t above 2 | 16 | +0.0056 | −0.0018 (−0.87) | −0.0041 (−3.19) | −0.0023 (−1.20) |

Exact alphas are computed as the paper gives them, and proxies with the stand-ins that the README's Formulas section lists (`reference/alpha_tags.csv`).

The alphas that did best in 2010-13 fell. Of the 16 with a t above 2 there (`reports/significance.md`), all have a lower IC in 2016-26, and pooled they lose 32% of their 2010-13 IC in 2014-15 and 73% in 2016-26 (t −3.19). But picking alphas for their 2010-13 results also picks their luck there. The typical standard error of a 2010-13 mean, 0.0027, is nearly as large as the spread of those means across the alphas, 0.0032, so much of that spread is luck, which does not repeat, and alphas picked for high means fall back even if nothing changed. The pick does not touch 2014-15, which is out of sample for them too: measured from there, their change after publication, c − b, is −0.0023 (t −1.20).

## How the alphas' order changed

Across the alphas, the 2010-13 means correlate +0.45 with the 2014-15 means and −0.38 with the 2016-26 means, and the 2014-15 means −0.05 with the 2016-26 ones. With about 5 independent alphas' worth of information, a correlation across the alphas is a pattern, not proof.

## Each alpha's changes

A t beyond ±3 is in bold.

| Alpha | 2010-13 mean | b | t | c | t | c − b | t |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | +0.0025 | +0.0048 | +0.80 | +0.0035 | +0.82 | −0.0013 | −0.22 |
| 2 | +0.0081 | −0.0064 | −1.74 | −0.0046 | −2.07 | +0.0018 | +0.52 |
| 3 | +0.0029 | −0.0032 | −0.97 | −0.0033 | −1.60 | −0.0001 | −0.03 |
| 4 | +0.0010 | +0.0018 | +0.27 | +0.0061 | +1.38 | +0.0043 | +0.64 |
| 5 | −0.0000 | +0.0039 | +0.55 | +0.0102 | +2.31 | +0.0063 | +0.94 |
| 6 | +0.0025 | −0.0015 | −0.32 | −0.0027 | −0.93 | −0.0012 | −0.25 |
| 7 | +0.0034 | +0.0017 | +0.37 | −0.0005 | −0.19 | −0.0022 | −0.50 |
| 8 | +0.0017 | −0.0006 | −0.09 | +0.0047 | +0.98 | +0.0053 | +0.83 |
| 9 | +0.0001 | +0.0055 | +0.76 | +0.0112 | +2.27 | +0.0057 | +0.83 |
| 10 | −0.0019 | +0.0051 | +0.75 | +0.0108 | +2.36 | +0.0057 | +0.87 |
| 11 | +0.0034 | +0.0071 | +1.45 | +0.0004 | +0.13 | −0.0067 | −1.43 |
| 12 | +0.0045 | −0.0004 | −0.09 | +0.0014 | +0.44 | +0.0018 | +0.44 |
| 13 | +0.0057 | +0.0010 | +0.28 | −0.0034 | −1.52 | −0.0044 | −1.30 |
| 14 | +0.0022 | −0.0018 | −0.37 | −0.0029 | −0.95 | −0.0011 | −0.24 |
| 15 | +0.0044 | −0.0030 | −1.04 | −0.0054 | −2.57 | −0.0023 | −0.86 |
| 16 | +0.0068 | −0.0003 | −0.08 | −0.0056 | −2.40 | −0.0053 | −1.74 |
| 17 | −0.0046 | +0.0060 | +0.95 | +0.0143 | **+3.18** | +0.0083 | +1.38 |
| 18 | −0.0043 | +0.0058 | +0.93 | +0.0146 | **+3.24** | +0.0087 | +1.46 |
| 19 | +0.0074 | −0.0017 | −0.23 | +0.0018 | +0.38 | +0.0035 | +0.50 |
| 20 | +0.0082 | +0.0079 | +1.36 | −0.0068 | −1.52 | −0.0147 | −2.43 |
| 21 | +0.0036 | +0.0025 | +0.51 | +0.0026 | +0.82 | +0.0001 | +0.02 |
| 22 | +0.0030 | +0.0030 | +0.78 | −0.0021 | −0.74 | −0.0051 | −1.37 |
| 23 | +0.0054 | −0.0030 | −0.53 | +0.0013 | +0.32 | +0.0043 | +0.82 |
| 24 | +0.0038 | +0.0021 | +0.34 | +0.0050 | +1.23 | +0.0028 | +0.47 |
| 25 | +0.0026 | +0.0032 | +0.46 | +0.0117 | +2.49 | +0.0085 | +1.27 |
| 26 | +0.0039 | −0.0004 | −0.10 | +0.0014 | +0.50 | +0.0018 | +0.45 |
| 27 | +0.0024 | −0.0035 | −1.07 | −0.0017 | −0.79 | +0.0018 | +0.60 |
| 28 | −0.0009 | +0.0037 | +0.73 | +0.0083 | +2.36 | +0.0046 | +0.92 |
| 29 | +0.0027 | −0.0018 | −0.28 | −0.0003 | −0.06 | +0.0015 | +0.24 |
| 30 | +0.0017 | −0.0005 | −0.10 | +0.0058 | +1.43 | +0.0063 | +1.19 |
| 31 | +0.0003 | +0.0009 | +0.21 | +0.0019 | +0.60 | +0.0010 | +0.25 |
| 32 | +0.0036 | −0.0029 | −0.48 | +0.0064 | +1.53 | +0.0093 | +1.68 |
| 33 | −0.0015 | −0.0027 | −0.32 | +0.0149 | +2.56 | +0.0176 | +2.24 |
| 34 | +0.0032 | +0.0055 | +0.94 | +0.0076 | +1.90 | +0.0020 | +0.36 |
| 35 | +0.0032 | +0.0034 | +0.46 | +0.0064 | +1.44 | +0.0030 | +0.41 |
| 36 | +0.0018 | +0.0028 | +0.70 | +0.0025 | +0.80 | −0.0002 | −0.06 |
| 37 | +0.0011 | −0.0054 | −0.84 | +0.0108 | +2.53 | +0.0162 | +2.68 |
| 38 | −0.0023 | +0.0004 | +0.05 | +0.0158 | +2.85 | +0.0154 | +1.96 |
| 39 | −0.0029 | +0.0035 | +0.46 | +0.0073 | +1.62 | +0.0038 | +0.51 |
| 40 | +0.0051 | −0.0044 | −0.88 | −0.0030 | −0.99 | +0.0014 | +0.29 |
| 41 | −0.0028 | +0.0034 | +0.51 | +0.0131 | +2.94 | +0.0098 | +1.58 |
| 42 | −0.0058 | −0.0030 | −0.45 | +0.0084 | +1.70 | +0.0114 | +1.85 |
| 43 | +0.0044 | +0.0035 | +0.57 | +0.0020 | +0.52 | −0.0015 | −0.25 |
| 44 | +0.0060 | +0.0004 | +0.10 | −0.0031 | −1.24 | −0.0035 | −0.98 |
| 45 | +0.0040 | −0.0009 | −0.25 | −0.0007 | −0.25 | +0.0003 | +0.08 |
| 46 | −0.0030 | +0.0052 | +0.84 | +0.0105 | +2.62 | +0.0053 | +0.90 |
| 47 | +0.0033 | +0.0006 | +0.07 | +0.0029 | +0.64 | +0.0024 | +0.31 |
| 48 | +0.0031 | +0.0015 | +0.62 | −0.0037 | −2.12 | −0.0051 | −2.38 |
| 49 | −0.0038 | +0.0048 | +0.71 | +0.0153 | **+3.46** | +0.0105 | +1.65 |
| 50 | +0.0052 | −0.0078 | −2.38 | −0.0040 | −1.77 | +0.0039 | +1.28 |
| 51 | −0.0055 | +0.0059 | +0.92 | +0.0162 | **+3.75** | +0.0103 | +1.71 |
| 52 | +0.0016 | −0.0031 | −0.53 | +0.0067 | +1.75 | +0.0098 | +1.76 |
| 53 | −0.0009 | −0.0005 | −0.09 | +0.0032 | +0.76 | +0.0037 | +0.68 |
| 54 | −0.0075 | +0.0028 | +0.46 | +0.0136 | **+3.27** | +0.0108 | +1.79 |
| 55 | +0.0071 | −0.0029 | −0.90 | −0.0047 | −2.19 | −0.0018 | −0.59 |
| 57 | −0.0039 | +0.0039 | +0.67 | +0.0123 | +2.98 | +0.0083 | +1.47 |
| 58 | +0.0026 | +0.0003 | +0.10 | −0.0031 | −1.52 | −0.0034 | −1.23 |
| 59 | +0.0030 | +0.0025 | +0.87 | −0.0025 | −1.29 | −0.0050 | −1.89 |
| 60 | +0.0011 | −0.0008 | −0.12 | +0.0086 | +2.00 | +0.0094 | +1.49 |
| 61 | +0.0006 | +0.0022 | +0.45 | +0.0002 | +0.05 | −0.0021 | −0.44 |
| 62 | −0.0010 | +0.0005 | +0.13 | +0.0044 | +1.55 | +0.0039 | +1.10 |
| 63 | +0.0006 | +0.0009 | +0.25 | +0.0001 | +0.04 | −0.0008 | −0.24 |
| 64 | −0.0034 | +0.0044 | +0.81 | +0.0077 | +2.33 | +0.0033 | +0.62 |
| 65 | +0.0026 | +0.0042 | +0.90 | −0.0036 | −1.19 | −0.0078 | −1.74 |
| 66 | +0.0028 | −0.0015 | −0.27 | +0.0027 | +0.83 | +0.0042 | +0.81 |
| 67 | +0.0041 | −0.0010 | −0.20 | +0.0000 | +0.01 | +0.0010 | +0.21 |
| 68 | −0.0005 | +0.0002 | +0.04 | +0.0068 | +2.52 | +0.0067 | +1.78 |
| 69 | +0.0015 | −0.0026 | −0.70 | −0.0040 | −1.52 | −0.0014 | −0.37 |
| 70 | +0.0012 | −0.0010 | −0.22 | +0.0036 | +1.08 | +0.0046 | +1.06 |
| 71 | +0.0014 | −0.0026 | −0.54 | +0.0053 | +1.63 | +0.0079 | +1.69 |
| 72 | +0.0048 | −0.0023 | −0.60 | −0.0015 | −0.57 | +0.0008 | +0.21 |
| 73 | +0.0054 | −0.0066 | −1.29 | −0.0055 | −1.39 | +0.0011 | +0.22 |
| 74 | +0.0027 | −0.0047 | −1.30 | −0.0024 | −0.99 | +0.0023 | +0.70 |
| 75 | +0.0004 | +0.0079 | +2.36 | +0.0052 | +2.30 | −0.0027 | −0.83 |
| 76 | −0.0006 | +0.0036 | +0.80 | +0.0051 | +1.80 | +0.0015 | +0.34 |
| 77 | −0.0016 | +0.0003 | +0.07 | +0.0025 | +0.78 | +0.0022 | +0.54 |
| 78 | +0.0053 | −0.0070 | −1.79 | −0.0039 | −1.59 | +0.0031 | +0.83 |
| 79 | +0.0041 | +0.0055 | +1.57 | −0.0017 | −0.69 | −0.0072 | −2.21 |
| 80 | +0.0025 | +0.0051 | +1.36 | −0.0032 | −1.23 | −0.0083 | −2.41 |
| 81 | +0.0051 | −0.0056 | −1.69 | −0.0053 | −2.26 | +0.0003 | +0.10 |
| 82 | +0.0019 | +0.0002 | +0.05 | +0.0013 | +0.45 | +0.0011 | +0.24 |
| 83 | +0.0024 | −0.0024 | −0.35 | +0.0083 | +1.67 | +0.0107 | +1.71 |
| 84 | +0.0035 | +0.0023 | +0.33 | +0.0005 | +0.11 | −0.0018 | −0.27 |
| 85 | +0.0022 | +0.0006 | +0.15 | +0.0004 | +0.14 | −0.0002 | −0.05 |
| 86 | −0.0034 | +0.0037 | +0.82 | +0.0094 | +2.99 | +0.0057 | +1.34 |
| 87 | −0.0003 | +0.0051 | +1.08 | +0.0055 | +1.58 | +0.0004 | +0.09 |
| 88 | +0.0002 | +0.0030 | +0.84 | −0.0011 | −0.40 | −0.0041 | −1.30 |
| 89 | +0.0063 | −0.0001 | −0.03 | −0.0066 | −2.73 | −0.0065 | −2.00 |
| 90 | +0.0006 | +0.0003 | +0.08 | +0.0056 | +1.99 | +0.0053 | +1.41 |
| 91 | −0.0001 | +0.0065 | +2.09 | +0.0004 | +0.18 | −0.0061 | −2.11 |
| 92 | +0.0008 | −0.0067 | −1.94 | +0.0033 | +1.46 | +0.0100 | **+3.04** |
| 93 | +0.0012 | −0.0068 | −1.85 | −0.0009 | −0.38 | +0.0060 | +1.71 |
| 94 | +0.0027 | −0.0063 | −1.90 | −0.0050 | −1.88 | +0.0014 | +0.44 |
| 95 | +0.0020 | −0.0056 | −1.36 | −0.0030 | −1.19 | +0.0026 | +0.65 |
| 96 | +0.0007 | +0.0032 | +1.17 | −0.0028 | −1.43 | −0.0060 | −2.53 |
| 97 | +0.0011 | −0.0005 | −0.16 | −0.0023 | −0.92 | −0.0017 | −0.56 |
| 98 | +0.0033 | −0.0009 | −0.24 | −0.0026 | −1.08 | −0.0016 | −0.44 |
| 99 | +0.0044 | −0.0047 | −1.22 | −0.0024 | −0.86 | +0.0023 | +0.63 |
| 100 | +0.0005 | −0.0023 | −0.83 | +0.0020 | +0.95 | +0.0043 | +1.70 |
| 101 | +0.0074 | +0.0014 | +0.18 | −0.0175 | **−3.40** | −0.0189 | −2.54 |

## Limits

1. **Luck.** Picking alphas for their results in one window makes them look worse in the next, and among 100 alphas a few clear any bar by chance; Benjamini and Hochberg's method, above, allows for the second.
2. **Few independent alphas.** The 100 alphas carry about as much information as 5 independent ones.
3. **Long windows.** c is the average change over 2016-26; it does not show when, within those years, an IC changed.
4. **2016-26 rests on fewer stocks** until January's download (`reports/ic.md`).
