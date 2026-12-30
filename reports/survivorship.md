# Survivorship check, run on 30 December 2026

Phase 3, task 3.7: do the results of tasks 3.2 to 3.6 depend on which companies are measured? They rest on the full universe, each day's members of the index that have prices, and that changes: companies join and leave, and 10%, 12% and 28% of the members have no prices in the three windows. If an alpha works better on some companies than on others, such a change can look like decay, or hide it.

The constant universe is the same 271 companies on all 4,181 study days, the ones in the index throughout (`data/processed/constant_universe.csv`, `reports/coverage.md`). This report measures the 100 alphas on those companies alone and sets the results beside the full universe's. The alphas keep the values they were built with, and every rule of `reports/ic.md`, `reports/significance.md`, `reports/decay.md` and `reports/portfolios.md` stays the same: only the stocks that are measured change.

`scripts/check_survivorship.py` takes about a minute. It saves the constant universe's daily ICs to `data/processed/ic_constant.parquet`, and its portfolios' daily gross returns and traded fractions to `portfolio_gross_constant.parquet` and `portfolio_traded_constant.parquet` in the same folder, with the study days as rows and the alphas as columns, for task 3.8.

## Both universes

| Window | Universe | Stocks a day | Alphas with t > 3 | Luck gives as many in | Median IC | Median break-even cost |
|---|---|---:|---:|---:|---:|---:|
| 2010-13 | Full | 450 | 5 | 0.15% | +0.0023 | +0.49 bps |
| 2010-13 | Constant | 271 | 6 | 0.15% | +0.0026 | +0.77 bps |
| 2014-15 | Full | 443 | 3 | 4.0% | +0.0016 | −0.10 bps |
| 2014-15 | Constant | 271 | 1 | 12.2% | +0.0021 | +0.18 bps |
| 2016-26 | Full | 363 | 26 | 0 of 2,000 | +0.0036 | +0.97 bps |
| 2016-26 | Constant | 271 | 24 | 0 of 2,000 | +0.0044 | +0.89 bps |

Stocks a day is the average number of members with a forward return. Luck's column is how often a history without any true IC gives at least as many alphas above 3 (`evaluate.luck_t`, `reports/significance.md`). Between the universes, the median ICs differ by at most 0.0008 and the counts by at most 2. Both put the windows in the same order, with the lowest median IC in 2014-15 and the highest in 2016-26. In neither would the median alpha cover trading costs of 2 bps in any window.

## The change across the windows

Decay is a change across the windows, so the question is whether the ICs changed by the same in both universes. Two separate t-statistics cannot answer it: a change with a t of −2.1 in one universe and −1.9 in the other falls on either side of a bar, and yet is much the same in both. But the two universes have the same days, and the constant one's companies are in both, so the median alpha's daily ICs in the two correlate 0.93. The gap, each day's IC on the constant universe less the same alpha's on the full one, leaves out most of what they share, and how the gap changes is how the two changes differ. The table gives the average alpha's changes (`evaluate.pooled_decay`), with t in brackets:

| Change | Full universe | Constant universe | The gap |
|---|---:|---:|---:|
| b, 2014-15 against 2010-13 | +0.0004 (+0.17) | −0.0005 (−0.17) | −0.0009 (−0.92) |
| c, 2016-26 against 2010-13 | +0.0024 (+1.50) | +0.0021 (+1.20) | −0.0003 (−0.51) |
| c − b, 2016-26 against 2014-15 | +0.0020 (+0.83) | +0.0026 (+1.02) | +0.0006 (+0.69) |

The gap's c has a standard error of 0.0006, against 0.0016 for the full universe's own c, so a difference shows up 2.6 times as sharply. The change from 2010-13 to 2016-26 differs between the universes by −0.0015 to +0.0009, a 95% interval. None of the changes differs between them by more than noise, so nothing suggests that the average alpha's IC moved because of which companies are measured. In neither universe did it fall by more than noise. The gap itself averages +0.0007 (t +1.20), −0.0002 (t −0.31) and +0.0003 (t +1.32) in the three windows.

## The alphas that fell

The constant universe's companies are the same in every window, so a fall that shows there too does not come from a change of companies, and one that shows in the full universe alone is suspect. Here an alpha fell if its c, the change in its IC from 2010-13 to 2016-26, has a t below −2. These alphas fell in at least one universe, with t in brackets:

| Alpha | c, full universe | c, constant universe | c, the gap | Fell in |
|---|---:|---:|---:|---|
| 2 | −0.0046 (−2.07) | −0.0025 (−1.00) | +0.0021 (+1.46) | Full only |
| 15 | −0.0054 (−2.57) | −0.0049 (−1.91) | +0.0005 (+0.34) | Full only |
| 16 | −0.0056 (−2.40) | −0.0073 (−2.68) | −0.0017 (−1.08) | Both |
| 48 | −0.0037 (−2.12) | −0.0047 (−2.12) | −0.0010 (−0.71) | Both |
| 55 | −0.0047 (−2.19) | −0.0060 (−2.32) | −0.0013 (−0.92) | Both |
| 81 | −0.0053 (−2.26) | −0.0062 (−2.38) | −0.0009 (−0.67) | Both |
| 89 | −0.0066 (−2.73) | −0.0061 (−2.25) | +0.0004 (+0.29) | Both |
| 101 | −0.0175 (−3.40) | −0.0149 (−2.61) | +0.0026 (+1.50) | Both |

Of the 8 alphas that fell in the full universe, 6 fell in the constant one too. Alphas 2 and 15 fell in the full universe alone, but the gap's t is within ±2, so the universes do not measurably differ on them. The other way, 21 alphas rose with a t above 2 in the full universe and 12 in the constant one.

**A fall in both universes is still no proof of decay.** The universes have the same days, and so the same luck. Of 100 alphas whose ICs never changed, about 2 would have a t below −2 all the same, and often in both. Benjamini and Hochberg's method, which keeps the expected share of false finds at 5%, accepts c for 10 alphas, 9 of which rose, in the full universe and for none in the constant one.

The same goes for the 16 alphas with t > 2 in 2010-13 on the full universe. Their average IC in each window, and its change c:

| Universe | 2010-13 | 2014-15 | 2016-26 | c |
|---|---:|---:|---:|---:|
| Full | +0.0056 | +0.0038 | +0.0015 | −0.0041 (−3.19) |
| Constant | +0.0060 | +0.0032 | +0.0017 | −0.0043 (−3.00) |

Their change is about the same in both universes, so it does not come from a change of companies. But picking alphas for their 2010-13 results also picks their luck there (`reports/decay.md`), and both universes share that luck.

## Fewer stocks, or other companies?

With 271 stocks a day's IC is noisier than with 363 to 450, so fewer alphas clear t > 3, whichever companies are measured. To separate what the constant universe's companies do from what its size does, `universe.random_picks` draws 400 random picks of 271 members: each puts all the companies in a random order, and holds the first 271 of each day's members in it. `evaluate.picks_ic` measures the alphas on all the picks at once, ranking each day's stocks a single time, over all the members, rather than again in each pick. The constant universe is measured in that way here too, which moves its median ICs by at most 0.0001 from the first table's, and no alpha's mean IC by more than 0.0007 (Alpha 19).

| Window | Measure | Constant universe | Typical pick | 95% of the picks | Picks at or above the constant universe |
|---|---|---:|---:|---:|---:|
| 2010-13 | Alphas with t > 3 | 6 | 3 | 1 to 9 | 19.8% |
| 2010-13 | Median IC | +0.0025 | +0.0021 | +0.0011 to +0.0031 | 17.8% |
| 2014-15 | Alphas with t > 3 | 1 | 1 | 0 to 4 | 79.8% |
| 2014-15 | Median IC | +0.0022 | +0.0020 | +0.0005 to +0.0034 | 42.2% |
| 2016-26 | Alphas with t > 3 | 24 | 25 | 19 to 30 | 67.5% |
| 2016-26 | Median IC | +0.0044 | +0.0036 | +0.0031 to +0.0041 | 0.2% |
| 2016-26 | Average IC, change from 2010-13 | +0.0021 | +0.0024 | +0.0014 to +0.0034 | 74.5% |

The typical pick's numbers are medians across the picks, each taken on its own. It has 3, 1 and 25 alphas with t > 3 in the three windows, against 5, 3 and 26 on the full universe. The constant universe's counts all lie within the picks' ranges, so its size is enough to explain where they differ from the full universe's. Its change in the average IC from 2010-13 to 2016-26 is ordinary among the picks too. Its median IC in 2016-26 is above their range. Hindsight can do that (see Limits), or the alphas may work better on the kind of company that lasts.

## Each alpha on the constant universe

Mean ICs, in bold where t is beyond ±3; break-even costs in bps; and c, with its t in brackets. The full universe's are in `reports/ic.md`, `reports/portfolios.md` and `reports/decay.md`.

| Alpha | IC, 2010-13 | IC, 2014-15 | IC, 2016-26 | Break-even, 2010-13 | Break-even, 2014-15 | Break-even, 2016-26 | c |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | +0.0037 | +0.0080 | +0.0053 | +0.91 | +0.83 | +0.75 | +0.0016 (+0.34) |
| 2 | **+0.0067** | +0.0013 | +0.0042 | +1.34 | −0.14 | +1.30 | −0.0025 (−1.00) |
| 3 | +0.0041 | −0.0005 | +0.0006 | +1.20 | +0.06 | +0.72 | −0.0035 (−1.47) |
| 4 | +0.0004 | +0.0024 | +0.0072 | +0.82 | +0.32 | +1.79 | +0.0068 (+1.40) |
| 5 | +0.0008 | +0.0026 | **+0.0116** | +1.12 | +0.29 | +2.48 | +0.0108 (+2.26) |
| 6 | +0.0025 | +0.0028 | −0.0001 | +0.84 | +0.88 | +0.17 | −0.0026 (−0.77) |
| 7 | +0.0036 | +0.0063 | +0.0046 | +0.51 | +1.31 | +0.73 | +0.0010 (+0.33) |
| 8 | +0.0007 | +0.0005 | +0.0066 | +0.39 | −0.61 | +1.69 | +0.0059 (+1.13) |
| 9 | +0.0026 | +0.0035 | **+0.0106** | +0.24 | +0.01 | +1.07 | +0.0080 (+1.48) |
| 10 | −0.0006 | +0.0020 | +0.0080 | −0.15 | −0.17 | +0.67 | +0.0087 (+1.74) |
| 11 | +0.0043 | +0.0080 | +0.0053 | +0.48 | +0.98 | +0.82 | +0.0010 (+0.28) |
| 12 | +0.0046 | +0.0053 | **+0.0063** | +0.24 | +0.43 | +0.54 | +0.0017 (+0.49) |
| 13 | **+0.0066** | +0.0052 | +0.0027 | +1.27 | +0.57 | +0.24 | −0.0039 (−1.53) |
| 14 | +0.0018 | +0.0031 | −0.0007 | +0.35 | +0.47 | −0.10 | −0.0025 (−0.73) |
| 15 | +0.0038 | −0.0001 | −0.0011 | +0.96 | −0.53 | −0.35 | −0.0049 (−1.91) |
| 16 | **+0.0082** | +0.0041 | +0.0009 | +1.63 | +0.48 | +0.13 | −0.0073 (−2.68) |
| 17 | −0.0040 | +0.0008 | **+0.0092** | −0.18 | −0.11 | +0.80 | +0.0131 (+2.64) |
| 18 | −0.0025 | +0.0006 | **+0.0108** | −0.03 | −0.50 | +1.55 | +0.0133 (+2.73) |
| 19 | +0.0087 | +0.0084 | **+0.0107** | +2.89 | +1.67 | +3.35 | +0.0020 (+0.40) |
| 20 | +0.0096 | **+0.0176** | +0.0014 | +1.18 | +1.32 | +0.25 | −0.0082 (−1.72) |
| 21 | +0.0026 | +0.0074 | +0.0062 | +1.32 | +1.48 | +1.54 | +0.0036 (+0.99) |
| 22 | +0.0044 | +0.0034 | +0.0002 | +0.65 | +0.66 | +0.24 | −0.0043 (−1.35) |
| 23 | +0.0061 | +0.0016 | +0.0073 | +1.34 | −0.25 | +1.52 | +0.0012 (+0.26) |
| 24 | +0.0018 | +0.0071 | **+0.0100** | +0.76 | +0.81 | +3.13 | +0.0083 (+1.81) |
| 25 | +0.0032 | +0.0039 | **+0.0143** | +0.49 | −0.11 | +1.92 | +0.0111 (+2.13) |
| 26 | +0.0032 | +0.0021 | **+0.0058** | +0.87 | −0.18 | +1.92 | +0.0026 (+0.82) |
| 27 | +0.0038 | −0.0031 | +0.0020 | +0.85 | −0.95 | +0.49 | −0.0017 (−0.70) |
| 28 | +0.0013 | +0.0050 | **+0.0080** | +0.30 | +0.61 | +1.34 | +0.0068 (+1.77) |
| 29 | +0.0008 | +0.0005 | +0.0042 | +0.79 | +0.19 | +0.90 | +0.0034 (+0.73) |
| 30 | +0.0027 | +0.0037 | +0.0083 | +1.21 | +0.95 | +2.14 | +0.0057 (+1.33) |
| 31 | +0.0028 | +0.0033 | +0.0022 | +1.74 | +0.56 | +1.70 | −0.0006 (−0.18) |
| 32 | +0.0026 | +0.0046 | **+0.0105** | +1.27 | −0.94 | +4.95 | +0.0079 (+1.68) |
| 33 | +0.0021 | −0.0059 | **+0.0135** | +0.57 | −0.88 | +1.60 | +0.0114 (+1.82) |
| 34 | +0.0080 | +0.0091 | **+0.0105** | +0.88 | +0.65 | +1.54 | +0.0025 (+0.57) |
| 35 | +0.0047 | +0.0088 | **+0.0113** | +1.00 | +0.90 | +1.78 | +0.0066 (+1.32) |
| 36 | +0.0014 | +0.0022 | +0.0058 | +0.16 | +0.14 | +1.07 | +0.0045 (+1.26) |
| 37 | +0.0033 | −0.0030 | **+0.0120** | +0.71 | −1.16 | +1.55 | +0.0087 (+1.81) |
| 38 | +0.0008 | −0.0015 | **+0.0141** | +0.72 | −0.68 | +2.06 | +0.0132 (+2.21) |
| 39 | −0.0026 | +0.0024 | +0.0067 | +0.90 | +0.86 | +3.95 | +0.0093 (+1.95) |
| 40 | +0.0042 | +0.0005 | +0.0028 | +1.36 | +0.18 | +1.06 | −0.0014 (−0.40) |
| 41 | +0.0001 | −0.0009 | **+0.0109** | +0.20 | −0.13 | +1.32 | +0.0108 (+2.21) |
| 42 | −0.0024 | −0.0038 | +0.0054 | +0.97 | −0.78 | +2.32 | +0.0078 (+1.59) |
| 43 | +0.0066 | +0.0089 | +0.0065 | +1.04 | +1.05 | +1.07 | −0.0001 (−0.02) |
| 44 | +0.0051 | +0.0050 | +0.0025 | +0.63 | +0.25 | +0.64 | −0.0026 (−0.90) |
| 45 | +0.0036 | +0.0038 | +0.0042 | +0.34 | +0.32 | +0.33 | +0.0006 (+0.21) |
| 46 | −0.0034 | −0.0008 | +0.0074 | +0.15 | −1.64 | +1.85 | +0.0108 (+2.42) |
| 47 | +0.0029 | +0.0060 | +0.0072 | +2.09 | +0.74 | +3.28 | +0.0043 (+0.87) |
| 48 | +0.0050 | +0.0052 | +0.0003 | +0.60 | +0.30 | −0.11 | −0.0047 (−2.12) |
| 49 | −0.0045 | −0.0037 | **+0.0108** | −0.45 | −1.10 | +1.23 | +0.0153 (+3.12) |
| 50 | +0.0056 | −0.0051 | +0.0030 | +2.92 | −2.32 | +0.72 | −0.0027 (−0.98) |
| 51 | −0.0052 | −0.0058 | **+0.0103** | −0.49 | −1.58 | +1.25 | +0.0155 (+3.23) |
| 52 | +0.0009 | −0.0007 | **+0.0092** | +0.84 | +0.44 | +2.12 | +0.0083 (+1.93) |
| 53 | +0.0032 | −0.0022 | +0.0032 | +0.39 | +0.20 | +0.30 | +0.0001 (+0.02) |
| 54 | −0.0036 | −0.0047 | +0.0069 | −0.06 | −0.27 | +0.89 | +0.0105 (+2.24) |
| 55 | **+0.0082** | +0.0041 | +0.0021 | +1.41 | +0.39 | +0.38 | −0.0060 (−2.32) |
| 57 | −0.0017 | −0.0014 | +0.0085 | +0.01 | −0.06 | +0.89 | +0.0102 (+2.26) |
| 58 | +0.0020 | +0.0011 | −0.0009 | +0.33 | −0.03 | −0.14 | −0.0029 (−1.18) |
| 59 | +0.0043 | +0.0051 | +0.0008 | +1.35 | +1.50 | +0.19 | −0.0036 (−1.58) |
| 60 | +0.0037 | +0.0031 | **+0.0102** | +0.86 | +0.26 | +1.72 | +0.0065 (+1.36) |
| 61 | +0.0016 | +0.0038 | +0.0019 | +2.78 | +0.44 | +1.79 | +0.0003 (+0.08) |
| 62 | +0.0018 | −0.0018 | +0.0031 | +0.35 | −0.69 | +0.22 | +0.0013 (+0.41) |
| 63 | +0.0034 | +0.0028 | −0.0002 | +1.77 | +1.55 | +0.27 | −0.0036 (−1.18) |
| 64 | −0.0045 | +0.0046 | +0.0047 | −0.83 | +0.78 | +2.06 | +0.0093 (+2.52) |
| 65 | +0.0005 | +0.0059 | −0.0007 | +1.72 | +1.73 | +0.41 | −0.0013 (−0.36) |
| 66 | +0.0024 | +0.0003 | +0.0062 | +1.19 | −0.27 | +2.19 | +0.0038 (+1.07) |
| 67 | +0.0036 | +0.0033 | +0.0047 | +0.69 | −0.07 | +0.82 | +0.0011 (+0.29) |
| 68 | +0.0001 | −0.0026 | **+0.0060** | −0.01 | −1.15 | +1.39 | +0.0059 (+1.93) |
| 69 | +0.0019 | −0.0040 | −0.0024 | +0.57 | −0.94 | −0.17 | −0.0043 (−1.43) |
| 70 | +0.0031 | −0.0031 | +0.0050 | +0.77 | −1.27 | +0.73 | +0.0019 (+0.50) |
| 71 | +0.0026 | −0.0039 | +0.0062 | +0.67 | −0.62 | +1.22 | +0.0036 (+1.00) |
| 72 | +0.0055 | +0.0005 | +0.0030 | +1.54 | −0.41 | +0.68 | −0.0026 (−0.86) |
| 73 | +0.0028 | +0.0007 | +0.0018 | +1.26 | +0.21 | +1.24 | −0.0010 (−0.22) |
| 74 | +0.0040 | −0.0039 | +0.0006 | +1.29 | −2.26 | +0.05 | −0.0034 (−1.29) |
| 75 | +0.0013 | +0.0059 | +0.0047 | +0.05 | +0.87 | +1.35 | +0.0034 (+1.28) |
| 76 | −0.0006 | +0.0032 | +0.0057 | +0.86 | +0.14 | +3.48 | +0.0063 (+1.93) |
| 77 | −0.0012 | +0.0003 | +0.0016 | +0.73 | +0.00 | +1.55 | +0.0028 (+0.80) |
| 78 | +0.0046 | −0.0025 | +0.0007 | +1.45 | −1.52 | +0.21 | −0.0039 (−1.43) |
| 79 | **+0.0078** | +0.0100 | +0.0025 | +1.46 | +1.96 | +0.94 | −0.0053 (−1.88) |
| 80 | +0.0022 | +0.0058 | −0.0000 | +0.37 | +1.05 | +0.01 | −0.0022 (−0.75) |
| 81 | **+0.0063** | −0.0026 | +0.0001 | +1.96 | −1.24 | −0.57 | −0.0062 (−2.38) |
| 82 | +0.0021 | +0.0040 | +0.0041 | +1.91 | +0.43 | +2.02 | +0.0020 (+0.65) |
| 83 | +0.0053 | +0.0002 | **+0.0109** | +0.74 | −0.08 | +1.61 | +0.0055 (+1.04) |
| 84 | +0.0046 | +0.0057 | +0.0037 | +1.20 | +0.81 | +1.13 | −0.0009 (−0.19) |
| 85 | +0.0011 | +0.0041 | +0.0023 | +0.19 | +0.78 | +0.35 | +0.0013 (+0.42) |
| 86 | −0.0017 | +0.0005 | +0.0050 | −0.08 | +0.42 | +0.85 | +0.0067 (+1.86) |
| 87 | −0.0002 | +0.0021 | +0.0056 | +0.16 | −0.39 | +1.39 | +0.0058 (+1.53) |
| 88 | −0.0003 | +0.0011 | −0.0015 | −0.45 | −0.26 | −0.44 | −0.0012 (−0.39) |
| 89 | +0.0058 | +0.0076 | −0.0004 | +1.28 | +1.20 | +0.36 | −0.0061 (−2.25) |
| 90 | +0.0007 | +0.0014 | **+0.0060** | +0.23 | −0.12 | +0.79 | +0.0053 (+1.65) |
| 91 | −0.0010 | +0.0061 | +0.0002 | +0.21 | +1.75 | −0.09 | +0.0012 (+0.47) |
| 92 | −0.0001 | −0.0083 | +0.0033 | +0.18 | −2.00 | +1.31 | +0.0034 (+1.23) |
| 93 | +0.0025 | −0.0064 | +0.0025 | +1.66 | −3.73 | +2.40 | +0.0000 (+0.01) |
| 94 | +0.0021 | −0.0080 | −0.0019 | +0.48 | −1.13 | +0.09 | −0.0040 (−1.31) |
| 95 | +0.0037 | −0.0034 | −0.0004 | +2.66 | −1.50 | +0.22 | −0.0040 (−1.37) |
| 96 | −0.0001 | +0.0044 | −0.0034 | +0.02 | +0.55 | −0.72 | −0.0032 (−1.37) |
| 97 | +0.0017 | −0.0002 | −0.0001 | +1.36 | +0.43 | +0.36 | −0.0018 (−0.60) |
| 98 | +0.0025 | +0.0040 | −0.0002 | +0.63 | +1.24 | −0.75 | −0.0027 (−0.97) |
| 99 | +0.0026 | −0.0003 | +0.0026 | +0.78 | −0.54 | +0.31 | +0.0000 (+0.01) |
| 100 | +0.0049 | +0.0010 | +0.0025 | +0.76 | +0.17 | +0.56 | −0.0024 (−0.99) |
| 101 | +0.0046 | +0.0102 | −0.0104 | +0.17 | +1.13 | −1.09 | −0.0149 (−2.61) |

## Limits

1. **Hindsight.** Nobody could have picked these companies in 2010: only now is it known which ones stayed in the index. Companies that last have mostly done well: their forward returns average 19.1%, 9.6% and 16.1% a year in the three windows (a day's average times 252), against 16.8%, 1.6% and 12.0% for the other members with prices. An alpha that buys stocks after a fall can look better on them, since the falls that ended in removal from the index are left out. So the constant universe is a second opinion, not a better measure, and nobody could have earned what its portfolios show.
2. **Companies without prices are in neither universe.** They are 10%, 12% and 28% of the index's members in the three windows. January's download will bring most of the last window's, but most of the first's are companies that were bought, merged or taken private, for which Tiingo has no prices (`reports/coverage.md`).
3. **The same alphas.** An alpha's value was computed with all of its day's members, so a rank inside its formula is a rank among them, not among the constant universe's companies. That keeps the signal the same in both universes, and only the stocks it is measured on differ.
