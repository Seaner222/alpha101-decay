# The cross-check against yli188's code, 21 December 2026

Task 2.7 sets this project's alphas against a public implementation of the paper: `101Alpha_code_1.py` of [yli188/WorldQuant_alpha101_code](https://github.com/yli188/WorldQuant_alpha101_code), at its one commit, `3bb9918` of 7 March 2019, whose SHA-256 is `e78cf3b39198a9999e127b977697aa13057a59aba8a6ad5b6b9080433ba6ac3e`. The repository has no license, so this one neither holds nor runs its code: the project's owner downloaded the file and, on 21 December 2026, ran it with `scripts/run_yli188.py`, on Python 3.14.3, pandas 3.1.2, numpy 2.5.5 and scipy 1.18.1. `scripts/compare_crosscheck.py` then computed the same alphas with this project's code and wrote this report.

## What was compared

- The sample: 50 price files drawn at random (seed 207) from the 241 files of the constant universe with every price and volume from 2 January 2008 to 31 December 2013, the stored adjusted prices, so both codes saw the same numbers: A, ALL, AMGN, AMT, APA, BAC, BF-B, CLX, CMS, CRM, DOV, DVA, ECL, ED, ES, F, GIS, GL, HBAN, HON, ICE, IFF, INTU, IP, ITW, J, KLAC, KR, L, MAR, MAS, MRK, NDAQ, NOC, NTRS, NUE, PEG, PFE, PLD, PSA, RVTY, SLB, TGT, TMO, UNH, UPS, USB, VLO, VMRK, XOM.
- The days: 1,006 trading days, 4 January 2010 to 31 December 2013, the paper's own sample, so 50,300 points (a day and a file) for each alpha. The two years before give every window its history.
- The alphas: the 18 of the 82 computed that use no rank, scale or indneutralize, which their code computes one stock at a time: 6, 7, 9, 12, 21, 23, 24, 26, 35, 41, 43, 46, 49, 51, 53, 54, 84, 101. Their code ranks and scales each stock's values against that stock's whole history, later days included, where the paper ranks and scales across the stocks of one day, so the 64 alphas that rank or scale cannot agree and were not compared.
- The operators: together, the 17 alphas their code computed use abs, correlation, delay, delta, sign, signedpower, stddev, sum, ts_max, ts_min and ts_rank. None uses covariance, decay_linear, log, product, ts_argmax, ts_argmin or min and max of two series, so this check leaves those untested, as it does rank, scale and indneutralize.

## Result

After the last stage, 17 of the 18 alphas agree with theirs on every point, 13 of them exactly; their code could not compute Alpha 23.

Each column counts the points at which the two codes disagree: one has a value and the other none, or both have one and they differ by more than 10^-12 plus 10^-9 times the larger. Each stage keeps the changes of the stages before it. The last column gives the largest difference left after the last stage, over the larger of the two values; 0 means that on every point the two codes give exactly the same number.

| Alpha | Their conventions that bear on it | As written | Conventions | Their changes | Running sums | Largest difference left |
|---:|---|---:|---:|---:|---:|---:|
| 6 | none | 2 | 2 | 2 | 0 | 0 |
| 7 | ts_rank from 1 to d, adv in shares, volume in shares | 21,159 | 0 | 0 | 0 | 8.9 × 10^-16 |
| 9 | none | 0 | 0 | 0 | 0 | 0 |
| 12 | none | 0 | 0 | 0 | 0 | 0 |
| 21 | adv in shares, volume in shares | 34,162 | 34,955 | 0 | 0 | 0 |
| 23 | none | their code failed | their code failed | their code failed | their code failed | - |
| 24 | none | 0 | 0 | 0 | 0 | 0 |
| 26 | ts_rank from 1 to d | 0 | 0 | 0 | 0 | 0 |
| 35 | ts_rank from 1 to d | 50,136 | 0 | 0 | 0 | 1.3 × 10^-15 |
| 41 | none | 0 | 0 | 0 | 0 | 0 |
| 43 | ts_rank from 1 to d, adv in shares | 50,300 | 0 | 0 | 0 | 2.2 × 10^-16 |
| 46 | none | 0 | 0 | 0 | 0 | 0 |
| 49 | none | 0 | 0 | 0 | 0 | 0 |
| 51 | none | 0 | 0 | 0 | 0 | 0 |
| 53 | none | 1,351 | 1,351 | 0 | 0 | 0 |
| 54 | none | 3 | 3 | 0 | 0 | 0 |
| 84 | ts_rank from 1 to d, windows rounded | 50,290 | 0 | 0 | 0 | 1.6 × 10^-15 |
| 101 | none | 0 | 0 | 0 | 0 | 0 |

## The stages

- **As written**: this project's alphas, as `build_alphas.py` computes them, but on the stored prices and with every file in the universe.
- **Conventions**: this project's code with their reading of the notation. ts_rank gives the rank of today's value from 1 to d, where this project's runs from 0 to 1; a window of a non-integer number of days is rounded to the nearest day, where this project takes the whole days in it; adv{d} is the mean of the shares traded, where the paper defines it in dollars; and Alphas 7 and 21 set the volume against it in shares. To read ts_rank their way, this project's rank, which runs from 0 to 1 in steps of 1/(d - 1), is multiplied by d - 1 and has 1 added. Unless d - 1 is a power of 2, that can leave a whole number off in its last binary digits, so the alphas that use ts_rank can differ from theirs in the last digits even after the last stage.
- **Their changes**: what their code does that the formula does not:
    - Alpha 6: a correlation that is missing or not a finite number is 0.
    - Alpha 21: -1 where the first condition holds or today's volume is above its 20-day mean, and 1 elsewhere: the second condition is left out and the third is turned around.
    - Alpha 26: a correlation that is missing or not a finite number is 0, before the 3-day max.
    - Alpha 53: a denominator of exactly 0 is 0.0001.
    - Alpha 54: a factor of the denominator, low - high, of exactly 0 is -0.0001.
- **Running sums**: pandas' rolling sum, standard deviation, covariance and correlation, which their code calls, in place of this project's, which add up each window from its own days. Running sums carry rounding from one window into the next.

## What their code could not compute

- Alpha 23 failed on every file: `InvalidIndexError: .at-based indexing can only have scalar indexers; use .loc instead`.

## Notes

- Alpha 6: the two points are J on 10 and 20 December 2012, where the 10-day correlation is near 0. Worked out exactly from the window's ten days, it differs from this project's value by at most 2.4 × 10^-13, the rounding to 12 decimal places, and from theirs by 3 to 4 × 10^-12: rounding that pandas' running sums carried over from earlier windows, when J traded more than ten times as many shares. With the history cut to start on 1 November 2012, pandas is off by less than 2 × 10^-15.
- Alpha 21: reading the volume and adv20 in shares rather than dollars puts 793 points on the other side of the third condition. Their code turns that condition around, so those points go from agreeing to disagreeing; their changes then account for every mismatch.
- Alpha 23: their code sets the alpha's values with pandas' `.at`, giving it many days at once, which pandas 3 refuses: `.at` takes one row and one column. The formula uses only sum and delta, which the other alphas check.
- Alpha 53: the points are the 676 days on which a file closed at its low, which makes the denominator 0, and the days 9 trading days after one, through the 9-day delta. This project's alpha has no value on them; theirs, dividing by 0.0001, has a median size of 3,841 on them, against 1.47 elsewhere.
- Alpha 54: the points are DVA, F and VMRK on 1 August 2012, where the stored open, high, low and close are one price, which makes the denominator 0. With ordinary volume that day (F traded 66 million shares), such a bar cannot be a day's real trading: it is a fault in the vendor's prices, which 15 of the 472 files priced that day share.
