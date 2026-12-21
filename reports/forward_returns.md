# Forward returns, checked on 22 December 2026

Phase 3, task 3.1. An alpha computed after day t's close is traded at the next open, so it earns the forward return from day t+1's open to day t+2's:

```text
fwd(t) = open(t+2) / open(t+1) - 1
```

`evaluate.forward_returns` computes it from the adjusted opens of `data/processed/open.parquet`, on the days each company was in the index on day t; whether it is still there on day t+1 or t+2 does not matter. The paper's four delay-0 alphas, 42, 48, 53 and 54, follow the same rule. `scripts/check_returns.py` computes the returns in a few seconds and writes this report, so no table of them is stored.

## How many member-days have one

An alpha has a value only on a member-day with prices, so those are the days that count. The constant universe is the 271 files in the index on every study day.

| Window | Member-days with prices | With a forward return | Share | Share in the constant universe |
|---|---:|---:|---:|---:|
| 2010-13 | 452,826 | 452,660 | 99.96% | 99.98% |
| 2014-15 | 223,321 | 223,281 | 99.98% | 99.99% |
| 2016-26 | 969,441 | 968,675 | 99.92% | 99.92% |

A forward return does not need day t's own prices, so 74, 9 and 12 member-days without them, frozen or blanked (`reports/clean_prices.md`), have one in the three windows; no alpha has a value on those days.

## Why the others have none

| Why | 2010-13 | 2014-15 | 2016-26 |
|---|---:|---:|---:|
| the tables end: day t is 17 and 18 August 2026 | 0 | 0 | 632 |
| the file ends: there is no open on day t+2 or after | 9 | 22 | 106 |
| a gap: day t+1's or t+2's open is missing, though the file goes on | 157 | 18 | 28 |

- **The tables end** on 18 August 2026, so the last two days have no later opens until later prices are saved.
- **The file ends** on 137 member-days in 69 files: the company's shares stopped trading on day t or t+1, while it was in the index, as at the takeovers of XTO Energy, McAfee and Red Hat. A takeover's premium comes when it is announced, not when it closes, so these days lose little.
- **A gap**: on 203 member-days the open of day t+1 or t+2 is missing, though the file goes on. 12 of them come before a day that a fix blanks, such as the last two days in the index of Sara Lee, ITT and Dean Foods, whose next day is blanked because a spin-off's prices are not saved. Nearly all the others come before a frozen bar, left empty. The most fall on 30 and 31 July 2012, 10 each.

## The timing

Each study day, the members' mean forward return is set against their mean close-to-close return of day t+k:

| k | −1 | 0 | +1 | +2 | +3 |
|---|---:|---:|---:|---:|---:|
| Correlation | 0.031 | 0.005 | 0.559 | 0.387 | −0.016 |

The forward return moves with day t+1's return, whose trading it spans from the open, and with day t+2's, whose move overnight it spans, and not with day t's own or the day before's. So it starts after day t's close, as the rule needs: an alpha computed after that close has seen none of it.

## Size

| Window | Mean a year | Close to close | Dividends add | Daily standard deviation | Beyond ±20% | Beyond ±40% |
|---|---:|---:|---:|---:|---:|---:|
| 2010-13 | +18.1% | +18.2% | +2.18% | 1.84% | 45 | 5 |
| 2014-15 | +6.2% | +6.1% | +2.68% | 1.61% | 24 | 0 |
| 2016-26 | +15.2% | +15.2% | +2.53% | 2.02% | 250 | 13 |

The mean a year is the members' mean forward return times 252, and close to close is the same for their return from day t's close to day t+1's. Because the opens are adjusted, a forward return includes a dividend that comes off the price at day t+2's open: on days without a split, the adjusted forward returns exceed those of the opens as traded by the amounts in the table, about the members' dividend yield. A split changes nothing: the largest rise and fall as traded across a split are those of C on 5 May 2011 (+886.6% as traded, −1.3% adjusted) and CMG on 24 June 2024 (−98.0% as traded, +2.3% adjusted).

## The largest forward returns

| File | Day t | Opens of | Forward return | What moved it |
|---|---|---|---:|---|
| FRCB | 10 Mar 2023 | 13 and 14 Mar 2023 | +85.7% | the run on First Republic, after SVB failed on 10 March 2023 |
| FRCB | 9 Mar 2023 | 10 and 13 Mar 2023 | −61.5% | the run on First Republic, after SVB failed on 10 March 2023 |
| MFE | 17 Aug 2010 | 18 and 19 Aug 2010 | +59.0% | Intel's bid for McAfee, August 2010 |
| THC | 8 Dec 2010 | 9 and 10 Dec 2010 | +50.2% | Community Health Systems' bid for Tenet, December 2010 |
| NFLX | 22 Jan 2013 | 23 and 24 Jan 2013 | +48.2% | Netflix's results, January 2013 |
| RHT | 25 Oct 2018 | 26 and 29 Oct 2018 | +47.8% | IBM's bid for Red Hat, October 2018 |
| PCG | 10 Jan 2019 | 11 and 14 Jan 2019 | −45.8% | PG&E's plan to file for bankruptcy, January 2019 |
| OXY | 5 Mar 2020 | 6 and 9 Mar 2020 | −45.1% | the oil price crash of 9 March 2020 |
| TIE | 8 Nov 2012 | 9 and 12 Nov 2012 | +45.0% | Precision Castparts' bid for Titanium Metals, November 2012 |
| FISV | 27 Oct 2025 | 28 and 29 Oct 2025 | −43.7% | Fiserv's results and cut forecast, October 2025 |
| BIIB | 26 Sep 2022 | 27 and 28 Sep 2022 | +43.6% | the results of Biogen's Alzheimer's drug trial, September 2022 |
| MRO | 5 Mar 2020 | 6 and 9 Mar 2020 | −43.5% | the oil price crash of 9 March 2020 |
| ARG | 3 Feb 2010 | 4 and 5 Feb 2010 | +42.8% | Air Products' bid for Airgas, February 2010 |
| APA | 5 Mar 2020 | 6 and 9 Mar 2020 | −42.7% | the oil price crash of 9 March 2020 |

Each matches the news of its days, so none is an error left in the prices.

## Limits

1. **The last two days**, 17 and 18 August 2026, have no forward return until later prices are saved.
2. **One-price bars.** 486 bars in the tables have one price for the open, high, low and close, 22 of them on study member-days, 14 on 1 August 2012, where task 2.7 found such bars to be faults in the vendor's prices (`reports/crosscheck.md`). Unlike frozen bars they are not left empty, so the 44 forward returns of member-days that use their opens may be off; the next build of the prices can leave them empty.
3. **Takeovers and spin-offs** cost the member-days above whose files end or whose next day is blanked.
