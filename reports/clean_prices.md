# What cleaning the saved price files found

Phase 1, task 1.5, built on 17 December 2026 from the 497 price files that the December download saved in `data/raw/tiingo/prices/`. The tables use 493 of them: LO's file has no rows, and the GENZ, LSI and MIL files hold other companies' prices. The build, `scripts/build_prices.py`, sent no requests. It is rerun when January's files arrive. Phase 3, task 3.1, widened the screen on 21 December 2026 and ran the build again with seven more decisions.

## The tables

Nine Parquet tables in `data/processed/`, each with 4,686 trading days as rows and 493 price files as columns:

| Table | What a cell holds |
|---|---|
| `open`, `high`, `low`, `close` | the day's prices, adjusted for dividends and splits |
| `volume` | the shares traded, adjusted for splits only |
| `dollar_volume` | the close times the shares traded, both as they were that day |
| `price_factor` | adjusted price = price × factor |
| `volume_factor` | adjusted volume = volume × factor |
| `member` | True on the days the file's company was in the index |

**A column is a file, not a ticker.** A file is one company's unbroken history, which the formulas' look-backs need whole. Anthem's prices before 28 June 2022 and Elevance Health's after are one file, ELV; the CB file holds ACE's prices and then Chubb Limited's, which is the same company under a new name. The 493 files serve 534 rows of the master list. 37 files serve more than one row, and no two rows that share a file overlap. `membership.parquet` stays as it was, by ticker on every weekday; `member.parquet` is the same membership by file, on trading days.

**The rows are the days the files have prices.** From 2 January 2008 to 18 August 2026 they have 4,686 days. The 174 weekdays missing from every file are exactly the New York Stock Exchange's holidays and its four special closures: Hurricane Sandy on 29 and 30 October 2012, and the days of mourning on 5 December 2018 and 9 January 2025. The build stops if a day falls on a weekend, or if fewer than half the files that span a day have a row for it. Prices start two years before the study, so a year-long look-back is full on its first day, 4 January 2010.

## The adjustment, rebuilt

Tiingo lists each day's cash dividend and split factor. Its adjusted prices follow one rule: on a day with a dividend D or a split s, every earlier price is multiplied by close / (close + D) / s, using that day's close. The rule fits all 26,796 days with an event in the 493 files but two, where Tiingo lists a dividend and does not apply it: Janus Capital's $0.11 on 3 May 2017 and PetSmart's $0.195 on 29 October 2014. In one more file, ANRZQ, Tiingo's factor moves by 0.07% on 27 July 2012 with no event, and back on 30 July.

Because of the rule, **an event changes the adjusted return of its own day and no other.** So a wrong event is fixed by correcting the list of events and applying the rule again, and that is how the build makes the adjusted prices. For 442 of the 445 files that need no fix, the rebuilt factor equals Tiingo's to within one part in a million, apart from a constant. The other three are JNS, PETM and ANRZQ, where the rebuilt factor follows the rule.

**Volume is adjusted for splits only.** A payout does not change the number of shares, so the tables do not scale volume for it. That matches Tiingo's adjusted volume on 26,735 of the 26,777 event days where the two can be compared. On 41 of the other 42, in 39 files, Tiingo also scales volume by the payout's price step, mostly at spin-offs: before eBay's PayPal spin-off in July 2015 it scales eBay's volume by 2.34, so the adjusted volume seems to fall by more than half on the day. Yet it leaves 57 other payouts of 10% or more alone.

**Adjusted price levels use the future.** An adjusted price depends on the dividends and splits that came after it. Ranking adjusted levels across stocks on a day, or differences of levels such as a five-day change in the close, therefore uses events that had not happened yet. The two factor tables undo that. The prices as they stood on day t are the adjusted prices of earlier days divided by day t's factor: `close[t-k] / price_factor[t]`, and likewise for volume. Returns, and ratios of prices within one stock, need no such step.

## The screen and the fixes

Most events are right. A screen picks out the ones a person must look at, on the days that matter: each row's days in the index, the 250 trading days before its first day, which the look-backs reach, and the 2 trading days after its last day, whose opens the forward returns of its last two days reach (task 3.1). R3 also looks at the 5 days after a row's last day.

| Rule | What it flags | Days |
|---|---|---|
| R1 | a dividend of 5% or more of the close before, which the close did not fall by half of | 25 |
| R2 | a dividend of 5% or more, or a split, on a day whose adjusted return is beyond 10% | 20 |
| R3 | a move beyond 20% with no event, in the 5 days from a row's first day or the 5 after its last, where a file may join two companies | 4 |
| R4 | a split that is no simple ratio (no number of old shares up to 20 makes the new ones whole), as when a spin-off is filed as a split | 42 |

It flags 75 days in 53 files: 53 member days, 12 in look-backs and 10 just after a row's last day. Sixteen of them break two rules. Each flagged day has a decision in the hand table `reference/price_fixes.csv`, with its evidence. The table also has 33 rows for days the screen does not flag. The build stops on a flagged day with no decision, and on a decision whose day the file no longer lists the same way, which a new download could cause.

| Fix | Rows | Meaning | Examples |
|---|---|---|---|
| drop | 50 | the listed event never happened | the old Chubb's 32 dividends in the CB file; LyondellBasell's $15 in January 2019 and TE Connectivity's $7 in May 2014; First Horizon's $1.00 a quarter in 2009 and 2010, when it paid its dividends in shares; Baker Hughes' $17.50, listed a day early |
| spinoff | 32 | a spin-off filed as a split: counted as the dividend that moves prices the same way, so volume is not scaled | Pentair and nVent; Merck and Organon; GE's two spin-offs; Honeywell's three; Aimco and Apartment Income REIT |
| set | 7 | the right event, worked out from the evidence | the cash in the two CCEP joins; the Time Warner Cable and TripAdvisor spin-offs, valued from the TWC and TRIP files; Fox's split from News Corp, moved to the day the file switches; WK Kellogg and Jefferies' Spectrum Brands shares, which Tiingo counts twice |
| keep | 14 | right as listed | the Tyco and DuPont merger ratios; AIG's reverse split; Wynn's $4 special dividend; PG&E's 75% jump in January 2019 |
| blank | 7 | the day cannot be valued, so its prices are left empty | CSC on 30 November 2015, without CSRA's prices; Aimco on 15 December 2020; Honeywell on 29 June 2026; Harris on 11 May 2009; the day after Sara Lee, ITT and Dean Foods left the index, each with a spin-off whose prices are not saved |

What the fixes change, as the adjusted return on the day:

| File | Day | Tiingo | Tables |
|---|---|---|---|
| CCEP | 4 Oct 2010 | −30.8% | +0.7% |
| CCEP | 31 May 2016 | −24.7% | +3.4% |
| TWX | 30 Mar 2009 | −27.9% | −2.9% |
| EXPE | 21 Dec 2011 | +3.6% | −2.7% |
| TFCFA | 19 Jun 2013 | −10.2% | +2.3% |
| TFCFA | 1 Jul 2013 | +14.6% | +1.4% |
| TEL | 15 May 2014 | +10.0% | −2.1% |
| BHI | 3 Jul 2017 | +37.9% | +5.8% |
| LYB | 14 Jan 2019 | +17.1% | −0.3% |
| FMC | 22 Feb 2019 | +14.5% | +0.4% |
| JEF | 27 Sep 2019 | +3.9% | −2.7% |
| K | 2 Oct 2023 | +0.5% | −5.6% |

Without the old Chubb's dividends, ACE's adjusted return falls by 2.2 to 3.4 percentage points a year from 2010 to 2015. Without the spin-off filed as a split, Aimco's volume before 15 December 2020 is no longer 9.3 times too large, nor EQT's before 13 November 2018 1.84 times or TechnipFMC's before 16 February 2021 1.34 times. Counted once, Jefferies' Spectrum Brands shares no longer divide its prices before 27 September 2019 by a further 1.068, or multiply its volume by it.

After the fixes, 21 moves beyond 40% remain on member days. All are real news, such as the collapse of SVB and First Republic in 2023, the oil crash of 9 March 2020, and bids for McAfee, Red Hat, Tenet and Cameron.

## Empty cells

A cell is empty, rather than filled with a guess, in three cases. The two factor tables keep their values on these days.

1. **Frozen days.** On 3,133 days a file's open, high, low and close all repeat the day before's close: a missing bar, not a quiet day. 110 of them are member days; `reports/check_labels.md`, which looked only at the check labels' files, found two of these. 94 of the 110 have volume: Corning traded 87 million shares on 23 October 2013. They cluster: 10 fall on 1 August 2012, the day of Knight Capital's trading glitch, 5 on 23 October 2013 and 3 on 6 May 2010, the day of the flash crash. More than half of the 3,133, 1,769 days, come in runs of 20 days or more, all after the company's last day in the index: XTO Energy's file stays frozen for 659 days after Exxon bought it in June 2010.
2. **Blanked by a fix.** Three member days, one look-back day and three days just after a row's last day, listed above.
3. **No row in the file.** On 23 member days the file has no row, all at the end of a company that another bought: its shares stopped trading a few days before the index dropped it. Red Hat has 4 such days; Juniper, TSYS and Noble Energy have 3 each; six more files have the other 10. Inside their spans, 19 files miss 2,716 days, none of them member days, such as Chesapeake's 905 from March 2021 to October 2024, after it came out of bankruptcy.

## The vendor-label table

Seven rows of `reference/vendor_labels.csv` change. Three files hold another company's prices, so their rows become "another" and lose their file. Three files that Tiingo lists as ETFs hold the right company's prices on the row's days, so their rows become "checked". HOT waits for its file to be checked.

| Row | Its days in the index | What the file holds | Kind now |
|---|---|---|---|
| GENZ, Genzyme | 4 Jan 2010 to 1 Apr 2011 | an ETF near $27, trading about $0.4 million a day | another |
| LSI, LSI Corporation | 4 Jan 2010 to 6 May 2014 | Life Storage, near $48, against LSI's $4 to $11 | another |
| MIL, Millipore | 4 Jan 2010 to 14 Jul 2010 | a $2 to $32 stock trading about $3 million a day | another |
| LLL, L-3 | 4 Jan 2010 to 28 Jun 2019 | L-3's prices, though Tiingo lists an ETF | checked |
| NVLS, Novellus | 4 Jan 2010 to 4 Jun 2012 | Novellus's prices to 4 June 2012, an ETF from 2015 | checked |
| TSS, TSYS | 4 Jan 2010 to 20 Sep 2019 | TSYS's prices, though Tiingo lists an ETF | checked |
| HOT, Starwood | 4 Jan 2010 to 22 Sep 2016 | not saved yet: a file from 2016, listed as an ETF | check |

The tables use the files of rows of kind label, relabel and checked. A row of kind check waits until its file has been checked. The build saves every row's source again to `data/processed/price_sources.csv`.

## How much of 2010–13 the tables hold

The master list's 880 rows that need prices have 502,983 member-days in 2010–13. The tables hold 452,900 of them, 90.0%, and 452,826 have prices; the other 74 are frozen days.

| Where the row's prices stand | Rows | Member-days 2010–13 | Share |
|---|---|---|---|
| in the tables | 534 | 452,900 | 90.0% |
| file not saved yet: January's batch | 274 | 5,254 | 1.0% |
| file awaiting a check (HOT, PARA, VIAC) | 3 | 1,006 | 0.2% |
| Tiingo had no prices (NYX, MDP and LO) | 3 | 2,232 | 0.4% |
| the label passed to a later company (reused) | 29 | 22,364 | 4.4% |
| Tiingo lacks the company (missing) | 27 | 12,941 | 2.6% |
| the file is another company's (another) | 10 | 6,286 | 1.2% |

The last four lines, 43,823 member-days or 8.7%, have no prices at Tiingo; they were 42,369, 8.4%, before GENZ, LSI and MIL were found. Seventeen labels with days in 2010–13 wait for January, such as META, DAL and VRTX.

## Still open

1. **January.** Download the 265 labels left and the HOT and PARA files, check those two, and run the build again. The screen will flag the new files' events for decisions.
2. **Decisions to revisit.** DuPont on 3 June 2019 keeps Tiingo's +12.6%, which rests on Corteva's price: check it when January brings Corteva's file. Aimco on 15 December 2020 and CSC on 30 November 2015 stay empty until another source gives the prices of Apartment Income REIT, which the master list does not have, and of CSRA, whose label Tiingo gave to a later company. The days blanked after Sara Lee, ITT and Dean Foods left the index leave the forward returns of each one's last two days in it empty until the prices of D.E Master Blenders, Exelis and WhiteWave are found.
3. **Small errors left.** First Horizon paid its dividends in new shares from 2008 to 2010, such as 2.67% in March 2009 and 1.50% in December 2009. The file lists each as a $1.00 cash dividend, which the table drops, so the adjusted returns miss them on those eight days; they can be set as splits once all eight rates are found. Lennar on 21 January 2025, and BD and FedEx in 2026, are judged from the prices alone. The cause of Honeywell's 0.9535 on 29 June 2026 is unknown.
4. **For Phase 2.** Rank stocks among the day's members only: a file can hold prices on days its company was not a member, and NVLS's file holds an ETF from 2015. Use the factor tables wherever price levels or volumes are compared across stocks.
5. **Ties at equal prices.** The prices as they stood carry the rounding of the factors that make them, so when two members' prices are equal, rounding decides whether they tie in a rank. When the alphas were rebuilt on the tables of task 3.1, 0.053% of their values moved by more than a billionth, all for that reason: with each day's prices rounded so that equal prices tie, the old and new tables give the same alphas on 18 check days. Rounding the prices as they stood, as `operators.py` rounds correlations, would make such ties exact.
