# How much of the index the price tables cover

Phase 1, task 1.6, built on 17 December 2026 from the tables of task 1.5 (`reports/clean_prices.md`). The build, `scripts/build_universe.py`, sent no requests. It saves the chart below, the list of members without prices in `reports/missing_names.csv`, and the constant universe in `data/processed/constant_universe.csv`. It is rerun after January's download, once `scripts/build_prices.py` has rebuilt the tables.

## What is counted

**A member-day is one company on one trading day in the index.** Coverage counts member-days rather than companies, because each day's ranking sees that day's members: a company in the index for three weeks matters for three weeks. Each member-day falls in one of three parts.

| Part | The member-day's prices |
|---|---|
| Prices in the tables | its company's file is in the tables and has a close that day |
| Still to download or check | its label is still to download, or its file still to check |
| No prices from Tiingo | the label passed to a later company, the file under it is another company's, Tiingo has no file for the company or answered with no prices, or the file lacks the day |

The last part includes 136 member-days on which a file in the tables has no close: the empty cells of task 1.5.

**The members are the master list's.** It corrects the source file in two ways. It adds six members the file leaves out: ACE, Tyco and Watson for years, and Twenty-First Century Fox's two share classes and MasterBrand for a day or two. And it drops two rows, CCEP in 2016 and CPRI from 2016 to 2018, that list a company a second time under another ticker. That gives 499 to 500 members a day in 2010–13, against 496 to 499 in the file alone; from 2016 the two agree, at 503 to 507. The corrections were kept on 17 December 2026, and `data/processed/membership.parquet` keeps the file's own view.

## Coverage by year

![Share of S&P 500 member-days with prices, 2010 to 2026](coverage.png)

The figures behind the chart, with the companies that have prices on at least one of their member-days. A company is named as the master list names it: by the change table where that table has it, else by its ticker.

| Year | Member-days | Prices in the tables | Still to download or check | No prices from Tiingo | Companies with prices |
|---|---|---|---|---|---|
| 2010 | 125,996 | 87.6% | 1.1% | 11.3% | 446 of 517 |
| 2011 | 125,998 | 89.3% | 1.2% | 9.5% | 459 of 519 |
| 2012 | 124,992 | 91.1% | 1.2% | 7.7% | 468 of 517 |
| 2013 | 125,997 | 92.0% | 1.5% | 6.5% | 468 of 518 |
| 2014 | 126,290 | 90.1% | 4.9% | 5.1% | 456 of 516 |
| 2015 | 126,701 | 86.5% | 9.1% | 4.4% | 446 of 532 |
| 2016 | 127,181 | 82.6% | 14.3% | 3.1% | 425 of 533 |
| 2017 | 126,744 | 79.9% | 18.1% | 2.0% | 414 of 532 |
| 2018 | 126,737 | 77.5% | 21.1% | 1.5% | 397 of 528 |
| 2019 | 127,262 | 74.7% | 24.4% | 0.9% | 385 of 527 |
| 2020 | 127,767 | 72.5% | 27.1% | 0.4% | 372 of 522 |
| 2021 | 127,260 | 70.1% | 29.5% | 0.4% | 361 of 524 |
| 2022 | 126,439 | 68.7% | 31.1% | 0.2% | 353 of 521 |
| 2023 | 125,750 | 67.9% | 31.9% | 0.2% | 347 of 518 |
| 2024 | 126,757 | 66.4% | 33.4% | 0.2% | 339 of 520 |
| 2025 | 125,752 | 64.8% | 35.0% | 0.1% | 331 of 523 |
| 2026, to 18 Aug | 78,973 | 63.6% | 36.4% | 0.0% | 321 of 516 |
| **2010–13** | 502,983 | **90.0%** | 1.2% | 8.7% | 489 of 573 |
| 2014–15 | 252,991 | 88.3% | 7.0% | 4.7% | 456 of 546 |
| 2016–26 | 1,346,622 | 72.0% | 27.2% | 0.9% | 437 of 720 |

Three things stand out.

**The early years lack the companies that left.** The part with no prices from Tiingo falls from 11.3% of 2010's member-days to 6.5% in 2013, and stays under 1% from 2019. These are companies that were bought, merged or taken private, whose labels Tiingo gave to later companies or whose prices it does not have. A test on the saved files alone would leave them out: judging the marathon by the finishers. The constant universe, below, is the check on that.

**The later years wait for January.** December's batch took the labels with the most days in 2010–13 first, so the 267 labels still to download or check hold 1.2% of 2010–13's member-days but 27.2% of 2016–26's. January's download moves that part into the first, unless Tiingo has nothing under a label.

**Counting companies gives a little less.** In 2010, 446 of 517 companies have prices, 86.3%, against 87.6% of member-days. So the companies without prices were in the index for fewer days of the year, on average, than those with them.

## 2010–13 in one number

**90.0% of 2010–13's member-days have prices in the tables.** January can add at most the 1.2% still to download or check, for 91.2%. The other 8.7% has no prices from Tiingo, and only another source can fill it.

## The missing names

`reports/missing_names.csv` lists the 346 rows of the master list that have member-days and no prices in the tables: first the 69 that Tiingo gives no prices for, then the 277 still to download or check, each from the most member-days to the fewest. A row gives the ticker, its first and last day in the index, the company where the change table names it, the row's kind and label, the reason, its member-days in each test window, and the note from `reference/vendor_labels.csv`.

| Reason | Rows | 2010–13 | 2014–15 | 2016–26 |
|---|---|---|---|---|
| the label passed to a later company, and Tiingo serves only the last holder | 29 | 22,364 | 9,268 | 11,133 |
| no file in Tiingo's list holds the company's prices | 27 | 12,941 | 912 | 125 |
| the file Tiingo serves is another company's | 10 | 6,286 | 1,396 | 179 |
| Tiingo has no prices under the label: NYX, MDP and LO | 3 | 2,232 | 363 | 0 |
| still to download | 274 | 5,254 | 17,218 | 364,083 |
| still to download, then to check: HOT, and PARA for PARA and VIAC | 3 | 1,006 | 504 | 1,608 |

The window columns count member-days. The 69 rows without prices from Tiingo cluster early, as the plan expected: 66 have member-days in 2010–13, and 26 were in the index for all of it, among them SunTrust, CBS, Anadarko, Monsanto, EMC and Dow Chemical. Only three joined after 2013: CSRA, ANSYS and IHS Markit.

## The constant universe

**271 files were in the index on every one of the 4,181 trading days from 4 January 2010 to 18 August 2026.** `data/processed/constant_universe.csv` lists them, with the tickers each file served in order, the master list's names for the company where it has them, and the days without a close. They hold about 54% of each window's member-days. Task 3.7 reruns the tests on them: decay in both universes is real, and decay only in the full one is suspect.

**A file, not a ticker.** 17 of the 271 companies changed ticker and kept one file. In order, they are BLL → BALL; BK → BNY; ABC → COR; DD → DWDP → DD; HCP → PEAK → DOC; ANTM → ELV; FISV → FI → FISV; SYMC → NLOK → GEN; TMK → GL; ARNC → HWM; JEC → J; HRS → LHX; MMC → MRSH; UTX → RTX; PKI → RVTY; BBT → TFC; and EQR → VMRK. A list by ticker would drop them and keep 254.

**The rule is strict, and the near misses are real index changes.** Eight more files were out of the index on 60 trading days or fewer, all at the study's two ends:

| File | Days out | When | Why |
|---|---|---|---|
| AVB | 1 | 18 Aug 2026 | left when Equity Residential bought AvalonBay |
| EA | 10 | from 5 Aug 2026 | bought by Saudi Arabia's Public Investment Fund, Silver Lake and Affinity Partners |
| CAG | 35 | from 30 Jun 2026 | dropped for its market value |
| CPB | 41 | from 22 Jun 2026 | dropped for its market value |
| NRG | 18 | to 28 Jan 2010 | joined on 29 Jan 2010 |
| BRK-B | 29 | to 12 Feb 2010 | joined on 16 Feb 2010, in Burlington Northern's seat |
| WBD | 38 | to 26 Feb 2010 | Discovery joined on 1 Mar 2010 |
| OKE | 48 | to 12 Mar 2010 | joined on 15 Mar 2010 |

The reasons for 2026 come from Wikipedia's table of index changes as saved for task 1.2; the dates for 2010 are the membership file's.

**Every constant file has prices.** All 271 are in the tables. 33 of them lack a close on 36 days in all, two days at most each: empty cells of task 1.5, which Phase 2 treats as missing.

**A check by company agrees, except on DuPont.** Counting the master list's companies instead of files, with or without prices, also finds 271 companies in the index on every day, so January's files cannot add one. They match the files one for one except on one line. The DD file joins the old DuPont, DD to 31 August 2017, to DowDuPont and then DuPont de Nemours. The master list instead traces DuPont de Nemours back to Dow Chemical, whose label Tiingo gave to a later company. Both views keep one constant company on this line, and the DD file's prices run unbroken; which history is the right one belongs with the DuPont revisit of task 1.5.

## Still open

1. **January.** Once the 265 labels and the HOT and PARA files are downloaded and checked, run `scripts/build_prices.py` and then `scripts/build_universe.py`. Most of the part still to come moves into the tables, and the rest into the part with no prices from Tiingo. The constant universe stays at 271 unless a decision in `reference/vendor_labels.csv` changes a file.
2. **The 8.7% with no prices from Tiingo.** Only another source can fill the 69 rows, such as the yfinance fill the plan names. Until then the full universe lacks them, and the constant universe is the check.
3. **The DuPont line,** above, with the DuPont revisit of task 1.5.
4. **For Phase 3.** Task 3.7 reads the constant universe from `data/processed/constant_universe.csv`.
