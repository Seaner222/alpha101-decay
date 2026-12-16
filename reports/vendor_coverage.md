# Does Tiingo carry the companies that left the index?

Phase 1, task 1.3, run on 14 December 2026. `scripts/check_coverage.py` reproduces every number here from the replies it saved in `data/raw/tiingo/`. Prices were asked for from 2 January 2008 to 18 August 2026.

## The list check

Tiingo publishes a list of every file of prices it keeps, with each file's first and last day. Of the master list's 880 rows that need prices, 818 fit a file under their label by date, 9 fit a file that starts late, 21 find files only for other dates, and 32 find no file. A fit by date says nothing about whose prices the file holds: AGN below fits, and holds the wrong company's.

## Twelve companies asked about one by one

Each was asked for its description (Tiingo's name for it and the file's first and last day), then for its prices. A frozen day is one whose open, high, low and close all repeat the day before's close: nothing traded, and Tiingo carried the last price forward.

| Asked for | Company, and its last day in the index | Prices that came back | Its days in the index |
|---|---|---|---|
| SIVBQ | SVB, failed; 14 Mar 2023 | SVB's, still trading over the counter | every trading day; the last 3 frozen |
| SBNY | Signature Bank, failed; 14 Mar 2023 | Signature's, still trading over the counter | every trading day; the last 2 frozen |
| FRCB | First Republic, failed; 3 May 2023 | First Republic's, still trading over the counter | every trading day; 1 and 2 May frozen |
| PCG | PG&E, bankrupt; 17 Jan 2019, back from 3 Oct 2022 | PG&E's | every trading day of both spells; 26 Mar 2010 frozen |
| XTO | XTO Energy, bought by ExxonMobil; 25 Jun 2010 | XTO's, then 659 frozen days to 7 Feb 2013 | every trading day; 26 Mar 2010 frozen |
| MHS | Medco, bought by Express Scripts; 30 Mar 2012 | Medco's, then 256 frozen days to 10 Apr 2013 | every trading day |
| XLNX | Xilinx, bought by AMD; 14 Feb 2022 | Xilinx's | every trading day; the last one frozen |
| HES | Hess, bought by Chevron; 22 Jul 2025 | Hess's, to 18 Jul 2025 | all but the last 2, and the one before them frozen |
| CEG | Constellation Energy Group, bought by Exelon; 12 Mar 2012 | only those of the Constellation Energy spun off in 2022 | none |
| Q | Qwest, bought by CenturyLink; 31 Mar 2011 | only Qnity's, from 3 Nov 2025 | none |
| AGN | Allergan Inc., bought by Actavis; 16 Mar 2015. Then Allergan plc, bought by AbbVie; 11 May 2020 | Allergan plc's (Watson's until 2013, then Actavis's), for both companies | every trading day, but the old Allergan's carry Actavis's prices; Allergan plc's last day missing |
| EKDKQ | Kodak; 17 Dec 2010 | none: Tiingo knows the label but lists no days of prices | none |

"Every trading day" means every day in PG&E's file, which matches Signature's day for day.

## What this means for the next tasks

1. **A label brings back the last company to use it, with that company's whole history.** All three labels that passed between companies did this. Asking for CEG returns the 2022 Constellation, though Tiingo's list shows a file for the old one. Asking for Q returns Qnity. Asking for AGN returns Allergan plc, whose history runs back through its years as Actavis and Watson Pharmaceuticals. So the old Allergan's days come back with its buyer's prices, and nothing in the file marks the switch: no gap, no jump at 17 March 2015. The prices open 2010 at $40.29, Watson's level, while the old Allergan traded above $60. And on 22 April 2014, when Valeant's bid for the old Allergan became public and its shares jumped, the file moves 1.4%. Only the description's name ("Allergan Inc"), its first day (22 June 1989) and eight small dividends in 2013–15 are the old Allergan's. CB, JCI and GAS look the same in Tiingo's list (one file spanning two companies), so check them the same way when task 1.4 downloads them. (Checked on 16 December 2026: all three hold their buyer's prices, as `reports/check_labels.md` shows.)
2. **The description's last day does not say when trading stopped.** XTO's file runs 2.6 years past its last trade, and Medco's a year, on frozen prices; Medco's even moves 2% on 28 March 2013, on no volume. Exits must come from the membership table, as they already do.
3. **Frozen prices hide the losses of failed companies.** SVB's file repeats $106.04 from 10 March 2023, when trading was halted, to 27 March. On 28 March it closes at $0.40 over the counter: -99.6%. Signature's repeats $70.00 from 13 March, the first trading day after regulators closed the bank, to 27 March, then closes at $0.13: -99.8%. Both left the index on 14 March, so a backtest that follows the index drops them at the frozen price, and their losses never enter it. First Republic's fall, -90% on 3 May, lands on its last day in the index, so it does. Task 1.5 needs two rules. Frozen days cannot be traded: SVB's opening price of $106.04 on 10 March was never on offer. And a company whose last days in the index are frozen needs a final return, such as its first real price after leaving. Takeovers lose little this way, since their last price is close to what the buyer paid, but their last day or two can be frozen or missing too (Xilinx, Hess). A frozen day can also be a gap in Tiingo's data: on 26 March 2010, PG&E's and XTO's files repeat the day before while the other files move.
4. **Some companies are missing outright.** Kodak's 243 trading days in the index have no prices at Tiingo, nor do the old Constellation's 552 or Qwest's 314. That makes three companies in this test with no prices for their days in the index, and a fourth, the old Allergan, with another company's. They need another source, or task 1.6 must count them as missing.

## Requests

25 requests to Tiingo's API, on 14 December 2026: two key checks, 12 descriptions and 11 files of prices. Kodak's prices were not asked for, since its description lists no days; the script now skips such names. The replies stay in `data/raw/tiingo/`, which git ignores, so a rerun sends nothing. The free plan reportedly allows 500 different tickers a month; this test used 13, AAPL for the key checks and the twelve above.
