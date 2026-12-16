# Whose prices are in the files that may hold two companies?

Phase 1, task 1.4, checked on 16 December 2026 in the price files that the December download saved in `data/raw/tiingo/prices/`, which start on 2 January 2008. The check sent no requests.

Asked for a label, Tiingo serves one file: the label's last holder, joined to the history of one company before it (`reports/vendor_coverage.md`). Thirteen rows of the hand table `reference/vendor_labels.csv` asked for a label whose file may hold two companies' prices, so they waited, as kind "check", until the file was saved. Six of their seven files are saved. The seventh, PARA, has no days in 2010–13, so it is in January's batch.

The test is the one used for the old Allergan in task 1.3: the price level on a known date, and events that only one of the two companies had, such as a bid for it, a spin-off or its dividends. A company's shares jump when a bid for it comes out; its bidder's do not.

## What each file holds

**CB holds ACE's prices, not the old Chubb's.** On 1 July 2015, when ACE's offer for the old Chubb came out, the file moved 0.8%, on 17.6 million shares against about a million on usual days; a target would have jumped. From 2008 to 2015 it carries two series of quarterly dividends: ACE's, which carry on in 2016, and the old Chubb's (37 cents a quarter in 2010, rising to 57 in 2015), which stop when the old Chubb does. Nothing in the file marks 15 January 2016, the day ACE took the old Chubb's name and label, except a frozen day.

**JCI holds Tyco's prices, not the old Johnson Controls'.** On 1 October 2012, when Tyco split into three (it spun off ADT, and its flow-control business merged with Pentair), the close halves from $56.26 to $28.50, and Tiingo records a $28.68 dividend. On 6 September 2016 the merger appears as a split of 0.955, the number of shares of Johnson Controls International that each Tyco share became.

**GAS holds AGL Resources' prices, not Nicor's.** On 7 December 2010, when AGL's offer for Nicor came out, the file fell 5.8% on 3.5 million shares; a target would have risen. On 24 August 2015, when Southern Company agreed to buy AGL, it rose 28.3%.

**DD holds the old DuPont's prices, then DowDuPont's, not Dow Chemical's.** On 9 March 2009, near the bottom of the crash, it closed at $16.14, DuPont's level; Dow's shares fell to about $6 that month. Its dividend stays at 41 cents a quarter through 2009, as DuPont's did, while Dow cut its own. On 1 September 2017 the merger appears as a split of 1.282, the number of DowDuPont shares that each DuPont share became; a Dow share became one. The file then carries DowDuPont to 31 May 2019, through the Dow spin-off on 2 April 2019, and DuPont de Nemours after the Corteva spin-off on 3 June. Tiingo's list has a DOW file from 1972 to 31 August 2017, Dow Chemical's last day of trading, but a request for DOW gets Dow Inc.'s file, which starts in 2019.

**CCEP holds both Coca-Cola Enterprises' prices.** On 25 February 2010, when Coca-Cola agreed to buy the old company's North American business, the file rose 32.9% on 60.9 million shares. It runs on through the new company from 4 October 2010 and joins Coca-Cola European Partners on 31 May 2016. Both joins leave out cash that holders were paid, and the falls they show match that cash (below).

**BRSL holds the old IGT's prices before 2015.** On 16 July 2014, when GTECH's offer for IGT came out, the file rose 9.2% on 74 million shares. On 7 April 2015 it joins the new IGT without adjustment, rising 13.6%; that is after the old IGT's last day in the index, 19 June 2014.

**PARA waits for January.** ViacomCBS's and Paramount Global's rows stay "check" until it is saved.

## The hand table

Seven rows hold the right company's prices. They become "checked", a new kind: ask for the label, whose prices on the row's days were checked. Four rows hold another company's prices and lose their label. The old Chubb, Nicor and the old Johnson Controls have no other file in Tiingo's list, so they become "another", like the old Allergan. Dow Chemical has a file that a request for its label cannot reach, so it becomes "reused", like CBS.

| Row | Its days in the index | The file asked for | Kind now |
|---|---|---|---|
| ACE | 15 Jul 2010 to 14 Jan 2016 | CB | checked |
| CB, the old Chubb | 4 Jan 2010 to 14 Jan 2016 | none: CB holds ACE's | another |
| CCE, the old Coca-Cola Enterprises | 4 Jan 2010 to 1 Oct 2010 | CCEP | checked |
| CCE, the new Coca-Cola Enterprises | 4 Oct 2010 to 30 May 2016 | CCEP | checked |
| DD, the old DuPont | 4 Jan 2010 to 31 Aug 2017 | DD | checked |
| DOW, Dow Chemical | 4 Jan 2010 to 31 Aug 2017 | none: DD holds DuPont's | reused |
| DWDP, DowDuPont | 1 Sep 2017 to 31 May 2019 | DD | checked |
| GAS, Nicor | 4 Jan 2010 to 9 Dec 2011 | none: GAS holds AGL's | another |
| IGT, the old IGT | 4 Jan 2010 to 19 Jun 2014 | BRSL | checked |
| JCI, the old Johnson Controls | 4 Jan 2010 to 5 Sep 2016 | none: JCI holds Tyco's | another |
| TYC, Tyco | 27 Aug 2010 to 5 Sep 2016 | JCI | checked |
| VIAC, ViacomCBS | 5 Dec 2019 to 16 Feb 2022 | PARA, not yet saved | check |
| PARA, Paramount Global | 17 Feb 2022 to 7 Aug 2025 | PARA, not yet saved | check |

## How much of 2010–13 has no prices at Tiingo

A member-day is one company on one of its days in the index. In the paper's window, 2010 to 2013 (1,006 trading days), the master list's 880 rows that need prices hold 502,983 member-days. Before the check, the 59 rows of kind reused, another or missing held 36,629 of them, 7.3%. The four rows above add 3,508: 1,006 each for the old Chubb, Dow Chemical and the old Johnson Controls, and 490 for Nicor. That makes 63 rows and 40,137 member-days, 8.0%.

Three labels came back empty in December: LO (Lorillard), NYX (NYSE Euronext) and MDP (Meredith). Their rows add 2,232 member-days, which makes 42,369, 8.4%. All these rows need another source, or task 1.6 counts them as missing. Gaps inside the saved files are not counted here.

## For task 1.5

1. **Rebuild CB's adjusted prices before 2016.** Tiingo's adjusted prices count the old Chubb's dividends as ACE's, which lifts ACE's adjusted returns by 1.9% to 2.7% a year from 2010 to 2015. The old Chubb's are the series that stops after 16 December 2015: 37 cents a quarter in 2010, then 39, 41, 44, 50 and 57. Rebuild the adjustment from the close, the split factors and ACE's dividends alone.
2. **Do not use returns across the CCEP joins as they stand.** On 4 October 2010 the file falls 30.8%, from $31.80 to $22.01, because each old share became a new share and $10 in cash, which the file leaves out; counting the cash, holders made about 0.7%. On 31 May 2016 it falls 24.7%, from $51.55 to $38.81, where each share became a CCEP share and $14.50; counting the cash, holders made about 3.4%. The first fall lands on the new company's first day in the index, and its lookbacks would see it. The second is the new company's final return, after its last day in the index.
3. **Two frozen days, on which nothing could be traded.** CB on 15 January 2016, the first day under the new label: open, high, low and close all repeat the day before's close of $111.02, though 6.9 million shares traded. And GAS on 6 February 2013, among AGL's days.
4. **The spin-offs need nothing.** Tiingo records them as dividends or split factors, so the adjusted prices carry across them: on 1 October 2012 the JCI file falls 49.3% unadjusted and rises 1.6% adjusted.
