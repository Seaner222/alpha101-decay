# Industry labels, built on 21 December 2026

`scripts/build_industry.py` gave 490 of the 493 price files an industry: the SIC code (Standard Industrial Classification) in the record that SEC keeps of its company. The paper leaves the classification behind IndClass open and names SIC among its examples. Here a code's first 2 digits are the sector, its first 3 the industry and all 4 the subindustry. The labels are in `data/processed/industry.csv`, which git ignores; the 3 files without one are listed below.

## Where the codes come from

- SEC's `submissions.zip`, its copy of Sat, 19 Dec 2026 06:02:27 GMT, saved on 21 December 2026 by `scripts/download_edgar.py`: 1,586,836,656 bytes, SHA-256 `1e63b0558bb22529cb1473db3f70334e84cadabdb36f0201c7822e02e672798c`.
- The zip holds a record of each of SEC's filers; 75,404 of them have a SIC code or a ticker. A record has one SIC code, the one SEC gives the company now or gave it last, so each file has one label for every day of the study.

Each file's record was found in one of four ways, tried in order (`src/alpha101/industry.py`):

| Way | When | Files | Member-days |
|---|---|---:|---:|
| hand | `reference/edgar_ciks.csv` gives it, with a note on why | 31 | 4.0% |
| ticker | the file's label still trades and exactly one record lists it; Wikipedia's list of today's members gives the same record, or, for a company not on it, the record's names are like the company's | 370 | 85.4% |
| listed | no single record lists the label, but Wikipedia's list gives one | 0 | 0.0% |
| name | exactly one record went by one of the company's names while it was in the index, and filed reports then | 92 | 10.7% |

## The groups

indneutralize sets each member against the mean of its group that day, so a member alone in its group gets 0, and a member without a label gets no value.

| Level | Digits | Groups | Groups a day | Members per group | Member-days alone | Member-days without a label |
|---|---:|---:|---:|---:|---:|---:|
| sector | 2 | 58 | 54 | 7.3 | 3.7% | 0.2% |
| industry | 3 | 136 | 121 | 3.2 | 13.7% | 0.2% |
| subindustry | 4 | 189 | 162 | 2.4 | 22.6% | 0.2% |

Groups a day and members per group are medians over the study days. With about 500 members, many four-digit codes have one company: on 22.6% of member-days a member is alone in its subindustry, and its value there is 0.

## A check against GICS

Wikipedia's list gives each of today's members its GICS sector, the classification that S&P and MSCI keep. Of the 313 labelled files on the list, 244 (78.0%) are in the GICS sector most common among the files of their SIC sector. The two schemes cut some lines of business differently, as the largest SIC sectors show:

| SIC sector | Most common code | Files | Their GICS sectors |
|---|---|---:|---|
| 49 | 4911 Electric Services | 30 | Utilities 25, Energy 3, Industrials 2 |
| 28 | 2834 Pharmaceutical Preparations | 24 | Health Care 12, Materials 7, Consumer Staples 4, Industrials 1 |
| 73 | 7372 Services-Prepackaged Software | 23 | Information Technology 11, Financials 6, Industrials 3, Communication Services 2, Consumer Discretionary 1 |
| 38 | 3841 Surgical & Medical Instruments & Apparatus | 22 | Health Care 13, Industrials 5, Information Technology 3, Consumer Discretionary 1 |
| 63 | 6331 Fire, Marine & Casualty Insurance | 19 | Financials 15, Health Care 4 |
| 35 | 3572 Computer Storage Devices | 18 | Industrials 9, Information Technology 9 |
| 36 | 3674 Semiconductors & Related Devices | 16 | Information Technology 14, Industrials 2 |
| 60 | 6021 National Commercial Banks | 16 | Financials 16 |

On 21 December 2026 each of the 69 files outside their SIC sector's most common GICS sector was checked by hand: each is the right company, in a line of business that the two schemes place apart, such as health insurers (SIC insurance, GICS Health Care) or card networks (SIC business services, GICS Financials).

## Files without a label

| File | Member-days | Why |
|---|---:|---|
| AABA | 1,877 | Altaba (Yahoo! until 2017): SEC's record, CIK 1011006, has had no SIC code since the company became an investment fund in 2017 |
| FRCB | 1,092 | First Republic Bank filed its reports with the FDIC, not SEC, so SEC has no record of it |
| SBNY | 309 | Signature Bank filed its reports with the FDIC, not SEC; SEC's record named Signature Bank Corp (CIK 1288784) is incorporated in Colorado and filed only ownership reports |

They hold 0.2% of member-days, and the 18 alphas that use IndClass give them no value.

## Decided by hand

`reference/edgar_ciks.csv` decides the files that the other ways leave undecided: a record whose names are not like the company's, a file that task 1.4 found under a later company's label, a name that two records carried, or no record found at all. Each row has a note on why.

| File | CIK | SEC's name | SIC |
|---|---:|---|---|
| AES | 874761 | AES CORP | 4991 Cogeneration Services & Small Power Producers |
| AGN | 1578845 | Allergan plc | 2834 Pharmaceutical Preparations |
| AIV | 922864 | APARTMENT INVESTMENT & MANAGEMENT CO | 6798 Real Estate Investment Trusts |
| BCR | 9892 | BARD C R INC /NJ/ | 3841 Surgical & Medical Instruments & Apparatus |
| BRSL | 353944 | INTERNATIONAL GAME TECHNOLOGY | 3990 Miscellaneous Manufacturing Industries |
| CB | 896159 | Chubb Ltd | 6331 Fire, Marine & Casualty Insurance |
| CCEP | 1491675 | COCA-COLA EUROPEAN PARTNERS US, LLC | 2086 Bottled & Canned Soft Drinks & Carbonated Waters |
| CPPRQ | 1166126 | Old COPPER Company, Inc. | 5311 Retail-Department Stores |
| CPWR | 859014 | COMPUWARE CORP | 7372 Services-Prepackaged Software |
| DD | 1666700 | DuPont de Nemours, Inc. | 2821 Plastic Materials, Synth Resins & Nonvulcan Elastomers |
| DFS | 1393612 | Discover Financial Services | 6141 Personal Credit Institutions |
| ESRX | 1532063 | Express Scripts Holding Co. | 5912 Retail-Drug Stores and Proprietary Stores |
| ETFC | 1015780 | E TRADE FINANCIAL CORP | 6035 Savings Institution, Federally Chartered |
| FDO | 34408 | FAMILY DOLLAR STORES INC | 5331 Retail-Variety Stores |
| HNZ | 46640 | Kraft Heinz Foods Co | 2030 Canned, Frozen & Preservd Fruit, Veg & Food Specialties |
| IPG | 51644 | INTERPUBLIC GROUP OF COMPANIES, INC. | 7311 Services-Advertising Agencies |
| JCI | 833444 | Johnson Controls International plc | 3585 Air-Cond & Warm Air Heatg Equip & Comm & Indl Refrig Equip |
| JDSU | 912093 | VIAVI SOLUTIONS INC. | 3674 Semiconductors & Related Devices |
| KRFT | 1545158 | Kraft Foods Group, Inc. | 2000 Food and Kindred Products |
| LLL | 1056239 | L 3 COMMUNICATIONS HOLDINGS INC | 3663 Radio & Tv Broadcasting & Communications Equipment |
| MJN | 1452575 | Mead Johnson Nutrition Co | 2000 Food and Kindred Products |
| NEBLQ | 1458891 | Noble Corp | 1381 Drilling Oil & Gas Wells |
| NVLS | 836106 | NOVELLUS SYSTEMS INC | 3559 Special Industry Machinery, NEC |
| RRD | 29669 | RR Donnelley & Sons Co | 2750 Commercial Printing |
| TAP | 24545 | MOLSON COORS BEVERAGE CO | 2082 Malt Beverages |
| TFCFA | 1308161 | TWENTY-FIRST CENTURY FOX, INC. | 4841 Cable & Other Pay Television Services |
| TSS | 721683 | TOTAL SYSTEM SERVICES INC | 7389 Services-Business Services, NEC |
| WINMQ | 1282266 | WINDSTREAM HOLDINGS, INC. | 4813 Telephone Communications (No Radiotelephone) |

## Limits

- A company carries today's code, or its last, back to 2010, even if its business has changed since.
- Two files hold two companies each (`reports/clean_prices.md`), and each has the code of the one with more member-days. In DD the old DuPont, a member until August 2017, has SIC code 2820 where DuPont de Nemours has 2821: the same industry, but another subindustry. In CCEP both Coca-Cola Enterprises have 2086.
