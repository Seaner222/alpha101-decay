# alpha101-decay

Do WorldQuant's [101 Formulaic Alphas](https://arxiv.org/abs/1601.00991) still predict next-day US stock returns ten years after publication, once trading costs are paid?

The paper tested its alphas on 2010 to 2013 data and deducted no trading costs. This project rebuilds the formulas in Python and runs the same tests in three windows on the point-in-time S&P 500: the paper's own sample (2010 to 2013), the gap before publication (2014 to 2015), and everything since (2016 onward).

**Status:** Phase 3, the test, is built: the forward returns, the daily ICs, their t-statistics, the decay regression, the multiple-testing count, the portfolios with their trading costs, the survivorship check and the headline chart. The write-up comes next.

## Headline chart

![The average daily IC of 100 alphas in three windows, a row per alpha, with the study's table above](reports/headline.png)

An alpha's IC on a day says how well its ranking of the stocks matched their next returns. Each row is one alpha and each dot its average daily IC in one window, filled if its t is above 3. The table on top gives the study's three measures in each window, on all the index's members and on the 271 companies that were in it throughout.

The rows are sorted by the IC in 2010-13, and that sets a trap. Luck helps to put an alpha at the top and does not last, so the top rows' later dots fall back, and the bottom rows' rise, even if nothing changes. The grey band allows for that. `evaluate.shuffled_calendars` deals the study's days out again 4,000 times, in blocks of 20 in a random order, into three windows of the real lengths, and `evaluate.shuffled_band` marks where 95% of the dots for 2016-26 then fall.

In the run of 30 December 2026, the average alpha held up after publication: its IC did not fall (+0.0018 in 2010-13, +0.0042 in 2016-26). But the alphas that led in 2010-13 no longer led: 26 of the 100 dots for 2016-26 fell outside the band, which only 1 shuffled calendar in 2,000 matches. And the edge stayed small: in every window, the median alpha broke even at a trading cost of under 1 basis point. `scripts/build_chart.py` draws the chart in a few seconds and writes `reports/headline.md`, which reads it in full. It checks the two claims of the chart's title each time, and writes nothing if the numbers no longer support them.

## Setup

Needs Python 3.12 or newer and a free [Tiingo](https://www.tiingo.com) API key. Run these from this folder.

Windows (PowerShell):

```powershell
py -3 -m venv .venv                      # or: python -m venv .venv
.venv\Scripts\python -m pip install --upgrade pip
.venv\Scripts\python -m pip install -r requirements.txt
copy .env.example .env                   # then paste your key: notepad .env
.venv\Scripts\python -m pytest
.venv\Scripts\python scripts\check_tiingo.py
```

macOS (Terminal):

```bash
python3 -m venv .venv                    # python3 --version must say 3.12 or newer
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt
cp .env.example .env                     # then paste your key: open -e .env
.venv/bin/python -m pytest
.venv/bin/python scripts/check_tiingo.py
```

The commands call the virtual environment's Python directly, so nothing needs activating. PowerShell blocks activation scripts by default on Windows.

## Layout

```text
src/alpha101/
    config.py      paths and the API key
    data.py        Phase 1: universe and price tables
    download.py    Phase 1: the request ledger and the download loop
    clean.py       Phase 1: the price files' events, fixes and tables
    universe.py    Phase 1: coverage by year and the constant universe, and Phase 3's random
                   picks of members to set it against
    inputs.py      Phase 2: the formulas' inputs, loaded from the tables
    operators.py   Phase 2: the paper's operators
    formulas.py    Phase 2: the paper's notation, read from a local copy of the paper
    alphas.py      Phase 2: the alphas' tags, and their values day by day
    crosscheck.py  Phase 2: the alphas set against a public implementation
    edgar.py       Phase 2: SEC's records of every filer
    industry.py    Phase 2: each price file's SEC record and industry code
    evaluate.py    Phase 3: the forward returns, the daily IC, its t-statistics, the decay
                   regression, what luck gives across many tests, the portfolios' costs, the
                   ICs on random picks of members, and the headline chart's shuffled calendars
tests/             pytest suite
scripts/           one-off checks
reference/         hand-checked tables, kept in git
notebooks/         exploration
reports/           figures and the write-up
data/              downloaded and processed data, never committed
```

## Data

Daily prices come from Tiingo's end-of-day API, with yfinance filling gaps. Index membership comes from [fja05680's S&P 500 history](https://github.com/fja05680/sp500), which keeps the companies that later left the index; the download is pinned to its 7 Sep 2026 update. Each ticker's runs of membership are checked against two Wikipedia pages, pinned to their 7 Dec 2026 revisions: the table of index changes on "Historical components of the S&P 500" and today's members on "List of S&P 500 companies". A hand-checked table, `reference/ticker_changes.csv`, says what each run that does not fit means: a renamed company, a ticker that passed to another company, a merger, or a member the file lists twice or leaves out. `scripts/build_tickers.py` joins the runs with that table into the ticker master list, which gives the symbol to download each company's prices under. The API key lives in `.env`, which git ignores.

`scripts/check_coverage.py` checks every row of the master list against Tiingo's own list of the symbols it carries, with each one's first and last day of prices, and saves the result to `data/processed/vendor_coverage.csv`. Tiingo updates that list daily; the checks use the copy saved in `data/raw/tiingo/`. Run with `--ask`, the script also asks Tiingo's API about twelve companies that left the index: at most 24 requests the first time and none after, since each reply is saved in `data/raw/tiingo/`. What came back on 14 December 2026, and what it means for the next steps, is in `reports/vendor_coverage.md`.

`scripts/download_prices.py` downloads each master row's prices from Tiingo, one request per label. A row is asked for under its own label unless the hand-checked table `reference/vendor_labels.csv` decides otherwise: the company is filed under another label, its label passed to a later company (asked for a label, Tiingo serves only its last holder), the file under the label is another company's, Tiingo lacks the company, or the file's prices need checking once saved. What the checks of the saved files found on 16 December 2026 is in `reports/check_labels.md`. The script saves each row's source to `data/processed/price_sources.csv`. Without `--go` it sends nothing and prints what it would ask for. With `--go` it asks first for the labels with the most days in the paper's window (2010 to 2013), one every 75 seconds, and stops when the free plan's limits are used: 50 requests an hour, 1,000 a day and, reportedly, 500 different tickers a month. Every request goes in the ledger `data/raw/tiingo/requests.csv`, which starts with the 27 requests sent on 13 and 14 December 2026, so a rerun carries on where the last one stopped and cannot overspend.

`scripts/build_prices.py` cleans the saved price files and stores them as nine tables in `data/processed/`, with the trading days as rows and the price files as columns: the adjusted open, high, low and close; the volume, adjusted for splits only; the dollar volume, the day's close times its shares traded, both as they were; the two adjustment factors; and the days each file's company was in the index. It rebuilds the adjustment from each file's dividends and splits, after the fixes in the hand-checked table `reference/price_fixes.csv`, and it stops if a screen of the events, on the days that the formulas and the forward returns reach, flags a day that the table does not decide. A file's open, high, low and close that only repeat the day before's close are left empty. It sends no requests. What the build found, last run on 21 December 2026, is in `reports/clean_prices.md`.

`scripts/build_universe.py` counts how many of each year's member-days, one company on one trading day in the index, have prices in the tables, and saves the chart `reports/coverage.png` and the list of members without prices, `reports/missing_names.csv`. It also saves the constant universe to `data/processed/constant_universe.csv`: the price files whose company was in the index on every trading day of the study, which Phase 3 uses to check for survivorship. It sends no requests. What the build of 17 December 2026 found is in `reports/coverage.md`.

## Formulas

`reference/alpha_tags.csv` tags each of the 101 formulas in Appendix A of the paper ([arXiv 1601.00991](https://arxiv.org/abs/1601.00991)) with the inputs it uses that free data lacks (vwap, the market cap and IndClass, an industry classification), whether it sets the volume against an average dollar volume, its delay, and the windows of the average dollar volume it uses. Its status says how the alpha is computed: exactly as the paper gives it (50 alphas), with stand-ins (50: the typical price, (high + low + close) / 3, for vwap; SIC codes from SEC EDGAR for IndClass; and in Alphas 7 and 21, which set the volume in shares against adv20, which the paper defines in dollars, the day's dollar volume, since in shares adv20 is the larger on almost every day and the comparison would almost always come out the same way), or not at all (Alpha 56, the only one that uses the market cap: average dollar volume, the obvious stand-in, measures trading rather than size). The paper's four delay-0 alphas, 42, 48, 53 and 54, trade at the next open like the rest. `alphas.read_alpha_tags` reads the table and checks it.

`inputs.load_inputs` loads the nine tables as one set, checking that they fit together, and adds the other inputs the formulas use: returns, the close-to-close return of the adjusted close; vwap, the typical price; adv{d}, the mean dollar volume of the last d days for each of the twelve windows the formulas use, which needs a dollar volume on at least three quarters of those days; and the universe, the days each file's company was in the index, which only rank and the other cross-sectional operators look at. The tables start two years before the study, so the look-backs have history on 4 January 2010, and on those warm-up days the universe is the members of 4 January 2010. The stored prices are adjusted to each file's last day, so they use dividends and splits that came later: Apple's adjusted close on 4 January 2010 is $6.40, against the $214.01 it traded at. `Inputs.as_of(day)` gives every price and volume as it stood on a day, which the formulas that compare price levels or volumes across stocks need.

`operators` holds the paper's thirteen time-series operators. Each looks down one file's column at its last d trading days, today included, so none of them can see a later day, and a non-integer d means floor(d) days, as the paper says; 196 of the 383 day counts in the formulas are non-integers. An operator uses the days in its window that have a value if they make up at least three quarters of it, the rule adv follows, and where it adds days up (`ts_sum`, `product` and `decay_linear`) a missing day counts as the average of the others, so that a gap leaves the scale alone. Requiring every day instead would leave 1.6% of member-days without a 250-day value, against 0.13% under this rule. Where the paper leaves a choice open, the module takes these: `ts_argmax` and `ts_argmin` count days ago, 0 for today, as WorldQuant's BRAIN platform does, so the public implementation that task 2.7 checks against, which counts from a window's first day, ranks the six alphas that use them in reverse; `ts_rank` runs from 0, when today's value is the window's lowest, to 1, its highest, since several formulas subtract it from 1 or set it against a cross-sectional rank; and `stddev` and `covariance` divide by n - 1. `stddev`, `covariance` and `correlation` work out each window's means first and the deviations from them second, and every sum over a window, `ts_sum` and those means included, is added up from that window's own days, so a day's value depends on its window alone, however much history comes before it. Running sums, which add the day entering a window and drop the one leaving it, are faster, but they carry the rounding of large values into later windows: the adv20 of FRCB, First Republic Bank's shares, fell from a peak of $2.1 billion to $516 by December 2025, and running sums put its 10-day correlation with the close on 12 December 2025 at -16.9, against the true -0.39. Even with the deviations summed window by window, running means gave 13 of the formulas a different value on some day when the history before it was cut. Over a window in which either series keeps one value, the correlation is 0, like the covariance and the standard deviation: a series that does not move does not move with another, while the correlation's own formula would divide 0 by 0. Taking it as missing instead would leave 16 alphas with a value on fewer than 95% of member-days, Alpha 96 on 2.2% of them. Correlations are rounded to 12 decimal places, so that two that are equal in exact arithmetic tie when a formula ranks them, instead of being ordered by their rounding errors. The formulas' sum(x, d) is `operators.ts_sum`, so that it leaves Python's sum alone.

The cross-sectional operators `rank`, `scale` and `indneutralize` compare the files on one day, and they take the universe as an argument that cannot be left out: they use only that day's members with a value, between 316 and 462 of them on a study day, and give every other file no value, so a company has no rank from before it joined the index. `rank` runs from 0, the day's lowest member, to 1, its highest, with tied members sharing their average rank, on the scale of `ts_rank`; the public implementation that task 2.7 checks against ranks down each file's column instead. `scale` divides each member's value by the day's sum of absolute values, and `indneutralize` subtracts the mean of the member's group, which task 2.8's SIC codes supply; a file without a group gets no value. The element-wise operators are `absolute`, the paper's abs, named so that it leaves Python's abs alone; `log`; `sign`; and `signedpower`, which keeps the sign of x, sign(x) times |x| to the power a. Every operator treats an infinity as a missing value and never returns one, so the log of 0, or 0 to a negative power, is missing. This matters because the day's lowest member has a rank of exactly 0, which six formulas take the log of, divide by or raise to a power that can be negative. Ranking from 1/n to 1 instead, as pandas' percentile rank does, would avoid the 0, but where a formula divides by a rank it would give that member a score up to about 400 times a typical one.

The formulas themselves are not in this repository, since, as the paper's Appendix B says, WorldQuant keeps the copyright in them. `formulas.read_formulas` reads them from the text of a local copy of the paper instead: save the PDF from arXiv as `data/paper/1601.00991.pdf`, which git ignores, and run `scripts/extract_formulas.py`. The script runs pdftotext, which comes with Git for Windows and, on macOS, with Poppler (`brew install poppler`), saves the text beside the PDF, and checks each formula against its fingerprint in `reference/formula_hashes.csv`, the first 16 hex digits of the SHA-256 of its tokens, so that spacing does not change it but a minus sign lost in extraction does. `formulas.parse` turns a formula into a tree, checking each operator, input and window. Two of the paper's conventions need a reading: min(x, d) and max(x, d) with a number of days are ts_min and ts_max, and with two series the smaller and the larger at each point; and ^ binds tighter than a minus sign, so -x^2 is -(x^2), while in none of the 101 formulas does it matter whether it binds tighter or looser than + and -. The tests of the notation use formulas made up for them, and the tests of the paper's own formulas run only where its text has been extracted.

`alphas.evaluate` computes a formula's tree on a set of inputs. Arithmetic that gives anything other than a finite number, such as a division by 0, gives a missing value; a comparison gives 1 or 0, which `||` and `&&` combine; `c ? x : y` takes x or y at each point; and each of them is missing where one of its sides is. Alphas 7 and 21 are read with the dollar volume where they set the volume against adv20. `alphas.compute_alphas` computes each alpha on each day from `Inputs.as_of(day)`, cut to the days its formula reads, so no value sees a later day, and the price levels and volumes are those of the day rather than ones adjusted for later dividends and splits. `scripts/build_alphas.py` builds 100 alphas, all but Alpha 56, and saves one table per alpha in `data/processed/alphas/`, with the 4,181 study days as rows, the price files as columns and values only on member-days. The 18 that use IndClass need the industry labels of `scripts/build_industry.py` (see Industry labels below); without them it builds the other 82. It takes about 45 minutes and sends no requests. What the build of 22 December 2026 found, including how many alphas the prices as they stood change, is in `reports/alphas.md`.

## Cross-check

Task 2.7 sets the alphas against a public implementation of the paper, `101Alpha_code_1.py` in [yli188/WorldQuant_alpha101_code](https://github.com/yli188/WorldQuant_alpha101_code), which computes 82 of them with pandas, one stock at a time. That repository has no license, so this one neither holds nor runs its code: you download the file, read it, and run it yourself. Only the 18 alphas without rank, scale or indneutralize are compared, since that code ranks and scales each stock's values against the stock's own history, later days included, rather than across the stocks of a day. `scripts/write_crosscheck_sample.py` draws 50 files from the 241 in the constant universe with every price and volume from 2008 to 2013, and writes their stored adjusted prices to `data/crosscheck/sample/`, one CSV per file, in the column names of China's Wind database, which that code reads. Then, from this folder, download the file at the repository's one commit and run it:

```powershell
New-Item -ItemType Directory -Force data\crosscheck\code
Invoke-WebRequest -UseBasicParsing "https://raw.githubusercontent.com/yli188/WorldQuant_alpha101_code/3bb9918dd7b62039f41a585a9e37bfd67ce3719f/101Alpha_code_1.py" -OutFile data\crosscheck\code\101Alpha_code_1.py
.venv\Scripts\python -I scripts\run_yli188.py
```

```bash
mkdir -p data/crosscheck/code
curl -o data/crosscheck/code/101Alpha_code_1.py "https://raw.githubusercontent.com/yli188/WorldQuant_alpha101_code/3bb9918dd7b62039f41a585a9e37bfd67ce3719f/101Alpha_code_1.py"
.venv/bin/python -I scripts/run_yli188.py
```

`run_yli188.py` imports the file without putting its folder on Python's path, computes the 18 alphas on each sample file, recording any that fail, and saves their values in `data/crosscheck/theirs/`. `scripts/compare_crosscheck.py` then computes the same alphas with this project's code in four stages: as written; with that code's conventions, ts_rank from 1 to d, windows rounded to the nearest day and adv in shares; with the changes it makes to five of the formulas; and with pandas' running sums. Each mismatch is put down to the stage that removes it, in `reports/crosscheck.md`. In the owner's run of 21 December 2026, 17 of the 18 alphas agree with theirs on every point after the last stage, 13 of them exactly and the other 4 to within 2 × 10^-15 of their size, and their code cannot compute Alpha 23 under pandas 3. None of the 18 uses ts_argmax, ts_argmin, decay_linear, product or covariance, so the check leaves those untested.

## Industry labels

Eighteen formulas neutralize against IndClass, an industry classification that the paper leaves open, naming SIC among its examples. Here it is the SIC code that SEC, the U.S. Securities and Exchange Commission, gives each company in its records: a code's first 2 digits are the sector, its first 3 the industry and all 4 the subindustry. SEC publishes every filer's record each night in one file, `submissions.zip` (about 1.5 GB), and refuses scripts that do not give a name and an email, so `scripts/download_edgar.py` reads them from `SEC_USER_AGENT` in `.env` (see `.env.example`). It sends one request, and only with `--go`, and saves the zip to `data/raw/edgar/`. `scripts/build_industry.py` then finds each price file's record and saves its code to `data/processed/industry.csv`, which `scripts/build_alphas.py` reads:

```powershell
notepad .env                             # add: SEC_USER_AGENT=Your Name you@example.com
.venv\Scripts\python scripts\download_edgar.py --go
.venv\Scripts\python scripts\build_industry.py
```

```bash
open -e .env                             # add: SEC_USER_AGENT=Your Name you@example.com
.venv/bin/python scripts/download_edgar.py --go
.venv/bin/python scripts/build_industry.py
```

A file's record is the one that lists its label, if the label still trades and Wikipedia's list of today's members gives the same record or the record's names are like the company's; failing that, the record that Wikipedia's list gives; failing that, the one record that went by one of the company's names while it was in the index and filed reports then. The hand-checked table `reference/edgar_ciks.csv` comes first: it decides the 31 files those ways leave in doubt, among them labels that passed to another company and files that hold an earlier company's prices, and leaves 3 without a code, two banks that reported to the FDIC rather than SEC and Altaba, which became a fund. SEC keeps one code per company, today's or its last, so a file has one label for the whole study. The build reads the zip in about half a minute and sends no requests. What the build of 21 December 2026 found, including a check against the GICS sectors on Wikipedia's list, is in `reports/industry.md`. With about 500 members, many four-digit codes hold one company, so on 22.6% of member-days a member is alone in its subindustry, and the alphas that neutralize by subindustry give it 0 there.

## Forward returns

Phase 3 sets each alpha against the return a trade on it earns. An alpha computed after day t's close is traded at the next open, so it earns fwd(t) = open(t+2) / open(t+1) - 1, from day t+1's open to day t+2's; the paper's four delay-0 alphas follow the same rule. `evaluate.forward_returns` computes it from the adjusted opens, so a dividend counts and a split does not, and keeps it on the days the company was in the index on day t, whether or not it is still there on day t+1. `evaluate.missing_forward_returns` says why a member-day has none: the tables end, the file ends, or an open is missing. `scripts/check_returns.py` computes the returns in a few seconds, checks that they start after day t's close, and writes `reports/forward_returns.md`, so no table of them is stored. Since the forward returns of a company's last two days in the index reach the opens of the next two days, the price screen of `scripts/build_prices.py` looks at those days too.

## Daily IC

`evaluate.daily_ic` sets an alpha against the forward returns. Each study day, it ranks the members that have both an alpha value and a forward return twice, once by each, and takes the correlation of the two rankings: Spearman's rank correlation, the alpha's IC that day, from −1 to +1, with tied values sharing their average rank. Ranks are used rather than the values, so that one stock's extreme return counts for no more than any other stock's. A day needs at least 100 such stocks (`evaluate.MIN_STOCKS`), since below that, chance alone moves a day's IC about as much as the daily ICs' whole spread; in the build of 22 December 2026 only Alpha 84, which loses most of its values after sharp falls, had such days. Each alpha keeps the sign the paper gives it. `evaluate.window_means` averages each alpha's daily ICs in each of the three windows. `scripts/build_ic.py` computes the daily ICs of the 100 alphas in about a minute, saves them to `data/processed/ic.parquet`, with the number of stocks behind each in `data/processed/ic_stocks.parquet`, and writes `reports/ic.md`. The report also sets the four delay-0 alphas against the paper's own timing, the return from day t's close to day t+1's (`evaluate.same_close_returns`), and checks that ties decided by rounding leave the means alone.

## Significance

`evaluate.window_tests` tests each alpha's mean IC in each window against zero. It regresses the window's daily ICs on a constant, whose estimate is their mean, with Newey and West's standard error (statsmodels' `cov_type="HAC"`), which allows for streaks: a persistent signal holds much the same positions for days, so its good and bad days cluster, and a plain standard error would make its t-statistic too large. The number of days apart whose ICs it links, the lags, follows Newey and West's rule of thumb (`evaluate.newey_west_lags`): 6, 5 and 8 in the three windows. `scripts/check_significance.py` computes the tests and writes `reports/significance.md`, so no table of them is stored. A t-statistic grows with the square root of the days, so the windows' counts of alphas with t > 3 cannot be compared as they stand: 2016-26 has 2.65 times the days of 2010-13.

## Decay regression

`evaluate.decay_regression` fits IC_t = a + b OOS_t + c POST_t + e_t to each alpha's daily ICs, with OOS = 1 in 2014-15 and POST = 1 in 2016-26, so that a is the 2010-13 mean IC and b and c are the changes from it to the later windows' means. It also gives c − b, the change from 2014-15 to 2016-26: 2014-15 is already out of sample, so c − b separates the effect of publication from the fall that any alpha picked for its 2010-13 results would show afterwards, as McLean and Pontiff do. Its standard errors are Newey and West's, with 9 lags by their rule of thumb. `evaluate.pooled_decay` fits the regression to all the alphas at once, each with its own a (alpha fixed effects), so that b and c are the average alpha's changes. Its standard errors are Driscoll and Kraay's: Newey and West's, applied to each day's sum across the alphas. On a given day the alphas' ICs rise and fall together, so treating every alpha-day as independent would overstate the t-statistics several times over. `scripts/check_decay.py` fits both in a few seconds and writes `reports/decay.md`, so no table of the regressions is stored.

## Multiple testing

With 100 alphas tested in each window, a few clear any bar by luck. `evaluate.luck_t` measures how many. In each window it takes each alpha's mean out of its daily ICs, so that no alpha has any true IC, and redraws the window's days in blocks of 20, each day keeping all the alphas' ICs together, since on a given day they rise and fall together. Each of 2,000 such histories gets the same Newey-West t-statistics (`evaluate.newey_west_t` computes them for all the alphas at once), and luck's counts of alphas that clear t > 3, Harvey, Liu and Zhu's hurdle, are set against the real ones. `evaluate.multiple_testing` adds Benjamini and Hochberg's correction, which keeps the expected share of false finds among the alphas it accepts at 5%, with Benjamini and Yekutieli's and Holm's beside it. `scripts/check_significance.py` writes both into `reports/significance.md` in about half a minute, and `scripts/check_decay.py` applies Benjamini and Hochberg's correction to the decay regression's changes in `reports/decay.md`.

## Portfolios and costs

An IC says how well an alpha orders the next day's returns, not whether following it would pay for the trades. `evaluate.rank_weights` turns each alpha into a daily portfolio: a stock's weight is its rank's distance from the middle rank, scaled so that the absolute weights add up to 1, half of them long and half short. In the paper's operators, that is scale(rank(alpha) − ½). `evaluate.portfolio_returns` buys day t's book at day t+1's open and holds it to day t+2's, and measures the fraction of it that the day's trades buy and sell, Σ|w(t) − w(t−1)|. A stock without a forward return keeps its weight and earns 0, since day t's close cannot know that its shares are about to stop trading. `evaluate.window_costs` takes trading costs of 0, 2, 5 and 10 basis points on each dollar traded from each window's mean return, and gives the break-even cost, which leaves nothing: the mean gross return over the mean traded fraction. `scripts/build_portfolios.py` does this for the 100 alphas in about a minute, saves the daily returns and traded fractions to `data/processed/portfolio_gross.parquet` and `data/processed/portfolio_traded.parquet`, and writes `reports/portfolios.md`. In the build of 30 December 2026, the median alpha traded 0.70 of its book a day and broke even at about 0.5, −0.1 and 1.0 basis points in the three windows, and no alpha's 95% interval reached 10.

## Survivorship check

The index's members change, and about a tenth of 2010-13's have no prices, so an IC can move because other companies are measured, not because the alpha decayed. `scripts/check_survivorship.py` measures the alphas again on the constant universe alone, the 271 companies in the index on every study day, with the alphas' values and every rule unchanged. The two universes have the same days, so the script measures their difference directly: `evaluate.decay_regression` and `evaluate.pooled_decay` take the gap, each day's IC on the constant universe less the full universe's. With fewer stocks an IC is noisier, whichever companies they are, so `universe.random_picks` draws 400 random picks of 271 members, and `evaluate.picks_ic` measures each alpha on all of them at once, to show what as few stocks give. The script takes about a minute and saves the constant universe's daily ICs, gross returns and traded fractions to `data/processed/ic_constant.parquet`, `data/processed/portfolio_gross_constant.parquet` and `data/processed/portfolio_traded_constant.parquet`. It writes `reports/survivorship.md`, whose first table sets both universes side by side in each window.

In the run of 30 December 2026 the two agreed: 6, 1 and 24 alphas had t > 3 on the constant universe, against 5, 3 and 26 on the full one, and the average alpha's change from 2010-13 to 2016-26 differed by only −0.0003 (t −0.51). Eight alphas' ICs fell with a t below −2 on the full universe, and six of them did on the constant one too. The ranks inside the formulas are still taken over all the members. In a one-off check the same day, recomputing every tenth day's alphas with ranks over the 271 companies alone moved no window's average IC by more than 0.0002.
