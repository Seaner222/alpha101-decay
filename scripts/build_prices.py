r"""Phase 1, task 1.5: clean the saved price files and store them as tables.

Run from the project root, once scripts/download_prices.py has saved price files:
    Windows:  .venv\Scripts\python scripts\build_prices.py
    macOS:    .venv/bin/python scripts/build_prices.py

Sends no requests. It decides each master row's source as the download does, from the
master list, Tiingo's list and reference/vendor_labels.csv, saves them again to
data/processed/price_sources.csv, and reads the saved file of every row whose prices can
be used. It screens the files' events on the days that matter
and stops, listing them, if the screen flags a day that reference/price_fixes.csv does not
decide. Otherwise it applies the fixes, rebuilds the adjustment and saves nine tables to
data/processed/, with the trading days as rows and the files as columns:
    open, high, low, close   adjusted prices
    volume                   shares traded, adjusted for splits
    dollar_volume            the close x the shares traded, both as they were that day
    price_factor             adjusted price = price x factor
    volume_factor            adjusted volume = volume x factor
    member                   True on the days the file's company was in the index
Then it prints what it found: the calendar, where Tiingo breaks its own rule, the fixes,
the empty cells and how many member-days have prices.
"""

from __future__ import annotations

import sys

import pandas as pd

from alpha101.clean import (
    EVENT_FIXES,
    FIELDS,
    MEMBER,
    PRICE_FILE_COLUMNS,
    PRICE_FIXES_CSV,
    PRICED_KINDS,
    SCREEN_RULES,
    clean_file,
    fixed_events,
    member_table,
    read_price_fixes,
    rule_misses,
    screen_events,
    table_path,
    trading_days,
    wide_tables,
)
from alpha101.config import PAPER_END, PROJECT_ROOT, STUDY_END, STUDY_START, ensure_data_dirs
from alpha101.data import (
    PRICE_SOURCES_CSV,
    price_sources,
    read_ticker_master,
    read_tiingo_prices,
    read_tiingo_tickers,
    read_vendor_labels,
)
from alpha101.download import read_ledger, to_ask


def relative(path) -> str:
    return path.relative_to(PROJECT_ROOT).as_posix()


def read_files(priced: pd.DataFrame) -> tuple[dict[str, pd.DataFrame], list[str], list[str]]:
    """Read each saved file that a priced row asks for; also list the labels not saved
    yet and the files saved with no rows."""
    files, waiting, empty = {}, [], []
    for label in sorted(priced["vendor"].unique()):
        frame = read_tiingo_prices(label)
        if frame is None:
            waiting.append(label)
        elif frame.empty:
            empty.append(label)
        elif list(frame.columns) != PRICE_FILE_COLUMNS:
            raise ValueError(f"{label}'s file has unexpected columns: {list(frame.columns)}")
        else:
            files[label] = frame
    return files, waiting, empty


def member_days(mask: pd.DataFrame, first: str, last: str) -> int:
    return int(mask.loc[first:last].to_numpy().sum())


def main() -> int:
    master = read_ticker_master()
    try:
        listed = read_tiingo_tickers()
    except FileNotFoundError:
        print("Tiingo's list is not saved yet: run scripts/check_coverage.py first.")
        return 1
    sources = price_sources(master, listed, read_vendor_labels())
    priced = sources[sources["kind"].isin(PRICED_KINDS)]
    ensure_data_dirs()
    sources.to_csv(PRICE_SOURCES_CSV, index=False, date_format="%Y-%m-%d", lineterminator="\n")
    files, unsaved, empty = read_files(priced)
    waiting = to_ask(unsaved, read_ledger())
    no_prices = [label for label in unsaved if label not in waiting]
    used = priced[priced["vendor"].isin(files)]
    print(f"The master list's {len(sources)} rows, whose sources are saved to"
          f" {relative(PRICE_SOURCES_CSV)}:")
    print(f"  {len(used):4d}  have a saved file with prices: {len(files)} files")
    print(f"  {int(priced['vendor'].isin(waiting).sum()):4d}  ask for {len(waiting)} labels"
          " not saved yet")
    print(f"  {int(priced['vendor'].isin(no_prices).sum()):4d}  ask for a label Tiingo has"
          f" no prices for: {', '.join(no_prices) or 'none'}")
    print(f"  {int(priced['vendor'].isin(empty).sum()):4d}  ask for a file saved with no rows:"
          f" {', '.join(empty) or 'none'}")
    rest = sources[~sources["kind"].isin(PRICED_KINDS)]["kind"].value_counts()
    for kind, count in rest.items():
        print(f"  {count:4d}  {kind}")

    dates = trading_days(files)
    weekdays = pd.bdate_range(dates[0], dates[-1])
    print(f"\nTrading calendar: {len(dates):,} days from {dates[0]:%d %b %Y} to {dates[-1]:%d %b %Y};"
          f" {len(weekdays) - len(dates)} weekdays closed")

    misses = [rule_misses(frame).assign(file=label) for label, frame in files.items()]
    misses = [m for m in misses if len(m)]
    print(f"\nDays on which Tiingo's adjustment breaks its own rule: {sum(map(len, misses))}"
          " (the rebuilt factor follows the rule)")
    for row in (pd.concat(misses).itertuples() if misses else []):
        print(f"  {row.file:6s} {row.date:%Y-%m-%d}  dividend {row.dividend:g}, split {row.split:g}:"
              f" Tiingo's step {row.tiingo_step:.6f}, the rule's {row.rule_step:.6f}")

    flagged = pd.concat(
        [screen_events(label, frame, used[used["vendor"] == label], dates)
         for label, frame in files.items()],
        ignore_index=True,
    )
    fixes = read_price_fixes()
    decided = set(zip(fixes["file"], fixes["date"]))
    undecided = flagged[[key not in decided for key in zip(flagged["file"], flagged["date"])]]
    print(f"\nThe screen flags {len(flagged)} days in {flagged['file'].nunique()} files"
          f" ({', '.join(f'{n} {w}' for w, n in flagged['where'].value_counts().items())}):")
    for rule, meaning in SCREEN_RULES.items():
        count = int(flagged["rules"].str.contains(rule).sum())
        print(f"  {count:4d}  {rule}: {meaning}")
    if len(undecided):
        print(f"\n{len(undecided)} flagged days have no decision in {relative(PRICE_FIXES_CSV)}:")
        print(undecided.to_string(index=False))
        print("\nDecide each one in the table, then run this again. No tables saved.")
        return 1
    strays = sorted(set(fixes["file"]) - set(files))
    if strays:
        print(f"\n{relative(PRICE_FIXES_CSV)} names files the tables do not use: {strays}")
        return 1

    cleaned, problems = {}, []
    for label, frame in files.items():
        try:
            events, blank = fixed_events(frame, fixes[fixes["file"] == label])
        except ValueError as err:
            problems.append(str(err).split("\n", 1)[1])
            continue
        cleaned[label] = clean_file(frame, events, blank)
    if problems:
        print("\nThe fix table does not fit the files:\n" + "\n".join(problems))
        return 1
    flagged_keys = set(zip(flagged["file"], flagged["date"]))
    extra = fixes[[key not in flagged_keys for key in zip(fixes["file"], fixes["date"])]]
    print(f"\nAll decided: {relative(PRICE_FIXES_CSV)} has {len(fixes)} rows in"
          f" {fixes['file'].nunique()} files, {len(extra)} of them for days the screen does not flag:")
    counts = fixes["fix"].value_counts()
    for fix in (*EVENT_FIXES, "blank"):
        print(f"  {counts.get(fix, 0):4d}  {fix}")

    tables = wide_tables(cleaned, dates)
    member = member_table(sources, dates, list(cleaned))
    frozen = pd.DataFrame({k: c["frozen"].reindex(dates, fill_value=False) for k, c in cleaned.items()})
    emptied = pd.DataFrame({k: c["empty"].reindex(dates, fill_value=False) for k, c in cleaned.items()})
    has_row = tables["price_factor"].notna()
    priced_cells = member & tables["close"].notna()
    print("\nMember-days in the tables, and how many have prices:")
    print(f"  {'':22s} {'2010-13':>10s} {'2010-26':>10s}")
    window, whole = (STUDY_START, PAPER_END), (STUDY_START, STUDY_END)
    lines = [
        ("member-days", member),
        ("with prices", priced_cells),
        ("frozen: left empty", member & frozen),
        ("blanked by a fix", member & emptied & ~frozen),
        ("no row in the file", member & ~has_row),
    ]
    for name, mask in lines:
        print(f"  {name:22s} {member_days(mask, *window):10,d} {member_days(mask, *whole):10,d}")
    print(f"  frozen days in all, on any day: {int(frozen.to_numpy().sum()):,}")

    for field in FIELDS:
        tables[field].to_parquet(table_path(field))
    member.to_parquet(table_path(MEMBER))
    shape = tables["close"].shape
    print(f"\nSaved {len(FIELDS) + 1} tables of {shape[0]:,} days x {shape[1]} files to"
          f" {relative(table_path(MEMBER).parent)}/: {', '.join(FIELDS + [MEMBER])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
