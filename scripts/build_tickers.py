r"""Phase 1, task 1.2: the ticker master list.

Run from the project root, after scripts/build_membership.py:
    Windows:  .venv\Scripts\python scripts\build_tickers.py
    macOS:    .venv/bin/python scripts/build_tickers.py

A spell is one unbroken run of membership. The script reads data/processed/membership.parquet
and prints how many tickers have one spell, two, and so on, and lists the tickers with
more than one: each is a company that left the index and came back, or a ticker that
passed to another company.

It then checks every spell against two Wikipedia pages, pinned to revisions and saved
once to data/raw/ (about 1.1 MB and 0.5 MB): the table of index changes, and the list of
today's members. It prints the spells that do not fit, and the Wikipedia rows that match
no spell, for a person to check.

Last, it joins the spells with the hand-checked change table, reference/ticker_changes.csv,
which says what each flagged spell means, and saves the master list to
data/processed/ticker_master.csv: one row per run of days on which one company holds one
label, with the symbol to download its prices under.
"""

from __future__ import annotations

import sys

import pandas as pd

from alpha101.config import PROJECT_ROOT, ensure_data_dirs
from alpha101.data import (
    MEMBERSHIP_PARQUET,
    TICKER_CHANGES_CSV,
    TICKER_MASTER_CSV,
    WIKIPEDIA_PAGES,
    download_wikipedia,
    master_list,
    membership_spells,
    read_ticker_changes,
    read_wikipedia_changes,
    read_wikipedia_list,
    spell_evidence,
    unmatched_changes,
)


def day(value) -> str:
    return "" if pd.isna(value) else f"{value:%Y-%m-%d}"


def main() -> int:
    if not MEMBERSHIP_PARQUET.exists():
        print("No membership table yet: run scripts/build_membership.py first.")
        return 1
    table = pd.read_parquet(MEMBERSHIP_PARQUET)
    spells = membership_spells(table)
    per_ticker = spells.groupby("ticker").size()
    print(f"{len(per_ticker):,} tickers, {len(spells):,} spells")
    print("\nTickers by number of spells:")
    print(per_ticker.value_counts().sort_index().rename_axis("spells").to_string())

    repeated = spells[spells["ticker"].isin(per_ticker.index[per_ticker > 1])]
    print("\nTickers with more than one spell:")
    print(repeated.to_string(index=False))

    changes = read_wikipedia_changes(download_wikipedia("changes"))
    members = read_wikipedia_list(download_wikipedia("list"))
    evidence = spell_evidence(spells, table.index, changes, members)
    flagged = evidence[evidence["check"] != ""]
    revisions = ", ".join(f"{page} page revision {rev}" for page, (_, rev) in WIKIPEDIA_PAGES.items())
    print(f"\nChecked against Wikipedia ({revisions}):")
    print(f"{len(evidence) - len(flagged)} spells fit, and {len(flagged)} have something to check.")
    for spell in flagged.itertuples():
        joined = f"{spell.list_name} {day(spell.list_added)}".strip()
        names = " / ".join(n for n in (spell.start_name, spell.end_name, joined) if n)
        print(
            f"  {spell.ticker}#{spell.spell} {day(spell.first_day)}..{day(spell.last_day)}"
            f" [{names}]: {spell.check}"
        )

    unmatched = unmatched_changes(changes, evidence, table.index)
    print(f"\nWikipedia rows inside the study that match no spell's start or end: {len(unmatched)}")
    for row in unmatched.itertuples():
        added = f"+{row.added} ({row.added_name})" if row.added else ""
        removed = f"-{row.removed} ({row.removed_name})" if row.removed else ""
        print(f"  {day(row.date)} {added} {removed} [no match: {row.unmatched}]")

    ticker_changes = read_ticker_changes()
    master = master_list(evidence, ticker_changes, table.index)
    ensure_data_dirs()
    master.to_csv(TICKER_MASTER_CSV, index=False, date_format="%Y-%m-%d", lineterminator="\n")
    print(
        f"\nMaster list: {len(master)} rows, from the spells and the {len(ticker_changes)} rows"
        f" of {TICKER_CHANGES_CSV.relative_to(PROJECT_ROOT).as_posix()}"
    )
    print(f"Saved to {TICKER_MASTER_CSV.relative_to(PROJECT_ROOT).as_posix()}")
    print("\nRows by kind (empty: the spell needs no change):")
    print(master["kind"].value_counts().rename_axis("kind").to_string())

    priced = master[master["symbol"] != ""]
    print(
        f"\n{priced['symbol'].nunique()} symbols to download, for {spells['ticker'].nunique()}"
        " labels in the file and the members it leaves out"
    )
    shared = master[master["shared_symbol"]]
    print(f"Symbols that stand for more than one company ({shared['symbol'].nunique()}):")
    for symbol, rows in shared.groupby("symbol"):
        holders = "; ".join(
            f"{r.company} ({r.ticker} {day(r.first_day)}..{day(r.last_day)})" for r in rows.itertuples()
        )
        print(f"  {symbol}: {holders}")

    # Members a day, before and after the change table: it drops the duplicate copies
    # and adds the members the file leaves out.
    counted = table.sum(axis=1)
    corrected = counted.copy()
    for row in master[master["kind"].isin(["duplicate", "missing"])].itertuples():
        corrected.loc[row.first_day : row.last_day] += -1 if row.kind == "duplicate" else 1
    years = counted.index.year

    def low_high(series: pd.Series) -> pd.Series:
        by_year = series.groupby(years)
        return by_year.min().astype(str) + "-" + by_year.max().astype(str)

    span = pd.DataFrame({"file": low_high(counted), "corrected": low_high(corrected)})
    print("\nMembers a day (lowest-highest), in the file and after the change table:")
    print(span.rename_axis("year").to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
