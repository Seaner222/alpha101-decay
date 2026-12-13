r"""Phase 1, task 1.2: list every ticker's spells of membership and check them against Wikipedia.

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
"""

from __future__ import annotations

import sys

import pandas as pd

from alpha101.data import (
    MEMBERSHIP_PARQUET,
    WIKIPEDIA_PAGES,
    download_wikipedia,
    membership_spells,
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
    return 0


if __name__ == "__main__":
    sys.exit(main())
