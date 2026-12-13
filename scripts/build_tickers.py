r"""Phase 1, task 1.2: list every ticker's spells of membership.

Run from the project root, after scripts/build_membership.py:
    Windows:  .venv\Scripts\python scripts\build_tickers.py
    macOS:    .venv/bin/python scripts/build_tickers.py

A spell is one unbroken run of membership. Reads data/processed/membership.parquet,
prints how many tickers have one spell, two, and so on, and lists the tickers with
more than one. Each of those is a company that left the index and came back, or a
ticker that passed to another company.
"""

from __future__ import annotations

import sys

import pandas as pd

from alpha101.data import MEMBERSHIP_PARQUET, membership_spells


def main() -> int:
    if not MEMBERSHIP_PARQUET.exists():
        print("No membership table yet: run scripts/build_membership.py first.")
        return 1
    spells = membership_spells(pd.read_parquet(MEMBERSHIP_PARQUET))
    per_ticker = spells.groupby("ticker").size()
    print(f"{len(per_ticker):,} tickers, {len(spells):,} spells")
    print("\nTickers by number of spells:")
    print(per_ticker.value_counts().sort_index().rename_axis("spells").to_string())

    repeated = spells[spells["ticker"].isin(per_ticker.index[per_ticker > 1])]
    print("\nTickers with more than one spell:")
    print(repeated.to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
