r"""Phase 1, task 1.1: build the point-in-time S&P 500 membership table.

Run from the project root:
    Windows:  .venv\Scripts\python scripts\build_membership.py
    macOS:    .venv/bin/python scripts/build_membership.py

Downloads the membership file once (about 5.5 MB) to data/raw/, saves the dates x
tickers table to data/processed/membership.parquet and prints a summary.
"""

from __future__ import annotations

import sys

from alpha101.config import PROJECT_ROOT
from alpha101.data import MEMBERSHIP_PARQUET, build_membership


def main() -> int:
    table = build_membership()
    size = table.sum(axis=1)
    print(f"Saved {MEMBERSHIP_PARQUET.relative_to(PROJECT_ROOT).as_posix()}")
    print(
        f"{len(table):,} weekdays from {table.index[0]:%d %b %Y} to {table.index[-1]:%d %b %Y}; "
        f"{table.shape[1]:,} stocks were members at some point"
    )
    print("\nMembers per day, by year:")
    print(size.groupby(size.index.year).agg(["min", "median", "max"]).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
