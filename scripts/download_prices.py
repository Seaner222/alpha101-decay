r"""Phase 1, task 1.4: download every master row's prices from Tiingo.

Run from the project root, once scripts/check_coverage.py has saved Tiingo's list:
    Windows:  .venv\Scripts\python scripts\download_prices.py [--go] [--most N]
    macOS:    .venv/bin/python scripts/download_prices.py [--go] [--most N]

Without --go it sends nothing. It decides which label to ask Tiingo for, row by row of
the master list: the row's own label, or the one the hand-checked table
reference/vendor_labels.csv gives, which also names the rows Tiingo cannot serve. It
saves that to data/processed/price_sources.csv, and prints the request list, the room
the ledger leaves in the free plan's limits, and the labels it would ask for next.

With --go it asks for them: one request per label, one every 75 seconds, the labels with
the most days in the paper's window (2010 to 2013) first. It stops when every label is
saved, when the day's 1,000 requests are used, at the first refusal, or after --most N
requests; once the month's 500 tickers are used, the labels left wait for next month.
Every request goes in the ledger, data/raw/tiingo/requests.csv, so a rerun carries on
where the last one stopped.
"""

from __future__ import annotations

import argparse
import sys

import pandas as pd

from alpha101.config import PROJECT_ROOT, MissingAPIKeyError, ensure_data_dirs, get_tiingo_key
from alpha101.data import (
    MEMBERSHIP_PARQUET,
    PRICE_SOURCES_CSV,
    SOURCE_KINDS,
    price_sources,
    read_ticker_master,
    read_tiingo_tickers,
    read_vendor_labels,
    request_list,
)
from alpha101.download import (
    LEDGER_CSV,
    OUTCOMES,
    PAUSE,
    download_prices,
    now_utc,
    read_ledger,
    room,
    to_ask,
)


def relative(path) -> str:
    return path.relative_to(PROJECT_ROOT).as_posix()


def report(sources: pd.DataFrame, plan: pd.DataFrame, ledger: pd.DataFrame) -> list[str]:
    """Print what a run would do; return the labels still to ask for, in order."""
    print(f"The master list's {len(sources)} rows that need prices, by where they come from:")
    counts = sources["kind"].value_counts()
    for kind, meaning in SOURCE_KINDS.items():
        print(f"  {counts.get(kind, 0):4d}  {kind}: {meaning}")
    print(f"Saved to {relative(PRICE_SOURCES_CSV)}")

    todo = to_ask(plan["vendor"], ledger)
    waiting = plan[plan["vendor"].isin(todo)]
    print(
        f"\n{len(plan)} labels to ask for: {len(plan) - len(todo)} done"
        f" (saved, or unknown to Tiingo), {len(todo)} still to ask,"
        f" {int((waiting['window_days'] > 0).sum())} of them with prices in 2010-13."
    )
    checks = plan.loc[plan["check"], "vendor"].tolist()
    print(f"Labels whose prices need checking once saved: {', '.join(checks)}")

    now = now_utc()
    left = room(ledger, now)
    print(
        f"\nRoom at {now:%Y-%m-%d %H:%M} UTC, from the ledger {relative(LEDGER_CSV)}:"
        f" {left.hour} requests this hour, {left.day} today,"
        f" {left.tickers} new tickers this month."
    )
    if len(waiting):
        print("Next to ask:")
    for row in waiting.head(10).itertuples():
        print(f"  {row.vendor:8s} {row.window_days:5d} days in 2010-13, {row.days:5d} in all")
    return todo


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description="Download prices from Tiingo (task 1.4).")
    parser.add_argument("--go", action="store_true", help="send the requests")
    parser.add_argument("--most", type=int, help="send at most this many requests")
    args = parser.parse_args(argv)

    master = read_ticker_master()
    try:
        files = read_tiingo_tickers()
    except FileNotFoundError:
        print("Tiingo's list is not saved yet: run scripts/check_coverage.py first.")
        return 1
    sources = price_sources(master, files, read_vendor_labels())
    ensure_data_dirs()
    sources.to_csv(PRICE_SOURCES_CSV, index=False, date_format="%Y-%m-%d", lineterminator="\n")
    plan = request_list(sources, pd.read_parquet(MEMBERSHIP_PARQUET).index)
    todo = report(sources, plan, read_ledger())
    if not args.go:
        print("\nNothing sent. Rerun with --go to ask for them.")
        return 0
    if not todo:
        print("\nNothing left to ask for.")
        return 0
    try:
        key = get_tiingo_key()
    except MissingAPIKeyError as err:
        print(f"\nNo key, so no requests: {err}")
        return 1

    print(f"\nAsking, one request every {PAUSE:.0f} seconds. Ctrl+C stops; a rerun carries on.",
          flush=True)
    try:
        result = download_prices(
            plan["vendor"], key, most=args.most, say=lambda line: print(line, flush=True)
        )
    except KeyboardInterrupt:
        print("\nStopped by hand. A rerun carries on from here.")
        return 1
    counts = ", ".join(f"{result[name]} {name}" for name in OUTCOMES if result[name])
    print(f"\nDone: {counts or 'nothing sent'}.")
    if result["stopped"]:
        print(f"Stopped early: {result['stopped']}")
    return 1 if result["refused"] or result["not prices"] else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
