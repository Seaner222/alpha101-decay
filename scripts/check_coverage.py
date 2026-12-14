r"""Phase 1, task 1.3: does Tiingo carry the companies that left the index?

Run from the project root, after scripts/build_tickers.py:
    Windows:  .venv\Scripts\python scripts\check_coverage.py [--ask]
    macOS:    .venv/bin/python scripts/check_coverage.py [--ask]

Part 1 needs no key and none of the free plan's requests. It saves Tiingo's list of
supported tickers once to data/raw/tiingo/ (about 0.8 MB), checks every row of the
master list against it, prints the rows that do not fit, and saves
data/processed/vendor_coverage.csv.

Part 2 is the plan's own test: twelve companies that left the index, asked about one
by one. With --ask it sends the requests for names not yet saved: one for each name's
description and, if the description lists days of prices, one for its prices, so at most
24, half the hourly limit. Each reply is saved in data/raw/tiingo/ and never asked for
again. Without --ask it reports on the replies already saved. reports/vendor_coverage.md
records what came back on 14 December 2026.
"""

from __future__ import annotations

import sys
import time

import pandas as pd
import requests

from alpha101.config import PROJECT_ROOT, MissingAPIKeyError, ensure_data_dirs, get_tiingo_key
from alpha101.data import (
    COVERAGE_VERDICTS,
    VENDOR_COVERAGE_CSV,
    TiingoRefusal,
    download_tiingo_meta,
    frozen_days,
    download_tiingo_prices,
    download_tiingo_tickers,
    read_ticker_master,
    read_tiingo_meta,
    read_tiingo_prices,
    read_tiingo_tickers,
    tiingo_prices_path,
    vendor_coverage,
)

# Twelve companies that left the index, chosen to differ in how they left. Each is asked
# for under the label Tiingo's list keeps it under: for SVB and First Republic that is
# the label they took after failing, not the one in the master list.
DELISTED_TEST = [
    # (label at Tiingo, ticker in the master list, how it left)
    ("SIVBQ", "SIVB", "failed in the index, 2023"),
    ("SBNY", "SBNY", "failed in the index, 2023"),
    ("FRCB", "FRC", "failed in the index, 2023"),
    ("PCG", "PCG", "bankrupt 2019 but kept trading; back in the index 2022"),
    ("XTO", "XTO", "bought by ExxonMobil, 2010"),
    ("MHS", "MHS", "bought by Express Scripts, 2012"),
    ("XLNX", "XLNX", "bought by AMD, 2022"),
    ("HES", "HES", "bought by Chevron, 2025"),
    ("CEG", "CEG", "bought by Exelon, 2012; the label reused from 2022"),
    ("Q", "Q", "bought by CenturyLink, 2011; the label reused from 2013"),
    ("AGN", "AGN", "two companies, bought in 2015 and in 2020"),
    ("EKDKQ", "EKDKQ", "left 2010; bankrupt 2012; shares cancelled 2013"),
]
PAUSE = 2.0  # seconds between requests


def day(value) -> str:
    return "" if pd.isna(value) else f"{value:%Y-%m-%d}"


def check_list(master: pd.DataFrame) -> None:
    """Part 1: the master list against Tiingo's list of files."""
    files = read_tiingo_tickers(download_tiingo_tickers())
    per_label = files.groupby("ticker").size()
    print(
        f"Tiingo's list: {len(files):,} files of US stock and ETF prices"
        f" under {len(per_label):,} labels,"
        f" the latest ending {day(files['end'].max())}."
        f" {int((per_label > 1).sum()):,} labels have more than one file: one per company."
    )
    coverage = vendor_coverage(master, files)
    ensure_data_dirs()
    coverage.to_csv(VENDOR_COVERAGE_CSV, index=False, date_format="%Y-%m-%d", lineterminator="\n")
    print(f"\nThe master list's {len(coverage)} rows that need prices, by verdict:")
    counts = coverage["verdict"].value_counts()
    for verdict, meaning in COVERAGE_VERDICTS.items():
        print(f"  {counts.get(verdict, 0):4d}  {verdict}: {meaning}")
    print(f"Saved to {VENDOR_COVERAGE_CSV.relative_to(PROJECT_ROOT).as_posix()}")

    def label_files(vendor: str) -> str:
        mine = files[files["ticker"] == vendor]
        listed = [
            f"{day(f.start)}..{day(f.end)} {f.exchange}"
            + ("" if f.asset_type == "Stock" else f" (filed as {f.asset_type})")
            for f in mine.itertuples()
        ]
        return "; ".join(listed) or "none"

    for verdict in [v for v in COVERAGE_VERDICTS if v != "covers"]:
        rows = coverage[coverage["verdict"] == verdict]
        if rows.empty:
            continue
        print(f"\n{verdict} ({len(rows)}):")
        for row in rows.itertuples():
            name = f" [{row.company}]" if row.company else ""
            via = "" if row.symbol == row.ticker else f" as {row.symbol}"
            print(
                f"  {row.ticker}{via} {day(row.first_day)}..{day(row.last_day)}{name}"
                f"  Tiingo's {row.vendor}: {label_files(row.vendor)}"
            )

    as_etf = coverage[coverage["asset_type"] == "ETF"]
    print(f"\nRows whose best file Tiingo lists as an ETF ({len(as_etf)}):")
    for row in as_etf.itertuples():
        print(f"  {row.ticker} {day(row.first_day)}..{day(row.last_day)} [{row.verdict}]"
              f"  Tiingo's {row.vendor}: {label_files(row.vendor)}")

    several = coverage[(coverage["files"] > 1) & (coverage["verdict"] == "covers")]
    print(
        f"\nRows that fit by date, under a label with more than one file at Tiingo"
        f" ({len(several)} rows, {several['vendor'].nunique()} labels):"
    )
    for vendor, rows in several.groupby("vendor"):
        held = [f"{r.ticker} {day(r.first_day)}..{day(r.last_day)}" for r in rows.itertuples()]
        print(f"  {vendor}: rows {'; '.join(held)}  files {label_files(vendor)}")


def ask(key: str) -> int:
    """Part 2's requests: a description for each name not yet asked about, then prices
    for each name whose description lists days of prices. Returns the number sent."""
    sent = 0
    for label, _, _ in DELISTED_TEST:
        if read_tiingo_meta(label) is None:
            download_tiingo_meta(label, key)
            sent += 1
            time.sleep(PAUSE)
        meta = read_tiingo_meta(label)
        if "ticker" in meta and meta.get("startDate") and not tiingo_prices_path(label).exists():
            try:
                download_tiingo_prices(label, key)
            except ValueError as err:
                print(f"  {label}: {err}")
            sent += 1
            time.sleep(PAUSE)
    return sent


def report(master: pd.DataFrame) -> None:
    """Part 2's record: for each name, whose prices Tiingo returns and for which days."""
    print("\nTwelve companies that left the index, asked about one by one.")
    print("A frozen day repeats the day before's close as its open, high, low and close.")
    for label, ticker, how in DELISTED_TEST:
        meta = read_tiingo_meta(label)
        print(f"\n{label} ({how})")
        if meta is None:
            print("  not asked yet: rerun with --ask")
            continue
        if "ticker" not in meta:
            print(f"  Tiingo has no such symbol: {meta.get('detail', '')[:100]}")
            continue
        named = f"{meta.get('name')!r}, on {meta.get('exchangeCode')}"
        if not meta.get("startDate"):
            print(f"  Tiingo knows it as {named}, but lists no days of prices for it")
            continue
        print(
            f"  Tiingo calls it {named},"
            f" with prices from {meta['startDate']} to {meta.get('endDate')}"
        )
        prices = read_tiingo_prices(label)
        if prices is None or prices.empty:
            print("  no prices came back")
            continue
        first, last = day(prices.index[0]), day(prices.index[-1])
        print(f"  {len(prices):,} days of prices came back, {first}..{last}")
        frozen = frozen_days(prices)
        moves = prices["adjClose"].pct_change().abs()
        rows = master[master["ticker"] == ticker]
        for row in rows.itertuples():
            inside = prices.loc[row.first_day : row.last_day].index
            who = row.company or ticker
            print(
                f"  {who}, in the index {day(row.first_day)}..{day(row.last_day)}:"
                f" prices on {len(inside):,} of its {row.days:,} weekdays"
            )
            if moves.loc[inside].notna().any():
                stuck = frozen.loc[inside]
                count = int(stuck.sum())
                biggest = moves.loc[inside].idxmax()
                print(
                    f"    {count} frozen day{'' if count == 1 else 's'}"
                    + (f", the last on {day(stuck[stuck].index[-1])}" if stuck.any() else "")
                    + f"; largest one-day move {moves.loc[biggest]:.0%} on {day(biggest)}"
                )
        held = prices.loc[: rows["last_day"].max()] if len(rows) else prices.iloc[:0]
        if len(held) and held.index[-1] < prices.index[-1]:
            close = held["close"].iloc[-1]
            after = prices.loc[held.index[-1] + pd.Timedelta(days=1) :]
            moved = after[after["close"] != close]
            then = (
                f"; the first new close is {moved['close'].iloc[0]:g} on {day(moved.index[0])},"
                f" {moved['close'].iloc[0] / close - 1:+.1%} from its last close in the index"
                if len(moved)
                else f"; the close stays at {close:g}"
            )
            print(
                f"  after its last day in the index: {len(after):,} days of prices,"
                f" {int(frozen.loc[after.index].sum()):,} of them frozen{then}"
            )


def main(argv: list[str]) -> int:
    master = read_ticker_master()
    check_list(master)
    if "--ask" in argv:
        try:
            sent = ask(get_tiingo_key())
        except MissingAPIKeyError as err:
            print(f"\nNo key, so no requests: {err}")
            return 1
        except (TiingoRefusal, requests.RequestException) as err:
            print(f"\nStopped: {err}")
            return 1
        print(f"\nSent {sent} requests to Tiingo.")
    report(master)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
