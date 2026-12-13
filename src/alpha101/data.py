"""Phase 1: the point-in-time S&P 500 universe and the daily price tables.

To build:
    membership   dates x tickers table, True when the stock was in the index (task 1.1)
    tickers      every member since 2010, with renamed tickers mapped
    download     Tiingo end-of-day prices, one cached CSV per ticker in data/raw/,
                 yfinance for gaps, within the free plan's request limits
    clean        adjusted OHLCV on one trading calendar, saved to data/processed/
                 as one Parquet file per field (rows = dates, columns = tickers)
    coverage     share of each year's members with prices, and the constant universe
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import requests

from alpha101.config import PROCESSED_DIR, RAW_DIR, STUDY_END, STUDY_START, ensure_data_dirs

# Task 1.1: index membership.
# The file has one row per date on which the index changed, and each row lists every
# member from that date until the next row. It covers 2 Jan 1996 to 18 Aug 2026.
# It comes from github.com/fja05680/sp500, pinned to the commit of its 7 Sep 2026
# update so that a rerun downloads the same file. Task 1.2 chose it over
# hanshof/sp500_constituents, which leaves out about 55 members a day in 2010,
# most of them companies that later left the index.
MEMBERSHIP_COMMIT = "a2430f2af0c79ddf0748e91de11bdeb1616ab5a7"
MEMBERSHIP_URL = (
    f"https://raw.githubusercontent.com/fja05680/sp500/{MEMBERSHIP_COMMIT}/"
    "S%26P%20500%20Historical%20Components%20%26%20Changes%20%28Updated%29.csv"
)
MEMBERSHIP_CSV = RAW_DIR / "fja05680_sp500_historical_components.csv"
MEMBERSHIP_PARQUET = PROCESSED_DIR / "membership.parquet"


def download_membership(path: Path = MEMBERSHIP_CSV, refresh: bool = False) -> Path:
    """Save the membership file (about 5.5 MB), unless a copy is already there."""
    if path.exists() and not refresh:
        return path
    response = requests.get(MEMBERSHIP_URL, timeout=60)
    response.raise_for_status()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(response.content)
    return path


def read_membership(path: Path = MEMBERSHIP_CSV) -> pd.Series:
    """Read the change rows as a Series: change date -> sorted list of member tickers."""
    rows = pd.read_csv(path, parse_dates=["date"]).dropna(subset=["tickers"])
    # If a date appears twice, the later line is the later snapshot.
    rows = rows.drop_duplicates(subset="date", keep="last").sort_values("date")
    members = [sorted({t.strip() for t in line.split(",")} - {""}) for line in rows["tickers"]]
    return pd.Series(members, index=pd.DatetimeIndex(rows["date"], name="date"), name="tickers")


def membership_table(changes: pd.Series, dates: pd.DatetimeIndex | None = None) -> pd.DataFrame:
    """Expand the change rows into a dates x tickers table, True when the stock was a member.

    Each day takes the latest change row on or before it: a forward fill. So the first
    day uses a row from before the span (4 Jan 2010 uses the row of 30 Dec 2009), and
    days after the last row raise, because changes after it are unknown.

    The default dates are the weekdays of the study span; task 1.5 moves the table onto
    the trading calendar of the price data.
    """
    if dates is None:
        dates = pd.bdate_range(STUDY_START, STUDY_END)
    dates = pd.DatetimeIndex(dates, name="date")
    first, last = changes.index[0], changes.index[-1]
    if dates.min() < first or dates.max() > last:
        raise ValueError(
            f"membership is known only from {first:%Y-%m-%d} to {last:%Y-%m-%d}, "
            f"not {dates.min():%Y-%m-%d} to {dates.max():%Y-%m-%d}"
        )

    # One row per change date and one column per ticker ever listed.
    tickers = sorted(set().union(*changes))
    column = {ticker: j for j, ticker in enumerate(tickers)}
    onehot = np.zeros((len(changes), len(tickers)), dtype=bool)
    for i, members in enumerate(changes):
        onehot[i, [column[t] for t in members]] = True
    rows = pd.DataFrame(onehot, index=changes.index, columns=pd.Index(tickers, name="ticker"))

    table = rows.reindex(dates, method="ffill")
    return table.loc[:, table.any()]  # drop stocks that were never members in the span


def build_membership(refresh: bool = False) -> pd.DataFrame:
    """Build the study span's membership table and save it to data/processed/."""
    ensure_data_dirs()
    table = membership_table(read_membership(download_membership(refresh=refresh)))
    table.to_parquet(MEMBERSHIP_PARQUET)
    return table
