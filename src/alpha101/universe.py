"""Phase 1, task 1.6: how much of the index the price tables cover, and the constant universe.

Coverage is counted in member-days: one company on one trading day in the index. Each
member-day falls in one of three parts (COVERAGE_PARTS). Its company's file is in the
tables and has a close that day; or its prices may still come, because its label is still
to download or its file still to check; or Tiingo gives no prices for it, because the
label passed to a later company, the file under it is another company's, Tiingo has no
file for the company or answered with no prices, or the file lacks the day. A year's
coverage is the share of its member-days in the first part.

The constant universe is the files whose company was in the index on every trading day of
the study. A file, not a ticker: a company that changed ticker keeps one file, so Anthem,
Elevance Health since 2022, stays in. random_picks draws random parts of the full universe
that are as small, for task 3.7 to set it against.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from alpha101.clean import PRICED_KINDS
from alpha101.config import PROCESSED_DIR, REPORTS_DIR
from alpha101.data import SOURCE_KINDS

# What scripts/build_universe.py saves: the constant universe, for Phase 3, and the chart
# and the list of missing names, for the report.
CONSTANT_UNIVERSE_CSV = PROCESSED_DIR / "constant_universe.csv"
COVERAGE_PNG = REPORTS_DIR / "coverage.png"
MISSING_NAMES_CSV = REPORTS_DIR / "missing_names.csv"

COVERAGE_PARTS = {
    "prices": "Prices in the tables",
    "waiting": "Still to download or check",
    "none": "No prices from Tiingo",
}
COUNT_COLUMNS = ["row", "period", "part", "days"]
CONSTANT_COLUMNS = ["file", "tickers", "company", "empty_days"]
HOLDER_COLUMNS = ["company", "tickers", "files", "unpriced_days"]


def _in_turn(values) -> str:
    """The values joined by spaces, in order, each run of repeats once: DD DWDP DD."""
    runs = []
    for value in values:
        if not runs or runs[-1] != value:
            runs.append(value)
    return " ".join(runs)


def holder(sources: pd.DataFrame) -> pd.Series:
    """Each source row's company as the master list names it: the change table's company,
    or else the row's ticker."""
    return sources["company"].where(sources["company"] != "", sources["ticker"]).rename("holder")


def row_status(sources: pd.DataFrame, files, waiting) -> pd.Series:
    """Each source row's part of COVERAGE_PARTS, before its empty cells are counted.

    sources comes from data.price_sources, files are the files in the tables, and waiting
    the labels whose prices may still come: still to download, or saved and still to check.
    A row is "prices" if its kind is one of PRICED_KINDS and its file is in the tables,
    "waiting" if it asks for a label that is waiting, and "none" otherwise.
    """
    files, waiting = set(files), set(waiting)
    in_tables = sources["kind"].isin(PRICED_KINDS) & sources["vendor"].isin(files)
    later = (sources["vendor"] != "") & sources["vendor"].isin(waiting) & ~in_tables
    status = np.where(in_tables, "prices", np.where(later, "waiting", "none"))
    return pd.Series(status, index=sources.index, name="status")


def members_a_day(sources: pd.DataFrame, days: pd.DatetimeIndex) -> pd.Series:
    """How many source rows were in the index on each of days."""
    days = pd.DatetimeIndex(days)
    change = np.zeros(len(days) + 1, dtype=np.int64)
    for first_day, last_day in zip(sources["first_day"], sources["last_day"]):
        change[days.searchsorted(first_day)] += 1
        change[days.searchsorted(last_day, side="right")] -= 1
    return pd.Series(np.cumsum(change)[:-1], index=days, name="members")


def window_of(days: pd.DatetimeIndex, windows: dict[str, tuple[str, str]]) -> pd.Series:
    """Each day's window, for the days inside one: windows maps a name to its first and
    last day. Raises ValueError if two windows share a day."""
    days = pd.DatetimeIndex(days)
    label = pd.Series(None, index=days, dtype=object, name="window")
    for name, (start, end) in windows.items():
        inside = (days >= pd.Timestamp(start)) & (days <= pd.Timestamp(end))
        if label[inside].notna().any():
            raise ValueError(f"the window {name} shares days with another")
        label[inside] = name
    return label.dropna()


def member_days(
    sources: pd.DataFrame, status: pd.Series, close: pd.DataFrame, periods: pd.Series
) -> pd.DataFrame:
    """Count each source row's member-days in each period, by part.

    sources and status as for row_status; close is the close table, trading days x files;
    periods gives each trading day to count its period, a year or a window, and the days
    not in its index are not counted. A "prices" row's days without a close, an empty cell
    or a day its file has no row for, count as "none".
    Returns one row per source row, period and part that has days, in the periods' order:
    row (the source row's index), period, part and days.
    """
    periods = periods.sort_index()
    days = pd.DatetimeIndex(periods.index)
    codes, labels = pd.factorize(periods.to_numpy())
    has_close = close.reindex(days).notna()
    records = []
    for i, first_day, last_day, vendor in zip(
        sources.index, sources["first_day"], sources["last_day"], sources["vendor"]
    ):
        first = days.searchsorted(first_day)
        after = days.searchsorted(last_day, side="right")
        if first >= after:
            continue
        span = codes[first:after]
        if status.at[i] == "prices":
            priced = has_close[vendor].to_numpy()[first:after]
            parts = {"prices": span[priced], "none": span[~priced]}
        else:
            parts = {status.at[i]: span}
        for part, part_codes in parts.items():
            tally = np.bincount(part_codes, minlength=len(labels))
            records += [(i, labels[code], part, int(tally[code])) for code in np.flatnonzero(tally)]
    counts = pd.DataFrame(records, columns=COUNT_COLUMNS)
    order = {label: k for k, label in enumerate(labels)}
    return counts.sort_values("period", key=lambda p: p.map(order), kind="stable", ignore_index=True)


def coverage(counts: pd.DataFrame) -> pd.DataFrame:
    """The member-days of each period by part, from member_days: one row per period, with
    each part's days, member_days, their sum, and each part's share, share_<part>."""
    periods = list(dict.fromkeys(counts["period"]))
    table = counts.pivot_table(
        index="period", columns="part", values="days", aggfunc="sum", fill_value=0
    )
    table = table.reindex(index=periods, columns=list(COVERAGE_PARTS), fill_value=0)
    table["member_days"] = table.sum(axis=1)
    for part in COVERAGE_PARTS:
        table[f"share_{part}"] = table[part] / table["member_days"]
    table.columns.name = None
    return table


def names_with_prices(counts: pd.DataFrame, sources: pd.DataFrame) -> pd.DataFrame:
    """The companies in the index in each period, as holder names them, and how many have
    prices on at least one of their member-days then: one row per period, with names and
    with_prices."""
    named = counts.assign(name=holder(sources).loc[counts["row"]].to_numpy())
    named["priced"] = named["part"] == "prices"
    each = named.groupby(["period", "name"], sort=False)["priced"].any()
    table = each.groupby(level="period", sort=False).agg(names="size", with_prices="sum")
    return table.astype("int64")


def _reason(kind: str, vendor: str, status: str, saved: set[str]) -> str:
    if status == "waiting":
        if kind == "check":
            return "saved, its prices still to check" if vendor in saved else "still to download, then to check"
        return "still to download"
    if kind in ("reused", "another", "missing"):
        return SOURCE_KINDS[kind]
    return "Tiingo has no prices under its label"


def missing_names(
    sources: pd.DataFrame, status: pd.Series, counts: pd.DataFrame, saved=()
) -> pd.DataFrame:
    """The source rows with member-days and no prices in the tables: first those Tiingo
    gives no prices for, then those whose prices may still come, each from the most
    member-days to the fewest.

    counts comes from member_days, by window, and saved lists the labels whose file is
    saved. One row per source row: its ticker, first_day, last_day, company, kind and
    vendor; status, "none" or "waiting"; reason, in words; days_<period>, its member-days
    in each period; and the source's note.
    """
    saved = set(saved)
    days = counts.pivot_table(index="row", columns="period", values="days", aggfunc="sum", fill_value=0)
    periods = list(dict.fromkeys(counts["period"]))
    rows = sources.loc[[i for i in days.index if status.at[i] != "prices"]]
    table = rows[["ticker", "first_day", "last_day", "company", "kind", "vendor"]].copy()
    table["status"] = status.loc[rows.index]
    table["reason"] = [
        _reason(kind, vendor, part, saved)
        for kind, vendor, part in zip(rows["kind"], rows["vendor"], table["status"])
    ]
    for period in periods:
        table[f"days_{period}"] = days.loc[rows.index, period].astype("int64")
    table["note"] = rows["note"]
    total = table[[f"days_{period}" for period in periods]].sum(axis=1)
    table = table.assign(_total=total, _order=(table["status"] == "waiting").astype(int))
    table = table.sort_values(["_order", "_total", "ticker"], ascending=[True, False, True])
    return table.drop(columns=["_total", "_order"]).reset_index(drop=True)


def constant_files(member: pd.DataFrame, first, last) -> list[str]:
    """The files of the member table whose company was in the index on every trading day
    from first to last, in the table's order."""
    span = member.loc[pd.Timestamp(first):pd.Timestamp(last)]
    if span.empty:
        raise ValueError("the member table has no days in the span")
    return [str(file) for file in span.columns[span.all(axis=0).to_numpy()]]


def constant_universe(
    files: list[str], sources: pd.DataFrame, close: pd.DataFrame, first, last
) -> pd.DataFrame:
    """One row per constant file: its file; tickers, the tickers it served from first to
    last, in order; company, the master list's names for it; and empty_days, the days from
    first to last on which it has no close."""
    first, last = pd.Timestamp(first), pd.Timestamp(last)
    rows = sources[sources["kind"].isin(PRICED_KINDS) & sources["vendor"].isin(files)]
    rows = rows[(rows["first_day"] <= last) & (rows["last_day"] >= first)].sort_values("first_day")
    empty = close.loc[first:last, files].isna().sum()
    records = []
    for file in files:
        own = rows[rows["vendor"] == file]
        tickers = _in_turn(own["ticker"])
        company = "; ".join(dict.fromkeys(name for name in own["company"] if name))
        records.append((file, tickers, company, int(empty[file])))
    return pd.DataFrame(records, columns=CONSTANT_COLUMNS)


def random_picks(
    universe: pd.DataFrame, size: int, picks: int, seed: int = 0
) -> list[tuple[slice, np.ndarray]]:
    """Random picks of a universe's files, size of them a day: what a smaller universe, such
    as the constant one, is set against, to tell which companies it holds from how few.

    universe is a table of True and False, with days as rows and files as columns. Each pick
    puts all the files in a random order of its own, and each day holds the first size of
    that day's files in it, so a pick changes only on the days the universe does. seed fixes
    the orders.

    Returns the days in runs with the same files, in order. Each run is the slice of its rows
    and a table with a row per file and a column per pick, True for the files the pick holds.
    Raises ValueError if size or picks is less than 1, or if a day has fewer than size files.
    """
    if size < 1 or picks < 1:
        raise ValueError("size and picks must be 1 or more")
    member = universe.to_numpy(dtype=bool)
    days, files = member.shape
    if (member.sum(axis=1) < size).any():
        raise ValueError(f"a day has fewer than {size} files in the universe")
    rng = np.random.default_rng(seed)
    place = np.column_stack([rng.permutation(files) for _ in range(picks)])
    changed = np.ones(days, dtype=bool)
    changed[1:] = (member[1:] != member[:-1]).any(axis=1)
    starts = np.flatnonzero(changed)
    runs = []
    for first, after in zip(starts, [*starts[1:], days]):
        # The files outside the universe go behind all the others.
        order = np.where(member[first][:, None], place, files)
        last = np.partition(order, size - 1, axis=0)[size - 1]
        runs.append((slice(int(first), int(after)), order <= last))
    return runs


def constant_holders(sources: pd.DataFrame, status: pd.Series, days: pd.DatetimeIndex) -> pd.DataFrame:
    """The companies, as holder names them, in the index on every one of days, whether or
    not they have prices: a check on constant_files that does not rest on Tiingo's files.

    One row per company: company; tickers, in order; files, the files of its rows with
    prices; and unpriced_days, its member-days on rows without them.
    """
    days = pd.DatetimeIndex(days)
    names = holder(sources)
    records = []
    for name, rows in sources.groupby(names, sort=True):
        rows = rows.sort_values("first_day")
        inside = np.zeros(len(days), dtype=bool)
        unpriced = 0
        for i, first_day, last_day in zip(rows.index, rows["first_day"], rows["last_day"]):
            first = days.searchsorted(first_day)
            after = days.searchsorted(last_day, side="right")
            inside[first:after] = True
            if status.at[i] != "prices":
                unpriced += max(after - first, 0)
        if inside.all():
            priced = [vendor for i, vendor in zip(rows.index, rows["vendor"]) if status.at[i] == "prices"]
            records.append(
                (name, _in_turn(rows["ticker"]), _in_turn(priced), unpriced)
            )
    return pd.DataFrame(records, columns=HOLDER_COLUMNS)
