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

from io import StringIO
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


# Task 1.2: the ticker master list.
# A ticker is a label, not a company. A company can change its label (FB became META
# on 9 Jun 2022), and a label can pass to another company (IR meant Ingersoll-Rand
# until 2 Mar 2020 and the former Gardner Denver after). So the list starts from each
# label's spells, its unbroken runs of membership, and then decides which company
# each spell means.
SPELL_COLUMNS = ["ticker", "spell", "first_day", "last_day", "days"]


def membership_spells(table: pd.DataFrame) -> pd.DataFrame:
    """List each ticker's spells: its unbroken runs of True in a membership table.

    Returns one row per spell, sorted by ticker and then by date:
        ticker     the label in the membership file
        spell      1 for the ticker's first run in the table, 2 for its second, ...
        first_day  the run's first day
        last_day   the run's last day, the day before the ticker left
        days       the number of the table's days (its rows) in the run
    A run that starts on the table's first day may have begun earlier, and one that
    ends on its last day may go on after it.
    """
    dates = table.index
    if not (dates.is_monotonic_increasing and dates.is_unique):
        raise ValueError("the table's dates must be unique and in ascending order")
    if not (table.dtypes == bool).all():
        raise ValueError("the table must hold only True and False")

    rows = []
    for ticker in table.columns:
        member = table[ticker].to_numpy(dtype=np.int8)
        # With a 0 added at each end, every run starts with a step of +1 and ends
        # with a step of -1, even a run that touches the table's first or last day.
        steps = np.diff(np.concatenate(([0], member, [0])))
        starts = np.flatnonzero(steps == 1)
        stops = np.flatnonzero(steps == -1)  # the day after each run's last day
        for spell, (start, stop) in enumerate(zip(starts, stops), start=1):
            rows.append((ticker, spell, dates[start], dates[stop - 1], int(stop - start)))
    spells = pd.DataFrame(rows, columns=SPELL_COLUMNS)
    return spells.sort_values(["ticker", "spell"], ignore_index=True)


# The second source names the company behind each label: two Wikipedia pages, pinned
# to their revisions of 7 Dec 2026 so that a rerun reads the same text. On 11 Aug 2026
# the table of index changes moved from "List of S&P 500 companies" to "Historical
# components of the S&P 500"; the list page still names today's members and the date
# each one joined.
WIKIPEDIA_PAGES = {
    "changes": ("Historical components of the S&P 500", 1390040279),
    "list": ("List of S&P 500 companies", 1390039731),
}
WIKIPEDIA_URL = "https://en.wikipedia.org/w/index.php"
USER_AGENT = "research-script/0.1"  # Wikipedia asks scripts to name themselves


def wikipedia_path(page: str) -> Path:
    """Where the saved copy of a pinned page lives: data/raw/wikipedia_sp500_<page>_<rev>.html."""
    _, revision = WIKIPEDIA_PAGES[page]
    return RAW_DIR / f"wikipedia_sp500_{page}_{revision}.html"


def download_wikipedia(page: str, refresh: bool = False) -> Path:
    """Save the HTML of one pinned page ("changes" or "list"), unless a copy is there."""
    path = wikipedia_path(page)
    if path.exists() and not refresh:
        return path
    title, revision = WIKIPEDIA_PAGES[page]
    response = requests.get(
        WIKIPEDIA_URL,
        params={"title": title, "oldid": revision, "action": "render"},
        headers={"User-Agent": USER_AGENT},
        timeout=60,
    )
    response.raise_for_status()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(response.content)
    return path


CHANGE_COLUMNS = ["date", "added", "added_name", "removed", "removed_name", "reason"]
_CHANGES_HEADER = [
    ("Effective Date", "Effective Date"),
    ("Added", "Ticker"),
    ("Added", "Security"),
    ("Removed", "Ticker"),
    ("Removed", "Security"),
    ("Reason", "Reason"),
    ("Refs", "Refs"),
]
_TICKER = r"[A-Z][A-Z0-9.]*"


def _read_wikipedia_table(path: Path, table_id: str) -> pd.DataFrame:
    text = Path(path).read_text(encoding="utf-8")
    return pd.read_html(StringIO(text), attrs={"id": table_id}, flavor="lxml")[0]


def _check_tickers(tickers: pd.Series, where: str) -> None:
    odd = sorted(set(tickers[~tickers.str.fullmatch(_TICKER)]))
    if odd:
        raise ValueError(f"unexpected tickers in {where}: {odd}")


def read_wikipedia_changes(path: Path | None = None) -> pd.DataFrame:
    """Read the changes page's table: one row per stock added or removed, oldest first.

    Columns: date, added, added_name, removed, removed_name, reason. The tickers are the
    ones the stocks traded under on that date. A row that only adds or only removes a
    stock has empty strings on the other side.
    """
    table = _read_wikipedia_table(path or wikipedia_path("changes"), "changes")
    if [tuple(column) for column in table.columns] != _CHANGES_HEADER:
        raise ValueError(f"unexpected columns in the changes table: {list(table.columns)}")
    table.columns = [*CHANGE_COLUMNS, "refs"]
    changes = table.drop(columns="refs")
    changes["date"] = pd.to_datetime(changes["date"], format="%B %d, %Y")
    for side in ("added", "removed"):
        # Three cells end in a stray " |" left over from the page's markup.
        tickers = changes[side].str.replace(r"\s*\|\s*$", "", regex=True).str.strip()
        changes[side] = tickers.fillna("")
        changes[f"{side}_name"] = changes[f"{side}_name"].fillna("")
        _check_tickers(changes[side][changes[side] != ""], "the changes table")
    changes["reason"] = changes["reason"].fillna("")
    # The page lists the newest change first; a stable sort keeps its order within a day.
    return changes.sort_values("date", kind="stable", ignore_index=True)


def read_wikipedia_list(path: Path | None = None) -> pd.DataFrame:
    """Read the list page's table of the index's members on 7 Dec 2026.

    Columns: ticker, name, added (the date the company joined, under whatever ticker
    it had then).
    """
    table = _read_wikipedia_table(path or wikipedia_path("list"), "constituents")
    columns = {"Symbol": "ticker", "Security": "name", "Date added": "added"}
    if not set(columns) <= set(table.columns):
        raise ValueError(f"unexpected columns in the list table: {list(table.columns)}")
    members = table[list(columns)].rename(columns=columns)
    members["added"] = pd.to_datetime(members["added"], format="%Y-%m-%d")
    _check_tickers(members["ticker"], "the list table")
    if members["ticker"].duplicated().any():
        raise ValueError("a ticker appears twice in the list table")
    return members.sort_values("ticker", ignore_index=True)


EVIDENCE_COLUMNS = [
    "start_date",
    "start_name",
    "end_date",
    "end_name",
    "list_name",
    "list_added",
    "check",
]


def spell_evidence(
    spells: pd.DataFrame,
    dates: pd.DatetimeIndex,
    changes: pd.DataFrame,
    members: pd.DataFrame,
    window_days: int = 7,
) -> pd.DataFrame:
    """Look up each spell's start and end in Wikipedia's two tables.

    spells    from membership_spells
    dates     the membership table's dates, which tell whether a spell runs past an end
    changes   from read_wikipedia_changes
    members   from read_wikipedia_list

    Adds to the spells:
        start_date, start_name  the changes row that adds the ticker within window_days
                                of the spell's first day (NaT and "" when there is none)
        end_date, end_name      the row that removes it within window_days of the day it
                                left, or after the study for a spell that runs to the end
        list_name, list_added   today's name and joining date, for a spell that runs to
                                the end with its ticker on the list page
        check                   what does not fit, for a person to look at; "" if it all fits
    The window allows for the file's dates, which differ from Wikipedia's by up to six days.
    """
    window = pd.Timedelta(days=window_days)
    first, last = dates[0], dates[-1]
    following = dict(zip(dates[:-1], dates[1:]))  # each day -> the table's next day
    listed = members.set_index("ticker")

    def near(side: str, ticker: str, day: pd.Timestamp) -> pd.DataFrame:
        gap = (changes["date"] - day).abs()
        rows = changes[(changes[side] == ticker) & (gap <= window)]
        return rows.loc[gap[rows.index].sort_values(kind="stable").index]

    # First pass: the rows that match each spell's own ticker.
    found = []
    for spell in spells.itertuples(index=False):
        start = end = None
        if spell.first_day > first:
            rows = near("added", spell.ticker, spell.first_day)
            start = rows.index[0] if len(rows) else None
        if spell.last_day < last:
            rows = near("removed", spell.ticker, following[spell.last_day])
            end = rows.index[0] if len(rows) else None
        else:
            later = changes[(changes["removed"] == spell.ticker) & (changes["date"] > last)]
            end = later.index[0] if len(later) else None
        found.append((start, end))
    used = {
        "added": {start for start, _ in found if start is not None},
        "removed": {end for _, end in found if end is not None},
    }

    def unmatched_near(side: str, day: pd.Timestamp) -> str:
        rows = changes[((changes["date"] - day).abs() <= window) & (changes[side] != "")]
        rows = rows[~rows.index.isin(used[side])]
        return ", ".join(f"{t} ({n})" for t, n in zip(rows[side], rows[f"{side}_name"]))

    # Second pass: what each spell's rows and the list page say, and what does not fit.
    records = []
    for spell, (start, end) in zip(spells.itertuples(index=False), found):
        notes = []
        if spell.first_day > first and start is None:
            nearby = unmatched_near("added", spell.first_day)
            notes.append("no row adds it" + (f"; rows nearby add {nearby}" if nearby else ""))
        if spell.last_day < last and end is None:
            nearby = unmatched_near("removed", following[spell.last_day])
            notes.append("no row removes it" + (f"; rows nearby remove {nearby}" if nearby else ""))
        # A row that adds or removes the ticker in the middle of an unbroken spell means
        # that the ticker changed hands there (IR in 2020) or that the file left a stock out.
        inside = (changes["date"] > spell.first_day + window) & (
            changes["date"] < spell.last_day - window
        )
        for side in ("added", "removed"):
            for row in changes[inside & (changes[side] == spell.ticker)].itertuples():
                name = getattr(row, f"{side}_name")
                verb = "adds" if side == "added" else "removes"
                notes.append(f"a row {verb} it on {row.date:%Y-%m-%d} ({name}), inside the spell")
        list_name, list_added = "", pd.NaT
        if spell.last_day == last:
            if spell.ticker in listed.index:
                list_name, list_added = listed.loc[spell.ticker, ["name", "added"]]
                if spell.first_day > first:
                    misfit = abs(list_added - spell.first_day) > window
                else:  # the spell began before the table, so the company should have too
                    misfit = list_added > first + window
                if misfit:
                    notes.append(f"the list page says it joined on {list_added:%Y-%m-%d}")
            elif end is None:
                notes.append("not on the list page, and no row removes it after the study")
        start_row = changes.loc[start] if start is not None else None
        end_row = changes.loc[end] if end is not None else None
        records.append(
            (
                start_row["date"] if start_row is not None else pd.NaT,
                start_row["added_name"] if start_row is not None else "",
                end_row["date"] if end_row is not None else pd.NaT,
                end_row["removed_name"] if end_row is not None else "",
                list_name,
                list_added,
                "; ".join(notes),
            )
        )
    evidence = pd.DataFrame(records, columns=EVIDENCE_COLUMNS, index=spells.index)
    return pd.concat([spells, evidence], axis=1)


def unmatched_changes(
    changes: pd.DataFrame, evidence: pd.DataFrame, dates: pd.DatetimeIndex
) -> pd.DataFrame:
    """List the changes rows inside the table's span that match no spell's start or end.

    evidence is the output of spell_evidence. A row whose added ticker starts no spell,
    or whose removed ticker ends none, usually names a stock that the file lists under
    another ticker, or one that the file leaves out. The column unmatched says which
    side failed: "added", "removed" or "both".
    """
    starts = set(zip(evidence["ticker"], evidence["start_date"]))
    ends = set(zip(evidence["ticker"], evidence["end_date"]))
    rows = changes[(changes["date"] > dates[0]) & (changes["date"] <= dates[-1])].copy()
    added_ok = [t == "" or (t, d) in starts for t, d in zip(rows["added"], rows["date"])]
    removed_ok = [t == "" or (t, d) in ends for t, d in zip(rows["removed"], rows["date"])]
    labels = {(False, True): "added", (True, False): "removed", (False, False): "both"}
    rows["unmatched"] = [labels.get(pair, "") for pair in zip(added_ok, removed_ok)]
    return rows[rows["unmatched"] != ""].reset_index(drop=True)
