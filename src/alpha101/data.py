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

import json
import re
import zipfile
from io import BytesIO, StringIO
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from alpha101.config import (
    PAPER_END,
    PROCESSED_DIR,
    RAW_DIR,
    REFERENCE_DIR,
    STUDY_END,
    STUDY_START,
    ensure_data_dirs,
)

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


def read_wikipedia_codes(path: Path | None = None) -> pd.DataFrame:
    """Read the list page's codes for each member on 7 Dec 2026.

    Columns: ticker (as the page writes it: BRK.B, where Tiingo writes BRK-B), cik (the
    company's SEC number; two share classes of one company share it) and sector (its GICS
    sector).
    """
    table = _read_wikipedia_table(path or wikipedia_path("list"), "constituents")
    columns = {"Symbol": "ticker", "CIK": "cik", "GICS Sector": "sector"}
    if not set(columns) <= set(table.columns):
        raise ValueError(f"unexpected columns in the list table: {list(table.columns)}")
    codes = table[list(columns)].rename(columns=columns)
    codes["cik"] = codes["cik"].astype(int)
    _check_tickers(codes["ticker"], "the list table")
    if codes["ticker"].duplicated().any():
        raise ValueError("a ticker appears twice in the list table")
    return codes.sort_values("ticker", ignore_index=True)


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


# The change table holds a person's decision about each spell the check flags. It also
# records what the check cannot see: a label that passed to another company after a
# gap, and a member the file leaves out because its later label collides with another
# member's. It is written by hand, so it lives in reference/, which git keeps.
TICKER_CHANGES_CSV = REFERENCE_DIR / "ticker_changes.csv"
TICKER_CHANGE_COLUMNS = [
    "ticker",
    "first_day",
    "last_day",
    "kind",
    "company",
    "symbol",
    "alt_symbols",
    "source",
    "note",
]
TICKER_CHANGE_KINDS = {
    "rename": "one company under more than one label; the symbol is its latest",
    "later_label": "the file shows a label the company took only after these days",
    "reuse": "the label stood for more than one company; the row names one of them",
    "merger": "a merger made a new security, and the index kept the position",
    "duplicate": "the file lists a company twice on these days; this copy is not a member",
    "missing": "a member the file leaves out, hidden under another company's label",
    "checked": "nothing to change: a gap or slip on Wikipedia, or the row names the company",
}


def read_ticker_changes(path: Path | None = None) -> pd.DataFrame:
    """Read the change table, reference/ticker_changes.csv, sorted by ticker and date.

    One row per run of days on which one company holds one label in the membership
    file (for a missing company, the label it traded under):
        ticker       the label
        first_day    the run's first day, one of the membership table's days
        last_day     the run's last day
        kind         one of TICKER_CHANGE_KINDS
        company      who holds the label on those days, with the share class when the
                     index holds two; rows for one company use the same words
        symbol       the label to ask a price vendor for: the company's current label,
                     or its last one if it no longer trades; empty only for a
                     duplicate, which needs no prices of its own
        alt_symbols  its other labels, oldest first: hints for checking a vendor, not
                     safe fallbacks, since some now belong to other companies
        source       the evidence: "changes <date>" for a row of Wikipedia's changes
                     table, "list" for the list page, or "own knowledge"
        note         the reason, in a sentence
    Raises ValueError, naming every bad row, if a row breaks these rules or overlaps
    another row for the same ticker.
    """
    path = TICKER_CHANGES_CSV if path is None else Path(path)
    table = pd.read_csv(path, dtype=str, keep_default_na=False)
    if list(table.columns) != TICKER_CHANGE_COLUMNS:
        raise ValueError(f"unexpected columns in {path.name}: {list(table.columns)}")
    for column in ("first_day", "last_day"):
        table[column] = pd.to_datetime(table[column], format="%Y-%m-%d")
    table = table.sort_values(["ticker", "first_day"], ignore_index=True)

    problems = []
    for row in table.itertuples():
        where = f"{row.ticker} from {row.first_day:%Y-%m-%d}"
        labels = [row.ticker, *([row.symbol] if row.symbol else []), *row.alt_symbols.split()]
        odd = [label for label in labels if not re.fullmatch(_TICKER, label)]
        if odd:
            problems.append(f"{where}: {odd} are not tickers")
        if row.kind not in TICKER_CHANGE_KINDS:
            problems.append(f"{where}: unknown kind {row.kind!r}")
        if row.last_day < row.first_day:
            problems.append(f"{where}: last_day comes before first_day")
        if not (row.company.strip() and row.source.strip()):
            problems.append(f"{where}: company and source must not be empty")
        if (row.kind == "duplicate") != (row.symbol == ""):
            problems.append(f"{where}: a duplicate row, and only a duplicate row, has no symbol")
    same_ticker = table["ticker"].eq(table["ticker"].shift())
    overlaps = table[same_ticker & (table["first_day"] <= table["last_day"].shift())]
    for row in overlaps.itertuples():
        problems.append(f"{row.ticker} from {row.first_day:%Y-%m-%d}: overlaps the row before")
    if problems:
        raise ValueError(f"{path.name} has {len(problems)} problems:\n  " + "\n  ".join(problems))
    return table


# The ticker master list joins the spells with the change table. A price download needs
# one symbol per run of days, and a run per company: the list splits a spell where its
# label passed to another company, and adds the members that the file leaves out.
MASTER_COLUMNS = [
    "ticker",
    "spell",
    "first_day",
    "last_day",
    "days",
    "kind",
    "company",
    "symbol",
    "alt_symbols",
    "shared_symbol",
]
TICKER_MASTER_CSV = PROCESSED_DIR / "ticker_master.csv"


def master_list(
    evidence: pd.DataFrame, changes: pd.DataFrame, dates: pd.DatetimeIndex
) -> pd.DataFrame:
    """Join each spell with its rows in the change table: the ticker master list.

    evidence comes from spell_evidence (its spell columns and its check), changes from
    read_ticker_changes, and dates are the membership table's dates. Returns one row
    per run of days on which one company holds one label, sorted by ticker and date:
        ticker, spell, first_day, last_day, days
            as in the spell list, except that a spell the change table splits gives
            one row per part, and a missing company gives a row with no spell
        kind, company, symbol, alt_symbols
            from the change table; a spell it leaves alone keeps its label as its
            symbol, with kind, company and alt_symbols empty
        shared_symbol
            True when the symbol stands for more than one company, so one price
            series cannot serve them all; each label the change table leaves alone
            counts as one company
    Raises ValueError, listing every problem, if the change table leaves out a flagged
    spell, if a spell's rows do not cover it exactly, if a missing company is in fact
    in the file, or if one company holds two labels on the same day.
    """
    dates = pd.DatetimeIndex(dates)
    spells = evidence[[*SPELL_COLUMNS, "check"]]
    off = changes[~changes["first_day"].isin(dates) | ~changes["last_day"].isin(dates)]
    if len(off):
        raise ValueError(
            "the change table has days the membership table lacks: "
            + ", ".join(f"{r.ticker} from {r.first_day:%Y-%m-%d}" for r in off.itertuples())
        )
    position = pd.Series(np.arange(len(dates)), index=dates)
    problems = []

    # Put each row with the spell it falls in; a missing company must have no spell then.
    parts: dict[tuple[str, int], list] = {}
    for row in changes.itertuples(index=False):
        where = f"{row.ticker} {row.first_day:%Y-%m-%d}..{row.last_day:%Y-%m-%d}"
        own = spells[spells["ticker"] == row.ticker]
        touching = own[(own["first_day"] <= row.last_day) & (own["last_day"] >= row.first_day)]
        if row.kind == "missing":
            if len(touching):
                problems.append(f"{where}: marked missing, but the file lists {row.ticker} then")
            continue
        holding = touching[
            (touching["first_day"] <= row.first_day) & (touching["last_day"] >= row.last_day)
        ]
        if len(holding) != 1:
            problems.append(f"{where}: not inside one spell of {row.ticker}")
            continue
        parts.setdefault((row.ticker, int(holding["spell"].iloc[0])), []).append(row)

    def day_after(day: pd.Timestamp) -> pd.Timestamp | None:
        i = position[day] + 1
        return dates[i] if i < len(dates) else None

    def record(row, spell):
        decision = (row.kind, row.company, row.symbol, row.alt_symbols)
        return (row.ticker, spell, row.first_day, row.last_day, *decision)

    records = []
    for spell in spells.itertuples(index=False):
        name = f"{spell.ticker}#{spell.spell}"
        rows = sorted(parts.get((spell.ticker, spell.spell), []), key=lambda r: r.first_day)
        if not rows:
            if spell.check:
                problems.append(f"{name}: flagged, but the change table has no row for it")
            unchanged = ("", "", spell.ticker, "")  # kind, company, symbol, alt_symbols
            records.append((spell.ticker, spell.spell, spell.first_day, spell.last_day, *unchanged))
            continue
        # The rows must tile the spell: the first starts on its first day, each next one
        # on the day after the one before ends, and the last ends on its last day.
        starts = [row.first_day for row in rows]
        expected = [spell.first_day, *(day_after(row.last_day) for row in rows[:-1])]
        if starts != expected or rows[-1].last_day != spell.last_day:
            problems.append(f"{name}: its rows do not cover the spell exactly")
        records += [record(row, spell.spell) for row in rows]
    records += [record(row, pd.NA) for row in changes[changes["kind"] == "missing"].itertuples()]

    columns = [c for c in MASTER_COLUMNS if c not in ("days", "shared_symbol")]
    master = pd.DataFrame(records, columns=columns)
    master["spell"] = master["spell"].astype("Int64")
    first, last = position[master["first_day"]].to_numpy(), position[master["last_day"]].to_numpy()
    master.insert(4, "days", last - first + 1)

    # A company is named by the change table, or else by its label.
    company = master["company"].where(master["company"] != "", master["ticker"])
    held = master.assign(holder=company)[master["kind"] != "duplicate"]
    held = held.sort_values(["holder", "first_day"])
    same_holder = held["holder"].eq(held["holder"].shift())
    clash = same_holder & (held["first_day"] <= held["last_day"].shift())
    before = held["ticker"].shift()
    for row, other in zip(held[clash].itertuples(), before[clash]):
        problems.append(
            f"{row.holder}: holds {other} and {row.ticker} at once, from {row.first_day:%Y-%m-%d}"
        )
    if problems:
        raise ValueError(
            f"the change table does not fit the spells ({len(problems)} problems):\n  "
            + "\n  ".join(problems)
        )

    priced = master["symbol"] != ""
    companies_per_symbol = company[priced].groupby(master.loc[priced, "symbol"]).nunique()
    master["shared_symbol"] = master["symbol"].map(companies_per_symbol).fillna(0).gt(1)
    return master.sort_values(["ticker", "first_day"], ignore_index=True)[MASTER_COLUMNS]


# Task 1.3: what Tiingo carries.
# Tiingo publishes a list of every symbol it has prices for, with the first and last day
# of each. The list needs no key and uses none of the free plan's requests, so it checks
# every symbol in the master list at once. Tiingo updates it daily: the checks use the
# copy saved in data/raw/tiingo/ until it is downloaded again.
TIINGO_DIR = RAW_DIR / "tiingo"
TIINGO_TICKERS_URL = "https://apimedia.tiingo.com/docs/tiingo/daily/supported_tickers.zip"
TIINGO_TICKERS_ZIP = TIINGO_DIR / "supported_tickers.zip"


def download_tiingo_tickers(path: Path = TIINGO_TICKERS_ZIP, refresh: bool = False) -> Path:
    """Save Tiingo's list of supported tickers, unless a copy is there."""
    if path.exists() and not refresh:
        return path
    response = requests.get(TIINGO_TICKERS_URL, headers={"User-Agent": USER_AGENT}, timeout=60)
    response.raise_for_status()
    if not zipfile.is_zipfile(BytesIO(response.content)):
        raise ValueError(f"{TIINGO_TICKERS_URL} did not return a zip file")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(response.content)
    return path


TIINGO_TICKER_COLUMNS = ["ticker", "exchange", "assetType", "priceCurrency", "startDate", "endDate"]
_MAX_LIST_BYTES = 100_000_000  # the list unpacks to about 5 MB; refuse anything far larger


def read_tiingo_tickers(path: Path | None = None) -> pd.DataFrame:
    """Read Tiingo's list of supported tickers, keeping the US stocks.

    Returns one row per file of prices: ticker (as Tiingo spells it), exchange,
    asset_type, and the first and last day of prices (start, end), sorted by ticker and
    start. A label that passed from one company to another has one row per company,
    each with its own days. Mutual funds, and prices in other currencies, are dropped.
    ETFs stay: the list files some companies as ETFs, such as IHS Markit (INFO).
    """
    path = path or TIINGO_TICKERS_ZIP
    with zipfile.ZipFile(path) as archive:
        members = archive.infolist()
        if [member.filename for member in members] != ["supported_tickers.csv"]:
            raise ValueError(f"{path.name} should hold supported_tickers.csv alone")
        if members[0].file_size > _MAX_LIST_BYTES:
            raise ValueError(f"{path.name} unpacks to {members[0].file_size:,} bytes")
        with archive.open(members[0]) as file:
            table = pd.read_csv(file, dtype=str, keep_default_na=False)
    if list(table.columns) != TIINGO_TICKER_COLUMNS:
        raise ValueError(f"{path.name} has unexpected columns: {list(table.columns)}")
    stocks = table[
        table["assetType"].isin(["Stock", "ETF"])
        & (table["priceCurrency"] == "USD")
        & (table["startDate"] != "")
        & (table["endDate"] != "")
    ]
    files = pd.DataFrame(
        {
            "ticker": stocks["ticker"],
            "exchange": stocks["exchange"],
            "asset_type": stocks["assetType"],
            "start": pd.to_datetime(stocks["startDate"], format="%Y-%m-%d"),
            "end": pd.to_datetime(stocks["endDate"], format="%Y-%m-%d"),
        }
    )
    return files.sort_values(["ticker", "start"], ignore_index=True)


def vendor_symbol(label: str) -> str:
    """The label as Tiingo spells it: a share class takes a hyphen, so BRK.B is BRK-B."""
    return label.replace(".", "-")


def read_ticker_master(path: Path | None = None) -> pd.DataFrame:
    """Read the master list that scripts/build_tickers.py saved, with its types restored."""
    path = path or TICKER_MASTER_CSV
    table = pd.read_csv(path, dtype=str, keep_default_na=False)
    if list(table.columns) != MASTER_COLUMNS:
        raise ValueError(f"{path.name} has unexpected columns: {list(table.columns)}")
    if not table["shared_symbol"].isin(["True", "False"]).all():
        raise ValueError(f"{path.name}: shared_symbol must be True or False")
    for column in ("first_day", "last_day"):
        table[column] = pd.to_datetime(table[column], format="%Y-%m-%d")
    table["spell"] = pd.array([int(s) if s else pd.NA for s in table["spell"]], dtype="Int64")
    table["days"] = table["days"].astype("int64")
    table["shared_symbol"] = table["shared_symbol"] == "True"
    return table


# The check of the master list against Tiingo's list. A week's slack: a company's last
# trade and its last day in the index can differ by a few days, as can the first ones.
COVERAGE_SLACK = pd.Timedelta(days=7)
COVERAGE_VERDICTS = {
    "covers": "a file under the symbol spans the row's days, give or take a week",
    "starts late": "the file that overlaps the row's days starts more than a week into them",
    "ends early": "the file that overlaps the row's days ends more than a week before they do",
    "partial": "the file that overlaps the row's days starts late and ends early",
    "other dates": "Tiingo's files under the symbol all lie outside the row's days",
    "no file": "Tiingo lists no US stock or ETF under the symbol",
}
COVERAGE_COLUMNS = [
    "ticker",
    "spell",
    "first_day",
    "last_day",
    "company",
    "symbol",
    "vendor",
    "files",
    "start",
    "end",
    "exchange",
    "asset_type",
    "verdict",
]
VENDOR_COVERAGE_CSV = PROCESSED_DIR / "vendor_coverage.csv"


def vendor_coverage(master: pd.DataFrame, files: pd.DataFrame) -> pd.DataFrame:
    """Check each master row's symbol against the files in Tiingo's list.

    master comes from master_list or read_ticker_master, files from read_tiingo_tickers.
    Returns one row per master row that needs prices (a duplicate needs none), in the
    master list's order: its ticker, spell, days, company and symbol; vendor, the symbol
    as Tiingo spells it; files, how many files Tiingo has under that label; the start,
    end, exchange and asset type of the file that best fits the row's days, empty when
    none overlaps them; and a verdict from COVERAGE_VERDICTS.

    Dates are all the list holds: a file that spans the right days may still hold
    another company's prices.
    """
    by_label = dict(tuple(files.groupby("ticker")))
    no_files = files.iloc[:0]
    records = []
    for row in master[master["symbol"] != ""].itertuples(index=False):
        vendor = vendor_symbol(row.symbol)
        mine = by_label.get(vendor, no_files)
        overlap = mine[(mine["start"] <= row.last_day) & (mine["end"] >= row.first_day)]
        late = overlap["start"] > row.first_day + COVERAGE_SLACK
        early = overlap["end"] < row.last_day - COVERAGE_SLACK
        best = None
        if mine.empty:
            verdict = "no file"
        elif overlap.empty:
            verdict = "other dates"
        elif (~late & ~early).any():
            best, verdict = overlap[~late & ~early].iloc[0], "covers"
        else:
            # The overlapping file that shares the most days with the row.
            ends = overlap["end"].clip(upper=row.last_day)
            span = ends - overlap["start"].clip(lower=row.first_day)
            pick = span.idxmax()
            best = overlap.loc[pick]
            verdict = {(True, False): "starts late", (False, True): "ends early"}.get(
                (bool(late[pick]), bool(early[pick])), "partial"
            )
        found = (pd.NaT, pd.NaT, "", "")
        if best is not None:
            found = (best["start"], best["end"], best["exchange"], best["asset_type"])
        row_days = (row.ticker, row.spell, row.first_day, row.last_day, row.company, row.symbol)
        records.append((*row_days, vendor, len(mine), *found, verdict))
    coverage = pd.DataFrame(records, columns=COVERAGE_COLUMNS)
    coverage["spell"] = coverage["spell"].astype("Int64")
    for column in ("start", "end"):
        coverage[column] = pd.to_datetime(coverage[column])
    return coverage


# Tiingo's API. The key goes in the Authorization header, never in the URL. Each reply
# is saved once, one file per symbol, so a rerun asks only for what is missing, and
# task 1.4's download reuses what task 1.3 fetched.
TIINGO_API = "https://api.tiingo.com/tiingo/daily"
TIINGO_META_DIR = TIINGO_DIR / "meta"
TIINGO_PRICES_DIR = TIINGO_DIR / "prices"
# Prices start two years before the study, so the formulas' look-backs of up to a year
# (250 trading days) are full on its first day.
PRICES_START = "2008-01-02"


class TiingoRefusal(RuntimeError):
    """Tiingo refused a request for a reason that stops every later one too: a bad key
    (HTTP 401 or 403) or the hourly limit (HTTP 429). status holds the HTTP status."""

    def __init__(self, message: str, status: int | None = None):
        super().__init__(message)
        self.status = status


def _tiingo_get(url: str, key: str, params: dict | None = None, session=None) -> requests.Response:
    """Send one GET request with the key in the header; raise TiingoRefusal on 401, 403, 429."""
    response = (session or requests).get(
        url,
        params=params,
        headers={"Content-Type": "application/json", "Authorization": f"Token {key}"},
        timeout=60,
    )
    if response.status_code in (401, 403, 429):
        raise TiingoRefusal(
            f"Tiingo answered HTTP {response.status_code} for {url}", response.status_code
        )
    return response


def tiingo_meta_path(symbol: str) -> Path:
    return TIINGO_META_DIR / f"{vendor_symbol(symbol)}.json"


def tiingo_prices_path(symbol: str) -> Path:
    return TIINGO_PRICES_DIR / f"{vendor_symbol(symbol)}.csv"


def download_tiingo_meta(symbol: str, key: str, session=None, refresh: bool = False) -> Path:
    """Save Tiingo's description of one symbol, unless a copy is there.

    A known symbol gives its name, exchange, and first and last day of prices; an
    unknown one (HTTP 404) is saved as {"status": 404, "detail": ...}, so a rerun does not
    ask again. Returns the file.
    """
    path = tiingo_meta_path(symbol)
    if path.exists() and not refresh:
        return path
    response = _tiingo_get(f"{TIINGO_API}/{vendor_symbol(symbol)}", key, session=session)
    if response.status_code == 404:
        meta = {"status": 404, "detail": response.text[:200]}
    else:
        response.raise_for_status()
        meta = response.json()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8", newline="\n")
    return path


def read_tiingo_meta(symbol: str) -> dict | None:
    """The saved description of one symbol, or None if it has not been asked for."""
    path = tiingo_meta_path(symbol)
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def download_tiingo_prices(
    symbol: str,
    key: str,
    session=None,
    start: str = PRICES_START,
    end: str = STUDY_END,
    refresh: bool = False,
) -> Path | None:
    """Save one symbol's daily prices from start to end as Tiingo's CSV, unless a copy is there.

    Returns the file, or None if Tiingo has no such symbol (HTTP 404). Raises ValueError
    if the reply is not a CSV of prices.
    """
    path = tiingo_prices_path(symbol)
    if path.exists() and not refresh:
        return path
    response = request_tiingo_prices(symbol, key, session=session, start=start, end=end)
    if response.status_code == 404:
        return None
    response.raise_for_status()
    return save_tiingo_prices(symbol, response)


def request_tiingo_prices(
    symbol: str, key: str, session=None, start: str = PRICES_START, end: str = STUDY_END
) -> requests.Response:
    """Ask once for one symbol's daily prices from start to end, as CSV; return the reply."""
    return _tiingo_get(
        f"{TIINGO_API}/{vendor_symbol(symbol)}/prices",
        key,
        params={"startDate": start, "endDate": end, "format": "csv"},
        session=session,
    )


def save_tiingo_prices(symbol: str, response) -> Path:
    """Save a reply as the symbol's prices file. Raise ValueError if it is not a CSV of
    prices. The reply goes to a temporary file first and is then renamed, so a save that
    is cut short leaves no file for a rerun to mistake for a finished one."""
    if not response.text.startswith("date,"):
        opening = response.text[:80]
        raise ValueError(f"Tiingo's reply for {symbol} is not a CSV of prices: {opening!r}")
    path = tiingo_prices_path(symbol)
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    part.write_bytes(response.content)
    part.replace(path)
    return path


def read_tiingo_prices(symbol: str) -> pd.DataFrame | None:
    """The saved prices of one symbol, indexed by date, or None if there are none."""
    path = tiingo_prices_path(symbol)
    if not path.exists():
        return None
    prices = pd.read_csv(path)
    dates = pd.to_datetime(prices.pop("date").str[:10], format="%Y-%m-%d")
    prices.index = pd.DatetimeIndex(dates, name="date")
    return prices


def frozen_days(prices: pd.DataFrame) -> pd.Series:
    """Mark the days on which no price moved: open, high, low and close all equal the day
    before's close.

    Tiingo fills such days with the last price when a stock is halted or has stopped
    trading: SVB's from 10 March 2023, when it was halted, and XTO's for years after its
    takeover. A price on a frozen day was never there to trade at. The first day is never
    frozen, having no day before it.
    """
    before = prices["close"].shift()
    return prices[["open", "high", "low", "close"]].eq(before, axis=0).all(axis=1)


# Task 1.4: which label to ask Tiingo for, row by row.
# Asked for a label, Tiingo serves the label's last holder (task 1.3): of the label's files
# in its list, the one that ends last. A master row is asked for under its own label when
# that file overlaps its days. The other rows are decided by hand in
# reference/vendor_labels.csv: a company that Tiingo files under another label, a label
# that passed to a later company, a file that overlaps the row but is another company's,
# a company Tiingo lacks, a file that may hold two companies' prices, which needs
# checking once it is saved, and a file whose prices were checked and are the company's
# (reports/check_labels.md).
VENDOR_LABELS_CSV = REFERENCE_DIR / "vendor_labels.csv"
VENDOR_LABEL_COLUMNS = ["ticker", "first_day", "kind", "vendor", "note"]
VENDOR_LABEL_KINDS = {
    "relabel": "Tiingo files the company under another label: ask for that one",
    "check": "ask for the label, then check whose prices came back before using them",
    "checked": "ask for the label: its prices on the row's days were checked and are the company's",
    "reused": "the label passed to a later company, and Tiingo serves only the last holder",
    "another": "the file Tiingo serves overlaps the row's days but is another company's",
    "missing": "no file in Tiingo's list holds the company's prices on the row's days",
}
_VENDOR_LABEL = r"[A-Z][A-Z0-9]*(?:-[A-Z0-9]+)*"  # as Tiingo spells it: BRK-B, CAM-RETIRED-514


def read_vendor_labels(path: Path | None = None) -> pd.DataFrame:
    """Read the hand-checked table reference/vendor_labels.csv, sorted by ticker and date.

    One row per master row that cannot simply be asked for under its own label, named by
    the master row's ticker and first day:
        kind     one of VENDOR_LABEL_KINDS
        vendor   the label to ask Tiingo for, as Tiingo spells it: required for relabel,
                 check and checked, and empty for the other kinds, which have nothing to
                 ask for
        note     the evidence, in a sentence
    Raises ValueError, naming every bad row, if a row breaks these rules or comes twice.
    """
    path = VENDOR_LABELS_CSV if path is None else Path(path)
    table = pd.read_csv(path, dtype=str, keep_default_na=False)
    if list(table.columns) != VENDOR_LABEL_COLUMNS:
        raise ValueError(f"unexpected columns in {path.name}: {list(table.columns)}")
    table["first_day"] = pd.to_datetime(table["first_day"], format="%Y-%m-%d")
    table = table.sort_values(["ticker", "first_day"], ignore_index=True)

    problems = []
    for row in table.itertuples():
        where = f"{row.ticker} from {row.first_day:%Y-%m-%d}"
        if not re.fullmatch(_TICKER, row.ticker):
            problems.append(f"{where}: {row.ticker!r} is not a ticker")
        if row.kind not in VENDOR_LABEL_KINDS:
            problems.append(f"{where}: unknown kind {row.kind!r}")
        elif (row.kind in ("relabel", "check", "checked")) != (row.vendor != ""):
            problems.append(
                f"{where}: relabel, check and checked rows, and only those, name a label"
            )
        if row.vendor and not re.fullmatch(_VENDOR_LABEL, row.vendor):
            problems.append(f"{where}: {row.vendor!r} is not a label as Tiingo spells it")
        if not row.note.strip():
            problems.append(f"{where}: the note must not be empty")
    twice = table[table.duplicated(["ticker", "first_day"])]
    for row in twice.itertuples():
        problems.append(f"{row.ticker} from {row.first_day:%Y-%m-%d}: comes more than once")
    if problems:
        raise ValueError(f"{path.name} has {len(problems)} problems:\n  " + "\n  ".join(problems))
    return table


def served_files(files: pd.DataFrame) -> pd.DataFrame:
    """The file Tiingo serves under each label: of the label's files, the one that ends
    last, and of two that end on the same day, the one that starts last.

    files comes from read_tiingo_tickers. Returns one row per label, indexed by it, with
    that file's start, end, exchange and asset_type.
    """
    last = files.sort_values(["ticker", "end", "start"]).groupby("ticker").tail(1)
    return last.set_index("ticker")[["start", "end", "exchange", "asset_type"]]


SOURCE_KINDS = {"label": "asked for under its own label", **VENDOR_LABEL_KINDS}
SOURCE_COLUMNS = [
    "ticker",
    "spell",
    "first_day",
    "last_day",
    "company",
    "symbol",
    "kind",
    "vendor",
    "start",
    "end",
    "note",
]
PRICE_SOURCES_CSV = PROCESSED_DIR / "price_sources.csv"


def price_sources(master: pd.DataFrame, files: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    """Decide which label to ask Tiingo for, for each master row that needs prices.

    master comes from read_ticker_master, files from read_tiingo_tickers and labels from
    read_vendor_labels. A row the table names takes its kind, label and note from there;
    any other row is asked for under its own symbol, as Tiingo spells it, with kind
    "label". Returns one row per master row that needs prices, in the master list's order:
    its ticker, spell, days, company and symbol; kind, one of SOURCE_KINDS; vendor, the
    label to ask for, empty when there is none; start and end, the days of the file Tiingo
    serves under that label; and the table's note.
    Raises ValueError, listing every problem, if a table row names no master row that
    needs prices, if a label to ask for is not in Tiingo's list, or if the file Tiingo
    serves under it misses the row's days: the table must decide each such row.
    """
    serving = served_files(files)
    needed = master[master["symbol"] != ""]
    keys = list(zip(needed["ticker"], needed["first_day"]))
    if len(set(keys)) != len(keys):
        raise ValueError("the master list names a ticker and first day more than once")
    decided = {(r.ticker, r.first_day): r for r in labels.itertuples(index=False)}
    problems = [
        f"{ticker} from {first:%Y-%m-%d}: the table names no master row that needs prices"
        for ticker, first in sorted(set(decided) - set(keys))
    ]

    records = []
    for row in needed.itertuples(index=False):
        where = f"{row.ticker} from {row.first_day:%Y-%m-%d}"
        entry = decided.get((row.ticker, row.first_day))
        if entry is None:
            kind, vendor, note = "label", vendor_symbol(row.symbol), ""
        else:
            kind, vendor, note = entry.kind, entry.vendor, entry.note
        start = end = pd.NaT
        if vendor and vendor not in serving.index:
            problems.append(f"{where}: Tiingo's list has no {vendor}; the table must decide it")
        elif vendor:
            start, end = serving.at[vendor, "start"], serving.at[vendor, "end"]
            if start > row.last_day or end < row.first_day:
                problems.append(
                    f"{where}: the file Tiingo serves under {vendor}"
                    f" ({start:%Y-%m-%d}..{end:%Y-%m-%d}) misses its days;"
                    " the table must decide it"
                )
        records.append(
            (row.ticker, row.spell, row.first_day, row.last_day, row.company, row.symbol,
             kind, vendor, start, end, note)
        )
    if problems:
        raise ValueError(
            f"the master list and the vendor-label table disagree ({len(problems)} problems):\n  "
            + "\n  ".join(problems)
        )
    sources = pd.DataFrame(records, columns=SOURCE_COLUMNS)
    sources["spell"] = sources["spell"].astype("Int64")
    for column in ("start", "end"):
        sources[column] = pd.to_datetime(sources[column])
    return sources


REQUEST_COLUMNS = ["vendor", "rows", "window_days", "days", "check"]


def _trading_days(dates: pd.DatetimeIndex, first, last) -> int:
    """How many of the (sorted) dates fall from first to last, both included."""
    if pd.isna(first) or pd.isna(last) or first > last:
        return 0
    return int(dates.searchsorted(last, side="right") - dates.searchsorted(first, side="left"))


def request_list(
    sources: pd.DataFrame, dates: pd.DatetimeIndex, window_end: str = PAPER_END
) -> pd.DataFrame:
    """One request per label, in the order to ask for them.

    sources comes from price_sources, and dates are the membership table's trading days.
    A label's days are the trading days on which the file Tiingo serves under it can
    price one of its rows: days inside both the row's and the file's. Returns one row per
    label that some row asks for:
        vendor       the label, as Tiingo spells it
        rows         how many master rows it serves
        window_days  its days in the paper's window, STUDY_START to window_end
        days         all its days
        check        True if one of its rows needs its prices checked once saved
    sorted by window_days and then days, largest first, then by label. The free plan's
    500 tickers a month cannot take every label at once, so the labels that price the
    paper's window come first.
    """
    dates = pd.DatetimeIndex(dates).sort_values()
    w0, w1 = pd.Timestamp(STUDY_START), pd.Timestamp(window_end)
    asked = sources[sources["vendor"] != ""]
    first = asked[["first_day", "start"]].max(axis=1)
    last = asked[["last_day", "end"]].min(axis=1)
    per_row = pd.DataFrame(
        {
            "vendor": asked["vendor"].to_numpy(),
            "days": [_trading_days(dates, a, b) for a, b in zip(first, last)],
            "window_days": [
                _trading_days(dates, max(a, w0), min(b, w1)) for a, b in zip(first, last)
            ],
            "check": (asked["kind"] == "check").to_numpy(),
        }
    )
    per_label = per_row.groupby("vendor", as_index=False).agg(
        rows=("days", "size"),
        window_days=("window_days", "sum"),
        days=("days", "sum"),
        check=("check", "any"),
    )
    order = per_label.sort_values(
        ["window_days", "days", "vendor"], ascending=[False, False, True], ignore_index=True
    )
    return order[REQUEST_COLUMNS]
