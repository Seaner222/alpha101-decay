"""Phase 1, task 1.5: clean the saved price files and store them as tables.

The tables have one row per trading day and one column per price file. The column is a
file, not a ticker, because a file is one company's unbroken history: Facebook's prices
before 9 June 2022 and Meta's after are one file, META. The trading days are the days on
which the files have prices, which are the New York Stock Exchange's.

Adjusted prices. Tiingo lists each day's cash dividend and split factor, and its adjusted
prices follow one rule: on a day with a dividend D or a split s, every earlier price is
multiplied by close / (close + D) / s, with that day's close. So an event changes the
adjusted return of its own day and no other, and a wrong event is fixed by correcting it
and applying the rule again. The cleaning does that: it applies the hand-checked fixes in
reference/price_fixes.csv to the events, then rebuilds the adjustment from them.

Volume is adjusted for splits only. Tiingo also scales it down before large payouts,
which would make volume seem to fall on the day of a spin-off.

Empty cells. A day on which open, high, low and close all repeat the day before's close
is a missing bar (data.frozen_days), so its prices and volume are left empty, as are the
days the fixes blank. A day that a file has no row for stays empty.

The factor tables. An adjusted price depends on the dividends and splits that came after
it, so comparing adjusted price levels across stocks on a day uses the future. The
factors let a later step see prices as they stood on a day t: divide an earlier day's
adjusted price by day t's factor.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from alpha101.config import PROCESSED_DIR, REFERENCE_DIR, STUDY_END
from alpha101.data import _VENDOR_LABEL, PRICES_START, frozen_days

# The columns of a Tiingo price file after its date.
PRICE_FILE_COLUMNS = [
    "close", "high", "low", "open", "volume",
    "adjClose", "adjHigh", "adjLow", "adjOpen", "adjVolume", "divCash", "splitFactor",
]
# One Parquet table per field in data/processed/, rows = trading days, columns = files.
FIELDS = [
    "open", "high", "low", "close", "volume", "dollar_volume", "price_factor", "volume_factor"
]
MEMBER = "member"  # the table of the days each file's company was in the index
EMPTIED = FIELDS[:6]  # the fields left empty on an empty day; the factors are kept
# The rows of price_sources whose file the tables use: asked for under their own label,
# under another label, or checked. A row of kind "check" waits until its file is checked.
PRICED_KINDS = ("label", "relabel", "checked")


def table_path(field: str, folder: Path | None = None) -> Path:
    """Where a field's table is saved: <folder>/<field>.parquet, in data/processed/ by default."""
    return (PROCESSED_DIR if folder is None else Path(folder)) / f"{field}.parquet"


def trading_days(
    prices: dict[str, pd.DataFrame], start: str = PRICES_START, end: str = STUDY_END
) -> pd.DatetimeIndex:
    """The trading calendar: every day from start to end on which a file has prices.

    prices maps each file's label to its prices, indexed by date. Raises ValueError if a day
    falls on a weekend, or if fewer than half of the files whose span covers a day have a
    row for it: a stray row, not a day on which the market traded.
    """
    frames = [frame for frame in prices.values() if len(frame)]
    if not frames:
        raise ValueError("no file has prices")
    stamps = pd.DatetimeIndex(np.concatenate([frame.index.to_numpy() for frame in frames]))
    rows = stamps.value_counts().sort_index()
    rows = rows[(rows.index >= pd.Timestamp(start)) & (rows.index <= pd.Timestamp(end))]
    days = pd.DatetimeIndex(rows.index, name="date")

    problems = [f"{day:%Y-%m-%d} is a weekend day" for day in days[days.day_of_week >= 5]]
    # How many files span each day: those that start on or before it, less those that end
    # before it.
    firsts = pd.DatetimeIndex([frame.index[0] for frame in frames]).sort_values()
    lasts = pd.DatetimeIndex([frame.index[-1] for frame in frames]).sort_values()
    spanning = firsts.searchsorted(days, side="right") - lasts.searchsorted(days, side="left")
    have = rows.to_numpy()
    thin = have * 2 < spanning
    for day, count, span in zip(days[thin], have[thin], spanning[thin]):
        problems.append(f"{day:%Y-%m-%d}: only {count} of the {span} files that span it have a row")
    if problems:
        raise ValueError("the files' days are not a trading calendar:\n  " + "\n  ".join(problems))
    return days


def price_factor(close: pd.Series, dividend: pd.Series, split: pd.Series) -> pd.Series:
    """The adjustment factor of one file, from its events: adjusted price = price x factor.

    The factor is 1 on the file's last day. On a day with a dividend or a split, the factor
    of every earlier day is multiplied by close / (close + dividend) / split, with that
    day's close: Tiingo's own rule.
    """
    step = (close / (close + dividend) / split).to_numpy(dtype=float)
    from_here = np.cumprod(step[::-1])[::-1]  # the product of the steps from each day on
    return pd.Series(np.append(from_here[1:], 1.0), index=close.index, name="price_factor")


def volume_factor(split: pd.Series) -> pd.Series:
    """The volume factor of one file, from its splits alone: adjusted volume = volume x factor.

    The factor is 1 on the file's last day, and a split multiplies the factor of every
    earlier day by the split.
    """
    from_here = np.cumprod(split.to_numpy(dtype=float)[::-1])[::-1]
    return pd.Series(np.append(from_here[1:], 1.0), index=split.index, name="volume_factor")


def rule_misses(prices: pd.DataFrame, tolerance: float = 1e-6) -> pd.DataFrame:
    """The days on which Tiingo's own adjustment breaks its rule.

    Tiingo's factor is adjClose / close. From one day to the next it should change only by
    the rule's step, close / (close + dividend) / split, which is 1 on a day with no event.
    Returns the days on which the two differ by more than tolerance: date, dividend, split,
    tiingo_step and rule_step. On such a day the rebuilt factor follows the rule.
    """
    factor = prices["adjClose"] / prices["close"]
    tiingo = factor.shift() / factor
    rule = prices["close"] / (prices["close"] + prices["divCash"]) / prices["splitFactor"]
    off = (tiingo / rule - 1).abs() > tolerance
    misses = pd.DataFrame(
        {
            "dividend": prices["divCash"],
            "split": prices["splitFactor"],
            "tiingo_step": tiingo,
            "rule_step": rule,
        }
    )[off]
    return misses.rename_axis("date").reset_index()


# The screen. Most events are right; these rules pick out the ones a person must look at.
# They look only at the days that matter: a row's days in the index, the LOOK_BACK trading
# days before its first day, which the formulas' look-backs reach, and the AHEAD trading
# days after its last, whose opens the forward returns of its last days reach (task 3.1).
# R3 looks at the EDGE days from its first day and after its last.
LOOK_BACK = 250
AHEAD = 2
EDGE = 5
SCREEN_RULES = {
    "R1": "a dividend of 5% or more of the close before, which the close did not fall by half of",
    "R2": "a dividend of 5% or more, or a split, on a day whose adjusted return is beyond 10%",
    "R3": "an adjusted move beyond 20% with no event, in the 5 days from a row's first day"
    " or in the 5 after its last: where a file may join two companies",
    "R4": "a split that is no simple ratio: no number of old shares up to 20 makes the new"
    " ones whole, as when a spin-off is filed as a split",
}
SCREEN_COLUMNS = [
    "file", "date", "rules", "where", "close_before", "close", "dividend", "split", "adjusted"
]


def _simple_ratio(split: np.ndarray) -> np.ndarray:
    old = np.arange(1, 21)
    new = split[:, None] * old[None, :]
    return (np.abs(new - np.round(new)) < 1e-4).any(axis=1)


def screen_events(
    file: str, prices: pd.DataFrame, rows: pd.DataFrame, dates: pd.DatetimeIndex
) -> pd.DataFrame:
    """Flag the days of one file whose event, or move without one, needs a person's look.

    prices is the file, rows the rows of price_sources it serves (first_day and last_day),
    and dates the trading calendar. Returns one row per flagged day, by date (SCREEN_COLUMNS):
    rules, the SCREEN_RULES it breaks joined by "+"; where, "member" for a day in the index,
    "look-back" for one of the LOOK_BACK days before, or "after" for one after the row's
    last day; the close before and the close; the listed dividend and split; and the day's
    adjusted return under the rule.
    """
    close, dividend, split = prices["close"], prices["divCash"], prices["splitFactor"]
    before = close.shift()
    share = dividend / before
    adjusted = (close + dividend) * split / before - 1
    price_move = close * split / before - 1  # the move of the price alone, across a split
    big = share >= 0.05
    rules = {
        "R1": big & (price_move > -share * split / 2),
        "R2": (big | (split != 1)) & (adjusted.abs() >= 0.10),
        "R3": (dividend == 0) & (split == 1) & (adjusted.abs() >= 0.20),
        "R4": pd.Series(~_simple_ratio(split.to_numpy(dtype=float)), index=prices.index),
    }

    member = pd.Series(False, index=prices.index)
    look_back = member.copy()
    ahead = member.copy()
    edges = member.copy()
    for row in rows.itertuples():
        first = dates.searchsorted(row.first_day)
        after = dates.searchsorted(row.last_day, side="right")
        member |= prices.index.isin(dates[first:after])
        look_back |= prices.index.isin(dates[max(0, first - LOOK_BACK):first])
        ahead |= prices.index.isin(dates[after:after + AHEAD])
        edges |= prices.index.isin(dates[first:first + EDGE].append(dates[after:after + EDGE]))
    matters = member | look_back | ahead
    where = {"R1": matters, "R2": matters, "R3": edges, "R4": matters}
    broken = pd.DataFrame({rule: rules[rule].fillna(False) & where[rule] for rule in rules})
    flagged = broken.any(axis=1)
    records = []
    for day in prices.index[flagged]:
        names = "+".join(rule for rule in rules if broken.at[day, rule])
        place = "member" if member[day] else "look-back" if look_back[day] else "after"
        records.append((file, day, names, place, before[day], close[day], dividend[day],
                         split[day], adjusted[day]))
    return pd.DataFrame(records, columns=SCREEN_COLUMNS)


# The fix table: a person's decision about each flagged event, and any other event or day
# found wrong. It is written by hand, so it lives in reference/, which git keeps.
PRICE_FIXES_CSV = REFERENCE_DIR / "price_fixes.csv"
PRICE_FIX_COLUMNS = [
    "file", "date", "fix", "dividend", "split", "was_dividend", "was_split", "note"
]
PRICE_FIX_KINDS = {
    "keep": "the day is right as the file has it: its event, or its move without one",
    "drop": "the listed dividend and split never happened: remove them",
    "set": "the day's event is the dividend and split given, not the listed ones",
    "spinoff": "the listed split is a spin-off: count it as the dividend that moves prices"
    " the same way, (close + dividend) x split - close, so volume is not scaled",
    "blank": "the day's prices cannot be trusted: leave them empty",
}
EVENT_FIXES = ("keep", "drop", "set", "spinoff")


def read_price_fixes(path: Path | None = None) -> pd.DataFrame:
    """Read the hand-checked fix table, reference/price_fixes.csv, sorted by file and date.

    One row per decision about one day of one file:
        file          the file's label, as Tiingo spells it
        date          the day
        fix           one of PRICE_FIX_KINDS
        dividend      for a set row, and only for one, the day's dividend and split
        split
        was_dividend  what the file lists that day, so that the build can tell when a new
        was_split     download has changed it: the day must then be looked at again
        note          the evidence, in a sentence
    A day has at most one event decision (keep, drop, set or spinoff) and at most one blank.
    Raises ValueError, naming every bad row, if a row breaks these rules.
    """
    path = PRICE_FIXES_CSV if path is None else Path(path)
    table = pd.read_csv(path, dtype=str, keep_default_na=False)
    if list(table.columns) != PRICE_FIX_COLUMNS:
        raise ValueError(f"unexpected columns in {path.name}: {list(table.columns)}")
    table["date"] = pd.to_datetime(table["date"], format="%Y-%m-%d")

    problems = []
    for column in ("dividend", "split", "was_dividend", "was_split"):
        text = table[column]
        values = pd.to_numeric(text.where(text != ""), errors="coerce")
        for i in table.index[(text != "") & values.isna()]:
            where = f"{table.at[i, 'file']} on {table.at[i, 'date']:%Y-%m-%d}"
            problems.append(f"{where}: {column} {text[i]!r} is not a number")
        table[column] = values
    for row in table.itertuples():
        where = f"{row.file} on {row.date:%Y-%m-%d}"
        if not re.fullmatch(_VENDOR_LABEL, row.file):
            problems.append(f"{where}: {row.file!r} is not a label as Tiingo spells it")
        if row.fix not in PRICE_FIX_KINDS:
            problems.append(f"{where}: unknown fix {row.fix!r}")
        if pd.isna(row.was_dividend) or pd.isna(row.was_split):
            problems.append(f"{where}: was_dividend and was_split must be given")
        given = (pd.notna(row.dividend), pd.notna(row.split))
        if (row.fix == "set") != any(given) or (row.fix == "set" and not all(given)):
            problems.append(f"{where}: set rows, and only those, give a dividend and a split")
        elif row.fix == "set" and not (row.dividend >= 0 and row.split > 0):
            problems.append(f"{where}: a dividend must not be negative, nor a split 0 or less")
        if row.fix == "drop" and row.was_dividend == 0 and row.was_split == 1:
            problems.append(f"{where}: the file lists no event to drop")
        if row.fix == "spinoff" and row.was_split == 1:
            problems.append(f"{where}: a spinoff row needs a listed split")
        if not row.note.strip():
            problems.append(f"{where}: the note must not be empty")
    decision = np.where(table["fix"] == "blank", "blank", "event")
    twice = table[table.assign(decision=decision).duplicated(["file", "date", "decision"])]
    for row in twice.itertuples():
        problems.append(f"{row.file} on {row.date:%Y-%m-%d}: decided more than once")
    if problems:
        raise ValueError(f"{path.name} has {len(problems)} problems:\n  " + "\n  ".join(problems))
    return table.sort_values(["file", "date", "fix"], ignore_index=True)


def fixed_events(prices: pd.DataFrame, fixes: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Apply one file's fixes to its events.

    prices is the file and fixes its rows of the fix table. Returns the events, with
    columns dividend and split and one row per day of the file, and a Series that is True
    on the days to blank. Raises ValueError, naming every bad row, if a fix names a day the
    file lacks, or if the file no longer lists what the fix says it did.
    """
    events = pd.DataFrame(
        {"dividend": prices["divCash"].astype(float), "split": prices["splitFactor"].astype(float)}
    )
    blank = pd.Series(False, index=prices.index, name="blank")
    problems = []
    for row in fixes.itertuples():
        where = f"{row.file} on {row.date:%Y-%m-%d}"
        if row.date not in prices.index:
            problems.append(f"{where}: the file has no such day")
            continue
        listed = prices.at[row.date, "divCash"], prices.at[row.date, "splitFactor"]
        if not np.allclose(listed, (row.was_dividend, row.was_split), rtol=1e-9, atol=1e-9):
            problems.append(
                f"{where}: the file lists dividend {listed[0]:g} and split {listed[1]:g},"
                f" not {row.was_dividend:g} and {row.was_split:g}; look at the day again"
            )
            continue
        if row.fix == "drop":
            events.loc[row.date] = (0.0, 1.0)
        elif row.fix == "set":
            events.loc[row.date] = (row.dividend, row.split)
        elif row.fix == "spinoff":
            close = prices.at[row.date, "close"]
            events.loc[row.date] = ((close + listed[0]) * listed[1] - close, 1.0)
        elif row.fix == "blank":
            blank[row.date] = True
    if problems:
        raise ValueError("the fix table does not fit the files:\n  " + "\n  ".join(problems))
    return events, blank


def clean_file(prices: pd.DataFrame, events: pd.DataFrame, blank: pd.Series) -> pd.DataFrame:
    """One file's cleaned fields, one row per day of the file:
        open, high, low, close  adjusted prices: the file's prices x price_factor
        volume                  shares traded, adjusted for splits: volume x volume_factor
        dollar_volume           the close x the shares traded, both as they were that day
        price_factor            from the events, by price_factor
        volume_factor           from the splits, by volume_factor
        frozen                  True on a frozen day: a missing bar
        empty                   True on the days left empty: frozen days and blanked ones
    events and blank come from fixed_events. On an empty day the first six fields are NaN.
    """
    prices_factor = price_factor(prices["close"], events["dividend"], events["split"])
    shares_factor = volume_factor(events["split"])
    frozen = frozen_days(prices)
    empty = frozen | blank
    cleaned = pd.DataFrame(
        {
            "open": prices["open"] * prices_factor,
            "high": prices["high"] * prices_factor,
            "low": prices["low"] * prices_factor,
            "close": prices["close"] * prices_factor,
            "volume": prices["volume"] * shares_factor,
            "dollar_volume": prices["close"] * prices["volume"],
            "price_factor": prices_factor,
            "volume_factor": shares_factor,
        }
    ).astype(float)
    cleaned.loc[empty, EMPTIED] = np.nan
    cleaned["frozen"] = frozen
    cleaned["empty"] = empty
    return cleaned


def member_table(
    sources: pd.DataFrame, dates: pd.DatetimeIndex, files: list[str]
) -> pd.DataFrame:
    """Trading days x files: True on the days the company a file serves was in the index.

    sources comes from data.price_sources. A row counts if its kind is one of PRICED_KINDS
    and its file is among files. Raises ValueError if two rows that share a file overlap.
    """
    dates = pd.DatetimeIndex(dates, name="date")
    rows = sources[sources["kind"].isin(PRICED_KINDS) & sources["vendor"].isin(files)]
    rows = rows.sort_values(["vendor", "first_day"])
    clash = rows["vendor"].eq(rows["vendor"].shift()) & (
        rows["first_day"] <= rows["last_day"].shift()
    )
    if clash.any():
        raise ValueError(
            "rows that share a file overlap: "
            + ", ".join(f"{r.vendor} from {r.first_day:%Y-%m-%d}" for r in rows[clash].itertuples())
        )
    member = np.zeros((len(dates), len(files)), dtype=bool)
    column = {file: j for j, file in enumerate(files)}
    for row in rows.itertuples():
        first = dates.searchsorted(row.first_day)
        after = dates.searchsorted(row.last_day, side="right")
        member[first:after, column[row.vendor]] = True
    return pd.DataFrame(member, index=dates, columns=pd.Index(files, name="file"))


def wide_tables(cleaned: dict[str, pd.DataFrame], dates: pd.DatetimeIndex) -> dict[str, pd.DataFrame]:
    """Put the files' cleaned fields side by side: one table per field of FIELDS, with the
    trading days as rows and the files, in the order given, as columns."""
    dates = pd.DatetimeIndex(dates, name="date")
    tables = {}
    for field in FIELDS:
        table = pd.DataFrame({file: frame[field] for file, frame in cleaned.items()})
        table = table.reindex(dates)
        table.columns.name = "file"
        tables[field] = table
    return tables
