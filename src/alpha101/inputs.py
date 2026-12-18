"""Phase 2, task 2.2: the formulas' inputs, loaded from the tables of task 1.5.

load_inputs reads the nine tables that scripts/build_prices.py saves in data/processed/,
one row per trading day and one column per price file, checks that they fit together,
and adds what the formulas use besides the prices and volume:
    returns   the close-to-close return of the adjusted close, so dividends and splits
              count; empty on a day whose close, or the day before's, is missing
    vwap      the typical price, (high + low + close) / 3, which stands in for the
              volume-weighted average price that free data lacks (task 2.1)
    adv       adv{d} for each window d in ADV_WINDOWS: the mean dollar volume of the last
              d days, which needs a dollar volume on ADV_COVERAGE of them
    universe  True on the days a file's company was in the index
Only rank and the other cross-sectional operators use the universe. Prices are not masked,
so a company that joins the index brings its earlier prices to the look-backs. The tables
start two years before the study, on data.PRICES_START, so that the look-backs have history
on its first day. No file is a member then, so on those warm-up days the universe is the
first study day's members, which gives the ranks inside a look-back a cross-section.

Prices as they stood on a day. The stored prices are adjusted to each file's last day, so
they use dividends and splits that came later: Apple's adjusted close on 4 January 2010 is
$6.40, against the $214.01 it traded at. A return, or a ratio of two prices of one stock,
is the same either way, but a comparison of price levels or volumes across stocks is not.
Inputs.as_of(day) gives every price and volume as it stood on that day.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from alpha101.clean import FIELDS, MEMBER, table_path
from alpha101.config import STUDY_START

# The windows d of the adv{d} that the formulas use, as reference/alpha_tags.csv lists them,
# and the share of a window's days that must have a dollar volume for its mean to count.
ADV_WINDOWS = (5, 10, 15, 20, 30, 40, 50, 60, 81, 120, 150, 180)
ADV_COVERAGE = 0.75


def typical_price(high: pd.DataFrame, low: pd.DataFrame, close: pd.DataFrame) -> pd.DataFrame:
    """The typical price, (high + low + close) / 3, which stands in for vwap."""
    return (high + low + close) / 3


def daily_returns(close: pd.DataFrame) -> pd.DataFrame:
    """Each day's close-to-close return: close / the day before's close - 1.

    With adjusted closes it counts dividends and splits. It is empty when either close is,
    since a return across a missing day would put two days' move in one.
    """
    return close / close.shift() - 1


def mean_dollar_volume(
    dollar_volume: pd.DataFrame, d: int, coverage: float = ADV_COVERAGE
) -> pd.DataFrame:
    """adv{d}: each day's mean dollar volume over the last d trading days, that day included.

    The mean counts if at least coverage of the d days have a dollar volume, so that one
    missing day does not empty every window that holds it. The dollar volume is as traded,
    so it needs no adjustment. Raises ValueError if d is not a whole number of days, 1 or more.
    """
    if not isinstance(d, (int, np.integer)) or d < 1:
        raise ValueError(f"a window must be a whole number of days, 1 or more, not {d!r}")
    return dollar_volume.rolling(int(d), min_periods=math.ceil(coverage * d)).mean()


def fill_warm_up(member: pd.DataFrame, study_start: str = STUDY_START) -> pd.DataFrame:
    """The universe: the member table, with every day before study_start given the members
    of the study's first trading day, the first on or after study_start.

    No file is a member before the study starts, so without this the warm-up days, which
    the look-backs reach back to, would have nothing to rank. Raises ValueError if no
    trading day falls on or after study_start.
    """
    first = member.index.searchsorted(pd.Timestamp(study_start))
    if first == len(member.index):
        raise ValueError(f"no trading day falls on or after {study_start}")
    values = member.to_numpy(copy=True)
    values[:first] = values[first]
    return pd.DataFrame(values, index=member.index, columns=member.columns)


@dataclass(frozen=True, eq=False)
class Inputs:
    """The formulas' inputs. Every table has the trading days as rows and the price files
    as columns, the same in all of them:
        open, high, low, close  prices, adjusted for the dividends and splits up to the
                                file's last day, or up to the day given to as_of
        volume                  shares traded, adjusted in the same way for splits only
        vwap                    the typical price
        returns                 the close-to-close return
        dollar_volume           the close times the shares traded, both as they were
        adv                     adv{d} by window: {d: table}
        universe                True on the days the file's company was in the index,
                                and on the warm-up days for the study's first members
        price_factor            adjusted price = price as traded x price_factor; a day
                                without a row takes the day before's, as no event falls on it
        volume_factor           adjusted volume = shares traded x volume_factor, likewise
    """

    open: pd.DataFrame
    high: pd.DataFrame
    low: pd.DataFrame
    close: pd.DataFrame
    volume: pd.DataFrame
    vwap: pd.DataFrame
    returns: pd.DataFrame
    dollar_volume: pd.DataFrame
    adv: dict[int, pd.DataFrame]
    universe: pd.DataFrame
    price_factor: pd.DataFrame
    volume_factor: pd.DataFrame

    def __repr__(self) -> str:
        days, files = self.close.shape
        dates = self.close.index
        span = f", {dates[0]:%Y-%m-%d} to {dates[-1]:%Y-%m-%d}" if days else ""
        return f"Inputs({days} days x {files} files{span}, adv {sorted(self.adv)})"

    def as_of(self, day, days: int | None = None) -> Inputs:
        """The inputs as they stood after the close of day.

        Keeps the trading days up to and including day, or only the last days of them, and
        divides every price by day's price factor and the volume by its volume factor. So
        day's own prices are the ones traded that day, and an earlier day's are adjusted
        for the dividends and splits up to day and for none after it. Returns, the dollar
        volume, adv and the universe need no such step: they keep their values from the
        full history, so the first row of a short slice keeps its return and its adv. The
        factors are divided too, so that as_of can be applied again for an earlier day.
        Raises ValueError if day is not one of the trading days, or if days is less than 1.
        """
        dates = self.close.index
        stamp = pd.Timestamp(day)
        if stamp not in dates:
            raise ValueError(f"{stamp:%Y-%m-%d} is not one of the tables' trading days")
        if days is not None and days < 1:
            raise ValueError(f"days must be 1 or more, not {days}")
        end = dates.get_loc(stamp) + 1
        rows = slice(0 if days is None else max(0, end - days), end)
        price_base = self.price_factor.iloc[end - 1]
        volume_base = self.volume_factor.iloc[end - 1]

        def prices(table: pd.DataFrame) -> pd.DataFrame:
            return table.iloc[rows].div(price_base, axis="columns")

        def volumes(table: pd.DataFrame) -> pd.DataFrame:
            return table.iloc[rows].div(volume_base, axis="columns")

        return Inputs(
            open=prices(self.open),
            high=prices(self.high),
            low=prices(self.low),
            close=prices(self.close),
            volume=volumes(self.volume),
            vwap=prices(self.vwap),
            returns=self.returns.iloc[rows],
            dollar_volume=self.dollar_volume.iloc[rows],
            adv={d: table.iloc[rows] for d, table in self.adv.items()},
            universe=self.universe.iloc[rows],
            price_factor=prices(self.price_factor),
            volume_factor=volumes(self.volume_factor),
        )


def load_inputs(
    folder: Path | None = None,
    study_start: str = STUDY_START,
    adv_windows: tuple[int, ...] = ADV_WINDOWS,
) -> Inputs:
    """Load the tables of scripts/build_prices.py and add the formulas' other inputs.

    folder holds the tables, data/processed/ by default; study_start is the study's first
    day, and the days before it are the warm-up; adv_windows are the windows of adv to add.
    Raises FileNotFoundError, naming the missing tables, if any has not been built, and
    ValueError, naming every problem, if they do not fit together: each table must have the
    same days as close, in order and each once, and the same files, each once; member must
    hold True or False and the rest floats; and study_start must fall within the days.
    """
    paths = {name: table_path(name, folder) for name in FIELDS + [MEMBER]}
    missing = [path.name for path in paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            f"no {', '.join(missing)} in {paths[MEMBER].parent}: run scripts/build_prices.py"
        )
    tables = {name: pd.read_parquet(path) for name, path in paths.items()}
    problems = _table_problems(tables, study_start)
    if problems:
        raise ValueError("the tables do not fit together:\n  " + "\n  ".join(problems))

    high, low, close = tables["high"], tables["low"], tables["close"]
    return Inputs(
        open=tables["open"],
        high=high,
        low=low,
        close=close,
        volume=tables["volume"],
        vwap=typical_price(high, low, close),
        returns=daily_returns(close),
        dollar_volume=tables["dollar_volume"],
        adv={d: mean_dollar_volume(tables["dollar_volume"], d) for d in adv_windows},
        universe=fill_warm_up(tables[MEMBER], study_start),
        price_factor=tables["price_factor"].ffill(),
        volume_factor=tables["volume_factor"].ffill(),
    )


def _table_problems(tables: dict[str, pd.DataFrame], study_start: str) -> list[str]:
    """What keeps the tables from fitting together, one line per problem; see load_inputs."""
    days, files = tables["close"].index, tables["close"].columns
    problems = []
    if not isinstance(days, pd.DatetimeIndex) or days.empty:
        problems.append("close: its rows are not trading days")
    elif not (days.is_monotonic_increasing and days.is_unique):
        problems.append("close: its days are not in order, each once")
    elif not days[0] <= pd.Timestamp(study_start) <= days[-1]:
        problems.append(
            f"the study's first day, {study_start}, is not within the days,"
            f" {days[0]:%Y-%m-%d} to {days[-1]:%Y-%m-%d}"
        )
    if not files.is_unique:
        problems.append("close: a file comes more than once")
    for name, table in tables.items():
        if not table.index.equals(days):
            problems.append(f"{name}: its days are not close's")
        if not table.columns.equals(files):
            problems.append(f"{name}: its files are not close's")
        if name == MEMBER:
            if not all(pd.api.types.is_bool_dtype(dtype) for dtype in table.dtypes):
                problems.append(f"{name}: its values are not all True or False")
        elif not all(pd.api.types.is_float_dtype(dtype) for dtype in table.dtypes):
            problems.append(f"{name}: its values are not all floats")
    return problems
