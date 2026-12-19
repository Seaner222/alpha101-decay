"""Phase 2: the paper's operators, on tables with a row per trading day and a column per file.

Time-series operators (task 2.3) work down each column: on each day they look at that file's
last d rows, today included, and return one number, so none of them sees a later day.
Cross-sectional operators (task 2.4) work across each row: on each day they compare the files
in the universe that day, the companies then in the index, and give every other file no
value. Element-wise operators work on each value alone. Definitions follow Appendix A of the
paper; where it leaves a choice open, this module says which it takes.

Windows. d counts trading days, that is rows. A non-integer d means floor(d) days, as the
paper says, and a window of less than one day raises ValueError.

Missing days. An operator over a window uses the window's days that have a value, as long as
at least COVERAGE of its days do, the rule adv{d} follows in inputs.py; otherwise its value
is missing. Where it adds days up (ts_sum, product, decay_linear), a missing day counts as
the average of the days present, so that a gap leaves the scale alone. delay and delta need
the day they point to, and ts_rank needs today's value.

Infinities. Every operator treats an infinity in its input as a missing value and never
returns one: where its result would not be a finite number, such as the log of 0 or 0 to a
negative power, the value is missing. The day's lowest member has a rank of 0, which six
formulas take the log of, divide by or raise to a power that can be negative, and the
formulas' own divisions can divide by zero; under this rule such a value is missing, and
the rules on missing values above decide the rest.

Choices the paper leaves open:
    ts_argmax, ts_argmin  how many days ago the max or min was: 0 if today, as WorldQuant's
                          BRAIN platform counts; a tie goes to the latest of the tied days
    ts_rank, rank         where a value falls among the window's days, or the day's
                          members: 0 if lowest and 1 if highest, (rank - 1) / (n - 1) for n
                          values, ties averaged
    stddev, covariance    divide by n - 1, for the n days present
    flat windows          where every value present in either series is the same, stddev,
                          covariance and correlation are 0: a series that does not move
                          does not move with another (correlation would divide 0 by 0)
    correlation           rounded to CORRELATION_DECIMALS places, so that two correlations
                          equal in exact arithmetic tie instead of being put in order by
                          rounding; the correlation of two runs of ts_rank values, which
                          take only a few values, often repeats exactly
    signedpower           sign(x) |x|^a, as the name says; the paper writes x^a, which
                          agrees wherever the formulas use it, since their x is never negative

Every sum over a window, the means inside stddev, covariance and correlation included, is
added up from that window's own days, in the same order wherever the window sits, so a value
depends on its window alone and not on the rows before it. Running sums, which add the day
entering a window and take away the day leaving it, are faster but carry rounding from
earlier rows into later windows. On the price tables, FRCB's adv20 fell from billions of
dollars to hundreds, and running sums gave its 10-day correlation with the close as -16.9,
against -0.39. Rounding too small to matter in one value can still decide the order of two
values that are equal in exact arithmetic, which ts_rank and rank then turn into large
differences: with running means, 13 of the formulas gave a day different values depending
on how much history came before it. stddev, covariance and correlation take two passes over
each window: its means first, then the deviations from them.

In the formulas, sum(x, d) is ts_sum, abs(x) is absolute, and min(x, d) and max(x, d) are
ts_min and ts_max.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import bottleneck as bn
import numpy as np
import pandas as pd

# The share of a window's days that must have a value for an operator over it to have one,
# the same share as inputs.ADV_COVERAGE.
COVERAGE = 0.75
# The decimal places a correlation is rounded to: far more than any formula can use, far
# fewer than the 16 or so at which rounding noise sits.
CORRELATION_DECIMALS = 12


def window_days(d) -> int:
    """The number of trading days in a window of d days: floor(d), since the paper takes a
    non-integer d to mean floor(d). Raises ValueError unless d is a number, 1 or more."""
    if isinstance(d, (bool, np.bool_)) or not isinstance(
        d, (int, float, np.integer, np.floating)
    ):
        raise ValueError(f"a window must be a number of days, not {d!r}")
    if isinstance(d, (float, np.floating)) and not math.isfinite(d):
        raise ValueError(f"a window must be a finite number of days, not {d!r}")
    if d < 1:
        raise ValueError(f"a window must be 1 day or more, not {d!r}")
    return int(math.floor(d))


def min_days(days: int) -> int:
    """How many of a window's days must have a value for an operator over it to have one:
    COVERAGE of them, rounded up."""
    return math.ceil(COVERAGE * days)


# Time series: each file's last d days.


def delay(x: pd.DataFrame, d) -> pd.DataFrame:
    """x d days ago: each column moved down d rows, so the first d rows are missing."""
    days = window_days(d)
    values = _values(x)
    out = np.full(values.shape, np.nan)
    if days < len(values):
        out[days:] = values[: len(values) - days]
    return _frame(out, x)


def delta(x: pd.DataFrame, d) -> pd.DataFrame:
    """Today's x minus x d days ago; missing if either is."""
    return _frame(_values(x) - delay(x, d).to_numpy(), x)


def ts_sum(x: pd.DataFrame, d) -> pd.DataFrame:
    """The sum of x over the last d days, the paper's sum(x, d). With days missing, it is d
    times the mean of the days present."""
    days = window_days(d)
    values = _values(x)
    present = ~np.isnan(values)
    total = _window_sum(np.where(present, values, 0.0), days)
    count = _window_sum(present.astype(float), days)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        out = days * (total / count)
    out[count < min_days(days)] = np.nan
    return _frame(out, x)


def product(x: pd.DataFrame, d) -> pd.DataFrame:
    """The product of x over the last d days. With days missing, each counts as the geometric
    mean of the days present: the product P of the n days present becomes sign(P) |P|^(d/n)."""
    days = window_days(d)
    values = _values(x)
    rows = len(values)
    present = ~np.isnan(values)
    filled = np.where(present, values, 1.0)
    prod = np.ones(values.shape)
    count = np.zeros(values.shape)
    for k in range(min(days, rows)):  # the day k days ago
        prod[k:] *= filled[: rows - k]
        count[k:] += present[: rows - k]
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        out = np.sign(prod) * np.abs(prod) ** (days / count)
    out[count < min_days(days)] = np.nan
    return _frame(out, x)


def stddev(x: pd.DataFrame, d) -> pd.DataFrame:
    """The standard deviation of x over the last d days, dividing by n - 1 for the n days
    present: 0 if they all have the same value, missing if fewer than 2 have one."""
    days = window_days(d)
    spread = _spread(_values(x), None, days)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.sqrt(spread.aa / (spread.n - 1))
    out[spread.flat] = 0.0
    out[spread.n < max(min_days(days), 2)] = np.nan
    return _frame(out, x)


def covariance(x: pd.DataFrame, y: pd.DataFrame, d) -> pd.DataFrame:
    """The covariance of x and y over the last d days on which both have a value, dividing
    by n - 1 for the n such days: 0 if either has the same value on all of them."""
    days = window_days(d)
    spread = _spread(*_pair(x, y), days)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = spread.ab / (spread.n - 1)
    out[spread.flat] = 0.0
    out[spread.n < max(min_days(days), 2)] = np.nan
    return _frame(out, x)


def correlation(x: pd.DataFrame, y: pd.DataFrame, d) -> pd.DataFrame:
    """The correlation of x and y over the last d days on which both have a value, rounded to
    CORRELATION_DECIMALS places. 0 if either has the same value on all of those days: it
    does not move, so the two do not move together."""
    days = window_days(d)
    spread = _spread(*_pair(x, y), days)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        out = spread.ab / np.sqrt(spread.aa * spread.bb)
    out = np.clip(np.where(np.isfinite(out), out, np.nan), -1.0, 1.0)
    out = np.round(out, CORRELATION_DECIMALS)
    out[spread.flat] = 0.0
    out[spread.n < max(min_days(days), 2)] = np.nan
    return _frame(out, x)


def ts_min(x: pd.DataFrame, d) -> pd.DataFrame:
    """The lowest x of the last d days."""
    return _frame(_move(x, d, bn.move_min), x)


def ts_max(x: pd.DataFrame, d) -> pd.DataFrame:
    """The highest x of the last d days."""
    return _frame(_move(x, d, bn.move_max), x)


def ts_argmin(x: pd.DataFrame, d) -> pd.DataFrame:
    """How many days ago x was at its lowest of the last d days: 0 if today, d - 1 at most.
    A tie goes to the latest of the tied days."""
    return _frame(_move(x, d, bn.move_argmin), x)


def ts_argmax(x: pd.DataFrame, d) -> pd.DataFrame:
    """How many days ago x was at its highest of the last d days: 0 if today, d - 1 at most.
    A tie goes to the latest of the tied days."""
    return _frame(_move(x, d, bn.move_argmax), x)


def ts_rank(x: pd.DataFrame, d) -> pd.DataFrame:
    """Where today's x falls among the last d days' values: 0 if it is the lowest and 1 if the
    highest, (rank - 1) / (n - 1) for the n days present, with tied values sharing their
    average rank. Missing if today's x is; 0.5 if today is the only day present."""
    return _frame((_move(x, d, bn.move_rank) + 1) / 2, x)


def decay_linear(x: pd.DataFrame, d) -> pd.DataFrame:
    """The mean of x over the last d days, weighted d for today, d - 1 for yesterday and so on
    down to 1, with the weights rescaled to sum to 1. With days missing, the weights of the
    days present are rescaled to sum to 1 instead."""
    days = window_days(d)
    values = _values(x)
    rows = len(values)
    present = ~np.isnan(values)
    filled = np.where(present, values, 0.0)
    total = np.zeros(values.shape)
    weight = np.zeros(values.shape)
    count = np.zeros(values.shape)
    for k in range(min(days, rows)):  # the day k days ago, weighted days - k
        total[k:] += (days - k) * filled[: rows - k]
        weight[k:] += (days - k) * present[: rows - k]
        count[k:] += present[: rows - k]
    with np.errstate(divide="ignore", invalid="ignore"):
        out = total / weight
    out[count < min_days(days)] = np.nan
    return _frame(out, x)


# Cross-section: each day's members. universe is a table of True and False with x's days and
# files, True where the file's company was in the index that day, such as Inputs.universe.


def rank(x: pd.DataFrame, universe: pd.DataFrame) -> pd.DataFrame:
    """Where each member's x falls among that day's members with a value: 0 for the lowest and
    1 for the highest, (rank - 1) / (n - 1) for n members, with tied values sharing their
    average rank; 0.5 if only one member has a value."""
    values = _members(x, universe)
    count = np.sum(~np.isnan(values), axis=1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(count > 1, (bn.nanrankdata(values, axis=1) - 1) / (count - 1), 0.5)
    out[np.isnan(values)] = np.nan
    return _frame(out, x)


def scale(x: pd.DataFrame, universe: pd.DataFrame, a: float = 1.0) -> pd.DataFrame:
    """Each member's x divided by the sum of the absolute values of that day's members, times
    a, so that they add up to a in absolute value. Missing on a day when that sum is 0."""
    a = _number(a, "scale's a")
    values = _members(x, universe)
    total = np.nansum(np.abs(values), axis=1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = a * values / total
    return _frame(out, x)


def indneutralize(x: pd.DataFrame, groups: pd.Series, universe: pd.DataFrame) -> pd.DataFrame:
    """Each member's x minus the mean of x over that day's members of its group with a value,
    the paper's x neutralized against groups g. groups gives each file's group, such as its
    industry, by file name; a file without one gets no value, and a member alone in its group
    that day gets 0."""
    if not isinstance(groups, pd.Series):
        raise TypeError(f"groups must be a Series of labels by file, not {type(groups).__name__}")
    if not groups.index.is_unique:
        raise ValueError("groups gives a file more than one label")
    codes, labels = pd.factorize(groups.reindex(x.columns))  # -1 for a file without a group
    values = _members(x, universe)
    out = np.full(values.shape, np.nan)
    for group in range(len(labels)):
        files = codes == group
        part = values[:, files]
        count = np.sum(~np.isnan(part), axis=1, keepdims=True)
        with np.errstate(divide="ignore", invalid="ignore"):
            out[:, files] = part - np.nansum(part, axis=1, keepdims=True) / count
    return _frame(out, x)


# Element-wise: each value alone.


def absolute(x: pd.DataFrame) -> pd.DataFrame:
    """|x|, the paper's abs(x), named so that it leaves Python's abs alone."""
    return _frame(np.abs(_values(x)), x)


def log(x: pd.DataFrame) -> pd.DataFrame:
    """The natural log of x; missing where x is 0 or below."""
    values = _values(x)
    return _frame(np.log(np.where(values > 0, values, np.nan)), x)


def sign(x: pd.DataFrame) -> pd.DataFrame:
    """-1, 0 or 1, as x is below 0, 0 or above 0."""
    return _frame(np.sign(_values(x)), x)


def signedpower(x: pd.DataFrame, a) -> pd.DataFrame:
    """x's sign times |x| to the power a: sign(x) |x|^a. a is a number, or a table with x's days
    and files. Missing where x or a is, and where the result would not be a finite number,
    such as 0 to a negative power."""
    if isinstance(a, pd.DataFrame):
        values, power = _pair(x, a)
    else:
        values, power = _values(x), _number(a, "signedpower's a")
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        out = np.sign(values) * np.abs(values) ** power
    # numpy follows C, where 1 to the power NaN is 1, so a missing power is set apart.
    return _frame(np.where(np.isnan(power), np.nan, out), x)


def _values(x) -> np.ndarray:
    """x's values as floats, with a missing value, or an infinity, as NaN. Raises TypeError
    unless x is a DataFrame."""
    if not isinstance(x, pd.DataFrame):
        raise TypeError(f"the operators take a DataFrame of days x files, not {type(x).__name__}")
    values = x.to_numpy(dtype=float, na_value=np.nan)
    infinite = np.isinf(values)
    return np.where(infinite, np.nan, values) if infinite.any() else values


def _number(a, what: str) -> float:
    """a as a float; raises ValueError unless it is a finite number."""
    if (
        isinstance(a, (bool, np.bool_))
        or not isinstance(a, (int, float, np.integer, np.floating))
        or not math.isfinite(a)
    ):
        raise ValueError(f"{what} must be a finite number, not {a!r}")
    return float(a)


def _frame(values: np.ndarray, like: pd.DataFrame) -> pd.DataFrame:
    """values as a table with like's days and files, with any infinity made missing."""
    if np.isinf(values).any():
        values = np.where(np.isinf(values), np.nan, values)
    return pd.DataFrame(values, index=like.index, columns=like.columns)


def _pair(x: pd.DataFrame, y: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """The values of x and y, which must have the same days and files; raises ValueError if not."""
    a, b = _values(x), _values(y)
    if not (x.index.equals(y.index) and x.columns.equals(y.columns)):
        raise ValueError("the two tables must have the same days and files, in the same order")
    return a, b


def _members(x: pd.DataFrame, universe: pd.DataFrame) -> np.ndarray:
    """x's values on the days its files were in the universe, missing elsewhere. Raises
    TypeError unless universe is a DataFrame, and ValueError unless it holds True or False for
    x's days and files."""
    values = _values(x)
    if not isinstance(universe, pd.DataFrame):
        raise TypeError(f"the universe must be a DataFrame, not {type(universe).__name__}")
    if not (universe.index.equals(x.index) and universe.columns.equals(x.columns)):
        raise ValueError("the universe must have the table's days and files, in the same order")
    if not all(pd.api.types.is_bool_dtype(dtype) for dtype in universe.dtypes):
        raise ValueError("the universe must hold only True or False")
    return np.where(universe.to_numpy(dtype=bool), values, np.nan)


def _move(x: pd.DataFrame, d, move) -> np.ndarray:
    """One of bottleneck's moving-window functions, down each column over the last d days,
    with the rule on missing days. A window longer than the table reaches back to its start."""
    days = window_days(d)
    values = _values(x)
    need = min_days(days)
    if len(values) < need:
        return np.full(values.shape, np.nan)
    return move(values, min(days, len(values)), min_count=need, axis=0)


class _Spread(NamedTuple):
    """Over each window's days on which a, and b if there is one, have a value: how many such
    days there are; the sums of the squares and products of the deviations from the window's
    means; and whether a, or b, has the same value on all of them."""

    n: np.ndarray
    aa: np.ndarray
    bb: np.ndarray
    ab: np.ndarray
    flat: np.ndarray


def _window_sum(values: np.ndarray, days: int) -> np.ndarray:
    """Down each column, the sum of each row's last days values, that row's included, added up
    from those values alone and in the same order wherever the window sits: the row's own
    value, then the day before's, and so on. A window longer than the table reaches back to
    its start."""
    rows = len(values)
    total = np.zeros(values.shape)
    with np.errstate(over="ignore", invalid="ignore"):
        for k in range(min(days, rows)):  # the day k days ago
            total[k:] += values[: rows - k]
    return total


def _spread(a: np.ndarray, b: np.ndarray | None, days: int) -> _Spread:
    """The sums of _Spread, in two passes: each window's means first, then the deviations from
    them. Every sum, the means' included, is added up from the window's own days, so the
    result depends on the window alone. A flat window is found by comparing its max and min,
    which involve no arithmetic."""
    rows = len(a)
    width = min(days, rows)
    present = ~np.isnan(a) if b is None else ~(np.isnan(a) | np.isnan(b))
    if width == 0:
        empty = np.zeros(a.shape)
        return _Spread(empty, empty, empty, empty, empty.astype(bool))
    weight = present.astype(float)
    n = _window_sum(weight, width)

    def centred(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        filled = np.where(present, values, 0.0)
        with np.errstate(divide="ignore", invalid="ignore"):
            mean = _window_sum(filled, width) / n
        return filled, np.nan_to_num(mean)

    def single_value(values: np.ndarray) -> np.ndarray:
        kept = np.where(present, values, np.nan)
        return bn.move_max(kept, width, min_count=1, axis=0) == bn.move_min(
            kept, width, min_count=1, axis=0
        )

    fa, ma = centred(a)
    aa = np.zeros(a.shape)
    if b is None:
        for k in range(width):  # the day k days ago, against the mean of today's window
            da = (fa[: rows - k] - ma[k:]) * weight[: rows - k]
            aa[k:] += da * da
        return _Spread(n, aa, aa, aa, single_value(a))
    fb, mb = centred(b)
    bb, ab = np.zeros(a.shape), np.zeros(a.shape)
    for k in range(width):
        da = (fa[: rows - k] - ma[k:]) * weight[: rows - k]
        db = (fb[: rows - k] - mb[k:]) * weight[: rows - k]
        aa[k:] += da * da
        bb[k:] += db * db
        ab[k:] += da * db
    return _Spread(n, aa, bb, ab, single_value(a) | single_value(b))
