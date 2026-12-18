"""Phase 2: the paper's operators, on tables with a row per trading day and a column per file.

Time-series operators (task 2.3) work down each column: on each day they look at that file's
last d rows, today included, and return one number, so none of them sees a later day.
Cross-sectional operators (task 2.4) work across each row, one day and every file.
Definitions follow Appendix A of the paper; where it leaves a choice open, this module says
which it takes.

Windows. d counts trading days, that is rows. A non-integer d means floor(d) days, as the
paper says, and a window of less than one day raises ValueError.

Missing days. An operator over a window uses the window's days that have a value, as long as
at least COVERAGE of its days do, the rule adv{d} follows in inputs.py; otherwise its value
is missing. Where it adds days up (ts_sum, product, decay_linear), a missing day counts as
the average of the days present, so that a gap leaves the scale alone. delay and delta need
the day they point to, and ts_rank needs today's value.

Choices the paper leaves open:
    ts_argmax, ts_argmin  how many days ago the max or min was: 0 if today, as WorldQuant's
                          BRAIN platform counts; a tie goes to the latest of the tied days
    ts_rank               where today's value falls among the window's: 0 if lowest and
                          1 if highest, (rank - 1) / (days present - 1), ties averaged
    stddev, covariance    divide by n - 1, for the n days present
    flat windows          where every value present is the same, stddev and covariance
                          are 0 and correlation is missing

stddev, covariance and correlation take two passes over each window: its means first, then
the deviations from them. Running sums, which add the day entering a window and take away
the day leaving it, are faster but carry the rounding of large earlier values into later
windows. On the price tables, FRCB's adv20 fell from billions of dollars to hundreds, and
running sums gave its 10-day correlation with the close as -16.9, against -0.39.

To implement in task 2.4, each with unit tests:
    cross-section   rank, scale, indneutralize
    element-wise    abs, log, sign, signedpower

In the formulas, sum(x, d) is ts_sum, and min(x, d) and max(x, d) are ts_min and ts_max.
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
    return _frame(days * _move(x, days, bn.move_mean), x)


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
    """The correlation of x and y over the last d days on which both have a value. Missing if
    either has the same value on all of those days, since it would then divide by zero."""
    days = window_days(d)
    spread = _spread(*_pair(x, y), days)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = spread.ab / np.sqrt(spread.aa * spread.bb)
    out = np.clip(np.where(np.isfinite(out), out, np.nan), -1.0, 1.0)
    out[spread.flat | (spread.n < max(min_days(days), 2))] = np.nan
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


def _values(x) -> np.ndarray:
    """x's values as floats, missing values as NaN. Raises TypeError unless x is a DataFrame."""
    if not isinstance(x, pd.DataFrame):
        raise TypeError(f"the operators take a DataFrame of days x files, not {type(x).__name__}")
    return x.to_numpy(dtype=float, na_value=np.nan)


def _frame(values: np.ndarray, like: pd.DataFrame) -> pd.DataFrame:
    """values as a table with like's days and files."""
    return pd.DataFrame(values, index=like.index, columns=like.columns)


def _pair(x: pd.DataFrame, y: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """The values of x and y, which must have the same days and files; raises ValueError if not."""
    a, b = _values(x), _values(y)
    if not (x.index.equals(y.index) and x.columns.equals(y.columns)):
        raise ValueError("the two tables must have the same days and files, in the same order")
    return a, b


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


def _spread(a: np.ndarray, b: np.ndarray | None, days: int) -> _Spread:
    """The sums of _Spread, in two passes: each window's means first, then the deviations from
    them. A mean carries a little rounding from earlier rows, but a deviation measured from a
    slightly wrong mean changes a sum of squares only by the square of that error, so large
    earlier values leave nothing that matters. A flat window is found by comparing its max and
    min, which involve no arithmetic."""
    rows = len(a)
    width = min(days, rows)
    present = ~np.isnan(a) if b is None else ~(np.isnan(a) | np.isnan(b))
    if width == 0:
        empty = np.zeros(a.shape)
        return _Spread(empty, empty, empty, empty, empty.astype(bool))
    weight = present.astype(float)
    n = bn.move_sum(weight, width, min_count=1, axis=0)

    def centred(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        filled = np.where(present, values, 0.0)
        with np.errstate(divide="ignore", invalid="ignore"):
            mean = bn.move_sum(filled, width, min_count=1, axis=0) / n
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
