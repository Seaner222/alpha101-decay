"""Phase 3: the three-window test (2010-2013, 2014-2015, 2016 onward).

The timing rule: an alpha computed after day t's close is traded at the next open, so it
earns fwd(t), the return from day t+1's open to day t+2's. The paper's four delay-0 alphas
follow the same rule.

Built: the forward returns (task 3.1). To build: daily rank IC, Newey-West t-statistics,
the decay regression, the multiple-testing count, and the portfolio and cost model.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# Why a day in the universe has no forward return, in the order missing_forward_returns
# tests them.
FWD_REASONS = {
    "end": "the tables end: day t is one of their last two days",
    "file ends": "the file has no open on day t+2 or after: its shares stopped trading",
    "gap": "the open of day t+1 or t+2 is missing, though the file has a later one",
    "not finite": "both opens are there, but the return is not a finite number",
}
MISSING_COLUMNS = ["date", "file", "reason"]


def forward_returns(open_: pd.DataFrame, universe: pd.DataFrame) -> pd.DataFrame:
    """fwd(t) = open(t+2) / open(t+1) - 1, kept only where universe is True on day t.

    open_ holds the adjusted opens, with trading days as rows and files as columns. A factor
    common to both opens cancels, so the adjusted opens give the return a holder earned,
    with any dividend, and a split changes nothing. universe is a table of True and False of
    the same shape: the days each file's company is in the index. Whether the company is
    still in it on day t+1 or t+2 does not matter, since the trade follows day t's signal.
    fwd(t) is missing where either open is, where the return is not a finite number, and on
    the last two days, which have no later opens. Day t's own prices play no part.
    """
    _check_tables(open_, universe)
    fwd = open_.shift(-2) / open_.shift(-1) - 1
    fwd = fwd.where(np.isfinite(fwd.to_numpy()))
    return fwd.where(universe)


def missing_forward_returns(open_: pd.DataFrame, universe: pd.DataFrame) -> pd.DataFrame:
    """The days in the universe without a forward return, and why: one row per day and file
    (MISSING_COLUMNS), in the order of the tables' rows and columns, with the first reason
    in FWD_REASONS that fits."""
    fwd = forward_returns(open_, universe)
    has = open_.notna().to_numpy()
    n = len(open_)
    rows, cols = np.nonzero(universe.to_numpy() & fwd.isna().to_numpy())
    # The last row with an open in each file, or -1 for a file without one.
    last = np.where(has.any(axis=0), n - 1 - np.argmax(has[::-1], axis=0), -1)
    gap = ~has[np.minimum(rows + 1, n - 1), cols] | ~has[np.minimum(rows + 2, n - 1), cols]
    reason = np.select(
        [rows >= n - 2, rows + 2 > last[cols], gap],
        ["end", "file ends", "gap"],
        default="not finite",
    )
    return pd.DataFrame(
        {"date": open_.index[rows], "file": open_.columns[cols], "reason": reason},
        columns=MISSING_COLUMNS,
    )


def _check_tables(open_: pd.DataFrame, universe: pd.DataFrame) -> None:
    if not (open_.index.equals(universe.index) and open_.columns.equals(universe.columns)):
        raise ValueError("open_ and universe must have the same days and files")
    if not (open_.index.is_monotonic_increasing and open_.index.is_unique):
        raise ValueError("the days must be in order, each once")
    if not (universe.dtypes == bool).all():
        raise ValueError("universe must hold only True and False")
    if not (open_.dtypes == float).all():
        raise ValueError("open_ must hold floats")
