"""Phase 3: the three-window test (2010-2013, 2014-2015, 2016 onward).

The timing rule: an alpha computed after day t's close is traded at the next open, so it
earns fwd(t), the return from day t+1's open to day t+2's. The paper's four delay-0 alphas
follow the same rule.

Built: the forward returns (task 3.1), the daily rank IC (task 3.2) and its Newey-West
t-statistics (task 3.3). To build: the decay regression, the multiple-testing count, and the
portfolio and cost model.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from statsmodels.regression.linear_model import OLS

from alpha101.config import WINDOWS
from alpha101.universe import window_of

# Why a day in the universe has no forward return, in the order missing_forward_returns
# tests them.
FWD_REASONS = {
    "end": "the tables end: day t is one of their last two days",
    "file ends": "the file has no open on day t+2 or after: its shares stopped trading",
    "gap": "the open of day t+1 or t+2 is missing, though the file has a later one",
    "not finite": "both opens are there, but the return is not a finite number",
}
MISSING_COLUMNS = ["date", "file", "reason"]
IC_COLUMNS = ["ic", "stocks"]
WINDOW_COLUMNS = ["mean", "days"]
TEST_COLUMNS = ["mean", "se", "t", "p", "days", "lags"]
# A day's IC needs at least this many stocks with an alpha value and a forward return. Its
# standard error from chance alone is about 1 / sqrt(stocks - 1), 0.1 at 100 stocks, as
# much as the daily ICs' whole spread from day to day.
MIN_STOCKS = 100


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
    _check_tables(universe, open_=open_)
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


def same_close_returns(close: pd.DataFrame, universe: pd.DataFrame) -> pd.DataFrame:
    """close(t+1) / close(t) - 1, kept where universe is True on day t.

    What an alpha traded at day t's own close earns: the paper's timing for its four delay-0
    alphas, which this project trades at the next open like the rest (forward_returns). Only
    the side note on those four uses it. close holds the adjusted closes, so a dividend
    counts and a split does not; the return is missing where either close is, where it is
    not a finite number, and on the last day.
    """
    _check_tables(universe, close=close)
    ret = close.shift(-1) / close - 1
    ret = ret.where(np.isfinite(ret.to_numpy()))
    return ret.where(universe)


def daily_ic(
    alpha: pd.DataFrame, fwd: pd.DataFrame, universe: pd.DataFrame, min_stocks: int = MIN_STOCKS
) -> pd.DataFrame:
    """Each day's rank IC: the Spearman correlation between alpha(t) and fwd(t) across the
    stocks of day t's universe that have both.

    alpha, fwd and universe have the same days as rows and files as columns. fwd holds the
    return each day's value earns, as forward_returns gives it, and universe is True on the
    days a file's company is in the index. Each day, the stocks with a finite alpha value
    and a finite return are ranked twice, by each, tied values sharing their average rank,
    and the IC is the correlation of the two rankings, from -1 to +1. Its sign stays as
    given: an alpha whose ICs are mostly negative is not flipped. The IC is missing on a day
    with fewer than min_stocks such stocks, and on one where they all share one alpha value
    or one return, since a correlation needs both to vary.

    Returns one row per day with the IC and the number of stocks behind it (IC_COLUMNS);
    the stocks are counted on every day, those under min_stocks too.
    """
    _check_tables(universe, alpha=alpha, fwd=fwd)
    ok = universe.to_numpy() & np.isfinite(alpha.to_numpy()) & np.isfinite(fwd.to_numpy())
    stocks = ok.sum(axis=1)
    middle = (stocks[:, None] + 1) / 2  # the mean of n average ranks, ties or not
    x = np.where(ok, alpha.where(ok).rank(axis=1).to_numpy() - middle, 0.0)
    y = np.where(ok, fwd.where(ok).rank(axis=1).to_numpy() - middle, 0.0)
    # Average ranks are whole or half numbers, so these sums are exact, and a day whose
    # values all tie gives exactly 0.
    xy, xx, yy = (x * y).sum(axis=1), (x * x).sum(axis=1), (y * y).sum(axis=1)
    defined = (stocks >= min_stocks) & (xx > 0) & (yy > 0)
    ic = np.full(len(stocks), np.nan)
    ic[defined] = xy[defined] / np.sqrt(xx[defined] * yy[defined])
    return pd.DataFrame({"ic": ic, "stocks": stocks}, index=alpha.index, columns=IC_COLUMNS)


def window_means(
    ic: pd.DataFrame, windows: dict[str, tuple[str, str]] = WINDOWS
) -> pd.DataFrame:
    """Each column's mean daily IC in each window, over the days that have an IC.

    ic holds daily ICs, the days as rows and the alphas as columns, each column as
    daily_ic's ic gives it; windows maps a name to its first and last day. Returns one row
    per column and window, indexed by both in their order, with the mean and the number of
    days it averages (WINDOW_COLUMNS). Days outside the windows play no part, and a window
    without a day that has an IC gets no mean and 0 days.
    """
    label = window_of(ic.index, windows).reindex(ic.index)
    values = ic.to_numpy(dtype=float)
    mean = np.full((ic.shape[1], len(windows)), np.nan)
    days = np.zeros((ic.shape[1], len(windows)), dtype=np.int64)
    for k, name in enumerate(windows):
        inside = values[(label == name).to_numpy()]
        has = np.isfinite(inside)
        days[:, k] = has.sum(axis=0)
        some = days[:, k] > 0
        mean[some, k] = np.where(has, inside, 0.0).sum(axis=0)[some] / days[some, k]
    index = pd.MultiIndex.from_product([ic.columns, list(windows)],
                                       names=[ic.columns.name, "window"])
    return pd.DataFrame({"mean": mean.ravel(), "days": days.ravel()}, index=index,
                        columns=WINDOW_COLUMNS)


def newey_west_lags(days: int) -> int:
    """Newey and West's (1994) rule of thumb for how many lags a HAC standard error counts,
    floor(4 (days / 100)^(2/9)): 6 for 1,000 days and 8 for 2,500. statsmodels uses it when
    it picks the lags itself."""
    return int(np.floor(4 * (days / 100) ** (2 / 9)))


def window_tests(
    ic: pd.DataFrame, windows: dict[str, tuple[str, str]] = WINDOWS, lags: int | None = None
) -> pd.DataFrame:
    """Each column's mean daily IC in each window, tested against zero.

    The window's daily ICs are regressed on a constant, whose estimate is their mean, with
    Newey and West's standard error (statsmodels' cov_type="HAC"). It adds the covariances
    of the ICs of days up to lags apart, the k-th weighted 1 - k / (lags + 1), so that
    streaks of good or bad days widen it, and it makes no small-sample correction; with no
    lags it is the plain standard error of the mean. lags defaults to newey_west_lags of the
    window's days with an IC. Days without an IC are left out, so the days on either side
    count as neighbours. t is the mean over its standard error, and p the two-sided p-value
    of t in the normal distribution.

    ic holds daily ICs, the days as rows and the alphas as columns; windows maps a name to
    its first and last day. Returns one row per column and window, indexed by both in their
    order, with the mean, the standard error, t, p, the days with an IC and the lags
    (TEST_COLUMNS). A window with fewer than 2 such days, or whose ICs are all equal, has a
    mean at most, and no test.
    """
    if lags is not None and lags < 0:
        raise ValueError("lags must be 0 or more")
    label = window_of(ic.index, windows).reindex(ic.index)
    values = ic.to_numpy(dtype=float)
    rows = []
    for k in range(ic.shape[1]):
        for name in windows:
            y = values[(label == name).to_numpy(), k]
            y = y[np.isfinite(y)]
            n = len(y)
            lag = newey_west_lags(n) if lags is None else lags
            row = [y.mean() if n else np.nan, np.nan, np.nan, np.nan, n, lag]
            if n >= 2 and np.ptp(y) > 0:
                fit = OLS(y, np.ones(n)).fit(cov_type="HAC", cov_kwds={"maxlags": lag})
                row[1:4] = fit.bse[0], fit.tvalues[0], fit.pvalues[0]
            rows.append(row)
    index = pd.MultiIndex.from_product([ic.columns, list(windows)],
                                       names=[ic.columns.name, "window"])
    tests = pd.DataFrame(rows, index=index, columns=TEST_COLUMNS)
    return tests.astype({"days": np.int64, "lags": np.int64})


def _check_tables(universe: pd.DataFrame, **values: pd.DataFrame) -> None:
    """Check that each table of values has the universe's days and files, that the days are
    in order, each once, and that the universe holds True and False and the values floats."""
    names = [*values, "universe"]
    together = f"{', '.join(names[:-1])} and {names[-1]}"
    for table in values.values():
        if not (table.index.equals(universe.index) and table.columns.equals(universe.columns)):
            raise ValueError(f"{together} must have the same days and files")
    if not (universe.index.is_monotonic_increasing and universe.index.is_unique):
        raise ValueError("the days must be in order, each once")
    if not (universe.dtypes == bool).all():
        raise ValueError("universe must hold only True and False")
    for name, table in values.items():
        if not (table.dtypes == float).all():
            raise ValueError(f"{name} must hold floats")
