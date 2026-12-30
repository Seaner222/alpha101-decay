"""Phase 3: the three-window test (2010-2013, 2014-2015, 2016 onward).

The timing rule: an alpha computed after day t's close is traded at the next open, so it
earns fwd(t), the return from day t+1's open to day t+2's. The paper's four delay-0 alphas
follow the same rule.

Built: the forward returns (task 3.1), the daily rank IC (task 3.2), its Newey-West
t-statistics (task 3.3), the decay regression (task 3.4), what luck gives across many tests
(task 3.5), the rank portfolios with their trading costs (task 3.6), the ICs on many random
picks of the universe, for the survivorship check (task 3.7), and the shuffled calendars
behind the headline chart's band (task 3.8).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm
from statsmodels.regression.linear_model import OLS
from statsmodels.stats.multitest import multipletests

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
# The decay regression's terms: a, the mean IC in the first window; b and c, its changes to
# the second window and to the third; and c - b, the change from the second to the third.
DECAY_TERMS = ["a", "b", "c", "c - b"]
POOLED_TERMS = DECAY_TERMS[1:]
DECAY_COLUMNS = ["estimate", "se", "t", "p", "days", "lags"]
# Each term as a combination of the regression's coefficients a, b and c.
_COMBINE = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [0, -1, 1]], dtype=float)
# The corrections multiple_testing makes, by statsmodels' names, and what each bounds.
MULTIPLE_TESTING = {
    "fdr_bh": "Benjamini and Hochberg's: the expected share of false finds among the tests"
    " that pass, if the tests are independent or positively related",
    "fdr_by": "Benjamini and Yekutieli's: the same share under any dependence, at a stricter"
    " bar",
    "holm": "Holm's: the chance of even one false find",
}
PORTFOLIO_COLUMNS = ["gross", "traded"]
BAND_COLUMNS = ["low", "high"]
# The one-way trading costs window_costs takes off the returns unless told otherwise, in
# basis points (hundredths of a percent) of the money traded.
COSTS_BPS = (0, 2, 5, 10)
BASIS_POINTS = 10_000  # in 1, that is 100%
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


def picks_ic(
    alpha: pd.DataFrame,
    fwd: pd.DataFrame,
    universe: pd.DataFrame,
    picks: list[tuple[slice, np.ndarray]],
    min_stocks: int = MIN_STOCKS,
) -> pd.DataFrame:
    """Each day's IC on many picks of the universe's stocks at once.

    alpha, fwd and universe are as for daily_ic, and picks as universe.random_picks gives
    them: for each run of days, the slice of its rows and a table of True and False with a
    row per file and a column per pick. Each day's stocks are ranked once, over the whole
    universe as in daily_ic, and a pick's IC is the correlation of those ranks over its own
    stocks. Ranking each pick's stocks again, as daily_ic would with the pick as its
    universe, moves an IC a little and takes many times as long. A pick of the whole
    universe gets daily_ic's ICs. As there, a day has no IC on a pick with fewer than
    min_stocks stocks that have both values, or whose stocks all share one rank.

    Returns a table with days as rows and picks as columns; a day in no run has no IC.
    """
    _check_tables(universe, alpha=alpha, fwd=fwd)
    shapes = {held.shape for _, held in picks}
    if len(shapes) != 1 or next(iter(shapes))[0] != universe.shape[1]:
        raise ValueError("every run of picks must have a row per file and the same picks")
    ok = universe.to_numpy() & np.isfinite(alpha.to_numpy()) & np.isfinite(fwd.to_numpy())
    x = np.where(ok, alpha.where(ok).rank(axis=1).to_numpy(), 0.0)
    y = np.where(ok, fwd.where(ok).rank(axis=1).to_numpy(), 0.0)
    parts = [ok.astype(float), x, y, x * x, y * y, x * y]
    ic = np.full((len(ok), next(iter(shapes))[1]), np.nan)
    for rows, held in picks:
        # A matrix product sums each part over each pick's stocks. The ranks are whole or
        # half numbers, so the sums are exact, and stocks that share one rank give exactly 0.
        stocks, sx, sy, sxx, syy, sxy = (part[rows] @ held.astype(float) for part in parts)
        n = np.maximum(stocks, 1)
        xy, xx, yy = sxy - sx * sy / n, sxx - sx * sx / n, syy - sy * sy / n
        defined = (stocks >= min_stocks) & (xx > 0) & (yy > 0)
        found = np.full(stocks.shape, np.nan)
        found[defined] = xy[defined] / np.sqrt(xx[defined] * yy[defined])
        ic[rows] = found
    return pd.DataFrame(ic, index=alpha.index).rename_axis(columns="pick")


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


def newey_west_t(values: np.ndarray, lags) -> np.ndarray:
    """Each column's mean over its Newey-West standard error, as window_tests computes them,
    for many columns at once.

    values holds one series per column, in order; a column's missing values are left out,
    so the values on either side count as neighbours. lags is one number for all the
    columns or one per column. The standard error adds the covariances of values up to lags
    apart, the k-th weighted 1 - k / (lags + 1), and makes no small-sample correction. A
    column whose values are all equal, or that has fewer than 2, gets no t.
    """
    values = np.array(values, dtype=float)  # a copy: the packing below changes it
    if values.ndim != 2:
        raise ValueError("values must hold one series per column")
    lags = np.broadcast_to(np.asarray(lags), values.shape[1:])
    if (lags < 0).any():
        raise ValueError("lags must be 0 or more")
    finite = np.isfinite(values)
    gaps = ~finite.all(axis=0)
    if gaps.any():
        # Move each such column's values to its top, in order, and its gaps below them.
        order = np.argsort(~finite[:, gaps], axis=0, kind="stable")
        values[:, gaps] = np.take_along_axis(values[:, gaps], order, axis=0)
        finite[:, gaps] = np.take_along_axis(finite[:, gaps], order, axis=0)
    n = finite.sum(axis=0)
    mean = np.where(finite, values, 0.0).sum(axis=0) / np.maximum(n, 1)
    e = np.where(finite, values - mean, 0.0)
    variance = (e * e).sum(axis=0)
    for k in range(1, int(lags.max(initial=0)) + 1):
        weight = np.clip(1 - k / (lags + 1), 0, None)
        variance += 2 * weight * (e[k:] * e[:-k]).sum(axis=0)
    high = np.max(np.where(finite, values, -np.inf), axis=0, initial=-np.inf)
    low = np.min(np.where(finite, values, np.inf), axis=0, initial=np.inf)
    testable = high > low
    t = np.full(values.shape[1], np.nan)
    t[testable] = mean[testable] * n[testable] / np.sqrt(variance[testable])
    return t


def luck_t(
    ic: pd.DataFrame,
    windows: dict[str, tuple[str, str]] = WINDOWS,
    resamples: int = 2000,
    block: int = 20,
    seed: int = 0,
) -> pd.DataFrame:
    """The t-statistics that luck alone gives each column's mean IC in each window.

    In each window, each column's mean is taken out of its daily ICs, so that no column has
    any true IC. A history as long as the window is then drawn from the window's days with
    an IC in some column, in blocks of block consecutive days that start at random and wrap
    from the window's last day to its first. Each day keeps all the columns' ICs together,
    so the history keeps how the columns move together, and the blocks keep how a day's IC
    follows the days before it. Each history's t-statistics are window_tests', from
    newey_west_t with newey_west_lags of each column's days in the history; resamples
    histories are drawn for each window, and seed fixes the draws.

    ic holds daily ICs, the days as rows and the alphas as columns; windows maps a name to
    its first and last day. Returns one row per window and history, indexed by both
    ("window", "resample"), with ic's columns. A window with fewer than 2 days gets no t.
    """
    if resamples < 1 or block < 1:
        raise ValueError("resamples and block must be 1 or more")
    rng = np.random.default_rng(seed)
    label = window_of(ic.index, windows).reindex(ic.index)
    values = ic.to_numpy(dtype=float)
    found = np.full((len(windows), resamples, ic.shape[1]), np.nan)
    for w, name in enumerate(windows):
        inside = values[(label == name).to_numpy()]
        has = np.isfinite(inside)
        inside, has = inside[has.any(axis=1)], has[has.any(axis=1)]
        days = len(inside)
        if days < 2:
            continue
        centred = inside - np.where(has, inside, 0.0).sum(axis=0) / np.maximum(has.sum(axis=0), 1)
        blocks = -(-days // block)
        for r in range(resamples):
            starts = rng.integers(0, days, blocks)
            rows = ((starts[:, None] + np.arange(block)) % days).ravel()[:days]
            history = centred[rows]
            lags = [newey_west_lags(n) for n in np.isfinite(history).sum(axis=0)]
            found[w, r] = newey_west_t(history, lags)
    index = pd.MultiIndex.from_product([list(windows), range(resamples)],
                                       names=["window", "resample"])
    return pd.DataFrame(found.reshape(-1, ic.shape[1]), index=index, columns=ic.columns)


def shuffled_calendars(
    ic: pd.DataFrame,
    windows: dict[str, tuple[str, str]] = WINDOWS,
    shuffles: int = 4000,
    block: int = 20,
    seed: int = 0,
) -> pd.DataFrame:
    """The means that the columns, sorted by the first window, would show had none changed.

    Part of what gives a column a high mean in one window is luck, which does not last. So
    in a chart sorted by the first window, the top rows' later means fall back and the
    bottom rows' rise, even if nothing changes. Shuffled calendars show by how much. Each
    one cuts the days of the windows, in order, into blocks of block consecutive days (the
    last may be shorter), puts the blocks in a random order, and deals the days out from the
    start: as many to the first window as it has, then as many to the second, and so on.
    Every column keeps all its ICs, so nothing about it has changed, and its windows differ
    by luck alone. Each day keeps all the columns' ICs together, so they still move together,
    and the blocks keep how a day's IC follows the days before it. The columns are then
    sorted again, by their means in the shuffled first window.

    ic holds daily ICs, the days as rows and the alphas as columns; windows maps a name to
    its first and last day, and the first one sorts. Only the days with an IC in some column
    are dealt, and a mean is over the column's days with an IC, as in window_means. Returns
    one row per window and shuffle, indexed by both ("window", "shuffle"), with the sorted
    places as columns: place 1 holds the column with the highest mean in the first window,
    which it keeps in the others. seed fixes the shuffles.
    """
    if shuffles < 1 or block < 1:
        raise ValueError("shuffles and block must be 1 or more")
    rng = np.random.default_rng(seed)
    label = window_of(ic.index, windows).reindex(ic.index).to_numpy()
    has = np.isfinite(ic.to_numpy(dtype=float))
    dealt = has.any(axis=1) & pd.notna(label)
    values = np.where(has, ic.to_numpy(dtype=float), 0.0)[dealt]
    has, label = has[dealt].astype(float), label[dealt]
    days = len(values)
    # The window that each day of a shuffled calendar falls in, from its first day on.
    falls_in = np.repeat(np.arange(len(windows)), [(label == name).sum() for name in windows])
    window = np.empty((shuffles, days), dtype=np.int8)  # where each shuffle puts each day
    for s in range(shuffles):
        blocks = rng.permutation(-(-days // block))
        order = (blocks[:, None] * block + np.arange(block)).ravel()
        window[s, order[order < days]] = falls_in
    means = np.full((len(windows), shuffles, ic.shape[1]), np.nan)
    for w in range(len(windows)):
        # A matrix product sums each column over the days each shuffle puts in the window.
        inside = (window == w).astype(float)
        counts = inside @ has
        np.divide(inside @ values, counts, out=means[w], where=counts > 0)
    by_first = np.argsort(-means[0], axis=1, kind="stable")
    means = np.take_along_axis(means, by_first[None], axis=2)
    index = pd.MultiIndex.from_product([list(windows), range(shuffles)],
                                       names=["window", "shuffle"])
    return pd.DataFrame(means.reshape(-1, ic.shape[1]), index=index,
                        columns=pd.RangeIndex(1, ic.shape[1] + 1, name="place"))


def shuffled_band(dots: pd.DataFrame, share: float = 0.95, smooth: int = 4) -> pd.DataFrame:
    """Where share of the shuffled calendars' means fall in each sorted place.

    dots holds one window's rows of shuffled_calendars: a row per shuffle and a column per
    place. A place's band runs between the two quantiles that leave (1 - share) / 2 of its
    means out on either side. A few thousand shuffles leave those quantiles a little uneven
    from one place to the next, so each is averaged with those of the smooth places on
    either side of it. Near the ends it takes as many on both sides as the nearer end
    allows, so that the average stays centred on its place, and the first place and the
    last keep their own. Returns one row per place, with the two ends (BAND_COLUMNS).
    """
    if not 0 < share < 1:
        raise ValueError("share must be between 0 and 1")
    if smooth < 0:
        raise ValueError("smooth must be 0 or more")
    tail = (1 - share) / 2
    ends = np.quantile(dots.to_numpy(dtype=float), [tail, 1 - tail], axis=0).T
    band = []
    for i in range(len(ends)):
        near = min(smooth, i, len(ends) - 1 - i)
        band.append(ends[i - near : i + near + 1].mean(axis=0))
    return pd.DataFrame(band, index=dots.columns, columns=BAND_COLUMNS)


def multiple_testing(p: pd.Series, rate: float = 0.05, method: str = "fdr_bh") -> pd.Series:
    """Which tests pass a correction for running many of them at once.

    p holds the tests' p-values; method is one of MULTIPLE_TESTING, and rate is the bound it
    keeps. Benjamini and Hochberg's, the default, sorts the p-values and passes the k
    smallest, k the largest rank whose p-value is at most k / m x rate for m tests. Missing
    p-values are neither tests nor passes. Returns True or False for each of p's tests, in
    its order. Wraps statsmodels' multipletests.
    """
    if method not in MULTIPLE_TESTING:
        raise ValueError(f"method must be one of {', '.join(MULTIPLE_TESTING)}")
    if not 0 < rate < 1:
        raise ValueError("rate must be between 0 and 1")
    p = pd.Series(p, dtype=float)
    passes = pd.Series(False, index=p.index, name="passes")
    tested = p.notna().to_numpy()
    if tested.any():
        passes[tested] = multipletests(p[tested].to_numpy(), alpha=rate, method=method)[0]
    return passes


def decay_regression(
    ic: pd.DataFrame, windows: dict[str, tuple[str, str]] = WINDOWS, lags: int | None = None
) -> pd.DataFrame:
    """Each column's decay regression, IC_t = a + b OOS_t + c POST_t + e_t.

    OOS is 1 on the days of the second window and POST on those of the third, so a is the
    mean daily IC in the first window, and b and c are the changes in the mean from the
    first window to the second and to the third; c - b is the change from the second to the
    third. The regression is fitted to the column's daily ICs over the days of the three
    windows that have an IC, with Newey and West's standard errors as in window_tests: no
    small-sample correction, and lags defaulting to newey_west_lags of those days. Days
    without an IC are left out, so the days on either side count as neighbours. t is the
    estimate over its standard error, and p its two-sided p-value in the normal
    distribution.

    ic holds daily ICs, the days as rows and the alphas as columns; windows maps three names
    to their first and last days, in this order: the base, out of sample and after
    publication. Returns four rows per column, a, b, c and c - b (DECAY_TERMS), indexed by
    the column and the term, with the estimate, the standard error, t, p, the days with an
    IC and the lags (DECAY_COLUMNS). A column with fewer than 2 days with an IC in some
    window, or whose ICs are all equal within some window, gets neither estimates nor tests.
    """
    if lags is not None and lags < 0:
        raise ValueError("lags must be 0 or more")
    codes = _window_codes(ic.index, windows)
    values = ic.to_numpy(dtype=float)
    testable = _testable(values, codes)
    rows = []
    for k in range(ic.shape[1]):
        has = (codes >= 0) & np.isfinite(values[:, k])
        n = int(has.sum())
        lag = newey_west_lags(n) if lags is None else lags
        estimate = se = np.full(len(DECAY_TERMS), np.nan)
        if testable[k]:
            switches = np.column_stack([codes[has] == 1, codes[has] == 2])
            X = np.column_stack([np.ones(n), switches.astype(float)])
            fit = OLS(values[has, k], X).fit(cov_type="HAC", cov_kwds={"maxlags": lag})
            estimate, se = _terms(_COMBINE, fit.params, fit.cov_params())
        rows += [[e, s, n, lag] for e, s in zip(estimate, se)]
    table = np.array(rows, dtype=float).reshape(-1, 4)
    index = pd.MultiIndex.from_product([ic.columns, DECAY_TERMS],
                                       names=[ic.columns.name, "term"])
    return _decay_table(table[:, 0], table[:, 1], table[:, 2], table[:, 3], index)


def pooled_decay(
    ic: pd.DataFrame,
    windows: dict[str, tuple[str, str]] = WINDOWS,
    lags: int | None = None,
    independent: bool = False,
) -> pd.DataFrame:
    """The decay regression pooled across the columns, each with its own a (alpha fixed
    effects) and b and c shared, so that b and c are the average column's changes.

    The fixed effects are removed by subtracting each column's mean from its ICs and from
    its switches, over its days with an IC, which leaves b, c and their standard errors as
    a dummy for each column would. The standard errors are Driscoll and Kraay's
    (statsmodels' cov_type="hac-groupsum"): Newey and West's, applied to the sum of each
    day's contributions across the columns, so that a day counts once however many columns
    it holds, and columns that move together add little. No small-sample correction. lags
    defaults to newey_west_lags of the days with an IC in some column; days without one
    are left out, so the days on either side count as neighbours. independent=True treats
    every column's day as independent of the others instead, with White's standard error
    and no lags: no test should use it, it only shows how much that matters.

    ic and windows as for decay_regression, whose columns without a test are left out.
    Returns three rows, b, c and c - b (POOLED_TERMS), indexed by term, with DECAY_COLUMNS;
    days counts the days with an IC in some column. With no column left, no estimates.
    """
    if lags is not None and lags < 0:
        raise ValueError("lags must be 0 or more")
    codes = _window_codes(ic.index, windows)
    values = ic.to_numpy(dtype=float)
    values = values[:, _testable(values, codes)][codes >= 0]
    codes = codes[codes >= 0]
    some = np.isfinite(values).any(axis=1)
    values, codes = values[some], codes[some]
    days = len(values)
    lag = 0 if independent else newey_west_lags(days) if lags is None else lags
    estimate = se = np.full(len(POOLED_TERMS), np.nan)
    if values.shape[1]:
        day, column = np.nonzero(np.isfinite(values))
        counts = np.bincount(column)

        def within(v: np.ndarray) -> np.ndarray:
            """v less its column's mean."""
            return v - (np.bincount(column, weights=v) / counts)[column]

        switches = [within((codes[day] == k).astype(float)) for k in (1, 2)]
        model = OLS(within(values[day, column]), np.column_stack(switches))
        if independent:
            fit = model.fit(cov_type="HC0")
        else:
            fit = model.fit(cov_type="hac-groupsum",
                            cov_kwds={"time": day, "maxlags": lag, "use_correction": False})
        estimate, se = _terms(_COMBINE[1:, 1:], fit.params, fit.cov_params())
    index = pd.Index(POOLED_TERMS, name="term")
    return _decay_table(estimate, se, days, lag, index)


def rank_weights(alpha: pd.DataFrame, universe: pd.DataFrame) -> pd.DataFrame:
    """Each day's portfolio of an alpha: each file's weight, as a share of the book.

    Each day, the stocks of the universe with a finite alpha value are ranked by it, tied
    values sharing their average rank. A stock's weight is its rank less the middle rank,
    over the sum of those distances' absolute values: long above the middle and short below
    it, the more the further, with the absolute weights adding up to 1, half of them long
    and half short. In the paper's operators, scale(rank(alpha) - 1/2). Every other file has
    a weight of 0, and so has every file on a day whose values all tie, or that has fewer
    than two: the book is empty. A day needs no minimum of stocks, unlike the IC.

    alpha and universe have the same days as rows and files as columns, as for daily_ic.
    Only day t's values and universe decide day t's weights, so they are known at its close.
    """
    _check_tables(universe, alpha=alpha)
    ok = universe.to_numpy() & np.isfinite(alpha.to_numpy())
    middle = (ok.sum(axis=1, keepdims=True) + 1) / 2  # the mean of n average ranks
    distance = np.where(ok, alpha.where(ok).rank(axis=1).to_numpy() - middle, 0.0)
    # Ranks are whole or half numbers, so the sum is exact, and 0 only when all tie.
    total = np.abs(distance).sum(axis=1, keepdims=True)
    weights = np.divide(distance, total, out=np.zeros_like(distance), where=total > 0)
    return pd.DataFrame(weights, index=alpha.index, columns=alpha.columns)


def portfolio_returns(weights: pd.DataFrame, fwd: pd.DataFrame) -> pd.DataFrame:
    """What a portfolio earns each day before costs, and how much of itself it trades.

    weights holds each day's weights, as rank_weights gives them, and fwd the return each
    day's position earns, as forward_returns gives it, with the same days and files. Day t's
    book is bought at day t+1's open and held to day t+2's, so its gross return is the sum
    of its weights times fwd(t). A stock held without a forward return (its shares stopped
    trading, or an open is missing) earns 0: leaving it out would use opens that day t's
    close cannot know. The traded fraction is the sum of |w(t) - w(t-1)| over the files,
    everything bought and sold to turn day t-1's book into day t's: 0 for an unchanged book,
    2 for one turned into its opposite. The weights are compared as they were set, without
    the drift from the day's returns.

    Returns one row per day with both (PORTFOLIO_COLUMNS). The gross return is missing on a
    day without any forward return, such as the last two, and the traded fraction on the
    first day, which has no book before it.
    """
    if not (fwd.index.equals(weights.index) and fwd.columns.equals(weights.columns)):
        raise ValueError("weights and fwd must have the same days and files")
    if not (weights.index.is_monotonic_increasing and weights.index.is_unique):
        raise ValueError("the days must be in order, each once")
    w, returns = weights.to_numpy(dtype=float), fwd.to_numpy(dtype=float)
    if not np.isfinite(w).all():
        raise ValueError("every weight must be a finite number, 0 for a file not held")
    earned = np.isfinite(returns)
    gross = (w * np.where(earned, returns, 0.0)).sum(axis=1)
    gross[~earned.any(axis=1)] = np.nan
    traded = np.full(len(w), np.nan)
    traded[1:] = np.abs(np.diff(w, axis=0)).sum(axis=1)
    return pd.DataFrame({"gross": gross, "traded": traded}, index=weights.index,
                        columns=PORTFOLIO_COLUMNS)


def window_costs(
    gross: pd.DataFrame,
    traded: pd.DataFrame,
    windows: dict[str, tuple[str, str]] = WINDOWS,
    costs: tuple[float, ...] = COSTS_BPS,
) -> pd.DataFrame:
    """What each column's portfolio keeps in each window after paying to trade.

    A cost of c on each dollar bought or sold takes c times the day's traded fraction from
    its gross return, so over a window the mean net return is the mean gross return less c
    times the mean traded fraction. The break-even cost, which leaves a mean of 0, is
    therefore the mean gross return over the mean traded fraction: it is negative if the
    portfolio loses before any cost, and missing if it never trades. Both means are over the
    window's days that have both a gross return and a traded fraction.

    gross and traded hold daily values from portfolio_returns, the days as rows and the
    portfolios as columns; windows maps a name to its first and last day; costs are one-way,
    in basis points of the money traded. Returns one row per column and window, indexed by
    both in their order: "gross" and "traded", the means a day; "breakeven", in basis
    points; "net 2" for a cost of 2, and so on for each cost, the mean net return a day; and
    "days", the days behind the means. Returns are fractions, so 0.0001 is one basis point.
    """
    if not (traded.index.equals(gross.index) and traded.columns.equals(gross.columns)):
        raise ValueError("gross and traded must have the same days and columns")
    if any(cost < 0 for cost in costs):
        raise ValueError("costs must be 0 or more")
    both = gross.notna() & traded.notna()
    earned = window_means(gross.where(both), windows)
    table = pd.DataFrame({"gross": earned["mean"],
                          "traded": window_means(traded.where(both), windows)["mean"]})
    breakeven = BASIS_POINTS * table["gross"] / table["traded"]
    table["breakeven"] = breakeven.where(table["traded"] > 0)
    for cost in costs:
        table[f"net {cost:g}"] = table["gross"] - cost / BASIS_POINTS * table["traded"]
    table["days"] = earned["days"]
    return table


def _window_codes(days: pd.Index, windows: dict[str, tuple[str, str]]) -> np.ndarray:
    """Each day's window for the decay regression: 0 for the base, 1 for out of sample and
    2 for after publication, and -1 for a day in none."""
    if len(windows) != 3:
        raise ValueError(
            "windows must name three windows: the base, out of sample and after publication"
        )
    label = window_of(days, windows).reindex(days)
    codes = np.full(len(days), -1)
    for k, name in enumerate(windows):
        codes[(label == name).to_numpy()] = k
    return codes


def _testable(values: np.ndarray, codes: np.ndarray) -> np.ndarray:
    """For each column of values, whether each of the three windows has ICs that are not all
    equal, which takes at least 2 days with an IC: what the decay regression needs to test
    the column."""
    testable = np.ones(values.shape[1], dtype=bool)
    for k in range(3):
        inside = values[codes == k]
        has = np.isfinite(inside)
        high = np.max(np.where(has, inside, -np.inf), axis=0, initial=-np.inf)
        low = np.min(np.where(has, inside, np.inf), axis=0, initial=np.inf)
        testable &= high > low
    return testable


def _terms(combine: np.ndarray, params: np.ndarray, cov: np.ndarray):
    """The estimates and standard errors of the combinations of the coefficients that are
    the rows of combine."""
    return combine @ params, np.sqrt(np.einsum("ij,jk,ik->i", combine, cov, combine))


def _decay_table(estimate, se, days, lags, index: pd.Index) -> pd.DataFrame:
    """The decay regression's table, with t and its two-sided p-value in the normal."""
    t = np.asarray(estimate) / np.asarray(se)
    table = pd.DataFrame({"estimate": estimate, "se": se, "t": t, "p": 2 * norm.sf(np.abs(t)),
                          "days": days, "lags": lags}, index=index, columns=DECAY_COLUMNS)
    return table.astype({"days": np.int64, "lags": np.int64})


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
