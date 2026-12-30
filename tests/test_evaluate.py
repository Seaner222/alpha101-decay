"""Phase 3, tasks 3.1 to 3.8: the forward returns, the daily IC, its Newey-West tests, the
decay regression, what luck gives across many tests, the rank portfolios with their trading
costs, the ICs on many picks of the universe at once, and the shuffled calendars. Every test
runs offline on small made-up tables."""

import warnings

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm, spearmanr
from statsmodels.regression.linear_model import OLS
from statsmodels.stats.sandwich_covariance import S_hac_simple

from alpha101 import evaluate
from alpha101.evaluate import (
    BAND_COLUMNS,
    COSTS_BPS,
    DECAY_COLUMNS,
    DECAY_TERMS,
    FWD_REASONS,
    IC_COLUMNS,
    MIN_STOCKS,
    MISSING_COLUMNS,
    POOLED_TERMS,
    PORTFOLIO_COLUMNS,
    TEST_COLUMNS,
    WINDOW_COLUMNS,
    daily_ic,
    decay_regression,
    forward_returns,
    luck_t,
    missing_forward_returns,
    multiple_testing,
    newey_west_lags,
    newey_west_t,
    picks_ic,
    pooled_decay,
    portfolio_returns,
    rank_weights,
    same_close_returns,
    shuffled_band,
    shuffled_calendars,
    window_costs,
    window_means,
    window_tests,
)
from alpha101.operators import rank, scale
from alpha101.universe import random_picks

DAYS = pd.bdate_range("2024-01-01", periods=8, name="date")
OPENS = [10, 20, 25, 30, 24, 12, 18, 9]


def table(columns: dict) -> pd.DataFrame:
    return pd.DataFrame(columns, index=DAYS, dtype=float)


def everyone(frame: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(True, index=frame.index, columns=frame.columns)


def test_the_forward_return_runs_from_the_next_open_to_the_one_after():
    open_ = table({"AAA": OPENS})
    fwd = forward_returns(open_, everyone(open_))
    # fwd(0) = 25 / 20 - 1; the last two days have no later opens.
    expected = [0.25, 0.2, -0.2, -0.5, 0.5, -0.5, np.nan, np.nan]
    np.testing.assert_allclose(fwd["AAA"].to_numpy(), expected)
    assert fwd.index.equals(open_.index) and fwd.columns.equals(open_.columns)


def test_day_ts_own_open_plays_no_part_in_its_forward_return():
    # The trade follows day t's signal, made after day t's close, so day t's prices must
    # not reach fwd(t): changing day 3's open changes fwd(1) and fwd(2) and nothing else.
    open_ = table({"AAA": OPENS})
    before = forward_returns(open_, everyone(open_))["AAA"]
    moved = open_.copy()
    moved.iloc[3, 0] = 99.0
    after = forward_returns(moved, everyone(moved))["AAA"]
    changed = (after != before) & before.notna()
    assert changed.tolist() == [False, True, True, False, False, False, False, False]


def test_the_universe_of_day_t_decides():
    open_ = table({"AAA": OPENS, "BBB": [5.0] * 8})
    universe = everyone(open_)
    universe.loc[DAYS[2]:, "AAA"] = False  # AAA leaves the index after day 1
    universe.loc[:DAYS[4], "BBB"] = False  # BBB joins it on day 5
    fwd = forward_returns(open_, universe)
    # Day 1's return is kept, though AAA is out of the index on days 2 and 3.
    assert fwd.loc[DAYS[1], "AAA"] == pytest.approx(0.2)
    assert fwd.loc[DAYS[2]:, "AAA"].isna().all()
    assert fwd.loc[:DAYS[4], "BBB"].isna().all()
    assert fwd.loc[DAYS[5], "BBB"] == 0.0


def test_a_missing_open_leaves_the_two_returns_that_reach_it_missing():
    open_ = table({"AAA": [10, 20, 25, np.nan, 24, 12, 18, 9]})
    fwd = forward_returns(open_, everyone(open_))
    assert fwd["AAA"].isna().tolist() == [False, True, True, False, False, False, True, True]


def test_a_return_that_is_not_a_finite_number_is_missing():
    open_ = table({"AAA": [10, 20, 0, 30, 24, 12, 18, 9]})
    fwd = forward_returns(open_, everyone(open_))
    assert np.isnan(fwd.loc[DAYS[1], "AAA"])  # 30 / 0
    assert fwd.loc[DAYS[0], "AAA"] == -1.0  # 0 / 20 - 1, a finite number
    assert not np.isinf(fwd.to_numpy()).any()


def test_a_dividend_counts_and_a_split_does_not():
    # As traded: a $2 dividend comes off the price on day 3, and a 2-for-1 split halves it on
    # day 5. Adjusted to the last day, each earlier price is multiplied by 98 / 100 for the
    # dividend and halved for the split, so the holder's return is 0 throughout.
    traded = np.array([100, 100, 100, 98, 98, 49, 49, 49], dtype=float)
    factor = np.array([0.98 / 2] * 3 + [1 / 2] * 2 + [1.0] * 3)
    fwd = forward_returns(table({"AAA": traded * factor}), everyone(table({"AAA": traded})))
    np.testing.assert_allclose(fwd["AAA"].iloc[:6].to_numpy(), 0.0, atol=1e-15)
    as_traded = forward_returns(table({"AAA": traded}), everyone(table({"AAA": traded})))
    assert as_traded["AAA"].iloc[1] == pytest.approx(-0.02)
    assert as_traded["AAA"].iloc[3] == pytest.approx(-0.5)


def test_forward_returns_check_their_tables():
    open_ = table({"AAA": OPENS})
    universe = everyone(open_)
    with pytest.raises(ValueError, match="same days and files"):
        forward_returns(open_, universe.iloc[1:])
    with pytest.raises(ValueError, match="same days and files"):
        forward_returns(open_, universe.rename(columns={"AAA": "BBB"}))
    with pytest.raises(ValueError, match="in order"):
        forward_returns(open_.iloc[::-1], universe.iloc[::-1])
    with pytest.raises(ValueError, match="True and False"):
        forward_returns(open_, universe.astype(float))
    with pytest.raises(ValueError, match="floats"):
        forward_returns(open_.astype(object), universe)


def test_missing_forward_returns_say_why():
    nan = np.nan
    open_ = table({
        "AAA": [10, 11, 12, 13, 14, 15, 16, 17],  # only the tables' end
        "BBB": [10, 11, 12, 13, nan, nan, nan, nan],  # the file ends on day 3
        "CCC": [10, 11, nan, 13, 14, 15, 16, 17],  # a gap on day 2
        "DDD": [10, 11, 12, 0, 14, 15, 16, 17],  # an open of 0 on day 3
        "EEE": [nan] * 8,  # a file without prices
    })
    universe = everyone(open_)
    universe.loc[DAYS[0], "CCC"] = False  # its missing return on day 0 is not listed
    universe.loc[DAYS[2]:, "EEE"] = False
    found = missing_forward_returns(open_, universe)
    expected = [
        (0, "EEE", "file ends"),
        (1, "CCC", "gap"),  # day 2's own missing open leaves fwd(2) alone
        (1, "EEE", "file ends"),
        (2, "BBB", "file ends"),
        (2, "DDD", "not finite"),  # 14 / 0; fwd(1) = 0 / 12 - 1 is a number
        (3, "BBB", "file ends"),
        (4, "BBB", "file ends"),
        (5, "BBB", "file ends"),
    ]
    expected += [(day, file, "end") for day in (6, 7) for file in ("AAA", "BBB", "CCC", "DDD")]
    assert list(found.columns) == MISSING_COLUMNS
    assert list(zip(found["date"], found["file"], found["reason"])) == [
        (DAYS[day], file, reason) for day, file, reason in expected
    ]
    assert set(found["reason"]) == set(FWD_REASONS)
    fwd = forward_returns(open_, universe)
    assert len(found) == int((universe & fwd.isna()).to_numpy().sum())


def test_missing_forward_returns_of_full_tables_are_the_last_two_days():
    open_ = table({"AAA": OPENS, "BBB": OPENS[::-1]})
    found = missing_forward_returns(open_, everyone(open_))
    assert list(zip(found["date"], found["file"])) == [
        (DAYS[6], "AAA"), (DAYS[6], "BBB"), (DAYS[7], "AAA"), (DAYS[7], "BBB")
    ]
    assert (found["reason"] == "end").all()


# Task 3.2: the daily IC.

FILES = ["AAA", "BBB", "CCC", "DDD", "EEE"]


def frame(rows) -> pd.DataFrame:
    """A table of the first len(rows) days, one list of values per day."""
    rows = np.asarray(rows, dtype=float)
    return pd.DataFrame(rows, index=DAYS[: len(rows)], columns=FILES[: rows.shape[1]])


def test_a_perfect_order_gives_plus_one_and_a_reversed_one_minus_one():
    fwd = frame([[0.01, 0.02, 0.03, 0.04, 0.05]] * 2)
    alpha = frame([[1, 2, 3, 4, 50], [5, 4, 3, 2, 1]])  # only the order counts, not the 50
    found = daily_ic(alpha, fwd, everyone(fwd), min_stocks=5)
    assert list(found.columns) == IC_COLUMNS and found.index.equals(fwd.index)
    assert found["ic"].tolist() == [1.0, -1.0]
    assert found["stocks"].tolist() == [5, 5]


def test_the_ic_is_spearmans_correlation_over_the_members_with_both_values():
    rng = np.random.default_rng(32)
    days = pd.bdate_range("2024-01-01", periods=40, name="date")
    files = [f"F{k:02}" for k in range(30)]
    shape = (len(days), len(files))
    alpha = pd.DataFrame(rng.integers(0, 8, shape).astype(float), index=days, columns=files)
    fwd = pd.DataFrame(np.round(rng.normal(0, 0.02, shape), 3), index=days, columns=files)
    alpha = alpha.mask(rng.random(shape) < 0.1).mask(rng.random(shape) < 0.03, np.inf)
    fwd = fwd.mask(rng.random(shape) < 0.1)
    universe = pd.DataFrame(rng.random(shape) < 0.8, index=days, columns=files)
    found = daily_ic(alpha, fwd, universe, min_stocks=3)
    for day in days:
        keep = universe.loc[day] & np.isfinite(alpha.loc[day]) & fwd.loc[day].notna()
        assert found.loc[day, "stocks"] == keep.sum()
        expected = spearmanr(alpha.loc[day, keep], fwd.loc[day, keep]).statistic
        assert found.loc[day, "ic"] == pytest.approx(expected, abs=1e-12)


def test_files_outside_the_universe_or_without_both_values_play_no_part():
    fwd = frame([[0.01, 0.02, 0.03, 0.04, 0.05]])
    alpha = frame([[1, 3, 2, 4, 5]])
    universe = everyone(fwd)
    # With EEE: 1 - 6 * 2 / (5 * 24); without it: 1 - 6 * 2 / (4 * 15).
    assert daily_ic(alpha, fwd, universe, min_stocks=2)["ic"].iloc[0] == pytest.approx(0.9)
    out = universe.copy()
    out["EEE"] = False
    no_alpha, no_fwd = alpha.copy(), fwd.copy()
    no_alpha["EEE"] = np.nan
    no_fwd["EEE"] = np.nan
    for a, f, u in [(alpha, fwd, out), (no_alpha, fwd, universe), (alpha, no_fwd, universe)]:
        found = daily_ic(a, f, u, min_stocks=2)
        assert found["ic"].iloc[0] == pytest.approx(0.8)
        assert found["stocks"].iloc[0] == 4


def test_a_day_whose_values_all_tie_has_no_ic():
    fwd = frame([[0.01, 0.02, 0.03, 0.04], [0.0] * 4, [0.01, 0.02, 0.03, 0.04]])
    alpha = frame([[2.0] * 4, [1, 2, 3, 4], [1, 2, 3, 4]])
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # no division of 0 by 0 on the way
        found = daily_ic(alpha, fwd, everyone(fwd), min_stocks=2)
    assert found["ic"].isna().tolist() == [True, True, False]
    assert found["ic"].iloc[2] == 1.0
    assert found["stocks"].tolist() == [4, 4, 4]


def test_a_day_under_the_floor_has_no_ic_but_its_stocks_are_counted():
    fwd = frame([[0.01, 0.02, 0.03, 0.04, 0.05]] * 2)
    alpha = frame([[1, 2, 3, 4, np.nan], [1, 2, 3, 4, 5]])
    found = daily_ic(alpha, fwd, everyone(fwd), min_stocks=5)
    assert found["ic"].isna().tolist() == [True, False]
    assert found["stocks"].tolist() == [4, 5]
    assert daily_ic(alpha, fwd, everyone(fwd), min_stocks=4)["ic"].tolist() == [1.0, 1.0]
    assert MIN_STOCKS == 100
    assert daily_ic(alpha, fwd, everyone(fwd))["ic"].isna().all()


def test_day_ts_value_meets_the_return_from_the_next_open_to_the_one_after():
    # A made-up signal in the order of the coming fwd(t) scores exactly 1 each day, so the
    # IC sets day t's value against the return of days t+1 and t+2, not one already earned.
    # The last two days have no forward return, so no stocks and no IC.
    rng = np.random.default_rng(7)
    open_ = pd.DataFrame(rng.uniform(10, 20, (len(DAYS), 5)), index=DAYS, columns=FILES)
    universe = everyone(open_)
    alpha = 3 * open_.shift(-2) / open_.shift(-1)
    found = daily_ic(alpha, forward_returns(open_, universe), universe, min_stocks=5)
    assert found["ic"].iloc[:6].tolist() == [1.0] * 6
    assert found["ic"].iloc[6:].isna().all()
    assert found["stocks"].tolist() == [5] * 6 + [0, 0]


def test_daily_ic_checks_its_tables():
    fwd = frame([[0.01, 0.02, 0.03]])
    universe = everyone(fwd)
    with pytest.raises(ValueError, match="alpha, fwd and universe must have the same days"):
        daily_ic(fwd.rename(columns={"AAA": "ZZZ"}), fwd, universe)
    with pytest.raises(ValueError, match="same days and files"):
        daily_ic(fwd, fwd.iloc[:, :2], universe)
    with pytest.raises(ValueError, match="True and False"):
        daily_ic(fwd, fwd, universe.astype(float))
    with pytest.raises(ValueError, match="alpha must hold floats"):
        daily_ic(fwd.astype(object), fwd, universe)
    with pytest.raises(ValueError, match="fwd must hold floats"):
        daily_ic(fwd, fwd.astype(object), universe)


def test_the_same_close_return_runs_from_day_ts_close_to_the_next():
    close = table({"AAA": OPENS, "BBB": [10, 0, 5, 5, 5, 5, 5, 5]})
    universe = everyone(close)
    universe.iloc[3, 0] = False
    ret = same_close_returns(close, universe)
    expected = [1.0, 0.25, 0.2, np.nan, -0.5, 0.5, -0.5, np.nan]
    np.testing.assert_allclose(ret["AAA"].to_numpy(), expected)
    assert ret["BBB"].iloc[0] == -1.0 and np.isnan(ret["BBB"].iloc[1])  # 5 / 0
    assert ret.index.equals(close.index) and ret.columns.equals(close.columns)


def test_window_means_average_the_days_with_an_ic():
    windows = {
        "first": ("2024-01-01", "2024-01-03"),
        "second": ("2024-01-04", "2024-01-08"),
        "empty": ("2024-01-09", "2024-01-09"),
    }
    ic = pd.DataFrame(
        {7: [0.1, np.nan, 0.3, -0.2, 0.0, 0.4, np.nan, 0.9],
         8: [np.nan, np.nan, np.nan, 0.05, 0.15, np.nan, np.nan, 0.5]},
        index=DAYS,
    )
    ic.columns.name = "alpha"
    found = window_means(ic, windows)  # 10 January, the last day, is in no window
    assert list(found.columns) == WINDOW_COLUMNS
    assert found.index.names == ["alpha", "window"]
    assert list(found.index) == [(alpha, name) for alpha in (7, 8) for name in windows]
    np.testing.assert_allclose(found["mean"].to_numpy(),
                               [0.2, 0.2 / 3, np.nan, np.nan, 0.1, np.nan])
    assert found["days"].tolist() == [2, 3, 0, 0, 2, 0]
    # By default the windows are the study's three, and every day of 2024 is in 2016-26.
    assert window_means(ic).loc[(7, "2016-26"), "days"] == 6


# Task 3.3: the Newey-West tests.

ALL = {"all": ("2024-01-01", "2030-12-31")}


def ic_frame(values, start: str = "2024-01-01") -> pd.DataFrame:
    """One alpha's daily ICs, on business days from start."""
    days = pd.bdate_range(start, periods=len(values), name="date")
    return pd.DataFrame({7: values}, index=days, dtype=float).rename_axis(columns="alpha")


def test_newey_west_lags_follow_the_rule_of_thumb():
    assert [newey_west_lags(n) for n in (100, 504, 1006, 2669, 4179)] == [4, 5, 6, 8, 9]
    # statsmodels' own choice when it is given no lags.
    x = np.random.default_rng(1).normal(size=(1006, 1))
    np.testing.assert_array_equal(S_hac_simple(x), S_hac_simple(x, nlags=newey_west_lags(1006)))


def test_the_standard_error_is_newey_wests():
    # In 300ths, the ICs' deviations from their mean of 4 are 5, -7, 2, 11, -10 and -1:
    # their squares sum to 300 and their products with the day before's to -127. With one
    # lag, weighted 1 - 1/2, the variance of the mean is (300 - 127) / 300^2 / 6^2.
    tests = window_tests(ic_frame([0.03, -0.01, 0.02, 0.05, -0.02, 0.01]), ALL, lags=1)
    assert list(tests.columns) == TEST_COLUMNS and list(tests.index) == [(7, "all")]
    found = tests.iloc[0]
    assert found["mean"] == pytest.approx(4 / 300, rel=1e-12)
    assert found["se"] == pytest.approx(np.sqrt(173) / 1800, rel=1e-12)
    assert found["t"] == pytest.approx(24 / np.sqrt(173), rel=1e-12)
    assert found["p"] == pytest.approx(2 * norm.sf(24 / np.sqrt(173)), rel=1e-9)
    assert (found["days"], found["lags"]) == (6, 1)


def test_with_no_lags_it_is_the_plain_standard_error_of_the_mean():
    y = np.random.default_rng(5).normal(0.01, 0.1, 300)
    found = window_tests(ic_frame(y), ALL, lags=0).iloc[0]
    assert found["se"] == pytest.approx(y.std(ddof=0) / np.sqrt(300), rel=1e-12)


def test_streaks_widen_the_standard_error_and_alternation_narrows_it():
    rng = np.random.default_rng(9)
    streaky = np.repeat(rng.normal(0, 0.1, 50), 5)  # five days alike in a row
    alternating = np.tile([0.1, -0.1], 125) + rng.normal(0, 0.01, 250)
    for y, wider in ((streaky, True), (alternating, False)):
        plain = window_tests(ic_frame(y), ALL, lags=0)["se"].iloc[0]
        hac = window_tests(ic_frame(y), ALL, lags=5)["se"].iloc[0]
        assert hac > 1.5 * plain if wider else hac < plain / 1.5


def test_days_without_an_ic_or_outside_the_window_are_left_out():
    y = np.random.default_rng(11).normal(0.01, 0.1, 40)
    gappy = y.copy()
    gappy[[3, 10, 11, 25]] = np.nan
    left_out = window_tests(ic_frame(y[np.isfinite(gappy)]), ALL, lags=2)
    pd.testing.assert_frame_equal(window_tests(ic_frame(gappy), ALL, lags=2), left_out)
    january = {"january": ("2024-01-01", "2024-01-31")}  # the first 23 of the 40 days
    found = window_tests(ic_frame(y), january, lags=2)
    expected = window_tests(ic_frame(y[:23]), january, lags=2)
    pd.testing.assert_frame_equal(found, expected)
    assert found["days"].iloc[0] == 23


def test_a_window_with_too_few_days_or_equal_ics_has_no_test():
    windows = {
        "one": ("2024-01-01", "2024-01-01"),
        "none": ("2024-01-02", "2024-01-02"),
        "equal": ("2024-01-03", "2024-01-05"),
    }
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # no mean of an empty window on the way
        tests = window_tests(ic_frame([0.02, np.nan, 0.05, 0.05, 0.05]), windows)
    np.testing.assert_allclose(tests["mean"].to_numpy(), [0.02, np.nan, 0.05], rtol=1e-12)
    assert tests[["se", "t", "p"]].isna().all().all()
    assert tests["days"].tolist() == [1, 0, 3]


def test_the_lags_follow_the_rule_for_each_windows_days_unless_given():
    rng = np.random.default_rng(13)
    days = pd.bdate_range("2013-01-01", periods=700, name="date")
    ic = pd.DataFrame(rng.normal(0, 0.1, (700, 2)), index=days, columns=[3, 4])
    tests = window_tests(ic)  # 261 days in 2010-13, 439 in 2014-15 and none in 2016-26
    assert tests["days"].tolist() == [261, 439, 0] * 2
    rule = [newey_west_lags(n) for n in (261, 439, 0)]
    assert tests["lags"].tolist() == rule * 2 and rule == [4, 5, 0]
    assert (window_tests(ic, lags=3)["lags"] == 3).all()
    with pytest.raises(ValueError, match="lags"):
        window_tests(ic, lags=-1)


def test_window_tests_agree_with_window_means():
    rng = np.random.default_rng(17)
    days = pd.bdate_range("2013-06-03", periods=900, name="date")
    ic = pd.DataFrame(rng.normal(0.003, 0.1, (900, 3)), index=days, columns=[1, 2, 3])
    ic = ic.mask(rng.random(ic.shape) < 0.05).rename_axis(columns="alpha")
    tests, means = window_tests(ic), window_means(ic)
    assert tests.index.equals(means.index) and tests.index.names == ["alpha", "window"]
    assert tests["days"].tolist() == means["days"].tolist()
    np.testing.assert_allclose(tests["mean"].to_numpy(), means["mean"].to_numpy(), rtol=1e-12)
    np.testing.assert_allclose(tests["t"], tests["mean"] / tests["se"], rtol=1e-12)


# Task 3.4: the decay regression.

# ic_frame's first 87 days fall into these: 23, 21 and 43 days.
THREE = {
    "first": ("2024-01-01", "2024-01-31"),
    "second": ("2024-02-01", "2024-02-29"),
    "third": ("2024-03-01", "2024-04-30"),
}
# Each term as a combination of the coefficients a, b and c.
COMBINE = {"a": [1, 0, 0], "b": [0, 1, 0], "c": [0, 0, 1], "c - b": [0, -1, 1]}
STATS = ["estimate", "se", "t", "p"]


def three_windows(days: pd.DatetimeIndex) -> np.ndarray:
    """The regression's design on days: a constant and THREE's two switches."""
    second = (days >= "2024-02-01") & (days < "2024-03-01")
    return np.column_stack([np.ones(len(days)), second, days >= "2024-03-01"]).astype(float)


def newey_west_by_hand(y: np.ndarray, X: np.ndarray, lags: int):
    """OLS estimates and their Newey-West covariance, written out: the covariances k days
    apart weighted 1 - k / (lags + 1), and no small-sample correction."""
    bread = np.linalg.inv(X.T @ X)
    beta = bread @ X.T @ y
    scores = X * (y - X @ beta)[:, None]
    meat = scores.T @ scores
    for k in range(1, lags + 1):
        cross = scores[k:].T @ scores[:-k]
        meat += (1 - k / (lags + 1)) * (cross + cross.T)
    return beta, bread @ meat @ bread


def panel(rng, alphas: int, days: int = 87, start: str = "2024-01-01") -> pd.DataFrame:
    """Daily ICs of alphas that share a common daily part."""
    index = pd.bdate_range(start, periods=days, name="date")
    values = rng.normal(0.01, 0.1, (days, 1)) + rng.normal(0, 0.05, (days, alphas))
    return pd.DataFrame(values, index=index, columns=range(1, alphas + 1)).rename_axis(
        columns="alpha")


def test_the_decay_regression_estimates_the_changes_in_the_window_means():
    rng = np.random.default_rng(34)
    ic = panel(rng, 3, days=110, start="2023-12-18")  # some days before and after THREE
    ic = ic.mask(rng.random(ic.shape) < 0.1)
    found = decay_regression(ic, THREE)
    assert list(found.columns) == DECAY_COLUMNS and found.index.names == ["alpha", "term"]
    assert list(found.index) == [(alpha, term) for alpha in (1, 2, 3) for term in DECAY_TERMS]
    estimate = found["estimate"].unstack("term")
    means = window_means(ic, THREE)
    m = means["mean"].unstack("window")
    expected = {"a": m["first"], "b": m["second"] - m["first"], "c": m["third"] - m["first"],
                "c - b": m["third"] - m["second"]}
    for term, values in expected.items():
        np.testing.assert_allclose(estimate[term], values, rtol=0, atol=1e-14)
    days = means["days"].groupby(level="alpha").sum()
    assert (found["days"].unstack("term")["a"] == days).all()


def test_with_no_lags_a_change_adds_the_variances_of_its_two_means():
    # With no lags each window's mean has the variance sum(e^2) / n^2 of its own residuals,
    # and the three means are uncorrelated.
    y = np.random.default_rng(35).normal(0.01, 0.1, 87)
    found = decay_regression(ic_frame(y), THREE, lags=0).loc[7]
    v = [((part - part.mean()) ** 2).sum() / len(part) ** 2 for part in np.split(y, [23, 44])]
    expected = {"a": v[0], "b": v[0] + v[1], "c": v[0] + v[2], "c - b": v[1] + v[2]}
    for term, variance in expected.items():
        assert found.loc[term, "se"] == pytest.approx(np.sqrt(variance), rel=1e-10)
    assert (found["days"] == 87).all() and (found["lags"] == 0).all()


def test_with_lags_the_standard_errors_are_newey_wests():
    y = np.repeat(np.random.default_rng(36).normal(0.01, 0.1, 29), 3)  # streaks of 3 days
    ic = ic_frame(y)
    beta, cov = newey_west_by_hand(y, three_windows(ic.index), lags=3)
    found = decay_regression(ic, THREE, lags=3).loc[7]
    plain = decay_regression(ic, THREE, lags=0).loc[7]
    for term, weights in COMBINE.items():
        w = np.array(weights, dtype=float)
        row = found.loc[term]
        assert row["estimate"] == pytest.approx(w @ beta, rel=1e-10, abs=1e-15)
        assert row["se"] == pytest.approx(np.sqrt(w @ cov @ w), rel=1e-10)
        assert row["t"] == pytest.approx(row["estimate"] / row["se"], rel=1e-12)
        assert row["p"] == pytest.approx(2 * norm.sf(abs(row["t"])), rel=1e-9)
        assert row["se"] > 1.2 * plain.loc[term, "se"]  # the streaks widen it


def test_days_without_an_ic_or_outside_the_windows_play_no_part_in_the_regression():
    rng = np.random.default_rng(37)
    days = pd.bdate_range("2023-12-18", "2024-05-17", name="date")
    y = rng.normal(0.01, 0.1, len(days))
    y[rng.random(len(days)) < 0.1] = np.nan
    gappy = pd.DataFrame({7: y}, index=days).rename_axis(columns="alpha")
    inside = (days >= "2024-01-01") & (days <= "2024-04-30")
    kept = gappy[gappy[7].notna() & inside]
    pd.testing.assert_frame_equal(decay_regression(gappy, THREE), decay_regression(kept, THREE))


def test_too_few_days_or_equal_ics_in_a_window_leave_an_alpha_without_estimates():
    ic = ic_frame(np.random.default_rng(38).normal(0.01, 0.1, 87))
    ic[8] = ic[7].where((ic.index < "2024-02-02") | (ic.index > "2024-02-29"))  # 1 day left
    ic[9] = ic[7].where(ic.index < "2024-03-01", 0.05)  # equal ICs in the third window
    found = decay_regression(ic, THREE)
    for alpha in (8, 9):
        assert found.loc[alpha][STATS].isna().all().all()
    assert found.loc[8, "days"].tolist() == [67] * 4 and found.loc[9, "days"].tolist() == [87] * 4
    pd.testing.assert_frame_equal(found.loc[7], decay_regression(ic[[7]], THREE).loc[7])


def test_the_decay_regressions_lags_follow_the_rule_unless_given():
    rng = np.random.default_rng(39)
    ic = panel(rng, 2, days=1044, start="2013-01-01")  # 2013 to 2016, in the default WINDOWS
    ic.iloc[100:700, 1] = np.nan  # 1,044 days with an IC against 444
    found = decay_regression(ic)
    days = window_means(ic)["days"].groupby(level="alpha").sum().tolist()
    assert found["days"].tolist() == [days[0]] * 4 + [days[1]] * 4
    rule = [newey_west_lags(n) for n in days]
    assert rule == [6, 5] and found["lags"].tolist() == [6] * 4 + [5] * 4
    assert (decay_regression(ic, lags=2)["lags"] == 2).all()
    with pytest.raises(ValueError, match="lags"):
        decay_regression(ic, lags=-1)
    with pytest.raises(ValueError, match="three windows"):
        decay_regression(ic, {"first": ("2013-01-01", "2013-12-31")})


def test_pooling_one_alpha_gives_its_own_regression():
    # With one alpha, a day's sum across the alphas is that alpha's own contribution, so
    # Driscoll and Kraay's standard error is Newey and West's.
    ic = ic_frame(np.repeat(np.random.default_rng(40).normal(0.01, 0.1, 29), 3))
    own = decay_regression(ic, THREE, lags=3).loc[7].loc[POOLED_TERMS]
    pooled = pooled_decay(ic, THREE, lags=3)
    assert list(pooled.columns) == DECAY_COLUMNS and list(pooled.index) == POOLED_TERMS
    np.testing.assert_allclose(pooled[STATS], own[STATS], rtol=1e-9)
    assert (pooled["days"] == 87).all() and (pooled["lags"] == 3).all()


def test_copies_of_one_alpha_add_nothing_unless_taken_as_independent():
    y = np.repeat(np.random.default_rng(41).normal(0.01, 0.1, 29), 3)
    one = ic_frame(y)
    copies = pd.concat([one] * 5, axis=1, ignore_index=True)
    pd.testing.assert_frame_equal(pooled_decay(copies, THREE), pooled_decay(one, THREE), rtol=1e-9)
    # Taken as independent, the five copies look like five times the data.
    white = decay_regression(one, THREE, lags=0).loc[7].loc[POOLED_TERMS, "se"].to_numpy()
    independent = pooled_decay(copies, THREE, independent=True)
    np.testing.assert_allclose(independent["se"], white / np.sqrt(5), rtol=1e-9)
    assert (independent["lags"] == 0).all()


def test_a_balanced_pool_is_the_regression_of_the_average_alphas_ic():
    ic = panel(np.random.default_rng(42), 4)
    pooled = pooled_decay(ic, THREE, lags=2)
    average = decay_regression(ic.mean(axis=1).to_frame(0), THREE, lags=2).loc[0]
    np.testing.assert_allclose(pooled[STATS], average.loc[POOLED_TERMS, STATS], rtol=1e-9)
    each = decay_regression(ic, THREE, lags=2)["estimate"].unstack("term")
    np.testing.assert_allclose(pooled["estimate"], each[POOLED_TERMS].mean(), rtol=1e-9)


def test_an_unbalanced_pool_matches_a_dummy_for_each_alpha():
    rng = np.random.default_rng(43)
    ic = panel(rng, 3)
    ic = ic.mask(rng.random(ic.shape) < 0.15)
    ic.iloc[40:46] = np.nan  # six days with no IC at all, left out
    found = pooled_decay(ic, THREE, lags=2)
    kept = ic[ic.notna().any(axis=1)]
    day, alpha = np.nonzero(np.isfinite(kept.to_numpy()))
    X = np.column_stack([np.eye(3)[alpha], three_windows(kept.index[day])[:, 1:]])
    fit = OLS(kept.to_numpy()[day, alpha], X).fit(
        cov_type="hac-groupsum", cov_kwds={"time": day, "maxlags": 2, "use_correction": False})
    (b, c), cov = fit.params[-2:], fit.cov_params()[-2:, -2:]
    np.testing.assert_allclose(found["estimate"], [b, c, c - b], rtol=1e-9)
    se = np.sqrt([cov[0, 0], cov[1, 1], cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]])
    np.testing.assert_allclose(found["se"], se, rtol=1e-9)
    assert (found["days"] == len(kept)).all()


def test_the_pool_leaves_out_alphas_without_a_test_and_follows_the_rule():
    rng = np.random.default_rng(44)
    ic = panel(rng, 2, days=110, start="2023-12-18")  # 87 of the days in THREE
    thin = ic.copy()
    thin[3] = ic[1].where(ic.index >= "2024-02-01")  # no day in the first window
    pooled = pooled_decay(ic, THREE)
    pd.testing.assert_frame_equal(pooled_decay(thin, THREE), pooled)
    assert newey_west_lags(87) == 3 and (pooled["days"] == 87).all() and (pooled["lags"] == 3).all()
    empty = pooled_decay(thin[[3]], THREE)
    assert empty[STATS].isna().all().all() and (empty["days"] == 0).all()
    with pytest.raises(ValueError, match="lags"):
        pooled_decay(ic, THREE, lags=-1)


# Task 3.5: what luck gives across many tests.


def test_newey_west_t_gives_window_tests_t_for_many_columns_at_once():
    rng = np.random.default_rng(45)
    values = rng.normal(0.01, 0.1, (120, 6))
    values[rng.random(values.shape) < 0.1] = np.nan
    values[np.arange(120) % 6 != 0, 3] = np.nan  # about 20 values: fewer lags than the rest
    values[:, 4] = 0.02  # all equal: no t
    values[1:, 5] = np.nan  # one value: no t
    days = pd.bdate_range("2024-01-01", periods=120, name="date")
    ic = pd.DataFrame(values, index=days, columns=range(1, 7)).rename_axis(columns="alpha")
    before = values.copy()
    for lags in (0, 3):
        expected = window_tests(ic, ALL, lags=lags)["t"].to_numpy()
        np.testing.assert_allclose(newey_west_t(values, lags), expected, rtol=1e-12)
    rule = window_tests(ic, ALL)  # each column's own lags
    assert rule["lags"].iloc[3] < rule["lags"].max() - 1
    found = newey_west_t(values, rule["lags"].to_numpy())
    np.testing.assert_allclose(found, rule["t"].to_numpy(), rtol=1e-12)
    np.testing.assert_array_equal(values, before)
    with pytest.raises(ValueError, match="lags"):
        newey_west_t(values, -1)


def test_luck_keeps_each_days_alphas_together():
    ic = panel(np.random.default_rng(46), 2)
    ic[3] = ic[1]
    luck = luck_t(ic, THREE, resamples=50, block=5)
    assert luck.index.names == ["window", "resample"] and list(luck.columns) == [1, 2, 3]
    assert list(luck.index) == [(window, r) for window in THREE for r in range(50)]
    np.testing.assert_array_equal(luck[3].to_numpy(), luck[1].to_numpy())
    assert not np.allclose(luck[1], luck[2])


def test_luck_takes_each_alphas_mean_out():
    y = 0.05 + np.random.default_rng(47).normal(0, 0.1, 300)
    ic = ic_frame(y)
    assert window_tests(ic, ALL)["t"].iloc[0] > 5
    luck = luck_t(ic, ALL, resamples=400, block=5)[7]
    assert abs(luck.mean()) < 0.2 and 0.8 < luck.std() < 1.2


def test_blocks_keep_streaks_and_single_days_break_them_up():
    # Each day's IC is mostly the day before's: streaks far longer than the lags allow for.
    rng = np.random.default_rng(51)
    y = np.zeros(300)
    for day in range(1, 300):
        y[day] = 0.95 * y[day - 1] + rng.normal(0, 0.01)
    ic = ic_frame(y)
    single = luck_t(ic, ALL, resamples=300, block=1)[7]
    blocks = luck_t(ic, ALL, resamples=300, block=50)[7]
    assert 0.8 < single.std() < 1.25 and blocks.std() > 1.6


def test_luck_gives_each_alpha_the_rules_lags_for_its_days(monkeypatch):
    seen = []

    def spy(values, lags):
        seen.append((len(values), np.isfinite(values).sum(axis=0), np.asarray(lags)))
        return newey_west_t(values, lags)

    monkeypatch.setattr(evaluate, "newey_west_t", spy)
    ic = panel(np.random.default_rng(52), 2)
    ic.iloc[np.arange(87) % 4 != 0, 1] = np.nan  # 22 of 87 days: fewer lags
    luck_t(ic, ALL, resamples=5, block=20)  # 87 days need 5 blocks, cut to 87
    assert len(seen) == 5
    for rows, counts, lags in seen:
        assert rows == 87 and counts[0] == 87
        assert list(lags) == [newey_west_lags(n) for n in counts] and lags[1] < lags[0]


def test_blocks_as_long_as_the_window_only_rotate_it():
    # A rotation keeps the mean, which is 0 once taken out, so every t is 0.
    luck = luck_t(panel(np.random.default_rng(48), 3), THREE, resamples=20, block=200)
    assert np.abs(luck.to_numpy()).max() < 1e-9


def test_luck_leaves_out_days_without_any_ic_and_windows_too_short():
    ic = panel(np.random.default_rng(49), 2)
    ic.iloc[5, 0] = np.nan  # one alpha's gap: the day stays
    gappy = ic.copy()
    gappy.iloc[[30, 31, 60]] = np.nan  # days without any IC: left out
    luck = luck_t(gappy, THREE, resamples=30)
    pd.testing.assert_frame_equal(luck, luck_t(gappy.drop(gappy.index[[30, 31, 60]]), THREE,
                                               resamples=30))
    assert luck.notna().all().all()
    short = {"one day": ("2024-01-01", "2024-01-01"), "rest": ("2024-01-02", "2024-04-30")}
    luck = luck_t(ic, short, resamples=5)
    assert luck.loc["one day"].isna().all().all() and luck.loc["rest"].notna().all().all()


def test_luck_follows_its_seed():
    ic = panel(np.random.default_rng(50), 2)
    first = luck_t(ic, THREE, resamples=10, seed=1)
    pd.testing.assert_frame_equal(first, luck_t(ic, THREE, resamples=10, seed=1))
    assert not first.equals(luck_t(ic, THREE, resamples=10, seed=2))
    for bad in ({"resamples": 0}, {"block": 0}):
        with pytest.raises(ValueError, match="1 or more"):
            luck_t(ic, THREE, **bad)


def test_benjamini_hochberg_passes_up_to_the_last_p_value_under_its_bar():
    # Sorted, the p-values meet bars of k / 5 x 5%: 0.001 <= 0.01 passes and 0.035 > 0.02
    # fails, but 0.037 <= 0.04 passes, so the four smallest pass; 0.5 > 0.05.
    p = pd.Series([0.5, 0.036, 0.001, 0.037, 0.035], index=list("vwxyz"))
    found = multiple_testing(p)
    assert found.tolist() == [False, True, True, True, True] and list(found.index) == list("vwxyz")
    # Holm's bars, 5% / (6 - k), stop at the first p-value above its bar: 0.035 > 0.0125.
    # Benjamini and Yekutieli's are Benjamini and Hochberg's over 1 + 1/2 + ... + 1/5.
    for method in ("holm", "fdr_by"):
        assert multiple_testing(p, method=method).tolist() == [False, False, True, False, False]
    # At 1% the bars are k / 5 x 1%, and only 0.001 <= 0.002 meets one.
    assert multiple_testing(p, rate=0.01).tolist() == [False, False, True, False, False]


def test_missing_p_values_are_neither_tests_nor_passes():
    # Counted as tests, the two gaps would lower the bars to k / 7 x 5% and pass only 0.001.
    p = pd.Series([0.5, 0.036, np.nan, 0.001, 0.037, 0.035, np.nan])
    assert multiple_testing(p).tolist() == [False, True, False, True, True, True, False]
    assert not multiple_testing(pd.Series([np.nan, np.nan])).any()
    with pytest.raises(ValueError, match="method"):
        multiple_testing(p, method="bonferroni")
    with pytest.raises(ValueError, match="rate"):
        multiple_testing(p, rate=0)


# Task 3.6: the rank portfolios and their trading costs.


def test_a_weight_is_the_ranks_distance_from_the_middle_over_all_the_distances():
    # Four stocks: 1.5, 0.5, 0.5 and 1.5 from the middle rank, 2.5, a total of 4. Five:
    # 2, 1, 0, 1 and 2 from 3, a total of 6. Only the order counts, not the 400.
    alpha = frame([[10, 20, 30, 40, np.nan], [1, 2, 3, 4, 400]])
    found = rank_weights(alpha, everyone(alpha))
    expected = [[-0.375, -0.125, 0.125, 0.375, 0], [-1 / 3, -1 / 6, 0, 1 / 6, 1 / 3]]
    np.testing.assert_allclose(found.to_numpy(), expected, atol=1e-15)
    assert found.index.equals(alpha.index) and found.columns.equals(alpha.columns)


def test_tied_values_share_their_average_rank_in_the_weights():
    # Ranks 1.5, 1.5, 3 and 4 around 2.5, then 1, 3, 3 and 3.
    alpha = frame([[1, 1, 2, 3], [5, 7, 7, 7]])
    expected = [[-0.25, -0.25, 0.125, 0.375], [-0.5, 1 / 6, 1 / 6, 1 / 6]]
    np.testing.assert_allclose(rank_weights(alpha, everyone(alpha)).to_numpy(), expected,
                               atol=1e-15)


def test_the_weights_are_the_papers_scale_of_rank_less_a_half():
    rng = np.random.default_rng(36)
    days = pd.bdate_range("2024-01-01", periods=40, name="date")
    files = [f"F{k:02}" for k in range(30)]
    shape = (len(days), len(files))
    alpha = pd.DataFrame(rng.integers(0, 8, shape).astype(float), index=days, columns=files)
    alpha = alpha.mask(rng.random(shape) < 0.1)
    universe = pd.DataFrame(rng.random(shape) < 0.8, index=days, columns=files)
    found = rank_weights(alpha, universe).to_numpy()
    paper = scale(rank(alpha, universe) - 0.5, universe).fillna(0.0).to_numpy()
    np.testing.assert_allclose(found, paper, atol=1e-14)
    # Each day half the book is long and half short, and the absolute weights add up to 1.
    np.testing.assert_allclose(np.where(found > 0, found, 0).sum(axis=1), 0.5, atol=1e-14)
    np.testing.assert_allclose(np.where(found < 0, found, 0).sum(axis=1), -0.5, atol=1e-14)


def test_a_file_outside_the_universe_or_without_a_finite_value_gets_no_weight():
    alpha = frame([[1, 2, 3, 4, 5]] * 3)
    universe = everyone(alpha)
    universe.iloc[0, 4] = False
    alpha.iloc[1, 4], alpha.iloc[2, 4] = np.nan, np.inf
    expected = [[-0.375, -0.125, 0.125, 0.375, 0]] * 3
    np.testing.assert_allclose(rank_weights(alpha, universe).to_numpy(), expected, atol=1e-15)


def test_a_day_whose_values_all_tie_or_with_fewer_than_two_has_an_empty_book():
    nan = np.nan
    alpha = frame([[2, 2, 2], [nan, nan, 1], [nan, nan, nan], [1, 2, 3]])
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # no division of 0 by 0 on the way
        found = rank_weights(alpha, everyone(alpha))
    assert found.to_numpy().tolist() == [[0, 0, 0], [0, 0, 0], [0, 0, 0], [-0.5, 0, 0.5]]


def test_the_gross_return_is_the_weights_times_the_forward_returns():
    weights = frame([[-0.375, -0.125, 0.125, 0.375], [0.5, 0, -0.5, 0]])
    fwd = frame([[0.01, 0.02, -0.01, 0.03], [0.02, 0.5, -0.01, 0.5]])
    found = portfolio_returns(weights, fwd)
    assert list(found.columns) == PORTFOLIO_COLUMNS and found.index.equals(weights.index)
    # -0.00375 - 0.0025 - 0.00125 + 0.01125, then 0.01 + 0.005.
    assert found["gross"].tolist() == pytest.approx([0.00375, 0.015])


def test_a_stock_held_without_a_forward_return_earns_nothing():
    nan = np.nan
    weights = frame([[-0.5, 0, 0.5], [-0.5, 0, 0.5], [0, 0, 0], [-0.5, 0, 0.5]])
    fwd = frame([[0.01, 0.02, 0.03], [0.01, 0.02, nan], [0.01, 0.02, 0.03], [nan, nan, nan]])
    found = portfolio_returns(weights, fwd)["gross"]
    # CCC's missing return adds 0 on day 1; an empty book earns 0; and on day 3 no return
    # is known, so neither is the portfolio's.
    assert found.iloc[:3].tolist() == pytest.approx([0.01, -0.005, 0.0])
    assert np.isnan(found.iloc[3])


def test_the_traded_fraction_adds_up_every_purchase_and_sale():
    nan = np.nan
    alpha = frame([
        [1, 2, 3, 4],
        [1, 2, 3, 5],  # the same order: nothing to trade
        [4, 3, 2, 1],  # the opposite book: every position turned over, 2
        [4, 3, 2, nan],  # DDD goes: from .375 .125 -.125 -.375 to .5 0 -.5 0
        [6, 6, 6, 6],  # all tied: the book is sold off, 1
        [1, 2, 3, 4],  # and bought back, 1
    ])
    weights = rank_weights(alpha, everyone(alpha))
    traded = portfolio_returns(weights, 0 * alpha.fillna(0))["traded"]
    assert np.isnan(traded.iloc[0])  # no book before the first
    assert traded.iloc[1:].tolist() == pytest.approx([0, 2, 1, 1, 1])


def test_day_ts_book_earns_the_return_from_the_next_open_to_the_one_after():
    # The weights follow the order of the returns to come, so the book gains on every day
    # that has them; the last two days have none.
    rng = np.random.default_rng(8)
    open_ = pd.DataFrame(rng.uniform(10, 20, (len(DAYS), 5)), index=DAYS, columns=FILES)
    universe = everyone(open_)
    weights = rank_weights(open_.shift(-2) / open_.shift(-1), universe)
    found = portfolio_returns(weights, forward_returns(open_, universe))["gross"]
    expected = [(weights.iloc[t] * (open_.iloc[t + 2] / open_.iloc[t + 1] - 1)).sum()
                for t in range(6)]
    np.testing.assert_allclose(found.iloc[:6].to_numpy(), expected, atol=1e-15)
    assert (found.iloc[:6] > 0).all() and found.iloc[6:].isna().all()


def test_the_portfolio_checks_its_tables():
    alpha = frame([[1, 2, 3], [3, 2, 1]])
    universe = everyone(alpha)
    weights, fwd = rank_weights(alpha, universe), 0 * alpha
    with pytest.raises(ValueError, match="same days and files"):
        rank_weights(alpha, universe.iloc[1:])
    with pytest.raises(ValueError, match="True and False"):
        rank_weights(alpha, universe.astype(float))
    for other in (fwd.iloc[1:], fwd.rename(columns={"AAA": "ZZZ"})):
        with pytest.raises(ValueError, match="same days and files"):
            portfolio_returns(weights, other)
    with pytest.raises(ValueError, match="in order"):
        portfolio_returns(weights.iloc[::-1], fwd.iloc[::-1])
    with pytest.raises(ValueError, match="finite"):
        portfolio_returns(weights.replace(0.0, np.nan), fwd)


TWO_WINDOWS = {"early": (str(DAYS[0].date()), str(DAYS[3].date())),
               "late": (str(DAYS[4].date()), str(DAYS[7].date()))}


def test_window_costs_give_the_break_even_cost_and_the_net_return():
    nan = np.nan
    # A's first day has no traded fraction and its last two no return: both are left out.
    gross = table({"A": [0.05, 0.001, 0.003, 0.002, -0.001, -0.003, nan, nan],
                   "B": [0.001] * 8, "C": [nan] * 8})
    traded = table({"A": [nan, 0.5, 0.7, 0.6, 1, 1, 1, 1], "B": [0.0] * 8, "C": [0.5] * 8})
    found = window_costs(gross, traded, TWO_WINDOWS)
    nets = [f"net {cost}" for cost in COSTS_BPS]
    assert list(found.columns) == ["gross", "traded", "breakeven", *nets, "days"]
    assert found.index.tolist() == [("A", "early"), ("A", "late"), ("B", "early"),
                                    ("B", "late"), ("C", "early"), ("C", "late")]
    early, late = found.loc[("A", "early")], found.loc[("A", "late")]
    assert early[["gross", "traded", "days"]].tolist() == pytest.approx([0.002, 0.6, 3])
    assert early["breakeven"] == pytest.approx(0.002 / 0.6 * 10_000)
    assert early[nets].tolist() == pytest.approx([0.002, 0.00188, 0.0017, 0.0014])
    # Losing before costs: a negative break-even.
    assert late[["gross", "breakeven", "days"]].tolist() == pytest.approx([-0.002, -20, 2])
    # B never trades, so no cost can break it even; C has no returns at all.
    assert np.isnan(found.loc[("B", "early"), "breakeven"])
    assert found.loc[("B", "early"), nets].tolist() == pytest.approx([0.001] * 4)
    assert found.loc[("C", "late")].drop("days").isna().all()
    assert found.loc[("C", "late"), "days"] == 0


def test_the_mean_net_return_is_the_mean_of_the_daily_ones():
    rng = np.random.default_rng(37)
    gross = pd.DataFrame(rng.normal(0, 0.01, (8, 3)), index=DAYS, columns=[1, 2, 3])
    traded = pd.DataFrame(rng.uniform(0, 1, (8, 3)), index=DAYS, columns=[1, 2, 3])
    gross, traded = gross.mask(rng.random((8, 3)) < 0.2), traded.mask(rng.random((8, 3)) < 0.2)
    found = window_costs(gross, traded, TWO_WINDOWS, costs=(2.5,))
    assert "net 2.5" in found.columns
    for (column, name), row in found.iterrows():
        first, last = TWO_WINDOWS[name]
        daily = (gross[column] - 0.00025 * traded[column]).loc[first:last].dropna()
        assert row["days"] == len(daily)
        assert row["net 2.5"] == pytest.approx(daily.mean())


def test_window_costs_check_their_tables():
    gross = table({"A": [0.001] * 8})
    with pytest.raises(ValueError, match="same days and columns"):
        window_costs(gross, gross.iloc[1:], TWO_WINDOWS)
    with pytest.raises(ValueError, match="same days and columns"):
        window_costs(gross, gross.rename(columns={"A": "B"}), TWO_WINDOWS)
    with pytest.raises(ValueError, match="0 or more"):
        window_costs(gross, gross, TWO_WINDOWS, costs=(2, -1))


# Task 3.7: the ICs on many picks of the universe at once.


def messy(rng, days: int = 12, files: int = 30):
    """An alpha with ties, gaps and infinities, forward returns with gaps, and a universe
    that changes every few days."""
    index = pd.bdate_range("2024-01-01", periods=days, name="date")
    columns = [f"F{k:02}" for k in range(files)]
    alpha = rng.integers(0, 12, (days, files)).astype(float)
    alpha[rng.random((days, files)) < 0.1] = np.nan
    alpha[rng.random((days, files)) < 0.03] = np.inf
    fwd = np.round(rng.normal(0, 0.02, (days, files)), 3)
    fwd[rng.random((days, files)) < 0.1] = np.nan
    member = np.repeat(rng.random((-(-days // 4), files)) < 0.8, 4, axis=0)[:days]
    return (pd.DataFrame(alpha, index, columns), pd.DataFrame(fwd, index, columns),
            pd.DataFrame(member, index, columns))


def test_a_picks_ic_keeps_the_ranks_of_the_whole_universe():
    alpha, fwd = frame([[1, 2, 3, 4, 5]]), frame([[0.01, 0.02, 0.03, 0.05, 0.04]])
    held = np.array([True, False, False, True, True])[:, None]  # AAA, DDD and EEE
    found = picks_ic(alpha, fwd, everyone(fwd), [(slice(0, 1), held)], min_stocks=3)
    # Their ranks over all five are 1, 4, 5 and 1, 5, 4, whose correlation is 69 / 78; ranked
    # again among themselves they would be 1, 2, 3 and 1, 3, 2, with a correlation of 0.5.
    assert found.iloc[0, 0] == pytest.approx(69 / 78)
    assert found.index.equals(fwd.index) and found.columns.name == "pick"


def test_a_pick_of_the_whole_universe_gets_the_daily_ic():
    alpha, fwd, universe = messy(np.random.default_rng(37))
    alpha.iloc[2] = 1.0  # a day whose values all tie
    alpha.iloc[5, 4:] = np.nan  # and one with few of them
    all_files = np.ones((alpha.shape[1], 2), dtype=bool)
    found = picks_ic(alpha, fwd, universe, [(slice(0, 12), all_files)], min_stocks=5)
    expected = daily_ic(alpha, fwd, universe, min_stocks=5)["ic"].to_numpy()
    assert np.isnan(expected).tolist() == [k in (2, 5) for k in range(12)]
    # Exactly, for each of the two picks.
    np.testing.assert_array_equal(found.to_numpy(), np.column_stack([expected, expected]))


def test_every_picks_ic_is_the_correlation_over_its_own_stocks():
    alpha, fwd, universe = messy(np.random.default_rng(38))
    picks = random_picks(universe, size=12, picks=7, seed=5)
    assert len(picks) == 3
    found = picks_ic(alpha, fwd, universe, picks, min_stocks=2)
    assert found.shape == (12, 7) and found.notna().all(axis=None)
    for rows, held in picks:
        for day in range(rows.start, rows.stop):
            keep = (universe.iloc[day] & np.isfinite(alpha.iloc[day])
                    & fwd.iloc[day].notna()).to_numpy()
            x, y = alpha.iloc[day][keep].rank(), fwd.iloc[day][keep].rank()
            for pick in range(7):
                own = held[keep, pick]
                expected = np.corrcoef(x[own], y[own])[0, 1]
                assert found.iloc[day, pick] == pytest.approx(expected, abs=1e-12)


def test_a_picks_day_has_an_ic_under_the_daily_ics_rules():
    alpha = frame([[1, 2, 3, 4, 5], [2, 2, 2, 4, 5], [1, 2, 3, 4, 5], [1, 2, np.nan, 4, 5],
                   [np.nan, np.nan, np.nan, 4, 5], [1, 2, 3, 4, 5]])
    fwd = frame([[0.01, 0.02, 0.03, 0.04, 0.05]] * 6)
    fwd.iloc[2, :3] = 0.01
    universe = everyone(fwd)
    universe.loc[DAYS[0], "AAA"] = False
    first, last = np.array([True] * 3 + [False] * 2), np.array([False] + [True] * 4)
    picks = [(slice(0, 5), np.column_stack([first, last]))]
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # no division of 0 by 0 on the way
        found = picks_ic(alpha, fwd, universe, picks, min_stocks=3)
    # The first pick has two stocks on day 0, since AAA is outside the universe; three that
    # share one value on day 1 and one return on day 2; two on day 3, since CCC has no value;
    # and none on day 4. Day 5 is in no run.
    assert found[0].isna().all()
    assert found[1].notna().tolist() == [True, True, True, True, False, False]
    assert picks_ic(alpha, fwd, universe, picks, min_stocks=2)[0].notna().tolist() == [
        True, False, False, True, False, False]
    assert picks_ic(alpha, fwd, universe, picks).isna().all(axis=None)  # MIN_STOCKS


def test_picks_ic_checks_its_tables():
    fwd = frame([[0.01, 0.02, 0.03]] * 2)
    universe, held = everyone(fwd), np.ones((3, 2), dtype=bool)
    with pytest.raises(ValueError, match="alpha, fwd and universe must have the same days"):
        picks_ic(fwd.iloc[:1], fwd, universe, [(slice(0, 2), held)])
    for picks in ([], [(slice(0, 2), held[:2])], [(slice(0, 1), held), (slice(1, 2), held[:, :1])]):
        with pytest.raises(ValueError, match="a row per file and the same picks"):
            picks_ic(fwd, fwd, universe, picks)


# Task 3.8: the shuffled calendars behind the headline chart's band.

# ic_frame's first 42 days fall into these: 10, 8 and 24 days.
DEAL = {
    "first": ("2024-01-01", "2024-01-12"),
    "second": ("2024-01-15", "2024-01-24"),
    "third": ("2024-01-25", "2024-02-27"),
}


def windows_dealt(block: int, shuffles: int = 40) -> np.ndarray:
    """The window of DEAL that each shuffle puts each of 42 days in. One alpha has an IC of
    2^i on day i, so the sum of a window's ICs names its days, and their number is known."""
    ic = ic_frame(2.0 ** np.arange(42))
    means = shuffled_calendars(ic, DEAL, shuffles=shuffles, block=block)
    window = np.full((shuffles, 42), -1)
    for w, (name, length) in enumerate({"first": 10, "second": 8, "third": 24}.items()):
        sums = np.rint(means.loc[name][1].to_numpy() * length).astype(np.int64)
        inside = (sums[:, None] >> np.arange(42)) & 1 == 1
        assert (inside.sum(axis=1) == length).all() and (window[inside] == -1).all()
        window[inside] = w
    assert (window >= 0).all()  # every day is in exactly one window
    return window


def test_a_shuffled_calendar_deals_every_day_once_in_whole_blocks():
    window = windows_dealt(block=5)  # eight blocks of 5 days and a last one of 2
    cut = np.zeros(len(window), dtype=int)
    for start in range(0, 42, 5):
        days = window[:, start : start + 5]
        assert (np.diff(days, axis=1) >= 0).all()  # a block's days are dealt in their order
        cut += days[:, 0] != days[:, -1]
    assert cut.max() == 2  # only the two borders between the windows cut a block
    assert len({tuple(row) for row in window}) == len(window)  # no two shuffles are alike
    # Every block gets to every window: the last, short one too.
    assert all(set(window[:, start]) == {0, 1, 2} for start in range(0, 42, 5))


def test_blocks_of_one_day_break_the_days_up():
    window = windows_dealt(block=1)
    borders = (np.diff(window, axis=1) != 0).sum(axis=1)
    assert borders.min() > 10  # neighbours part: whole blocks of 5 allow 10 borders at most
    assert (np.diff(windows_dealt(block=5), axis=1) != 0).sum(axis=1).max() <= 10


def test_each_shuffle_sorts_the_alphas_again_and_keeps_their_means_together():
    ic = panel(np.random.default_rng(60), 4)
    means = shuffled_calendars(ic, THREE, shuffles=30, block=5)
    assert means.index.names == ["window", "shuffle"] and means.columns.name == "place"
    assert list(means.index) == [(window, s) for window in THREE for s in range(30)]
    assert list(means.columns) == [1, 2, 3, 4]
    first, second, third = (means.loc[window].to_numpy() for window in THREE)
    assert (np.diff(first, axis=1) <= 0).all()
    # Over the whole calendar each place adds up to all the ICs of one alpha.
    totals = 23 * first + 21 * second + 43 * third
    np.testing.assert_allclose(np.sort(totals, axis=1), np.tile(np.sort(ic.sum()), (30, 1)))
    assert len({tuple(np.argsort(row)) for row in totals}) > 1  # not always the same order


def test_an_alpha_that_never_changes_keeps_its_mean_in_every_window():
    days = pd.bdate_range("2024-01-01", periods=87, name="date")
    ic = pd.DataFrame({"x": 0.01, "y": 0.03, "z": 0.02}, index=days)
    ic.iloc[::7, 0] = np.nan  # its gaps are left out, not counted as 0
    ic.iloc[10, 1] = np.inf  # and so is an IC that is not a finite number
    means = shuffled_calendars(ic, THREE, shuffles=20, block=5)
    np.testing.assert_allclose(means, np.tile([0.03, 0.02, 0.01], (60, 1)), rtol=1e-12)


def test_a_single_block_leaves_the_calendar_as_it_is():
    rng = np.random.default_rng(61)
    ic = panel(rng, 5, days=110, start="2023-12-18")  # some days before and after THREE
    ic = ic.mask(rng.random(ic.shape) < 0.1)
    means = shuffled_calendars(ic, THREE, shuffles=2, block=87)
    real = window_means(ic, THREE)["mean"].unstack("window").sort_values("first", ascending=False)
    for window in THREE:
        np.testing.assert_allclose(means.loc[window], [real[window]] * 2, rtol=1e-12)


def test_luck_alone_makes_the_first_places_fall_back_and_the_last_ones_rise():
    rng = np.random.default_rng(62)
    days = pd.bdate_range("2024-01-01", periods=87, name="date")
    ic = pd.DataFrame(rng.normal(0, 0.1, (87, 12)), index=days)  # no alpha has any true IC
    means = shuffled_calendars(ic, THREE, shuffles=400, block=1)
    average = means.groupby(level="window").mean()
    assert average.at["first", 1] > 0.02 > 0.01 > average.at["third", 1]
    assert average.at["first", 12] < -0.02 < -0.01 < average.at["third", 12]


def test_the_shuffles_leave_out_days_without_any_ic_and_outside_the_windows():
    ic = panel(np.random.default_rng(63), 3, days=110, start="2023-12-18")
    ic.iloc[25, 0] = np.nan  # one alpha's gap: the day stays
    gappy = ic.copy()
    gappy.iloc[[30, 31, 60]] = np.nan  # days without any IC
    inside = ic.loc["2024-01-01":"2024-04-30"].index.difference(ic.index[[30, 31, 60]])
    found = shuffled_calendars(gappy, THREE, shuffles=20, block=5)
    pd.testing.assert_frame_equal(found, shuffled_calendars(ic.loc[inside], THREE, shuffles=20,
                                                            block=5))


def test_an_alpha_without_ics_comes_last_and_a_window_without_days_has_no_means():
    ic = panel(np.random.default_rng(64), 3)
    ic[2] = np.nan
    windows = THREE | {"later": ("2025-01-01", "2025-12-31")}
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        means = shuffled_calendars(ic, windows, shuffles=10, block=5)
    assert means.loc["later"].isna().all().all()
    for window in THREE:
        has = means.loc[window].notna()
        assert has[1].all() and has[2].all() and not has[3].any()


def test_the_shuffles_follow_their_seed():
    ic = panel(np.random.default_rng(65), 3)
    first = shuffled_calendars(ic, THREE, shuffles=10, seed=1)
    pd.testing.assert_frame_equal(first, shuffled_calendars(ic, THREE, shuffles=10, seed=1))
    assert not first.equals(shuffled_calendars(ic, THREE, shuffles=10, seed=2))
    pd.testing.assert_frame_equal(shuffled_calendars(ic, THREE),
                                  shuffled_calendars(ic, THREE, shuffles=4000, block=20, seed=0))
    for bad in ({"shuffles": 0}, {"block": 0}):
        with pytest.raises(ValueError, match="1 or more"):
            shuffled_calendars(ic, THREE, **bad)


def test_the_band_holds_the_middle_of_each_places_means():
    # A place's means are 0 to 100 above its own start, so 90% of them run from 5 to 95.
    start = np.array([0, 10, 40, 20, 30, 50, 60])
    places = pd.RangeIndex(1, 8, name="place")
    dots = pd.DataFrame(np.arange(101.0)[::-1, None] + start, columns=places)
    band = shuffled_band(dots, share=0.9, smooth=0)
    assert list(band.columns) == BAND_COLUMNS and band.index.equals(places)
    np.testing.assert_allclose(band["low"], 5 + start)
    np.testing.assert_allclose(band["high"], 95 + start)
    # Averaged over two places on either side, over one next to the ends, and at the ends
    # not at all.
    centred = np.array([0, 50 / 3, 20, 30, 40, 140 / 3, 60])
    band = shuffled_band(dots, share=0.9, smooth=2)
    np.testing.assert_allclose(band["low"], 5 + centred)
    np.testing.assert_allclose(band["high"], 95 + centred)
    default = shuffled_band(dots)
    np.testing.assert_allclose(default.loc[1], [2.5, 97.5])
    np.testing.assert_allclose(default.loc[4], np.array([2.5, 97.5]) + 30)  # all but none
    for bad in ({"share": 0}, {"share": 1}, {"smooth": -1}):
        with pytest.raises(ValueError, match="share|smooth"):
            shuffled_band(dots, **bad)


def test_the_band_holds_its_share_of_the_shuffles():
    ic = panel(np.random.default_rng(66), 30)
    dots = shuffled_calendars(ic, THREE, shuffles=2000, block=5).loc["third"]
    band = shuffled_band(dots)
    pd.testing.assert_frame_equal(band, shuffled_band(dots, share=0.95, smooth=4))
    inside = (dots >= band["low"]) & (dots <= band["high"])
    assert abs(inside.mean().mean() - 0.95) < 0.005
    assert inside.mean().between(0.93, 0.97).all()
