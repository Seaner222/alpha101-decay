"""Phase 3, tasks 3.1 to 3.3: the forward returns, the daily IC and its Newey-West tests.
Every test runs offline on small made-up tables."""

import warnings

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm, spearmanr
from statsmodels.stats.sandwich_covariance import S_hac_simple

from alpha101.evaluate import (
    FWD_REASONS,
    IC_COLUMNS,
    MIN_STOCKS,
    MISSING_COLUMNS,
    TEST_COLUMNS,
    WINDOW_COLUMNS,
    daily_ic,
    forward_returns,
    missing_forward_returns,
    newey_west_lags,
    same_close_returns,
    window_means,
    window_tests,
)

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
