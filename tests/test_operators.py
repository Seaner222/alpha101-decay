"""Tests for the time-series operators of task 2.3 (alpha101.operators): small tables worked
out by hand, and random ones checked against a slow version that takes one window at a time.
They cover task 2.5's list for these operators (missing days, ties, a window longer than the
history, flat windows) and the rule that no operator sees a later day. They run offline."""

import math

import numpy as np
import pandas as pd
import pytest

from alpha101 import inputs
from alpha101 import operators as op

nan = np.nan
ONE = ["delay", "delta", "ts_sum", "product", "stddev", "ts_min", "ts_max", "ts_argmin",
       "ts_argmax", "ts_rank", "decay_linear"]
TWO = ["covariance", "correlation"]


def frame(*columns) -> pd.DataFrame:
    """A table with one column per list, named AAA, BBB and so on, on consecutive weekdays."""
    days = pd.bdate_range("2010-01-04", periods=len(columns[0]), name="date")
    names = ["AAA", "BBB", "CCC", "DDD"][: len(columns)]
    data = {name: np.asarray(values, dtype=float) for name, values in zip(names, columns)}
    return pd.DataFrame(data, index=days).rename_axis(columns="file")


def column(result: pd.DataFrame, name: str = "AAA") -> list:
    return result[name].tolist()


def approx(values):
    return pytest.approx(values, nan_ok=True)


def run(name: str, x: pd.DataFrame, y: pd.DataFrame, d) -> pd.DataFrame:
    operator = getattr(op, name)
    return operator(x, y, d) if name in TWO else operator(x, d)


def random_tables(rows: int = 60) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Two tables of four random walks, with gaps, a flat stretch, a late start and a column of
    small whole numbers, which ties often."""
    rng = np.random.default_rng(0)
    x = 100 + rng.normal(0, 1, (rows, 4)).cumsum(axis=0)
    x[rng.random((rows, 4)) < 0.1] = nan
    x[20:27, 1] = 101.0
    x[:, 2] = rng.integers(0, 4, rows)
    x[7:9, 2] = nan
    x[:5, 3] = nan
    y = 50 + rng.normal(0, 1, (rows, 4)).cumsum(axis=0)
    y[rng.random((rows, 4)) < 0.1] = nan
    y[30:36, 0] = 49.0
    return frame(*x.T), frame(*y.T)


def slow(name: str, x: pd.DataFrame, y: pd.DataFrame | None, d) -> np.ndarray:
    """The operator worked out one window at a time, straight from the module's definitions."""
    days, a = math.floor(d), x.to_numpy(dtype=float)
    b = None if y is None else y.to_numpy(dtype=float)
    need = math.ceil(0.75 * days)
    out = np.full(a.shape, nan)
    for j in range(a.shape[1]):
        for t in range(a.shape[0]):
            if name in ("delay", "delta"):
                if t >= days:
                    then = a[t - days, j]
                    out[t, j] = then if name == "delay" else a[t, j] - then
                continue
            start = max(0, t - days + 1)
            wa = a[start : t + 1, j][::-1]  # wa[k] is k days ago
            wb = None if b is None else b[start : t + 1, j][::-1]
            keep = ~np.isnan(wa) if wb is None else ~(np.isnan(wa) | np.isnan(wb))
            n = keep.sum()
            if n < need:
                continue
            ago, va = np.flatnonzero(keep), wa[keep]
            if name == "ts_sum":
                out[t, j] = days * va.mean()
            elif name == "product":
                p = va.prod()
                out[t, j] = np.sign(p) * abs(p) ** (days / n)
            elif name == "ts_min":
                out[t, j] = va.min()
            elif name == "ts_max":
                out[t, j] = va.max()
            elif name == "ts_argmin":
                out[t, j] = ago[np.argmin(va)]  # the first in today-first order is the latest
            elif name == "ts_argmax":
                out[t, j] = ago[np.argmax(va)]
            elif name == "ts_rank":
                if keep[0]:
                    rank = (va < wa[0]).sum() + ((va == wa[0]).sum() + 1) / 2
                    out[t, j] = (rank - 1) / (n - 1) if n > 1 else 0.5
            elif name == "decay_linear":
                weights = days - ago
                out[t, j] = (weights * va).sum() / weights.sum()
            elif n >= 2:
                vb = va if wb is None else wb[keep]
                flat = va.min() == va.max() or vb.min() == vb.max()
                if name == "stddev":
                    out[t, j] = 0.0 if flat else va.std(ddof=1)
                elif name == "covariance":
                    out[t, j] = 0.0 if flat else np.cov(va, vb, ddof=1)[0, 1]
                else:
                    out[t, j] = nan if flat else np.corrcoef(va, vb)[0, 1]
    return out


# Windows


@pytest.mark.parametrize(
    "d, days",
    [(1, 1), (5, 5), (9.4, 9), (np.float64(2.99), 2), (np.int64(20), 20), (17.9171, 17)],
)
def test_a_window_is_the_whole_number_of_days(d, days):
    assert op.window_days(d) == days
    assert type(op.window_days(d)) is int


@pytest.mark.parametrize("d", [0, 0.99, -3, nan, math.inf, "5", None, True])
def test_a_window_needs_a_number_of_days_of_1_or_more(d):
    with pytest.raises(ValueError, match="a window must be"):
        op.window_days(d)
    with pytest.raises(ValueError, match="a window must be"):
        op.ts_sum(frame([1.0, 2.0]), d)


def test_three_quarters_of_a_window_must_have_a_value_as_for_adv():
    assert [op.min_days(d) for d in (1, 2, 3, 4, 5, 10, 20, 250)] == [1, 2, 3, 3, 4, 8, 15, 188]
    assert op.COVERAGE == inputs.ADV_COVERAGE


# delay and delta


def test_delay_moves_each_column_down_d_rows():
    x = frame([1, 2, 4, 7, nan, 16], [5, 4, 3, 2, 1, 0])
    assert column(op.delay(x, 2)) == approx([nan, nan, 1, 2, 4, 7])
    assert column(op.delay(x, 2.7), "BBB") == approx([nan, nan, 5, 4, 3, 2])
    assert op.delay(x, 6).isna().all().all()


def test_delta_is_today_minus_d_days_ago():
    x = frame([1, 2, 4, 7, nan, 16])
    assert column(op.delta(x, 1)) == approx([nan, 1, 2, 3, nan, nan])
    assert column(op.delta(x, 3)) == approx([nan, nan, nan, 6, nan, 12])


# Sums and products


def test_ts_sum_adds_up_the_last_d_days():
    x = frame([1, 2, nan, 4, 5, 6])
    assert column(op.ts_sum(x, 2)) == approx([nan, 3, nan, nan, 9, 11])


def test_ts_sum_counts_a_missing_day_as_the_mean_of_the_others():
    # A 4-day window needs 3 days with a value; with 3, the fourth counts as their mean.
    x = frame([1, 2, nan, 4, 5, 6])
    assert column(op.ts_sum(x, 4)) == approx([nan, nan, nan, 4 * 7 / 3, 4 * 11 / 3, 4 * 5])


def test_product_multiplies_the_last_d_days():
    x = frame([2, 3, 4, 5, 0, -1])
    assert column(op.product(x, 3)) == approx([nan, nan, 24, 60, 0, 0])
    assert column(op.product(x, 1)) == approx([2, 3, 4, 5, 0, -1])


def test_product_counts_a_missing_day_as_the_geometric_mean_of_the_others():
    x = frame([2, -1, 3, nan, 0.5, 4])
    six, one_and_a_half = 6 ** (4 / 3), 1.5 ** (4 / 3)
    assert column(op.product(x, 4)) == approx([nan, nan, -six, -six, -one_and_a_half, six])


def test_decay_linear_weights_today_most():
    # Weights 3, 2, 1 for today, yesterday and the day before: (3 x 4 + 2 x 2 + 1 x 1) / 6.
    x = frame([1, 2, 4, nan, 8])
    assert column(op.decay_linear(x, 3)) == approx([nan, nan, 17 / 6, nan, nan])


def test_decay_linear_rescales_the_weights_of_the_days_present():
    # 4-day windows: on day 3 today is missing, and on day 4 the day before is.
    x = frame([1, 2, 4, nan, 8])
    assert column(op.decay_linear(x, 4)) == approx([nan, nan, 24 / 9, 17 / 6, 42 / 7])


# Spread


def test_stddev_divides_by_n_minus_1():
    x = frame([1, 2, 3, 4, 6])
    expected = [nan, nan, 1.0, math.sqrt(5 / 3), math.sqrt(8.75 / 3)]
    assert column(op.stddev(x, 4)) == approx(expected)
    assert column(op.stddev(frame([3, 7]), 2)) == approx([nan, 4 / math.sqrt(2)])


def test_covariance_and_correlation_on_a_small_case():
    x, y = frame([1, 2, 3, 4]), frame([1, 3, 2, 0])
    assert column(op.covariance(x, y, 3)) == approx([nan, nan, 0.5, -1.5])
    assert column(op.correlation(x, y, 3)) == approx([nan, nan, 0.5, -3 / math.sqrt(2 * 42 / 9)])


def test_correlation_of_a_straight_line_is_1_or_minus_1():
    x = frame([1, 2, 3, 4, 5])
    assert column(op.correlation(x, 2 * x + 1, 5))[-1] == approx(1.0)
    assert column(op.correlation(x, -x, 2)) == approx([nan, -1, -1, -1, -1])


def test_correlation_uses_the_days_on_which_both_have_a_value():
    x, y = frame([1, 2, nan, 3]), frame([1, 3, 5, 2])
    assert column(op.correlation(x, y, 4))[-1] == approx(0.5)
    assert column(op.covariance(x, y, 4))[-1] == approx(0.5)


def test_a_flat_window_has_no_spread_even_after_large_values():
    flat, other = frame([5e9, 3e9, 516, 516, 516, 516]), frame([1, 2, 3, 5, 4, 6])
    assert column(op.stddev(flat, 3))[-2:] == [0.0, 0.0]
    assert column(op.covariance(flat, other, 3))[-2:] == [0.0, 0.0]
    assert np.isnan(column(op.correlation(flat, other, 3))[-2:]).all()
    assert np.isnan(column(op.correlation(other, flat, 3))[-2:]).all()


def test_spread_stays_exact_after_a_fall_of_many_orders_of_magnitude():
    # Like FRCB: a dollar volume in the billions that falls to the hundreds. Running sums
    # carry the rounding of the billions into the later windows; the two passes must not.
    rng = np.random.default_rng(7)
    volume = np.r_[rng.normal(2e9, 4e8, 300), 516 + rng.normal(0, 30, 30)]
    price = np.r_[rng.normal(100, 5, 300), 3 + rng.normal(0, 0.2, 30)]
    corr = op.correlation(frame(price), frame(volume), 10)["AAA"].to_numpy()
    spread = op.stddev(frame(volume), 10)["AAA"].to_numpy()
    for t in range(310, 330):
        window = slice(t - 9, t + 1)
        expected = np.corrcoef(price[window], volume[window])[0, 1]
        assert corr[t] == pytest.approx(expected, abs=1e-9)
        assert spread[t] == pytest.approx(np.std(volume[window], ddof=1), rel=1e-9)


# Order statistics


def test_ts_min_and_ts_max_use_the_days_present():
    x = frame([3, 1, nan, 4, 1, 5])
    assert column(op.ts_min(x, 4)) == approx([nan, nan, nan, 1, 1, 1])
    assert column(op.ts_max(x, 4)) == approx([nan, nan, nan, 4, 4, 5])
    assert column(op.ts_max(x, 3)) == approx([nan, nan, nan, nan, nan, 5])


def test_ts_argmax_and_ts_argmin_count_days_ago():
    x = frame([1, 5, 3, 2, 5, 0])
    assert column(op.ts_argmax(x, 3)) == approx([nan, nan, 1, 2, 0, 1])
    assert column(op.ts_argmin(x, 3)) == approx([nan, nan, 2, 0, 1, 0])


def test_ts_argmax_and_ts_argmin_give_a_tie_to_the_latest_day():
    x = frame([2, 2, 1, 1])
    assert column(op.ts_argmax(x, 3)) == approx([nan, nan, 1, 2])
    assert column(op.ts_argmin(x, 3)) == approx([nan, nan, 0, 0])


def test_ts_argmax_counts_the_missing_days_it_skips():
    x = frame([4, nan, 1, 2])
    assert column(op.ts_argmax(x, 4))[-1] == 3
    assert column(op.ts_argmin(x, 4))[-1] == 1


def test_ts_rank_runs_from_0_for_the_lowest_to_1_for_the_highest():
    x = frame([1, 3, 2, 3, nan, 0])
    assert column(op.ts_rank(x, 3)) == approx([nan, nan, 0.5, 0.75, nan, nan])
    assert column(op.ts_rank(x, 4)) == approx([nan, nan, 0.5, 2.5 / 3, nan, 0.0])
    assert column(op.ts_rank(frame([1, 2, 3]), 3))[-1] == 1.0
    assert column(op.ts_rank(frame([1, 2, 3]), 1)) == [0.5, 0.5, 0.5]


# Every operator


@pytest.mark.parametrize("name", ONE + TWO)
@pytest.mark.parametrize("d", [1, 2, 3, 5, 9.7, 20, 70])
def test_matches_a_slow_version_that_takes_one_window_at_a_time(name, d):
    x, y = random_tables()
    expected = slow(name, x, y if name in TWO else None, d)
    np.testing.assert_allclose(
        run(name, x, y, d).to_numpy(), expected, rtol=1e-9, atol=1e-12, equal_nan=True
    )


@pytest.mark.parametrize("name", ONE + TWO)
def test_no_operator_sees_a_later_day(name):
    x, y = random_tables()
    before = run(name, x, y, 7)
    later = x.index > x.index[30]
    x2, y2 = x.copy(), y.copy()
    x2.loc[later] = np.random.default_rng(1).normal(0, 1e6, (later.sum(), 4))
    y2.loc[later] = nan
    after = run(name, x2, y2, 7)
    pd.testing.assert_frame_equal(after.loc[~later], before.loc[~later], check_exact=True)


@pytest.mark.parametrize("name", ONE + TWO)
def test_keeps_the_days_and_files_and_leaves_the_input_alone(name):
    x, y = random_tables()
    x_before, y_before = x.copy(), y.copy()
    out = run(name, x, y, 5)
    assert out.index.equals(x.index) and out.columns.equals(x.columns)
    assert (out.dtypes == float).all()
    pd.testing.assert_frame_equal(x, x_before)
    pd.testing.assert_frame_equal(y, y_before)


@pytest.mark.parametrize("name", ONE + TWO)
def test_a_window_longer_than_the_table_gives_nothing_but_does_not_fail(name):
    x, y = random_tables(rows=5)
    assert run(name, x, y, 10).isna().all().all()
    empty_x, empty_y = x.iloc[:0], y.iloc[:0]
    assert run(name, empty_x, empty_y, 3).shape == (0, 4)


def test_the_two_tables_must_have_the_same_days_and_files():
    x, y = random_tables()
    with pytest.raises(ValueError, match="same days and files"):
        op.correlation(x, y.iloc[1:], 5)
    with pytest.raises(ValueError, match="same days and files"):
        op.covariance(x, y[["BBB", "AAA", "CCC", "DDD"]], 5)


def test_the_operators_take_tables():
    with pytest.raises(TypeError, match="DataFrame"):
        op.ts_sum(pd.Series([1.0, 2.0]), 2)
