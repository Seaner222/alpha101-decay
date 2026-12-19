"""Tests for the operators (alpha101.operators): the time-series operators of task 2.3, and the
cross-sectional and element-wise operators of task 2.4. Small tables worked out by hand, and
random ones checked against slow versions that take one window, or one day, at a time. They
cover task 2.5's list (missing values, ties, a window longer than the history, flat windows,
files outside the universe, infinities) and the rule that no operator sees a later day. They
run offline."""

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
CROSS = ["rank", "scale", "indneutralize"]
ELEMENT = ["absolute", "log", "sign", "signedpower"]
ALL = ONE + TWO + CROSS + ELEMENT
GROUPS = pd.Series({"AAA": "tech", "BBB": "tech", "CCC": "bank"})  # DDD has no group


def frame(*columns) -> pd.DataFrame:
    """A table with one column per list, named AAA, BBB and so on, on consecutive weekdays."""
    days = pd.bdate_range("2010-01-04", periods=len(columns[0]), name="date")
    names = ["AAA", "BBB", "CCC", "DDD"][: len(columns)]
    data = {name: np.asarray(values, dtype=float) for name, values in zip(names, columns)}
    return pd.DataFrame(data, index=days).rename_axis(columns="file")


def table(*rows) -> pd.DataFrame:
    """A table with one row per list, on consecutive weekdays, and files F00, F01 and so on."""
    values = np.asarray(rows, dtype=float)
    days = pd.bdate_range("2010-01-04", periods=len(values), name="date")
    files = pd.Index([f"F{j:02}" for j in range(values.shape[1])], name="file")
    return pd.DataFrame(values, index=days, columns=files)


def everyone(x: pd.DataFrame) -> pd.DataFrame:
    """A universe in which every file of x is a member on every day."""
    return pd.DataFrame(True, index=x.index, columns=x.columns)


def members(x: pd.DataFrame, *rows) -> pd.DataFrame:
    """A universe for x, one row of 1s and 0s per day."""
    return pd.DataFrame(np.asarray(rows, dtype=bool), index=x.index, columns=x.columns)


def column(result: pd.DataFrame, name: str = "AAA") -> list:
    return result[name].tolist()


def approx(values):
    return pytest.approx(values, nan_ok=True)


def run(name: str, x: pd.DataFrame, y: pd.DataFrame, d) -> pd.DataFrame:
    """Any operator on x. y is the second table, and y / 50 the powers of signedpower; d is the
    window of the operators that take one; every file is a member on every day."""
    operator = getattr(op, name)
    if name in ONE:
        return operator(x, d)
    if name in TWO:
        return operator(x, y, d)
    if name == "signedpower":
        return operator(x, y / 50)
    if name == "indneutralize":
        return operator(x, GROUPS, everyone(x))
    if name in CROSS:
        return operator(x, everyone(x))
    return operator(x)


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
                    out[t, j] = 0.0 if flat else np.corrcoef(va, vb)[0, 1]
    return out


def random_cross_section(rows: int = 40, files: int = 12):
    """A table of random values with gaps and frequent ties, a universe that changes from day
    to day, and groups that leave two files out; with a day without values, a day with one
    value, a day of zeros and a day without members."""
    rng = np.random.default_rng(5)
    values = rng.normal(0, 1, (rows, files))
    values[:, :4] = rng.integers(-2, 3, (rows, 4))  # small whole numbers, which tie often
    values[rng.random((rows, files)) < 0.15] = nan
    values[5] = nan
    values[6, 1:] = nan
    values[7] = 0.0
    member = rng.random((rows, files)) < 0.8
    member[6, 0] = True
    member[8] = False
    x = table(*values)
    universe = pd.DataFrame(member, index=x.index, columns=x.columns)
    groups = pd.Series(["a", "b", "c"] * (files // 3), index=x.columns).drop(x.columns[-1])
    groups.iloc[3] = None
    return x, universe, groups


def slow_cross_section(name: str, x, universe, groups) -> np.ndarray:
    """The operator worked out one day and one file at a time, straight from the definitions."""
    a, member = x.to_numpy(dtype=float), universe.to_numpy(dtype=bool)
    labels = groups.reindex(x.columns)
    out = np.full(a.shape, nan)
    for t in range(a.shape[0]):
        keep = member[t] & ~np.isnan(a[t])
        v = a[t, keep]
        for j in np.flatnonzero(keep):
            if name == "rank":
                rank = (v < a[t, j]).sum() + ((v == a[t, j]).sum() + 1) / 2
                out[t, j] = (rank - 1) / (len(v) - 1) if len(v) > 1 else 0.5
            elif name == "scale":
                total = np.abs(v).sum()
                out[t, j] = a[t, j] / total if total > 0 else nan
            elif pd.notna(labels.iloc[j]):
                same = keep & (labels == labels.iloc[j]).to_numpy()
                out[t, j] = a[t, j] - a[t, same].mean()
    return out


def with_holes(x: pd.DataFrame, value: float) -> pd.DataFrame:
    """x with value, or minus value, in five places."""
    out = x.copy()
    for row, col, sign in [(3, 0, 1), (10, 1, -1), (11, 1, 1), (25, 2, -1), (40, 3, 1)]:
        out.iloc[row, col] = sign * value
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


def test_a_flat_window_has_no_spread_and_no_correlation_even_after_large_values():
    flat, other = frame([5e9, 3e9, 516, 516, 516, 516]), frame([1, 2, 3, 5, 4, 6])
    assert column(op.stddev(flat, 3))[-2:] == [0.0, 0.0]
    assert column(op.covariance(flat, other, 3))[-2:] == [0.0, 0.0]
    assert column(op.correlation(flat, other, 3))[-2:] == [0.0, 0.0]
    assert column(op.correlation(other, flat, 3))[-2:] == [0.0, 0.0]


def test_a_flat_window_needs_its_days_like_any_other():
    # Two days with a value are too few for a 4-day correlation, flat or not.
    flat, other = frame([nan, nan, 516, 516]), frame([1, 2, 3, 5])
    assert column(op.correlation(flat, other, 4)) == approx([nan, nan, nan, nan])
    assert column(op.correlation(flat, other, 2)) == approx([nan, nan, nan, 0.0])


def test_correlation_is_rounded_to_12_decimal_places():
    x, y = random_tables()
    out = op.correlation(x, y, 9).to_numpy()
    kept = out[~np.isnan(out)]
    assert len(kept) > 100
    assert np.array_equal(kept, np.round(kept, op.CORRELATION_DECIMALS))


def test_correlations_equal_in_exact_arithmetic_tie():
    # The same five pairs of sixths, like ts_rank values, in two orders: their correlations
    # are equal, but the order of the sums would set them about 1e-16 apart.
    x = np.array([5, 4, 3, 3, 6]) / 6
    y = np.array([1, 5, 4, 0, 2]) / 6
    order = [0, 4, 2, 1, 3]
    out = op.correlation(frame(x, x[order]), frame(y, y[order]), 5).iloc[-1]
    assert out["AAA"] == out["BBB"]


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


# Cross-section


def test_rank_runs_from_0_for_the_lowest_member_to_1_for_the_highest():
    # The scale of ts_rank: (rank - 1) / (n - 1) among the n members with a value.
    x = table([30, 10, 20, nan, 5], [1, 2, 3, 4, 5])
    out = op.rank(x, members(x, [1, 1, 1, 1, 0], [1, 1, 1, 1, 1]))
    assert out.iloc[0].tolist() == approx([1, 0, 0.5, nan, nan])
    assert out.iloc[1].tolist() == approx([0, 0.25, 0.5, 0.75, 1])


def test_rank_gives_tied_members_their_average_rank():
    x = table([5, 5, 1, 7])
    assert op.rank(x, everyone(x)).iloc[0].tolist() == [0.5, 0.5, 0.0, 1.0]


def test_rank_gives_a_lone_member_0_5_and_a_day_without_members_nothing():
    x = table([3, nan, 8], [nan, nan, nan], [1, 2, 3])
    out = op.rank(x, members(x, [1, 1, 0], [1, 1, 1], [0, 0, 0]))
    np.testing.assert_array_equal(out.to_numpy(), [[0.5, nan, nan], [nan] * 3, [nan] * 3])


def test_rank_leaves_out_files_outside_the_universe():
    # A file outside the index, however extreme, changes no member's rank.
    x = table([1, 2, 3, -100])
    assert op.rank(x, members(x, [1, 1, 1, 0])).iloc[0].tolist() == approx([0, 0.5, 1, nan])


def test_rank_compares_the_files_on_a_day_not_the_days_of_a_file():
    # The public code that task 2.7 checks against ranks down each column instead.
    x = table([1, 2], [3, 0], [5, 4])
    assert op.rank(x, everyone(x)).to_numpy().tolist() == [[0, 1], [1, 0], [1, 0]]


def test_scale_makes_the_members_add_up_to_1_in_absolute_value():
    x = table([30, -10, 20, nan, 5])
    universe = members(x, [1, 1, 1, 1, 0])
    assert op.scale(x, universe).iloc[0].tolist() == approx([0.5, -1 / 6, 1 / 3, nan, nan])
    assert op.scale(x, universe, 2).iloc[0].tolist() == approx([1, -1 / 3, 2 / 3, nan, nan])


def test_scale_gives_nothing_on_a_day_whose_members_are_all_0():
    x = table([0, 0, nan], [0, 4, 7])
    assert op.scale(x, members(x, [1, 1, 1], [1, 0, 0])).isna().all().all()


def test_indneutralize_subtracts_the_mean_of_the_members_of_the_group():
    x = table([30, 10, 20, nan, 5], [5, 5, 1, 7, 9])
    universe = members(x, [1, 1, 1, 1, 0], [1, 1, 1, 1, 1])
    groups = pd.Series({"F00": "tech", "F01": "tech", "F02": "bank", "F03": "bank",
                        "F04": "bank"})
    out = op.indneutralize(x, groups, universe)
    # On the first day F02 is the only bank with a value and a place in the index: it gets 0.
    assert out.iloc[0].tolist() == approx([10, -10, 0, nan, nan])
    assert out.iloc[1].tolist() == approx([0, 0, 1 - 17 / 3, 7 - 17 / 3, 9 - 17 / 3])


def test_indneutralize_gives_a_file_without_a_group_nothing():
    # Groups can be codes, as SIC codes will be; F03 has none, and its value counts for no one.
    x = table([1, 2, 3, 100], [4, 6, 8, 100])
    codes = pd.Series({"F00": 3571, "F01": 3571, "F02": 3571})
    expected = [[-1, 0, 1, nan], [-2, 0, 2, nan]]
    np.testing.assert_array_equal(op.indneutralize(x, codes, everyone(x)).to_numpy(), expected)
    labels = pd.Series({"F00": "a", "F01": "a", "F02": "a", "F03": None})
    np.testing.assert_array_equal(op.indneutralize(x, labels, everyone(x)).to_numpy(), expected)


def test_indneutralize_finds_each_file_s_group_by_its_name():
    x = table([1, 2, 3, 4])
    groups = pd.Series({"F00": "a", "F01": "b", "F02": "a", "F03": "b"})
    other_order = pd.concat([groups.iloc[::-1], pd.Series({"ZZZ": "a"})])  # and a stranger
    out = op.indneutralize(x, groups, everyone(x))
    assert out.iloc[0].tolist() == [-1, -1, 1, 1]
    pd.testing.assert_frame_equal(op.indneutralize(x, other_order, everyone(x)), out)


def test_indneutralize_needs_one_label_per_file():
    x = table([1, 2])
    with pytest.raises(TypeError, match="Series"):
        op.indneutralize(x, {"F00": "a", "F01": "a"}, everyone(x))
    with pytest.raises(ValueError, match="more than one label"):
        op.indneutralize(x, pd.Series(["a", "b", "a"], index=["F00", "F01", "F00"]), everyone(x))


def test_the_cross_section_needs_a_universe_with_the_same_days_and_files():
    x = table([1, 2, 3], [4, 5, 6])
    universe = everyone(x)
    with pytest.raises(ValueError, match="the table's days and files"):
        op.rank(x, universe.iloc[1:])
    with pytest.raises(ValueError, match="the table's days and files"):
        op.scale(x, universe[["F01", "F00", "F02"]])
    with pytest.raises(ValueError, match="True or False"):
        op.rank(x, universe.astype(float))
    with pytest.raises(TypeError, match="DataFrame"):
        op.indneutralize(x, pd.Series({"F00": "a"}), universe.to_numpy())


@pytest.mark.parametrize("name", CROSS)
def test_matches_a_slow_version_that_takes_one_day_at_a_time(name):
    x, universe, groups = random_cross_section()
    universe_before, groups_before = universe.copy(), groups.copy()
    if name == "indneutralize":
        out = op.indneutralize(x, groups, universe)
    else:
        out = getattr(op, name)(x, universe)
    expected = slow_cross_section(name, x, universe, groups)
    np.testing.assert_allclose(out.to_numpy(), expected, rtol=1e-9, atol=1e-12, equal_nan=True)
    pd.testing.assert_frame_equal(universe, universe_before)
    pd.testing.assert_series_equal(groups, groups_before)


# Element-wise


def test_absolute_and_sign():
    x = frame([-2, 0, 3.5, nan])
    assert column(op.absolute(x)) == approx([2, 0, 3.5, nan])
    assert column(op.sign(x)) == approx([-1, 0, 1, nan])


def test_log_is_the_natural_log_and_missing_at_0_or_below():
    assert column(op.log(frame([math.e, 1, 0, -1, nan]))) == approx([1, 0, nan, nan, nan])


def test_signedpower_keeps_the_sign_of_x():
    # A plain power would square -4 into 16, and have no square root of it.
    x = frame([-4, 4, 0, -0.25, nan])
    assert column(op.signedpower(x, 2)) == approx([-16, 16, 0, -0.0625, nan])
    assert column(op.signedpower(x, 0.5)) == approx([-2, 2, 0, -0.5, nan])


def test_signedpower_takes_a_table_of_powers():
    # 1 to a missing power, and 0 to a negative one, are missing too.
    x, a = frame([2, -2, 1, 1, 0]), frame([3, 2, nan, 5, -1])
    assert column(op.signedpower(x, a)) == approx([8, -4, nan, 1, nan])


@pytest.mark.parametrize("a", [nan, math.inf, "2", None, True])
def test_a_power_or_a_scale_must_be_a_finite_number(a):
    x = frame([1.0, 2.0])
    with pytest.raises(ValueError, match="must be a finite number"):
        op.signedpower(x, a)
    with pytest.raises(ValueError, match="must be a finite number"):
        op.scale(x, everyone(x), a)


# Infinities


def test_the_log_of_a_rank_of_0_is_missing():
    # The day's lowest member has a rank of 0, which six formulas take the log of, divide by
    # or raise to a power that can be negative.
    x = table([3, 1, 2])
    ranks = op.rank(x, everyone(x))
    assert op.log(ranks).iloc[0].tolist() == approx([0, nan, math.log(0.5)])
    assert op.ts_sum(1 / ranks, 1).iloc[0].tolist() == approx([1, nan, 2])


@pytest.mark.parametrize("name", ALL)
def test_every_operator_treats_an_infinity_as_a_missing_value(name):
    x, y = random_tables()
    with_inf = run(name, with_holes(x, math.inf), with_holes(y, math.inf), 5)
    with_nan = run(name, with_holes(x, nan), with_holes(y, nan), 5)
    pd.testing.assert_frame_equal(with_inf, with_nan, check_exact=True)


@pytest.mark.filterwarnings("ignore::RuntimeWarning")  # numpy's word on the overflows
@pytest.mark.parametrize("name", ALL)
def test_no_operator_returns_an_infinity(name):
    # Values whose sums, squares, products and powers overflow, and a log and a power of 0.
    big = 1e308
    x = frame([big, big, big, -big, big, 0], [big, 0, 0, 1e-300, 1e200, 0],
              [1e-300, 1e200, -1e200, 1e-300, 5, 1e200], [big, -big, big, big, nan, 2])
    y = frame([500] * 6, [-50] * 6, [-100] * 6, [big, -big, big, big, big, -big])
    assert not np.isinf(run(name, x, y, 3).to_numpy()).any()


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
@pytest.mark.parametrize("d", [3, 9.7, 20])
def test_a_window_s_value_depends_on_that_window_alone(name, d):
    # Values in the trillions, then ordinary ones. A running sum would carry the rounding of
    # the trillions into the later windows, so a day's value would depend on whether the
    # table starts before them; the value from the window's own rows must be the same, bit
    # for bit.
    rng = np.random.default_rng(11)
    x = np.r_[rng.normal(1e12, 1e11, (40, 4)), rng.normal(0, 1, (40, 4))]
    y = np.r_[rng.normal(-1e12, 1e11, (40, 4)), rng.normal(5, 1, (40, 4))]
    x[:, 2] = np.r_[rng.integers(0, 3, 40) * 1e12, rng.integers(0, 3, 40)]  # ties
    x[rng.random(x.shape) < 0.1] = nan
    xs, ys = frame(*x.T), frame(*y.T)
    full = run(name, xs, ys, d).to_numpy()
    need = math.floor(d) + (1 if name in ("delay", "delta") else 0)
    for t in range(60, 80):
        rows = slice(t + 1 - need, t + 1)
        part = run(name, xs.iloc[rows], ys.iloc[rows], d).to_numpy()
        assert np.array_equal(part[-1], full[t], equal_nan=True)


@pytest.mark.parametrize("name", ALL)
def test_no_operator_sees_a_later_day(name):
    x, y = random_tables()
    before = run(name, x, y, 7)
    later = x.index > x.index[30]
    x2, y2 = x.copy(), y.copy()
    x2.loc[later] = np.random.default_rng(1).normal(0, 1e6, (later.sum(), 4))
    y2.loc[later] = nan
    after = run(name, x2, y2, 7)
    pd.testing.assert_frame_equal(after.loc[~later], before.loc[~later], check_exact=True)


@pytest.mark.parametrize("name", ALL)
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


@pytest.mark.parametrize("name", ALL)
def test_a_table_without_days_or_without_files_does_not_fail(name):
    x, y = random_tables()
    assert run(name, x.iloc[:0], y.iloc[:0], 3).shape == (0, 4)
    assert run(name, x.iloc[:, :0], y.iloc[:, :0], 3).shape == (60, 0)


def test_the_two_tables_must_have_the_same_days_and_files():
    x, y = random_tables()
    with pytest.raises(ValueError, match="same days and files"):
        op.correlation(x, y.iloc[1:], 5)
    with pytest.raises(ValueError, match="same days and files"):
        op.covariance(x, y[["BBB", "AAA", "CCC", "DDD"]], 5)
    with pytest.raises(ValueError, match="same days and files"):
        op.signedpower(x, y.iloc[1:])


def test_the_operators_take_tables():
    with pytest.raises(TypeError, match="DataFrame"):
        op.ts_sum(pd.Series([1.0, 2.0]), 2)
    with pytest.raises(TypeError, match="DataFrame"):
        op.log(np.array([[1.0, 2.0]]))
    x = table([1, 2])
    with pytest.raises(TypeError, match="DataFrame"):
        op.rank(x.iloc[0], everyone(x))
