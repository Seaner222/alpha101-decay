"""Tests for the cross-check of task 2.7 (alpha101.crosscheck): the sample, the running of
outside code, the readings of the notation and the comparison. The outside code is never
run here: a stand-in module, made up for the tests, takes its place. The tests marked paper
read the formulas from a local copy of the paper's text (see tests/test_formulas.py) and are
skipped without one. All run offline."""

import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.stats import rankdata

from alpha101 import crosscheck as cc
from alpha101 import formulas as fm
from alpha101 import operators as op
from alpha101.alphas import alpha_tree, computable, evaluate, read_alpha_tags
from alpha101.config import PAPER_TEXT
from alpha101.inputs import Inputs, daily_returns, mean_dollar_volume, typical_price

nan = np.nan
PAPER = Path(os.environ.get("ALPHA101_PAPER_TEXT", PAPER_TEXT))
paper = pytest.mark.skipif(not PAPER.is_file(), reason="no local text of the paper")

# A stand-in for the outside code, made up for these tests: a class Alphas that reads Wind's
# column names and units, as the harness expects, with alphas that do one thing each.
STAND_IN = '''
import warnings

import numpy as np
import pandas as pd


class Alphas:
    def __init__(self, df_data):
        self.open = df_data["S_DQ_OPEN"]
        self.high = df_data["S_DQ_HIGH"]
        self.low = df_data["S_DQ_LOW"]
        self.close = df_data["S_DQ_CLOSE"]
        self.volume = df_data["S_DQ_VOLUME"] * 100
        self.returns = df_data["S_DQ_PCTCHANGE"]
        self.vwap = df_data["S_DQ_AMOUNT"] * 1000 / (df_data["S_DQ_VOLUME"] * 100 + 1)

    def alpha001(self):  # the close's rank among its last 3 days, from 1, times the range
        def rank_of_last(window):
            return (window < window[-1]).sum() + ((window == window[-1]).sum() + 1) / 2

        return self.close.rolling(3).apply(rank_of_last, raw=True) * (self.high - self.low)

    def alpha002(self):  # a table of one column
        return pd.DataFrame({"anything": self.volume / self.vwap})

    def alpha003(self):  # fails
        raise KeyError("no such column")

    def alpha004(self):  # changes the close in place
        self.close[:] = 0.0
        return self.close

    def alpha005(self):  # the close, as any earlier alpha left it
        return self.close * 1.0

    def alpha006(self):  # warns
        warnings.warn("a made-up warning", FutureWarning)
        return self.returns

    def alpha007(self):  # a number, not a series
        return 1.0

    def alpha008(self):  # the returns, as set from the sample
        return self.returns * 1.0
'''


def make_inputs(rows=120, files=("F0", "F1", "F2"), seed=0, start="2008-01-02") -> Inputs:
    """Random inputs laid out like inputs.load_inputs's, with every file in the universe."""
    rng = np.random.default_rng(seed)
    days = pd.bdate_range(start, periods=rows, name="date")
    names = pd.Index(list(files), name="file")
    shape = (rows, len(files))

    def table(values):
        return pd.DataFrame(values, index=days, columns=names)

    close = table(50 * np.exp(rng.normal(0, 0.02, shape).cumsum(axis=0)))
    high = close * (1 + rng.uniform(0, 0.03, shape))
    low = close * (1 - rng.uniform(0, 0.03, shape))
    opening = low + (high - low) * rng.uniform(0, 1, shape)
    volume = table(rng.integers(1_000, 90_000, shape).astype(float))
    dollar_volume = close * volume
    return Inputs(
        open=opening,
        high=high,
        low=low,
        close=close,
        volume=volume,
        vwap=typical_price(high, low, close),
        returns=daily_returns(close),
        dollar_volume=dollar_volume,
        adv={d: mean_dollar_volume(dollar_volume, d) for d in (5, 20)},
        universe=table(np.ones(shape, dtype=bool)),
        price_factor=table(np.ones(shape)),
        volume_factor=table(np.ones(shape)),
    )


def same(a, b) -> bool:
    return np.array_equal(np.asarray(a, dtype=float), np.asarray(b, dtype=float), equal_nan=True)


@pytest.fixture
def stand_in(tmp_path):
    folder = tmp_path / "code"
    folder.mkdir()
    path = folder / cc.CODE_NAME
    path.write_bytes(STAND_IN.encode("utf-8"))
    return path


@pytest.fixture
def tables(tmp_path):
    inputs = make_inputs()
    cc.write_sample(inputs, tmp_path / "sample")
    return cc.read_sample(tmp_path / "sample")


# The sample


def test_complete_files_need_every_price_and_a_volume_above_0():
    inputs = make_inputs(files=("F0", "F1", "F2", "F3"))
    inputs.close.iloc[50, 1] = nan
    inputs.volume.iloc[60, 2] = 0.0
    inputs.open.iloc[0, 3] = nan
    end = inputs.close.index[-1]
    assert cc.complete_files(inputs, ["F3", "F2", "F1", "F0"], end=end) == ["F0"]
    # A gap outside the days asked about does not count.
    later = inputs.close.index[1]
    assert cc.complete_files(inputs, ["F0", "F3"], start=later, end=end) == ["F0", "F3"]


def test_choose_sample_draws_the_same_files_from_the_same_seed():
    files = [f"F{j}" for j in range(30)]
    first = cc.choose_sample(files, 10, seed=1)
    assert first == cc.choose_sample(list(reversed(files)), 10, seed=1)
    assert first == sorted(first) and len(set(first)) == 10 and set(first) <= set(files)
    assert first != cc.choose_sample(files, 10, seed=2)
    with pytest.raises(ValueError, match="31 files wanted from 30"):
        cc.choose_sample(files, 31)


def test_sample_inputs_cut_files_and_days_and_put_every_file_in_the_universe():
    inputs = make_inputs(files=("F0", "F1", "F2"))
    inputs.universe.iloc[:, 1] = False
    days = inputs.close.index
    sample = cc.sample_inputs(inputs, ["F2", "F1"], start=days[10], end=days[29])
    assert list(sample.close.columns) == ["F2", "F1"]
    assert sample.close.index.equals(days[10:30])
    assert same(sample.adv[20], inputs.adv[20].iloc[10:30][["F2", "F1"]])
    assert same(sample.returns, inputs.returns.iloc[10:30][["F2", "F1"]])
    assert sample.universe.to_numpy().all() and sample.universe.shape == (20, 2)


def test_a_wind_table_is_in_wind_units_and_holds_the_exact_values():
    inputs = make_inputs()
    table = cc.wind_table(inputs, "F1")
    assert list(table.columns) == list(cc.WIND_COLUMNS + cc.EXACT)
    assert table.index.name == "date" and table.index.equals(inputs.close.index)
    for column, field in [("S_DQ_OPEN", "open"), ("S_DQ_HIGH", "high"), ("S_DQ_LOW", "low"),
                          ("S_DQ_CLOSE", "close"), ("volume", "volume"), ("vwap", "vwap"),
                          ("returns", "returns")]:
        assert same(table[column], getattr(inputs, field)["F1"]), column
    lots, amount = table["S_DQ_VOLUME"], table["S_DQ_AMOUNT"]
    assert np.allclose(lots * 100, table["volume"], rtol=1e-15, atol=0)
    assert same(table["S_DQ_PCTCHANGE"], 100 * table["returns"])
    their_vwap = amount * 1000 / (lots * 100 + 1)
    assert np.allclose(their_vwap, table["vwap"], rtol=1e-13, atol=0)


def test_the_sample_reads_back_exactly(tmp_path):
    inputs = make_inputs()
    paths = cc.write_sample(inputs, tmp_path / "sample")
    assert [path.name for path in paths] == ["F0.csv", "F1.csv", "F2.csv"]
    assert b"\r" not in paths[0].read_bytes()
    tables = cc.read_sample(tmp_path / "sample")
    assert sorted(tables) == ["F0", "F1", "F2"]
    for file, table in tables.items():
        expected = cc.wind_table(inputs, file)
        assert list(table.columns) == list(expected.columns)
        assert table.index.equals(pd.DatetimeIndex(expected.index).as_unit("ns"))
        assert same(table, expected), file
    assert cc.sample_problems(tables, inputs) == []


def test_writing_a_sample_removes_the_last_one(tmp_path):
    folder = tmp_path / "sample"
    cc.write_sample(make_inputs(files=("A", "B")), folder)
    cc.write_sample(make_inputs(files=("C",)), folder)
    assert sorted(path.name for path in folder.glob("*.csv")) == ["C.csv"]


def test_sample_problems_name_a_changed_value_and_other_files(tmp_path):
    inputs = make_inputs()
    cc.write_sample(inputs, tmp_path / "sample")
    tables = cc.read_sample(tmp_path / "sample")
    tables["F1"].iloc[40, tables["F1"].columns.get_loc("vwap")] += 1e-9
    assert cc.sample_problems(tables, inputs) == ["F1: vwap differs"]
    del tables["F2"]
    assert cc.sample_problems(tables, inputs) == ["the sample holds other files than the inputs' 3"]


def test_read_sample_needs_csvs_with_every_column(tmp_path):
    with pytest.raises(FileNotFoundError, match="write_crosscheck_sample"):
        cc.read_sample(tmp_path)
    cc.wind_table(make_inputs(), "F0").drop(columns="vwap").to_csv(tmp_path / "F0.csv")
    with pytest.raises(ValueError, match="F0.csv lacks vwap"):
        cc.read_sample(tmp_path)


# Running the outside code: the stand-in here


def test_their_alphas_run_on_each_file_with_the_exact_inputs(stand_in, tables):
    module = cc.load_their_code(stand_in)
    values, outcomes = cc.run_their_code(module, tables, [1, 2, 8])
    assert sorted(values) == [1, 2, 8]
    for file, table in tables.items():
        close = table["S_DQ_CLOSE"].to_numpy()
        ranks = np.full(len(close), nan)
        for row in range(2, len(close)):
            ranks[row] = rankdata(close[row - 2 : row + 1])[-1]
        expected = ranks * (table["S_DQ_HIGH"] - table["S_DQ_LOW"]).to_numpy()
        assert np.allclose(values[1][file], expected, rtol=1e-15, atol=0, equal_nan=True)
        # volume, vwap and returns are the sample's own, not those worked out from Wind's units
        assert same(values[2][file], table["volume"] / table["vwap"])
        assert same(values[8][file], table["returns"])
    assert all(outcome == {"failed": {}, "warnings": []} for outcome in outcomes.values())
    assert values[1].index.equals(next(iter(tables.values())).index)
    assert list(values[1].columns) == sorted(tables)


def test_a_failure_is_recorded_and_the_run_goes_on(stand_in, tables):
    module = cc.load_their_code(stand_in)
    seen = []
    values, outcomes = cc.run_their_code(module, tables, [3, 7, 5],
                                         progress=lambda alpha, outcome: seen.append(alpha))
    assert seen == [3, 7, 5]
    assert outcomes[3]["failed"] == dict.fromkeys(sorted(tables), "KeyError: 'no such column'")
    assert set(outcomes[7]["failed"]) == set(tables)
    assert outcomes[7]["failed"]["F0"].startswith("TypeError: alpha 7 gave a float")
    assert values[3].isna().all().all() and values[7].isna().all().all()
    assert outcomes[5]["failed"] == {}
    assert same(values[5]["F1"], tables["F1"]["S_DQ_CLOSE"])


def test_each_alpha_gets_an_object_of_its_own(stand_in, tables):
    module = cc.load_their_code(stand_in)
    values, _ = cc.run_their_code(module, tables, [4, 5])
    assert (values[4] == 0).all().all()
    for file, table in tables.items():
        assert same(values[5][file], table["S_DQ_CLOSE"])
        assert not (table["S_DQ_CLOSE"] == 0).any()


def test_warnings_are_recorded_once_each(stand_in, tables):
    module = cc.load_their_code(stand_in)
    _, outcomes = cc.run_their_code(module, tables, [6])
    assert outcomes[6] == {"failed": {}, "warnings": ["FutureWarning: a made-up warning"]}


def test_load_their_code_needs_the_file_and_its_class(tmp_path):
    with pytest.raises(FileNotFoundError, match="download it from https://raw"):
        cc.load_their_code(tmp_path / cc.CODE_NAME)
    other = tmp_path / "other.py"
    other.write_bytes(b"x = 1\n")
    with pytest.raises(AttributeError, match="defines no class Alphas"):
        cc.load_their_code(other)


def test_their_values_and_the_run_record_read_back(stand_in, tables, tmp_path):
    module = cc.load_their_code(stand_in)
    values, outcomes = cc.run_their_code(module, tables, [1, 3, 6])
    record = cc.run_record(stand_in, tables, outcomes)
    assert record["code"] == cc.CODE_NAME and record["commit"] == cc.COMMIT
    assert record["sha256"] == hashlib.sha256(STAND_IN.encode("utf-8")).hexdigest()
    assert record["bytes"] == len(STAND_IN.encode("utf-8"))
    assert record["pandas"] == pd.__version__ and record["numpy"] == np.__version__
    assert record["files"] == 3 and record["first_day"] == "2008-01-02"
    assert record["alphas"]["3"]["failed"]["F2"] == "KeyError: 'no such column'"
    folder = tmp_path / "theirs"
    (folder).mkdir()
    (folder / "alpha_099.parquet").write_bytes(b"stale")
    cc.write_theirs(values, record, folder)
    read, again = cc.read_theirs(folder)
    assert sorted(read) == [1, 3, 6] and again == json.loads(json.dumps(record))
    for alpha, table in values.items():
        assert same(read[alpha], table) and list(read[alpha].columns) == list(table.columns)
        assert read[alpha].index.equals(table.index)
    assert b"\r" not in (folder / cc.RUN_RECORD).read_bytes()


def test_read_theirs_needs_a_run(tmp_path):
    with pytest.raises(FileNotFoundError, match="run_yli188"):
        cc.read_theirs(tmp_path)


# Their readings, computed by this project's code


def test_nearest_day_rounds_where_floor_does_not():
    assert [cc.nearest_day(d) for d in (7, 4.96796, 15.3217, 20.7127, 2.5, 1)] == [
        7, 5, 15, 21, 3, 1,
    ]
    for bad in (0.5, 0, "5", float("nan")):
        with pytest.raises(ValueError):
            cc.nearest_day(bad)


def test_rank_from_one_is_the_rank_with_ties_averaged():
    rng = np.random.default_rng(3)
    x = pd.DataFrame(rng.integers(0, 4, (60, 3)).astype(float))
    out = cc.rank_from_one(x, 4.6).to_numpy()
    for row in range(4, 60):
        for col in range(3):
            expected = rankdata(x.iloc[row - 4 : row + 1, col])[-1]
            assert out[row, col] == pytest.approx(expected, abs=1e-12)


def test_convention_operators_round_every_window_and_rank_from_1():
    inputs = make_inputs()
    close, volume = inputs.close, inputs.volume
    operators = cc.convention_operators()
    assert set(operators) == set(fm.WINDOWED)
    cases = {
        "delay(close, 2.6)": close.shift(3),
        "delta(close, 1.4)": close - close.shift(1),
        "ts_max(close, 4.5)": op.ts_max(close, 5),
        "sum(close, 2.5)": op.ts_sum(close, 3),
        "correlation(low, open, 5.7)": op.correlation(inputs.low, inputs.open, 6),
        "ts_rank(close, 3.8)": 1 + 3 * op.ts_rank(close, 4),
    }
    for formula, expected in cases.items():
        out = evaluate(fm.parse(formula), inputs, operators=operators)
        assert same(out, expected.where(np.isfinite(expected))), formula


def test_running_sums_are_pandas_rolling_windows():
    inputs = make_inputs()
    close, volume = inputs.close, inputs.volume
    cases = {
        "sum(close, 5)": close.rolling(5).sum(),
        "stddev(close, 4.6)": close.rolling(5).std(),
        "covariance(low, open, 6)": inputs.low.rolling(6).cov(inputs.open),
        "correlation(low, open, 6)": inputs.low.rolling(6).corr(inputs.open),
    }
    for formula, expected in cases.items():
        out = evaluate(fm.parse(formula), inputs, operators=cc.RUNNING_SUMS)
        assert same(out, expected), formula


def test_share_adv_is_the_mean_of_shares_over_full_windows():
    inputs = make_inputs()
    inputs.volume.iloc[30, 0] = nan
    adv = cc.share_adv(inputs.volume, [5, 20])
    assert sorted(adv) == [5, 20]
    assert same(adv[5], inputs.volume.rolling(5).mean())
    assert adv[5].iloc[:4].isna().all().all() and adv[5].iloc[30:35, 0].isna().all()


def test_missing_as_zero():
    table = pd.DataFrame({"a": [1.0, nan, np.inf, -np.inf, -2.0]})
    out = cc.missing_as_zero(lambda x: x)(table)
    assert out["a"].tolist() == [1.0, 0.0, 0.0, 0.0, -2.0]


def test_guarding_zero_denominators_replaces_each_factor_that_is_0():
    inputs = make_inputs()
    high = inputs.high.copy()
    high.iloc[50, 0] = inputs.close.iloc[50, 0]
    inputs = Inputs(**{**vars(inputs), "high": high})
    plain = fm.parse("(open - low) / ((high - close) * open)")
    guarded = cc.guard_zero_denominators(plain, -0.5)
    low, opening = inputs.low.to_numpy(), inputs.open.to_numpy()
    gap = (high - inputs.close).to_numpy()
    expected = (opening - low) / (np.where(gap == 0, -0.5, gap) * opening)
    assert same(evaluate(guarded, inputs), expected)
    assert np.isnan(evaluate(plain, inputs).iloc[50, 0])
    # The numerator is left alone, and a tree without a division is unchanged.
    ratio = cc.guard_zero_denominators(fm.parse("(high - close) / (high - close)"), 2.0)
    assert evaluate(ratio, inputs).iloc[50, 0] == 0.0
    assert cc.guard_zero_denominators(fm.parse("delta(close, 2) * 3"), 2.0) == fm.parse(
        "delta(close, 2) * 3"
    )


# The shape of their alpha 21, made up here with other names and numbers.
SHAPED_21 = (
    "((open < close) ? -3 : ((high < low) ? 3 :"
    " (((2 < (close / open)) || ((close / open) == 2)) ? 4 : -4)))"
)


def test_their_alpha_21_keeps_the_first_condition_or_the_strict_comparison():
    inputs = make_inputs()
    tree = fm.parse(SHAPED_21)
    theirs = cc.their_alpha_21(tree)
    assert theirs == ("if", ("||", tree[1], tree[3][3][1][1]), tree[2], tree[3][2])
    close, opening = inputs.close.to_numpy(), inputs.open.to_numpy()
    expected = np.where((opening < close) | (2 < close / opening), -3.0, 3.0)
    assert same(evaluate(theirs, inputs), expected)


def test_their_alpha_21_refuses_other_shapes():
    for formula in (
        "close",
        "(open < close) ? 1 : 2",
        "(open < close) ? 1 : ((high < low) ? 2 : 3)",
        "(open < close) ? 1 : ((high < low) ? 2 : ((low < high) ? 3 : 4))",
    ):
        with pytest.raises(ValueError, match="shape of alpha 21"):
            cc.their_alpha_21(fm.parse(formula))


def test_their_changes_go_to_the_alphas_they_belong_to():
    tree = fm.parse("(close - open) / (high - low)")
    assert cc.their_tree(53, tree) == cc.guard_zero_denominators(tree, 0.0001)
    assert cc.their_tree(54, tree) == cc.guard_zero_denominators(tree, -0.0001)
    assert cc.their_tree(21, fm.parse(SHAPED_21)) == cc.their_alpha_21(fm.parse(SHAPED_21))
    assert cc.their_tree(7, tree) == tree
    operators = cc.convention_operators()
    assert cc.their_operators(7, operators) == operators
    for alpha in (6, 26):
        changed = cc.their_operators(alpha, operators)
        assert set(changed) == set(operators)
        assert changed["correlation"] is not operators["correlation"]
        assert all(changed[name] is operators[name] for name in operators if name != "correlation")


def test_windows_found_where_rounding_differs():
    tree = fm.parse("ts_rank(delta(close, 4.6), 20.2) + sum(close, 3.5) * delay(open, 2.4)")
    assert cc.rounded_windows(tree) == [3.5, 4.6]
    assert cc.adv_windows(fm.parse("(volume / adv20) + adv5")) == [5, 20]


def test_the_stages_add_their_readings_in_turn():
    inputs = make_inputs()
    sample = cc.sample_inputs(inputs, ["F0", "F2"])
    plain = fm.parse("ts_rank(volume / adv20, 5) * delta(close, 2.6)")
    written = fm.parse("ts_rank(volume / adv5, 5) * delta(close, 2.6)")
    stages = cc.our_stages(9, written, plain, sample)
    assert list(stages) == list(cc.STAGES)
    assert same(stages["as written"], evaluate(written, sample))
    volume, close = sample.volume, sample.close
    shares = volume / volume.rolling(20).mean()
    expected = (1 + 4 * op.ts_rank(shares, 5)) * (close - close.shift(3))
    assert same(stages["conventions"], expected)
    assert same(stages["their changes"], expected) and same(stages["running sums"], expected)


def test_their_changes_stage_guards_a_zero_denominator_for_alpha_53():
    inputs = make_inputs()
    sample = cc.sample_inputs(inputs, ["F0", "F1"])
    sample.low.iloc[50, 0] = sample.close.iloc[50, 0]  # close - low is 0 that day
    tree = fm.parse("(high - close) / (close - low)")
    stages = cc.our_stages(53, tree, tree, sample)
    assert np.isnan(stages["as written"].iloc[50, 0]) and np.isnan(stages["conventions"].iloc[50, 0])
    expected = (sample.high.iloc[50, 0] - sample.close.iloc[50, 0]) / 0.0001
    assert stages["their changes"].iloc[50, 0] == expected
    assert stages["running sums"].iloc[50, 0] == expected
    assert same(stages["their changes"].drop(index=sample.close.index[50]),
                stages["conventions"].drop(index=sample.close.index[50]))


def test_the_running_sums_stage_uses_pandas_and_keeps_their_changes():
    inputs = make_inputs()
    sample = cc.sample_inputs(inputs, ["F0", "F1"])
    sample.low.iloc[10:20, 0] = 60.0  # flat: pandas' correlation is missing there, theirs 0
    tree = fm.parse("ts_min(correlation(low, open, 4), 2)")
    stages = cc.our_stages(26, tree, tree, sample)
    raw = sample.low.rolling(4).corr(sample.open)
    assert not np.isfinite(raw.to_numpy()[14:20, 0]).any()
    corr = raw.where(np.isfinite(raw), 0.0)
    assert same(stages["running sums"], op.ts_min(corr, 2))
    assert stages["running sums"].iloc[16:20, 0].eq(0).all()


# Comparison


def test_agreement_counts_each_kind_of_point():
    days = pd.bdate_range("2009-12-30", periods=6)
    ours = pd.DataFrame({"A": [9.0, 1.0, nan, 3.0, nan, np.inf],
                         "B": [9.0, 2.0, 5.0, 1.0 + 1e-10, 7.0, 1e-13]}, index=days)
    theirs = pd.DataFrame({"B": [0.0, 2.0, nan, 1.0, 7.5, 0.0],
                           "A": [0.0, 1.0, 4.0, 3.0, nan, nan]}, index=days)
    result = cc.agreement(ours, theirs, start="2010-01-01", end="2010-12-31")
    # The first two days fall before the start. A agrees on 3 points: 3 against 3, missing
    # against missing, and inf, which counts as missing, against missing. B agrees on 2:
    # 1 + 1e-10 against 1, within 1e-9 of 1, and 1e-13 against 0, within 1e-12. Both have a
    # value on 4 points, of which only 3 against 3 is exactly equal, and 1e-13 against 0 is
    # the largest difference over the larger, 1.
    assert result == cc.Agreement(points=8, agree=5, differ=1, only_ours=1, only_theirs=1,
                                  both=4, equal=1, largest=1.0)
    assert result.mismatches == 3
    wrong = cc.mismatches(ours, theirs, start="2010-01-01", end="2010-12-31")
    assert wrong.index.equals(days[2:]) and list(wrong.columns) == ["A", "B"]
    assert wrong.to_numpy().tolist() == [[True, True], [False, False], [False, True], [False, False]]


def test_agreement_gives_the_largest_difference_left():
    days = pd.bdate_range("2010-01-04", periods=5)
    ours = pd.DataFrame({"A": [2.0, -4.0, 8.0, nan, np.inf], "B": [1.0] * 5}, index=days)
    theirs = pd.DataFrame({"A": [2.0, -4.0 * (1 + 2**-50), 8.0, 5.0, np.inf],
                           "B": [1.0, 1.0, 1.0 + 2**-40, 1.0, 1.0]}, index=days)
    result = cc.agreement(ours, theirs)
    # An infinity on both sides counts as missing on both, so it is neither both nor equal.
    assert (result.both, result.equal, result.mismatches) == (8, 6, 1)
    assert result.largest == pytest.approx(2**-40, rel=1e-6)
    same_values = cc.agreement(ours, ours)
    assert (same_values.equal, same_values.largest) == (8, 0.0)


def test_agreement_scales_its_tolerance_with_the_values():
    days = pd.bdate_range("2010-01-04", periods=2)
    ours = pd.DataFrame({"A": [1e6, 1e6]}, index=days)
    theirs = pd.DataFrame({"A": [1e6 + 1e-4, 1e6 + 1e-2]}, index=days)
    assert cc.agreement(ours, theirs).differ == 1


def test_agreement_needs_the_same_files_and_days():
    days = pd.bdate_range("2010-01-04", periods=3)
    ours = pd.DataFrame({"A": [1.0, 2.0, 3.0]}, index=days)
    with pytest.raises(ValueError, match="same files and days"):
        cc.agreement(ours, ours.rename(columns={"A": "B"}))
    with pytest.raises(ValueError, match="same files and days"):
        cc.agreement(ours, ours.iloc[1:])


def test_covered_operators_leave_out_the_cross_sectional_ones():
    trees = [fm.parse("delta(close, 3) * ts_rank(open, 4)"), fm.parse("rank(open) + low")]
    used, left = cc.covered_operators(trees)
    assert used == ["delta", "rank", "ts_rank"]
    assert "rank" not in left and "scale" not in left and "indneutralize" not in left
    assert "delta" not in left and {"ts_argmax", "decay_linear", "covariance"} <= set(left)
    assert set(used) | set(left) | {"scale", "indneutralize"} == set(fm.WINDOWED) | set(fm.OTHERS)


def test_a_note_explains_only_the_counts_it_was_written_for():
    note = ((5, 5, 0, 0), "the made-up reason.")
    assert cc.checked_note(note, [5, 5, 0, 0]) == "the made-up reason."
    stale = cc.checked_note(note, (5, 4, 0, 0))
    assert "another look" in stale and "5, 5, 0, 0" in stale


def test_the_whole_cross_check_on_made_up_code(stand_in, tmp_path):
    """Write a sample, run the stand-in on it, and set its alpha 1 against the same made-up
    formula computed by this project: the two disagree as written, through ts_rank's
    convention, and agree once their convention is used."""
    inputs = make_inputs(rows=200)
    cc.write_sample(inputs, tmp_path / "sample")
    tables = cc.read_sample(tmp_path / "sample")
    values, _ = cc.run_their_code(cc.load_their_code(stand_in), tables, [1])
    cc.write_theirs(values, cc.run_record(stand_in, tables, {1: {"failed": {}, "warnings": []}}),
                    tmp_path / "theirs")
    theirs, _ = cc.read_theirs(tmp_path / "theirs")
    sample = cc.sample_inputs(inputs, sorted(tables))
    assert cc.sample_problems(tables, sample) == []
    tree = fm.parse("ts_rank(close, 3.2) * (high - low)")
    stages = cc.our_stages(1, tree, tree, sample)
    start, end = inputs.close.index[5], inputs.close.index[-1]
    as_written = cc.agreement(stages["as written"], theirs[1], start, end)
    assert as_written.differ == as_written.points
    for stage in cc.STAGES[1:]:
        assert cc.agreement(stages[stage], theirs[1], start, end).mismatches == 0


# The paper's formulas


@pytest.fixture(scope="module")
def paper_formulas():
    return fm.read_formulas(PAPER)


@paper
def test_the_alphas_compared_are_those_without_a_cross_sectional_operator(paper_formulas):
    tags = read_alpha_tags()
    trees = {alpha: alpha_tree(alpha, paper_formulas[alpha], tags) for alpha in computable(tags)}
    assert cc.time_series_alphas(trees) == list(cc.COMPARED)
    assert len(trees) - len(cc.COMPARED) == 64


@paper
def test_alpha_21_has_the_shape_their_reading_needs(paper_formulas):
    tree = fm.parse(paper_formulas[21])
    theirs = cc.their_alpha_21(tree)
    strict = theirs[1][2]
    assert fm.names(strict) == {"volume", "adv20"} and strict[0] == "<"


@paper
def test_alphas_53_and_54_divide_once_and_the_guard_changes_them(paper_formulas):
    def divisions(node):
        if node[0] in ("num", "var"):
            return 0
        children = node[2] if node[0] == "call" else node[1:]
        return (node[0] == "/") + sum(divisions(child) for child in children)

    for alpha in (53, 54):
        tree = fm.parse(paper_formulas[alpha])
        assert divisions(tree) == 1
        assert cc.their_tree(alpha, tree) != tree


@paper
def test_only_alpha_84_has_windows_that_round_otherwise(paper_formulas):
    found = {alpha: cc.rounded_windows(fm.parse(paper_formulas[alpha])) for alpha in cc.COMPARED}
    assert {alpha: windows for alpha, windows in found.items() if windows} == {
        84: [4.96796, 20.7127]
    }
    assert all(math.floor(d) + 1 == cc.nearest_day(d) for d in found[84])


@paper
def test_their_changes_name_alphas_that_are_compared(paper_formulas):
    assert set(cc.THEIR_CHANGES) <= set(cc.COMPARED)
    assert set(cc.ZERO_DENOMINATORS) | set(cc.CORRELATION_AS_ZERO) | {21} == set(cc.THEIR_CHANGES)
    for alpha in cc.CORRELATION_AS_ZERO:
        assert "correlation" in fm.calls(fm.parse(paper_formulas[alpha]))
