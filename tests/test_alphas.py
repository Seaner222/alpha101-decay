"""Tests for the alphas (alpha101.alphas): the tag table of task 2.1, and the evaluation of the
formulas of task 2.6. The evaluation is tested on formulas made up for it, so those tests
always run; the tests marked paper compute the paper's own formulas, read from a local copy
of its text (see tests/test_formulas.py), and are skipped without one. All run offline."""

import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from alpha101 import formulas as fm
from alpha101 import operators as op
from alpha101.alphas import (
    ALPHA_TAG_COLUMNS,
    ALPHAS,
    INDCLASS_LEVELS,
    alpha_tree,
    computable,
    compute_alphas,
    evaluate,
    read_alpha_tags,
)
from alpha101.config import PAPER_TEXT
from alpha101.inputs import ADV_WINDOWS, Inputs, daily_returns, mean_dollar_volume, typical_price

nan = np.nan
PAPER = Path(os.environ.get("ALPHA101_PAPER_TEXT", PAPER_TEXT))
paper = pytest.mark.skipif(not PAPER.is_file(), reason="no local text of the paper")

# What the paper (arXiv 1601.00991) says, which the table must keep: footnote 11 names the
# delay-0 alphas, and Appendix A's formulas name the inputs.
DELAY_0 = [42, 48, 53, 54]
INDCLASS = [48, 58, 59, 63, 67, 69, 70, 76, 79, 80, 82, 87, 89, 90, 91, 93, 97, 100]
ADV_USED = [5, 10, 15, 20, 30, 40, 50, 60, 81, 120, 150, 180]


def plain_rows():
    """The rows of a valid table: every alpha exact, using nothing that free data lacks."""
    return [
        {"alpha": str(a), "vwap": "0", "cap": "0", "indclass": "", "volume_vs_adv": "0",
         "delay": "1", "adv": "", "status": "exact", "note": ""}
        for a in ALPHAS
    ]


def save(rows, path, columns=ALPHA_TAG_COLUMNS):
    pd.DataFrame(rows).reindex(columns=columns).to_csv(path, index=False)
    return path


# The tag table


def test_the_table_keeps_what_the_paper_says():
    tags = read_alpha_tags()
    uses_indclass = tags["indclass"].map(bool)
    assert list(tags.index) == list(ALPHAS)
    assert list(tags.index[tags["delay"] == 0]) == DELAY_0
    assert list(tags.index[tags["cap"]]) == [56]
    assert list(tags.index[uses_indclass]) == INDCLASS
    assert {level for levels in tags["indclass"] for level in levels} == set(INDCLASS_LEVELS)
    assert tags.loc[67, "indclass"] == ("sector", "subindustry")
    assert int(tags["vwap"].sum()) == 43
    assert int((tags["vwap"] & uses_indclass).sum()) == 13
    assert sorted({w for windows in tags["adv"] for w in windows}) == ADV_USED
    assert int(tags["adv"].map(bool).sum()) == 45
    assert tags.loc[98, "adv"] == (5, 15)
    assert list(tags.index[tags["volume_vs_adv"]]) == [7, 21]


def test_the_table_skips_only_the_cap_alpha():
    tags = read_alpha_tags()
    assert tags["status"].value_counts().to_dict() == {"exact": 50, "proxy": 50, "skip": 1}
    assert tags.loc[56, "status"] == "skip" and tags.loc[56, "note"]
    assert set(tags.index[tags["status"] == "proxy"]) == set(
        tags.index[tags["vwap"] | tags["indclass"].map(bool) | tags["volume_vs_adv"]]
    )
    assert tags.loc[7, "note"] and tags.loc[21, "note"]


def test_read_alpha_tags_types_the_columns(tmp_path):
    rows = plain_rows()
    rows[66].update(vwap="1", indclass="sector subindustry", adv="20 81", status="proxy")
    rows[55].update(cap="1", status="skip", note="no market cap")
    rows[41].update(delay="0")
    rows[6].update(volume_vs_adv="1", adv="20", status="proxy")
    tags = read_alpha_tags(save(rows, tmp_path / "tags.csv"))
    assert tags["vwap"].dtype == bool and tags["cap"].dtype == bool
    assert tags["volume_vs_adv"].dtype == bool
    assert list(tags.index[tags["vwap"]]) == [67] and list(tags.index[tags["cap"]]) == [56]
    assert list(tags.index[tags["volume_vs_adv"]]) == [7]
    assert tags.loc[67, "indclass"] == ("sector", "subindustry")
    assert tags.loc[67, "adv"] == (20, 81)
    assert tags.loc[1, "indclass"] == () and tags.loc[1, "adv"] == ()
    assert list(tags.index[tags["delay"] == 0]) == [42]
    assert tags.loc[56, "note"] == "no market cap" and tags.loc[1, "note"] == ""


def test_read_alpha_tags_names_every_bad_row(tmp_path):
    rows = plain_rows()
    rows[0].update(vwap="1")
    rows[1].update(status="proxy")
    rows[2].update(cap="1", vwap="1", status="proxy")
    rows[3].update(cap="1", status="skip")
    rows[4].update(status="later")
    rows[5].update(indclass="sector sector", status="proxy")
    rows[6].update(indclass="subsector", status="proxy")
    rows[7].update(adv="20 5")
    rows[8].update(adv="x")
    rows[9].update(delay="2")
    rows[10].update(alpha="12")
    rows[12].update(volume_vs_adv="1")
    rows[13].update(volume_vs_adv="yes")
    rows.append(dict(rows[11], alpha="102"))
    with pytest.raises(ValueError) as error:
        read_alpha_tags(save(rows, tmp_path / "tags.csv"))
    message = str(error.value)
    expected = [
        "alpha 1: it uses vwap, so it cannot be exact",
        "alpha 2: it uses none of vwap, cap, indclass and volume_vs_adv, so it is exact, not a"
        " proxy",
        "alpha 3: cap has no stand-in, so it cannot be a proxy",
        "alpha 4: a skipped alpha needs a note",
        "alpha 5: unknown status 'later'",
        "alpha 6: indclass 'sector sector' must name levels from sector, industry, subindustry",
        "alpha 7: indclass 'subsector' must name levels",
        "alpha 8: adv '20 5' must list whole days, each once, ascending",
        "alpha 9: adv 'x' must list whole days",
        "alpha 10: delay must be 0 or 1",
        "alpha 12: comes more than once",
        "alpha 13: it uses volume_vs_adv, so it cannot be exact",
        "alpha 14: volume_vs_adv must be 0 or 1",
        "alpha 102: the paper's alphas run from 1 to 101",
        "no row for alpha 11",
    ]
    for text in expected:
        assert text in message
    assert message.startswith(f"tags.csv has {len(expected)} problems")


def test_read_alpha_tags_checks_the_columns(tmp_path):
    path = save(plain_rows(), tmp_path / "tags.csv", columns=ALPHA_TAG_COLUMNS[:-1])
    with pytest.raises(ValueError, match="unexpected columns"):
        read_alpha_tags(path)


# Inputs to compute on


def make_inputs(rows=40, files=5, seed=0, adv_windows=(5, 10, 20), split=True) -> Inputs:
    """Random inputs laid out like inputs.load_inputs's. Each file trades near 70, except F0,
    which trades near 100 and, with split, splits 2-for-1 halfway, after which it trades near
    50: its stored prices, adjusted to its last day, are half what it traded at before the
    split. F1 misses two days. Like the index, the universe changes seldom: F2 joins a
    quarter of the way in, F3 leaves three quarters of the way in, and F4 is out for two
    days halfway."""
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2010-01-04", periods=rows, name="date")
    names = pd.Index([f"F{j}" for j in range(files)], name="file")

    def table(values):
        return pd.DataFrame(values, index=days, columns=names)

    traded = 70 * np.exp(rng.normal(0, 0.02, (rows, files)).cumsum(axis=0))
    traded[:, 0] *= 100 / 70
    shares = rng.integers(1_000, 5_000, (rows, files)).astype(float)
    price_factor, volume_factor = np.ones((rows, files)), np.ones((rows, files))
    if split:
        half = rows // 2
        traded[half:, 0] /= 2
        shares[half:, 0] *= 2
        price_factor[:half, 0], volume_factor[:half, 0] = 0.5, 2.0
    traded[[7, 8], 1] = nan
    close = traded * price_factor
    high = close * (1 + rng.uniform(0, 0.03, (rows, files)))
    low = close * (1 - rng.uniform(0, 0.03, (rows, files)))
    opening = low + (high - low) * rng.uniform(0, 1, (rows, files))
    dollar_volume = table(traded * shares)
    member = np.ones((rows, files), dtype=bool)
    member[: rows // 4, 2] = False
    member[3 * rows // 4 :, 3] = False
    member[rows // 2 : rows // 2 + 2, 4] = False
    high, low, close = table(high), table(low), table(close)
    return Inputs(
        open=table(opening),
        high=high,
        low=low,
        close=close,
        volume=table(shares * volume_factor),
        vwap=typical_price(high, low, close),
        returns=daily_returns(close),
        dollar_volume=dollar_volume,
        adv={d: mean_dollar_volume(dollar_volume, d) for d in adv_windows},
        universe=table(member),
        price_factor=table(price_factor),
        volume_factor=table(volume_factor),
    )


def on_members(inputs: Inputs, values) -> np.ndarray:
    """values where the file is a member and they are finite, missing elsewhere."""
    values = np.broadcast_to(np.asarray(values, dtype=float), inputs.close.shape)
    keep = inputs.universe.to_numpy() & np.isfinite(values)
    return np.where(keep, values, nan)


def run(formula: str, inputs: Inputs, groups=None) -> np.ndarray:
    return evaluate(fm.parse(formula), inputs, groups).to_numpy()


def same(a, b) -> bool:
    return np.array_equal(np.asarray(a, dtype=float), np.asarray(b, dtype=float), equal_nan=True)


# Evaluating a formula


def test_evaluate_works_on_each_value_and_keeps_only_members():
    inputs = make_inputs()
    close, opening = inputs.close.to_numpy(), inputs.open.to_numpy()
    out = evaluate(fm.parse("close - 2 * open"), inputs)
    assert out.index.equals(inputs.close.index) and out.columns.equals(inputs.close.columns)
    assert same(out, on_members(inputs, close - 2 * opening))
    assert np.isnan(out.to_numpy()[~inputs.universe.to_numpy()]).all()


def test_a_constant_formula_gives_every_member_its_value():
    inputs = make_inputs()
    assert same(run("-1 * 1", inputs), on_members(inputs, -1.0))


def test_a_division_by_zero_is_missing_and_stays_missing():
    inputs = make_inputs()
    assert np.isnan(run("close / (close - close)", inputs)).all()
    # numpy would make 1 / (1 / 0) a 0; a missing value in gives a missing value out.
    assert np.isnan(run("1 / (1 / (close - close))", inputs)).all()
    assert np.isnan(run("(close - close) / (close - close)", inputs)).all()


def test_a_power_is_missing_where_its_base_or_power_is():
    inputs = make_inputs()
    gap = np.isnan(inputs.close.to_numpy())
    assert gap.any()
    # numpy follows C, where 1 to a missing power, and a missing value to the power 0, are 1.
    assert np.isnan(run("1 ^ close", inputs)[gap]).all()
    assert np.isnan(run("close ^ 0", inputs)[gap]).all()
    assert same(run("close ^ 2", inputs), on_members(inputs, inputs.close.to_numpy() ** 2))
    assert same(run("2 ^ 3 ^ 2", inputs), on_members(inputs, 512.0))
    assert np.isnan(run("(close - close) ^ -1", inputs)).all()
    assert np.isnan(run("(-1 * close) ^ 0.5", inputs)).all()


def test_comparisons_give_1_or_0_and_are_missing_where_either_side_is():
    inputs = make_inputs()
    close, opening = inputs.close.to_numpy(), inputs.open.to_numpy()
    expected = np.where(np.isnan(close), nan, (close < opening).astype(float))
    assert same(run("close < open", inputs), on_members(inputs, expected))
    for symbol, compare in [(">", np.greater), ("<=", np.less_equal), (">=", np.greater_equal),
                            ("==", np.equal), ("!=", np.not_equal)]:
        expected = np.where(np.isnan(close), nan, compare(close, opening).astype(float))
        assert same(run(f"close {symbol} open", inputs), on_members(inputs, expected)), symbol
    assert same(run("close == close", inputs), on_members(inputs, close * 0 + 1))


def test_or_and_and_work_on_the_1s_and_0s_of_comparisons():
    inputs = make_inputs()
    close, opening = inputs.close.to_numpy(), inputs.open.to_numpy()
    either = np.where(np.isnan(close), nan, (close <= opening).astype(float))
    assert same(run("(close < open) || (close == open)", inputs), on_members(inputs, either))
    both = np.where(np.isnan(close), nan, ((close < opening) & (close > 0)).astype(float))
    assert same(run("(close < open) && (close > 0)", inputs), on_members(inputs, both))


def test_a_choice_takes_its_branch_at_each_point_and_is_missing_without_a_condition():
    inputs = make_inputs()
    close, opening, high = (inputs.close.to_numpy(), inputs.open.to_numpy(),
                            inputs.high.to_numpy())
    picked = np.where(np.isnan(close), nan, np.where(close < opening, high, opening))
    assert same(run("(close < open) ? high : open", inputs), on_members(inputs, picked))
    signs = np.where(np.isnan(close), nan, np.where(close < opening, 1.0, -1.0))
    assert same(run("close < open ? 1 : (-1 * 1)", inputs), on_members(inputs, signs))
    # The branch not taken may be missing.
    assert same(run("close == close ? open : close", inputs),
                on_members(inputs, np.where(np.isnan(close), nan, opening)))


def test_min_and_max_take_two_series_point_by_point_or_one_over_days():
    inputs = make_inputs()
    close, opening = inputs.close.to_numpy(), inputs.open.to_numpy()
    lower = np.where(np.isnan(close), nan, np.minimum(close, opening))
    assert same(run("min(close, open)", inputs), on_members(inputs, lower))
    higher = np.where(np.isnan(close), nan, np.maximum(close, opening))
    assert same(run("max(close, open)", inputs), on_members(inputs, higher))
    assert same(run("min(close, 3)", inputs), on_members(inputs, op.ts_min(inputs.close, 3)))
    assert same(run("max(close, 3.5)", inputs), on_members(inputs, op.ts_max(inputs.close, 3)))


@pytest.mark.parametrize(
    "template",
    [
        "{a} + {b}", "{a} - {b}", "{a} * {b}", "{a} / {b}", "{a} ^ {b}", "{a} < {b}",
        "{a} == {b}", "({a} > 0) || ({b} > 0)", "({a} > 0) && ({b} > 0)", "min({a}, {b})",
        "max({a}, {b})", "{a} > 0 ? {b} : 1",
    ],
)
def test_one_missing_side_makes_the_result_missing_whichever_side_it_is(template):
    # A file without prices on a day lacks all four of them, so pair close with yesterday's
    # open: on the first day only the open is missing, on F1's two gaps the close first.
    inputs = make_inputs()
    for a, b in [("close", "delay(open, 1)"), ("delay(open, 1)", "close")]:
        out = run(template.format(a=a, b=b), inputs)
        assert np.isnan(out[0]).all(), (template, a)
        assert np.isnan(out[7:9, 1]).all(), (template, a)
        assert not np.isnan(out[1:7]).all(), (template, a)


def test_the_operators_are_those_of_operators_py():
    inputs = make_inputs()
    close, opening, member = inputs.close, inputs.open, inputs.universe
    groups = {"sector": pd.Series(["a", "b", "a", "b", "a"], index=close.columns)}
    cases = {
        "delay(close, 2)": op.delay(close, 2),
        "delta(close, 2)": op.delta(close, 2),
        "sum(close, 3)": op.ts_sum(close, 3),
        "product(close, 3)": op.product(close, 3),
        "stddev(close, 5)": op.stddev(close, 5),
        "ts_argmax(close, 4)": op.ts_argmax(close, 4),
        "Ts_ArgMin(close, 4)": op.ts_argmin(close, 4),
        "Ts_Rank(close, 6)": op.ts_rank(close, 6),
        "decay_linear(close, 4)": op.decay_linear(close, 4),
        "correlation(close, open, 6)": op.correlation(close, opening, 6),
        "covariance(close, open, 6)": op.covariance(close, opening, 6),
        "rank(close)": op.rank(close, member),
        "scale(close)": op.scale(close, member),
        "scale(close, 3)": op.scale(close, member, 3),
        "abs(close - open)": op.absolute(close - opening),
        "log(close)": op.log(close),
        "sign(close - open)": op.sign(close - opening),
        "SignedPower(close - open, 2)": op.signedpower(close - opening, 2),
        "SignedPower(close, open / 100)": op.signedpower(close, opening / 100),
        "IndNeutralize(close, IndClass.sector)": op.indneutralize(close, groups["sector"], member),
    }
    for formula, expected in cases.items():
        assert same(run(formula, inputs, groups), on_members(inputs, expected)), formula


def test_evaluate_can_use_other_time_series_operators():
    inputs = make_inputs()
    close, member = inputs.close, inputs.universe
    windows = []

    def doubled_sum(x, d):
        windows.append(d)
        return 2 * op.ts_sum(x, d)

    tree = fm.parse("sum(close, 3.5) + rank(close)")
    out = evaluate(tree, inputs, operators={"sum": doubled_sum})
    expected = 2 * op.ts_sum(close, 3) + op.rank(close, member)
    assert same(out, on_members(inputs, expected)) and windows == [3.5]
    assert same(run("sum(close, 3)", inputs), on_members(inputs, op.ts_sum(close, 3)))


def test_volume_set_against_an_adv_is_read_as_the_dollar_volume():
    inputs = make_inputs()
    tree = fm.volume_in_dollars(fm.parse("(adv5 < volume) ? 1 : 0"))
    adv5, dollars = inputs.adv[5].to_numpy(), inputs.dollar_volume.to_numpy()
    expected = np.where(np.isnan(adv5) | np.isnan(dollars), nan, (adv5 < dollars).astype(float))
    assert same(evaluate(tree, inputs), on_members(inputs, expected))


def test_evaluate_refuses_what_it_cannot_compute():
    inputs = make_inputs()
    with pytest.raises(ValueError, match="cap"):
        run("rank(cap)", inputs)
    with pytest.raises(ValueError, match="adv7 is not among the inputs' windows"):
        run("adv7", inputs)
    with pytest.raises(ValueError, match="no groups for IndClass.industry"):
        run("indneutralize(high, IndClass.industry)", inputs, {"sector": pd.Series(dtype=str)})


# From formula to alpha


def test_alpha_tree_checks_the_formula_against_its_tags(tmp_path):
    rows = plain_rows()
    rows[0].update(vwap="1", adv="20", status="proxy")
    rows[6].update(volume_vs_adv="1", adv="10", status="proxy")
    tags = read_alpha_tags(save(rows, tmp_path / "tags.csv"))
    assert alpha_tree(1, "rank(vwap) * adv20", tags) == fm.parse("rank(vwap) * adv20")
    tree = alpha_tree(7, "(adv10 < volume) ? close : open", tags)
    assert tree == fm.volume_in_dollars(fm.parse("(adv10 < volume) ? close : open"))
    assert "dollar_volume" in fm.names(tree)
    with pytest.raises(ValueError, match="alpha 1: its tags of vwap, adv do not match"):
        alpha_tree(1, "rank(close)", tags)
    with pytest.raises(ValueError, match="alpha 2: its tags of indclass, volume_vs_adv, adv"):
        alpha_tree(2, "indneutralize(adv40 < volume, IndClass.sector)", tags)
    with pytest.raises(ValueError, match="alpha 3: its tags of cap do not match"):
        alpha_tree(3, "rank(cap)", tags)


def test_computable_skips_the_cap_alpha_and_waits_for_industry_groups():
    tags = read_alpha_tags()
    now = computable(tags)
    assert len(now) == 82 and 56 not in now and not set(now) & set(INDCLASS)
    groups = {level: pd.Series(dtype=str) for level in INDCLASS_LEVELS}
    assert computable(tags, groups) == [a for a in ALPHAS if a != 56]
    assert 67 not in computable(tags, {"sector": pd.Series(dtype=str)})


# Computing alphas day by day

WINDOWED = [
    "ts_rank(correlation(rank(close), rank(volume), 6), 4)",
    "decay_linear(delta(close, 2), 5) + stddev(returns, 7) * adv10",
    "ts_argmax(close, 5) - ts_argmin(open, 4) + product(close / open, 3)",
    "covariance(rank(high), rank(low), 5) * ts_max(close, 3) - min(low, 6)",
    "sum(close, 5) / delay(close, 3) < 1 ? scale(volume) : rank(vwap)",
]


def test_compute_alphas_uses_the_prices_as_they_stood_each_day():
    # Before its split F0 traded near 100, above the rest, but its stored, adjusted prices
    # are near 50, below them: on those days rank(close) must put it at the top.
    inputs = make_inputs()
    days = inputs.close.index[[5, 12, 19, 20, 30, 39]]
    out = compute_alphas({1: fm.parse("rank(close)")}, inputs, days)[1]
    assert out.index.equals(days) and out.columns.equals(inputs.close.columns)
    assert (out["F0"].iloc[:3] == 1).all()
    for day in days:
        expected = evaluate(fm.parse("rank(close)"), inputs.as_of(day)).loc[day]
        assert same(out.loc[day], expected)
    stored = evaluate(fm.parse("rank(close)"), inputs).loc[days[:3], "F0"]
    assert (stored == 0).all()


def test_compute_alphas_matches_the_full_history_where_nothing_was_adjusted():
    # Without splits, as_of changes nothing, so each day's value from the rows its formula
    # reads must be, bit for bit, its value from the whole history.
    inputs = make_inputs(rows=60, split=False)
    trees = {i: fm.parse(formula) for i, formula in enumerate(WINDOWED)}
    days = inputs.close.index[20:]
    out = compute_alphas(trees, inputs, days)
    for i, tree in trees.items():
        assert same(out[i], evaluate(tree, inputs).loc[days]), WINDOWED[i]
        assert out[i].notna().to_numpy().mean() > 0.5, WINDOWED[i]


def test_compute_alphas_never_sees_a_later_day():
    inputs = make_inputs(rows=60)
    trees = {i: fm.parse(formula) for i, formula in enumerate(WINDOWED + ["rank(close)"])}
    days = inputs.close.index[25:35]
    before = compute_alphas(trees, inputs, days)
    later = inputs.close.index > days[-1]
    rng = np.random.default_rng(9)

    def scramble(table):
        changed = table.copy()
        if changed.dtypes.iloc[0] == bool:
            changed.loc[later] = rng.random((later.sum(), table.shape[1])) < 0.5
        else:
            changed.loc[later] = rng.normal(0, 1e6, (later.sum(), table.shape[1]))
        return changed

    scrambled = Inputs(**{
        name: ({d: scramble(t) for d, t in value.items()} if isinstance(value, dict)
               else scramble(value))
        for name, value in vars(inputs).items()
    })
    after = compute_alphas(trees, scrambled, days)
    for i in trees:
        assert same(after[i], before[i]), i


def test_compute_alphas_reports_its_progress():
    inputs = make_inputs()
    calls = []
    compute_alphas({1: fm.parse("rank(close)")}, inputs, inputs.close.index[:4],
                   progress=lambda done, total: calls.append((done, total)))
    assert calls == [(1, 4), (2, 4), (3, 4), (4, 4)]


# The paper's own formulas, from the local copy


@pytest.fixture(scope="module")
def paper_trees():
    tags = read_alpha_tags()
    return {a: alpha_tree(a, f, tags) for a, f in fm.read_formulas(PAPER).items()}


@pytest.fixture(scope="module")
def long_inputs():
    """Random inputs long enough for the deepest formula, 251 days, and every adv window."""
    return make_inputs(rows=320, files=12, seed=4, adv_windows=ADV_WINDOWS)


def random_groups(inputs: Inputs) -> dict[str, pd.Series]:
    codes = np.arange(inputs.close.shape[1]) % 6
    files = inputs.close.columns
    return {"subindustry": pd.Series(codes, index=files),
            "industry": pd.Series(codes // 2, index=files),
            "sector": pd.Series(codes // 3, index=files)}


@paper
def test_every_alpha_but_56_can_be_computed(paper_trees, long_inputs):
    groups = random_groups(long_inputs)
    for alpha, tree in paper_trees.items():
        if alpha == 56:
            with pytest.raises(ValueError, match="cap"):
                evaluate(tree, long_inputs, groups)
            continue
        out = evaluate(tree, long_inputs, groups).to_numpy()
        assert out.shape == long_inputs.close.shape, alpha
        assert not np.isinf(out).any(), alpha
        assert np.isnan(out[~long_inputs.universe.to_numpy()]).all(), alpha
        # Past every look-back and adv window. Alpha 81 takes the log of a product of 14
        # days' ranks, which a rank of 0 makes missing: with 12 files, half the time.
        assert (~np.isnan(out[260:])).mean() > 0.4, alpha


@paper
def test_every_alpha_gives_the_same_value_from_the_rows_it_reads(paper_trees, long_inputs):
    groups = random_groups(long_inputs)
    rows = len(long_inputs.close)
    for alpha, tree in paper_trees.items():
        if alpha == 56:
            continue
        full = evaluate(tree, long_inputs, groups).to_numpy()
        reach = fm.lookback(tree) + 1
        for end in (reach + 5, rows - 7, rows):
            cut = slice(end - reach, end)
            part = Inputs(**{
                name: ({d: t.iloc[cut] for d, t in value.items()} if isinstance(value, dict)
                       else value.iloc[cut])
                for name, value in vars(long_inputs).items()
            })
            assert same(evaluate(tree, part, groups).to_numpy()[-1], full[end - 1]), alpha


@paper
def test_no_alpha_sees_a_later_day(paper_trees, long_inputs):
    groups = random_groups(long_inputs)
    trees = {a: t for a, t in paper_trees.items() if a != 56}
    days = long_inputs.close.index[[260, 280]]
    before = compute_alphas(trees, long_inputs, days, groups)
    later = long_inputs.close.index > days[-1]
    rng = np.random.default_rng(2)
    scrambled = {}
    for name, value in vars(long_inputs).items():
        tables = value if isinstance(value, dict) else {None: value}
        changed = {}
        for key, table in tables.items():
            table = table.copy()
            if table.dtypes.iloc[0] == bool:
                table.loc[later] = rng.random((later.sum(), table.shape[1])) < 0.5
            else:
                table.loc[later] = rng.lognormal(3, 2, (later.sum(), table.shape[1]))
            changed[key] = table
        scrambled[name] = changed if isinstance(value, dict) else changed[None]
    after = compute_alphas(trees, Inputs(**scrambled), days, groups)
    for alpha in trees:
        assert same(after[alpha], before[alpha]), alpha


@paper
def test_reading_volume_in_dollars_changes_alphas_7_and_21(paper_trees, long_inputs):
    raw = {a: fm.parse(f) for a, f in fm.read_formulas(PAPER).items() if a in (7, 21)}
    for alpha, tree in raw.items():
        as_read = evaluate(paper_trees[alpha], long_inputs).to_numpy()
        as_written = evaluate(tree, long_inputs).to_numpy()
        assert not same(as_read, as_written), alpha
