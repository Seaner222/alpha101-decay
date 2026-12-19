"""Tests for the reader of the formulas (alpha101.formulas, task 2.6). The tests of the notation
use formulas made up for them, so they always run. The tests marked paper read the formulas
from a local copy of the paper's text, data/paper/1601.00991.txt or the file the environment
variable ALPHA101_PAPER_TEXT names, and are skipped without one. All run offline."""

import os
from pathlib import Path

import pandas as pd
import pytest

from alpha101 import formulas as fm
from alpha101.alphas import read_alpha_tags
from alpha101.config import PAPER_TEXT

PAPER = Path(os.environ.get("ALPHA101_PAPER_TEXT", PAPER_TEXT))
paper = pytest.mark.skipif(not PAPER.is_file(), reason="no local text of the paper")


def num(value):
    return ("num", float(value))


def var(name):
    return ("var", name)


def call(name, *arguments):
    return ("call", name, tuple(arguments))


# Tokens


def test_tokens_are_numbers_names_and_symbols():
    assert fm.tokens("Ts_Rank(close, 9.5) <= .5 || IndClass.sector") == [
        ("name", "Ts_Rank"), ("op", "("), ("name", "close"), ("op", ","), ("num", "9.5"),
        ("op", ")"), ("op", "<="), ("num", ".5"), ("op", "||"), ("name", "IndClass.sector"),
    ]


def test_tokens_read_a_dash_as_a_minus_sign():
    assert fm.tokens("close \u2212 open \u2013 1") == fm.tokens("close - open - 1")


def test_tokens_stop_at_an_unknown_character():
    with pytest.raises(fm.FormulaError, match="unknown character at position 6"):
        fm.tokens("close $ open")


# Parsing


def test_the_usual_order_of_operations():
    assert fm.parse("open + high * low") == ("+", var("open"), ("*", var("high"), var("low")))
    assert fm.parse("open - high - low") == ("-", ("-", var("open"), var("high")), var("low"))
    assert fm.parse("open / high * low") == ("*", ("/", var("open"), var("high")), var("low"))
    assert fm.parse("(open + high) * low") == ("*", ("+", var("open"), var("high")), var("low"))


def test_a_power_binds_tightest_and_from_the_right():
    assert fm.parse("-close ^ 2") == ("neg", ("^", var("close"), num(2)))
    assert fm.parse("2 ^ 3 ^ 2") == ("^", num(2), ("^", num(3), num(2)))
    assert fm.parse("close ^ -1") == ("^", var("close"), ("neg", num(1)))
    assert fm.parse("open * close ^ 2") == ("*", var("open"), ("^", var("close"), num(2)))


def test_loose_power_binds_looser_than_plus_and_minus():
    assert fm.parse("open + close ^ 2", loose_power=True) == (
        "^", ("+", var("open"), var("close")), num(2))
    assert fm.parse("(open + close) ^ 2") == fm.parse("(open + close) ^ 2", loose_power=True)


def test_comparisons_logic_and_choices():
    assert fm.parse("open < close ? 1 : -1") == (
        "if", ("<", var("open"), var("close")), num(1), ("neg", num(1)))
    assert fm.parse("open < close || open == close") == (
        "||", ("<", var("open"), var("close")), ("==", var("open"), var("close")))
    assert fm.parse("open < 1 && close > 2 || high >= 3") == (
        "||", ("&&", ("<", var("open"), num(1)), (">", var("close"), num(2))),
        (">=", var("high"), num(3)))
    # c1 ? x : c2 ? y : z is c1 ? x : (c2 ? y : z).
    assert fm.parse("open < 1 ? 1 : close < 1 ? 2 : 3") == (
        "if", ("<", var("open"), num(1)), num(1),
        ("if", ("<", var("close"), num(1)), num(2), num(3)))


def test_names_ignore_case():
    assert fm.parse("Ts_ArgMax(Close, 5)") == call("ts_argmax", var("close"), num(5))
    assert fm.parse("IndNeutralize(close, IndClass.SubIndustry)") == call(
        "indneutralize", var("close"), var("indclass.subindustry"))


def test_min_and_max_with_a_number_of_days_are_ts_min_and_ts_max():
    assert fm.parse("min(close, 5)") == call("ts_min", var("close"), num(5))
    assert fm.parse("MAX(close, 9.7)") == call("ts_max", var("close"), num(9.7))
    assert fm.parse("min(close, open)") == call("min", var("close"), var("open"))
    assert fm.parse("max(rank(close), 0.5 * open)") == call(
        "max", call("rank", var("close")), ("*", num(0.5), var("open")))


@pytest.mark.parametrize(
    "formula, problem",
    [
        ("", "empty"),
        ("rank(close", "expected ')'"),
        ("close open", "unexpected 'open'"),
        ("close +", "ends too soon"),
        ("close ? 1", "expected ':'"),
        (")", "unexpected ')'"),
        ("price", "unknown input 'price'"),
        ("advance", "unknown input 'advance'"),
        ("adv0", "unknown input 'adv0'"),
        ("frobnicate(close)", "unknown operator 'frobnicate'"),
        ("rank(close, 5)", "rank takes 1 arguments, not 2"),
        ("delta(close)", "delta takes 2 arguments, not 1"),
        ("correlation(close, open)", "correlation takes 3 arguments, not 2"),
        ("ts_rank(close, open)", "ts_rank's window must be a number of days"),
        ("sum(close, 0.5)", "sum's window must be a number of days, 1 or more"),
        ("scale(close, open)", "scale's a must be a number"),
        ("indneutralize(close, sector)", "indneutralize's second argument must be IndClass"),
        ("indneutralize(close, IndClass.country)", "unknown IndClass level 'country'"),
        ("rank(IndClass.sector)", "IndClass outside indneutralize"),
    ],
)
def test_parse_names_what_is_wrong(formula, problem):
    with pytest.raises(fm.FormulaError, match=problem.replace("(", r"\(").replace(")", r"\)")):
        fm.parse(formula)


# What a tree reads


def test_lookback_adds_up_the_days_each_path_reads():
    assert fm.lookback(fm.parse("close")) == 0
    assert fm.lookback(fm.parse("delta(close, 3)")) == 3
    assert fm.lookback(fm.parse("ts_rank(delta(close, 3), 5)")) == 3 + 4
    assert fm.lookback(fm.parse("correlation(close, delay(open, 2), 10)")) == 2 + 9
    assert fm.lookback(fm.parse("sum(close, 9.7) + delay(open, 12)")) == 12
    assert fm.lookback(fm.parse("rank(adv20) * returns")) == 0
    assert fm.lookback(fm.parse("min(close, 5) + min(close, delay(open, 4))")) == 4


def test_names_and_calls_list_what_a_formula_uses():
    tree = fm.parse("rank(Ts_Rank(vwap, 3)) < indneutralize(adv10, IndClass.sector) ? 1 : close")
    assert fm.names(tree) == {"vwap", "adv10", "indclass.sector", "close"}
    assert fm.calls(tree) == {"rank", "ts_rank", "indneutralize"}


@pytest.mark.parametrize(
    "formula, read",
    [
        ("(adv10 < volume) ? close : open", "(adv10 < dollar_volume) ? close : open"),
        ("(2 < (volume / adv5)) || ((volume / adv5) == 2)",
         "(2 < (dollar_volume / adv5)) || ((dollar_volume / adv5) == 2)"),
        ("rank(volume) * (volume > -1 * adv5)", "rank(volume) * (dollar_volume > -1 * adv5)"),
        ("rank(adv20) < rank(volume)", "rank(adv20) < rank(volume)"),
        ("correlation(volume, adv20, 5) < 0", "correlation(volume, adv20, 5) < 0"),
        ("volume < close", "volume < close"),
        ("volume * adv20", "volume * adv20"),
    ],
)
def test_volume_in_dollars_reads_volume_set_against_an_adv_as_dollar_volume(formula, read):
    # The parser knows no dollar_volume, so the expected tree is parsed with returns, which
    # none of these formulas uses, in its place.
    expected = fm.parse(read.replace("dollar_volume", "returns"))
    expected = rename(expected, "returns", "dollar_volume")
    assert fm.volume_in_dollars(fm.parse(formula)) == expected


def rename(tree, old, new):
    """tree with the input old renamed new."""
    if tree == ("var", old):
        return ("var", new)
    if tree[0] in ("num", "var"):
        return tree
    if tree[0] == "call":
        return ("call", tree[1], tuple(rename(t, old, new) for t in tree[2]))
    return (tree[0], *(rename(t, old, new) for t in tree[1:]))


# Reading the paper's text


def made_up_text(formulas: dict[int, str]) -> str:
    """A text laid out like pdftotext's of the paper: a heading, the formulas, some split
    across lines and page breaks with the page number at the top of the next page, minus
    signs as U+2212, and the next heading."""
    lines = ["Appendix A: Formulaic Alphas", "A.1. Formulaic Expressions for Alphas"]
    for alpha, formula in formulas.items():
        text = formula.replace("-", "\u2212")
        if alpha % 10 == 3:
            half = len(text) // 2
            cut = text.index(" ", half)
            text = text[:cut] + f"\n\x0c{alpha // 10 + 20}\n" + text[cut + 1:]
        lines.append(f"Alpha#{alpha}: {text}")
    lines += ["A.1. Functions and Operators", "abs(x), log(x), sign(x) = standard definitions"]
    return "\n".join(lines) + "\n"


def made_up_formulas() -> dict[int, str]:
    return {a: f"rank(delta(close, {a % 7 + 1})) * -{a} + (close - open) / {a + 0.5}"
            for a in fm.ALPHAS}


def fingerprints_of(formulas: dict[int, str]) -> dict[int, str]:
    return {a: fm.fingerprint(f) for a, f in formulas.items()}


def test_split_formulas_drops_page_numbers_and_reads_minus_signs():
    formulas = made_up_formulas()
    assert fm.split_formulas(made_up_text(formulas)) == formulas


def test_a_page_number_before_the_page_break_is_dropped_too():
    text = made_up_text({1: "rank(close)", 2: "close - open"}).replace(
        "Alpha#2:", "\n7\n\x0cAlpha#2:")
    assert fm.split_formulas(text) == {1: "rank(close)", 2: "close - open"}


def test_split_formulas_needs_both_ends_of_the_list():
    text = made_up_text({1: "rank(close)"})
    with pytest.raises(fm.FormulaError, match="no list of formulas"):
        fm.split_formulas(text.replace("Alpha#1:", "Alpha 1"))
    with pytest.raises(fm.FormulaError, match="no list of formulas"):
        fm.split_formulas(text.replace("Functions and Operators", "Operators"))


def test_split_formulas_refuses_an_alpha_given_twice():
    text = made_up_text({1: "rank(close)", 2: "close"}).replace("Alpha#2:", "Alpha#1:")
    with pytest.raises(fm.FormulaError, match="alpha 1 twice"):
        fm.split_formulas(text)


def test_read_formulas_checks_every_fingerprint(tmp_path):
    formulas = made_up_formulas()
    path = tmp_path / "paper.txt"
    path.write_text(made_up_text(formulas), encoding="utf-8")
    assert fm.read_formulas(path, fingerprints_of(formulas)) == formulas

    lost_minus = {**formulas, 5: formulas[5].replace("-", "", 1), 12: formulas[12] + " * 2"}
    path.write_text(made_up_text(lost_minus), encoding="utf-8")
    with pytest.raises(fm.FormulaError) as error:
        fm.read_formulas(path, fingerprints_of(formulas))
    assert "alpha 5 does not match its fingerprint" in str(error.value)
    assert "alpha 12 does not match its fingerprint" in str(error.value)
    assert str(error.value).startswith("2 problems")


def test_read_formulas_names_missing_and_extra_alphas(tmp_path):
    formulas = made_up_formulas()
    path = tmp_path / "paper.txt"
    path.write_text(made_up_text({a: f for a, f in formulas.items() if a != 40}), encoding="utf-8")
    expected = fingerprints_of(formulas)
    with pytest.raises(fm.FormulaError, match="no formula for alpha 40"):
        fm.read_formulas(path, expected)
    path.write_text(made_up_text({**formulas, 102: "close"}), encoding="utf-8")
    with pytest.raises(fm.FormulaError, match="alpha 102 is not one of the fingerprinted"):
        fm.read_formulas(path, expected)
    with pytest.raises(FileNotFoundError, match="extract_formulas"):
        fm.read_formulas(tmp_path / "none.txt", expected)


def test_a_fingerprint_ignores_spacing_but_nothing_else():
    assert fm.fingerprint("rank(close)*-1") == fm.fingerprint(" rank ( close ) * - 1 ")
    assert fm.fingerprint("rank(close) * -1") != fm.fingerprint("rank(close) * 1")
    assert fm.fingerprint("Rank(close)") != fm.fingerprint("rank(close)")
    assert len(fm.fingerprint("close")) == fm.FINGERPRINT_DIGITS


def test_the_fingerprint_table_gives_each_alpha_one(tmp_path):
    prints = fm.read_fingerprints()
    assert sorted(prints) == list(fm.ALPHAS)
    assert len(set(prints.values())) == len(prints)
    bad = pd.DataFrame({"alpha": [str(a) for a in fm.ALPHAS], "fingerprint": ["0" * 16] * 101})
    bad.loc[3, "fingerprint"] = "xyz"
    bad.to_csv(tmp_path / "hashes.csv", index=False)
    with pytest.raises(ValueError, match="bad rows: 4"):
        fm.read_fingerprints(tmp_path / "hashes.csv")
    bad.iloc[:100].assign(fingerprint="0" * 16).to_csv(tmp_path / "short.csv", index=False)
    with pytest.raises(ValueError, match="each alpha from 1 to 101"):
        fm.read_fingerprints(tmp_path / "short.csv")


# The paper's own formulas, from the local copy


@pytest.fixture(scope="module")
def the_formulas():
    return fm.read_formulas(PAPER)


@paper
def test_the_paper_s_101_formulas_match_their_fingerprints(the_formulas):
    assert sorted(the_formulas) == list(fm.ALPHAS)


@paper
def test_every_formula_parses_and_none_depends_on_how_tightly_a_power_binds(the_formulas):
    for alpha, formula in the_formulas.items():
        assert fm.parse(formula) == fm.parse(formula, loose_power=True), alpha


@paper
def test_the_formulas_read_what_their_tags_say(the_formulas):
    tags = read_alpha_tags()
    for alpha, formula in the_formulas.items():
        read, row = fm.names(fm.parse(formula)), tags.loc[alpha]
        assert ("vwap" in read) == row["vwap"], alpha
        assert ("cap" in read) == row["cap"], alpha
        levels = {name.split(".")[1] for name in read if name.startswith("indclass.")}
        assert levels == set(row["indclass"]), alpha
        windows = sorted(int(name[3:]) for name in read if fm._ADV.fullmatch(name))
        assert windows == list(row["adv"]), alpha


@paper
def test_only_alphas_7_and_21_set_volume_against_an_adv(the_formulas):
    changed = []
    for alpha, formula in the_formulas.items():
        tree = fm.parse(formula)
        read = fm.volume_in_dollars(tree)
        if read != tree:
            changed.append(alpha)
            assert "volume" not in fm.names(read), alpha  # all of their volume is in dollars
    assert changed == [7, 21]
    tags = read_alpha_tags()
    assert list(tags.index[tags["volume_vs_adv"]]) == changed


@paper
def test_what_the_formulas_reach_back_to_and_call(the_formulas):
    trees = {alpha: fm.parse(formula) for alpha, formula in the_formulas.items()}
    depth = {alpha: fm.lookback(tree) for alpha, tree in trees.items()}
    assert max(depth.values()) == depth[48] == 251
    assert sorted(depth.values())[50] == 19
    pointwise = [a for a, tree in trees.items() if fm.calls(tree) & {"min", "max"}]
    assert pointwise == [71, 73, 76, 77, 82, 87, 88, 92, 96]
