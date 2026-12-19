"""Phase 2: the 101 alphas, computed from the formulas read off the paper.

reference/alpha_tags.csv (task 2.1) records what each formula uses that free data lacks, its
delay and its adv windows, and whether its alpha is computed exactly, with stand-ins, or not
at all; read_alpha_tags reads it. The formulas themselves come from the paper through
formulas.read_formulas, never from the repo, and alpha_tree checks each one against its tags.
evaluate computes a formula on a set of inputs, and compute_alphas computes alphas one day at
a time, each from the inputs as they stood after that day's close (task 2.6).

The notation's rules, beyond the operators' own in operators.py:
    + - * / ^       ^ is a plain power. As for the operators, a result that is not a finite
                    number, such as a division by zero, is missing, and so is a result with
                    a missing value in it: 1 to a missing power is missing, though numpy,
                    following C, makes it 1
    comparisons     1 if true and 0 if false; missing if either side is
    && and ||       on the 1s and 0s of comparisons, 1 or 0; missing if either side is
    c ? x : y       x where c is not 0 and y where it is; missing where c is
    min and max     of two series, the smaller and the larger at each point; missing where
                    either is
An alpha has a value only on the days its file's company was in the index, the universe.
"""

from __future__ import annotations

import dataclasses
import math
import re
from collections import Counter
from collections.abc import Callable, Mapping
from pathlib import Path

import numpy as np
import pandas as pd

from alpha101 import operators as op
from alpha101.config import REFERENCE_DIR
from alpha101.formulas import (
    ALPHAS,
    COMPARISONS,
    INDCLASS_LEVELS,
    WINDOWED,
    FormulaError,
    lookback,
    names,
    parse,
    volume_in_dollars,
)
from alpha101.inputs import Inputs

# The tag table: for each formula of the paper's Appendix A, what it uses that free data
# lacks or that needs reading (vwap, cap, IndClass, and volume set against an adv), its
# delay, and its adv windows. It was read off the paper (arXiv 1601.00991) by hand and is
# checked against the formulas whenever they are computed (alpha_tree).
ALPHA_TAGS_CSV = REFERENCE_DIR / "alpha_tags.csv"
ALPHA_TAG_COLUMNS = [
    "alpha", "vwap", "cap", "indclass", "volume_vs_adv", "delay", "adv", "status", "note",
]
# What stands in for each input that free data lacks, or for the input a formula reads in
# the wrong unit. cap has none.
STAND_INS = {
    "vwap": "the typical price, (high + low + close) / 3",
    "indclass": "the SIC code in each company's SEC EDGAR record: its first 2 digits for"
    " sector, 3 for industry and all 4 for subindustry (task 2.8)",
    "volume_vs_adv": "the dollar volume, in place of volume where the formula sets it against"
    " an adv{d}, which the paper defines in dollars (formulas.volume_in_dollars)",
}
ALPHA_STATUSES = {
    "exact": "computed as the paper gives it: the formula uses none of vwap, cap and IndClass,"
    " and sets no volume against an adv",
    "proxy": "computed with the stand-ins in STAND_INS for what it uses",
    "skip": "not computed, for the reason in the note",
}
_NUMBER = r"[1-9][0-9]*"
_ADV = re.compile(r"adv([1-9][0-9]*)")
# The inputs a formula's names stand for, as fields of Inputs. dollar_volume is not one of
# the paper's names: formulas.volume_in_dollars puts it in place of volume.
_FIELDS = ("open", "high", "low", "close", "volume", "vwap", "returns", "dollar_volume")
# The formulas' names for operators whose name in operators.py differs.
_OPERATORS = {"sum": "ts_sum", "abs": "absolute"}


def read_alpha_tags(path: Path | None = None) -> pd.DataFrame:
    """Read the hand-checked table reference/alpha_tags.csv, indexed by alpha.

    One row for each of the paper's 101 alphas:
        vwap           True if the formula uses vwap, the day's volume-weighted average price
        cap            True if it uses cap, the market capitalisation
        indclass       the IndClass levels it neutralizes against, a tuple of
                       INDCLASS_LEVELS in the order the formula names them, empty if none
        volume_vs_adv  True if it sets volume, in shares, against an adv{d}, which the paper
                       defines in dollars; the dollar volume then stands in for volume there
        delay          0 for the four alphas the paper trades at the close of the day they
                       are computed for, 1 for the rest; here all of them trade at the next
                       open
        adv            the windows d of the adv{d} it uses, a tuple of whole days, ascending
        status         one of ALPHA_STATUSES
        note           why, in a sentence: required for a skipped alpha
    An alpha that uses none of vwap, cap, IndClass and volume_vs_adv is exact; one that uses
    any of them is a proxy if each has a stand-in in STAND_INS, and otherwise is skipped. Any
    alpha may be skipped, with a note.
    Raises ValueError, naming every bad row, if a row breaks these rules, or if an alpha
    comes twice or not at all.
    """
    path = ALPHA_TAGS_CSV if path is None else Path(path)
    table = pd.read_csv(path, dtype=str, keep_default_na=False)
    if list(table.columns) != ALPHA_TAG_COLUMNS:
        raise ValueError(f"unexpected columns in {path.name}: {list(table.columns)}")

    problems = []
    for row in table.itertuples(index=False):
        where = f"alpha {row.alpha}"
        if not re.fullmatch(_NUMBER, row.alpha):
            problems.append(f"{where}: not an alpha number")
        for column in ("vwap", "cap", "volume_vs_adv", "delay"):
            if getattr(row, column) not in ("0", "1"):
                problems.append(f"{where}: {column} must be 0 or 1")
        levels = row.indclass.split()
        if any(level not in INDCLASS_LEVELS for level in levels) or len(set(levels)) < len(levels):
            problems.append(
                f"{where}: indclass {row.indclass!r} must name levels from"
                f" {', '.join(INDCLASS_LEVELS)}, each once"
            )
        windows = row.adv.split()
        whole = all(re.fullmatch(_NUMBER, w) for w in windows)
        if not whole or windows != sorted(set(windows), key=int):
            problems.append(f"{where}: adv {row.adv!r} must list whole days, each once, ascending")
        uses = [name for name in ("vwap", "cap") if getattr(row, name) == "1"]
        uses += ["indclass"] if levels else []
        uses += ["volume_vs_adv"] if row.volume_vs_adv == "1" else []
        lacking = [name for name in uses if name not in STAND_INS]
        if row.status not in ALPHA_STATUSES:
            problems.append(f"{where}: unknown status {row.status!r}")
        elif row.status == "exact" and uses:
            problems.append(f"{where}: it uses {', '.join(uses)}, so it cannot be exact")
        elif row.status == "proxy" and not uses:
            problems.append(
                f"{where}: it uses none of vwap, cap, indclass and volume_vs_adv, so it is"
                " exact, not a proxy"
            )
        elif row.status == "proxy" and lacking:
            problems.append(
                f"{where}: {', '.join(lacking)} has no stand-in, so it cannot be a proxy"
            )
        elif row.status == "skip" and not row.note.strip():
            problems.append(f"{where}: a skipped alpha needs a note")
    counts = Counter(int(a) for a in table["alpha"] if re.fullmatch(_NUMBER, a))
    for alpha in sorted(counts):
        if counts[alpha] > 1:
            problems.append(f"alpha {alpha}: comes more than once")
        if alpha not in ALPHAS:
            problems.append(f"alpha {alpha}: the paper's alphas run from 1 to 101")
    absent = [str(alpha) for alpha in ALPHAS if alpha not in counts]
    if absent:
        problems.append(f"no row for alpha {', '.join(absent)}")
    if problems:
        raise ValueError(f"{path.name} has {len(problems)} problems:\n  " + "\n  ".join(problems))

    tags = table.assign(
        alpha=table["alpha"].astype(int),
        vwap=table["vwap"] == "1",
        cap=table["cap"] == "1",
        indclass=[tuple(text.split()) for text in table["indclass"]],
        volume_vs_adv=table["volume_vs_adv"] == "1",
        delay=table["delay"].astype(int),
        adv=[tuple(int(w) for w in text.split()) for text in table["adv"]],
    )
    return tags.set_index("alpha").sort_index()


# From formula to alpha


def alpha_tree(alpha: int, formula: str, tags: pd.DataFrame) -> tuple:
    """alpha's formula as a tree (formulas.parse) as this project computes it: with the dollar
    volume in place of volume where its tags say volume_vs_adv. Raises ValueError, naming
    them, if the tags of vwap, cap, indclass, volume_vs_adv or adv do not match the formula."""
    tree = parse(formula)
    read, row = names(tree), tags.loc[alpha]
    reading = volume_in_dollars(tree)
    found = {
        "vwap": "vwap" in read,
        "cap": "cap" in read,
        "indclass": {name.split(".", 1)[1] for name in read if name.startswith("indclass.")},
        "volume_vs_adv": reading != tree,
        "adv": sorted(int(match.group(1)) for name in read if (match := _ADV.fullmatch(name))),
    }
    tagged = {
        "vwap": bool(row["vwap"]),
        "cap": bool(row["cap"]),
        "indclass": set(row["indclass"]),
        "volume_vs_adv": bool(row["volume_vs_adv"]),
        "adv": list(row["adv"]),
    }
    wrong = [column for column in found if found[column] != tagged[column]]
    if wrong:
        raise ValueError(f"alpha {alpha}: its tags of {', '.join(wrong)} do not match its formula")
    return reading


def computable(tags: pd.DataFrame, groups: dict[str, pd.Series] | None = None) -> list[int]:
    """The alphas that can be computed: those not skipped whose IndClass levels, if they use
    any, all have groups."""
    groups = groups or {}
    return [
        int(alpha)
        for alpha, row in tags.iterrows()
        if row["status"] != "skip" and all(level in groups for level in row["indclass"])
    ]


def evaluate(
    node: tuple,
    inputs: Inputs,
    groups: dict[str, pd.Series] | None = None,
    operators: Mapping[str, Callable] | None = None,
) -> pd.DataFrame:
    """The formula's tree computed on inputs: a table with their days and files, missing
    outside the universe. groups gives each IndClass level's groups, a label by file, for
    indneutralize. operators, by the formulas' names, replace the time-series operators of
    operators.py: each takes the same arguments as the one it replaces and returns a table
    like it, which the cross-check of task 2.7 uses to compute an alpha the way other code
    does. Raises ValueError if the formula reads cap, an adv window the inputs lack, or an
    IndClass level without groups."""
    value = _Evaluation(inputs, groups or {}, operators or {}).value(node)
    like = inputs.close
    values = np.full(like.shape, value, dtype=float) if np.ndim(value) == 0 else value
    member = inputs.universe.to_numpy(dtype=bool)
    out = np.where(member & np.isfinite(values), values, np.nan)
    return pd.DataFrame(out, index=like.index, columns=like.columns)


def compute_alphas(
    trees: dict[int, tuple],
    inputs: Inputs,
    days,
    groups: dict[str, pd.Series] | None = None,
    progress: Callable[[int, int], None] | None = None,
) -> dict[int, pd.DataFrame]:
    """Each alpha's value on each of days, as it stood after that day's close.

    For each day, the formulas see inputs.as_of(day): the trading days up to that day, with
    the prices and volume adjusted for the dividends and splits up to it and for none after,
    so no value uses a later day; the alphas trade at the next open. Each formula is computed
    on the rows it reads (formulas.lookback) and today's, which gives the same value as any
    longer history, since every operator's value depends on its window alone. trees are by
    alpha; progress, if given, is called with the days done and the days in all after each
    day. Returns a table for each alpha, with days as rows and the inputs' files as columns,
    missing outside the universe."""
    days = pd.DatetimeIndex(days, name=inputs.close.index.name)
    reach = {alpha: lookback(tree) + 1 for alpha, tree in trees.items()}
    rows = max(reach.values(), default=1)
    files = inputs.close.columns
    values = {alpha: np.full((len(days), len(files)), np.nan) for alpha in trees}
    for i, day in enumerate(days):
        view = inputs.as_of(day, days=rows)
        for alpha, tree in trees.items():
            values[alpha][i] = evaluate(tree, _last_rows(view, reach[alpha]), groups).to_numpy()[-1]
        if progress is not None:
            progress(i + 1, len(days))
    return {alpha: pd.DataFrame(v, index=days, columns=files) for alpha, v in values.items()}


def cut_rows(inputs: Inputs, rows: slice) -> Inputs:
    """inputs cut to rows, a slice of their trading days, with nothing adjusted."""
    changes = {}
    for field in dataclasses.fields(inputs):
        value = getattr(inputs, field.name)
        if isinstance(value, dict):
            changes[field.name] = {d: table.iloc[rows] for d, table in value.items()}
        else:
            changes[field.name] = value.iloc[rows]
    return dataclasses.replace(inputs, **changes)


def _last_rows(inputs: Inputs, rows: int) -> Inputs:
    """inputs cut to their last rows days."""
    if rows >= len(inputs.close):
        return inputs
    return cut_rows(inputs, slice(len(inputs.close) - rows, None))


class _Evaluation:
    """One formula computed on one set of inputs. A value is a number or an array with the
    inputs' days as rows and files as columns."""

    def __init__(
        self,
        inputs: Inputs,
        groups: dict[str, pd.Series],
        operators: Mapping[str, Callable] | None = None,
    ):
        self.inputs, self.groups, self.like = inputs, groups, inputs.close
        self.operators = operators or {}

    def table(self, value) -> pd.DataFrame:
        values = np.full(self.like.shape, value, dtype=float) if np.ndim(value) == 0 else value
        return pd.DataFrame(values, index=self.like.index, columns=self.like.columns)

    def value(self, node: tuple):
        tag = node[0]
        if tag == "num":
            return node[1]
        if tag == "var":
            return self.variable(node[1])
        if tag == "neg":
            return -self.value(node[1])
        if tag == "call":
            return self.call(node[1], node[2])
        if tag == "if":
            return _choose(*(self.value(child) for child in node[1:]))
        a, b = self.value(node[1]), self.value(node[2])
        if tag in _ARITHMETIC:
            with np.errstate(all="ignore"):
                return _finite(_ARITHMETIC[tag](a, b))
        if tag == "^":
            return _power(a, b)
        if tag in COMPARISONS:
            return _compare(tag, a, b)
        if tag in ("&&", "||"):
            return _logical(tag, a, b)
        raise FormulaError(f"unknown node {tag!r}")

    def variable(self, name: str):
        if name in _FIELDS:
            return getattr(self.inputs, name).to_numpy(dtype=float)
        match = _ADV.fullmatch(name)
        if match:
            d = int(match.group(1))
            if d not in self.inputs.adv:
                windows = sorted(self.inputs.adv)
                raise ValueError(f"adv{d} is not among the inputs' windows, {windows}")
            return self.inputs.adv[d].to_numpy(dtype=float)
        if name == "cap":
            raise ValueError("the formula uses cap, the market cap, which free data lacks")
        raise ValueError(f"unknown input {name!r}")

    def call(self, name: str, arguments: tuple):
        if name in WINDOWED:
            series = [self.table(self.value(argument)) for argument in arguments[:-1]]
            function = self.operators.get(name, _operator(name))
            return function(*series, arguments[-1][1]).to_numpy(dtype=float)
        if name in ("min", "max"):
            return _pointwise(name, self.value(arguments[0]), self.value(arguments[1]))
        x = self.table(self.value(arguments[0]))
        universe = self.inputs.universe
        if name == "rank":
            return op.rank(x, universe).to_numpy()
        if name == "scale":
            a = arguments[1][1] if len(arguments) == 2 else 1.0
            return op.scale(x, universe, a).to_numpy()
        if name == "indneutralize":
            level = arguments[1][1].split(".", 1)[1]
            if level not in self.groups:
                raise ValueError(f"no groups for IndClass.{level}: task 2.8 supplies them")
            return op.indneutralize(x, self.groups[level], universe).to_numpy()
        if name == "signedpower":
            a = self.value(arguments[1])
            return op.signedpower(x, self.table(a) if np.ndim(a) else a).to_numpy()
        return _operator(name)(x).to_numpy()


_ARITHMETIC = {"+": np.add, "-": np.subtract, "*": np.multiply, "/": np.divide}
_COMPARE = {
    "<": np.less, ">": np.greater, "<=": np.less_equal, ">=": np.greater_equal,
    "==": np.equal, "!=": np.not_equal,
}


def _operator(name: str):
    return getattr(op, _OPERATORS.get(name, name))


def _finite(values):
    """values with anything that is not a finite number made missing; a number stays one."""
    if np.ndim(values) == 0:
        number = float(values)
        return number if math.isfinite(number) else math.nan
    return np.where(np.isfinite(values), values, np.nan)


def _missing(value):
    return ~np.isfinite(value)


def _power(a, b):
    with np.errstate(all="ignore"):
        out = np.power(np.float64(a) if np.ndim(a) == 0 else a, b)
    return _finite(np.where(_missing(a) | _missing(b), np.nan, out))


def _compare(symbol: str, a, b):
    with np.errstate(invalid="ignore"):
        result = _COMPARE[symbol](a, b).astype(float)
    return _finite(np.where(_missing(a) | _missing(b), np.nan, result))


def _logical(symbol: str, a, b):
    true_a, true_b = np.not_equal(a, 0), np.not_equal(b, 0)
    result = (true_a | true_b) if symbol == "||" else (true_a & true_b)
    return _finite(np.where(_missing(a) | _missing(b), np.nan, result.astype(float)))


def _choose(condition, yes, no):
    picked = np.where(np.not_equal(condition, 0), yes, no)
    return _finite(np.where(_missing(condition), np.nan, picked))


def _pointwise(name: str, a, b):
    out = (np.minimum if name == "min" else np.maximum)(a, b)
    return _finite(np.where(_missing(a) | _missing(b), np.nan, out))
