"""Phase 2, task 2.6: the formulas of the paper's Appendix A, read from the paper, and their
notation.

The repo holds none of the formulas: Appendix B of the paper says WorldQuant keeps the
copyright in them, and the repo is public. read_formulas reads them from the text of a copy
of the paper (arXiv 1601.00991) kept in data/paper/, which scripts/extract_formulas.py makes
with pdftotext, and checks each against its fingerprint in reference/formula_hashes.csv: the
first 16 hex digits of the SHA-256 of its tokens. So a formula read wrong stops the build
before it is used; read as Latin-1 instead of UTF-8, the text loses 12 minus signs from 11
formulas.

parse turns a formula into a tree of tuples, which alphas.evaluate computes:
    ("num", value)               a number
    ("var", name)                an input: open, high, low, close, volume, vwap, returns,
                                 cap, adv{d}, or IndClass.{level} for indneutralize
    ("neg", x)                   minus x
    (symbol, x, y)               x and y joined by + - * / ^, by a comparison < > <= >= == !=,
                                 or by && or ||
    ("if", condition, x, y)      condition ? x : y
    ("call", name, arguments)    an operator, with a tuple of arguments; a window is a number
Names ignore case, so Ts_Rank is ts_rank and IndClass.sector is indclass.sector. min and max
with a number of days are ts_min and ts_max, and with two series the smaller and the larger
of the two at each point: the paper uses both.

The paper does not say how tightly its operators bind. parse takes the usual order, loosest
first: c ? x : y, ||, &&, the comparisons, + and -, * and /, a minus sign, and ^, which binds
from the right. Where ^ sits in that order changes none of the paper's formulas, which the
tests check by parsing each of them with ^ looser than + and - as well.
"""

from __future__ import annotations

import hashlib
import math
import re
from pathlib import Path

import pandas as pd

from alpha101.config import REFERENCE_DIR

FORMULA_HASHES_CSV = REFERENCE_DIR / "formula_hashes.csv"
ALPHAS = range(1, 102)
FINGERPRINT_DIGITS = 16
INDCLASS_LEVELS = ("sector", "industry", "subindustry")

# The dashes PDF text uses for a minus sign, all read as "-".
DASHES = dict.fromkeys(map(ord, "\u2212\u2013\u2012\u2010\u2011\u00ad"), "-")
# Where the formulas start and end in the paper's text, and how each begins.
_START = re.compile(r"Alpha\s*#\s*1\s*:")
_END = re.compile(r"A\.1\.\s*Functions\s+and\s+Operators")
_LABEL = re.compile(r"Alpha\s*#\s*(\d+)\s*:")
# A page number on a line of its own, just after or just before a page break.
_PAGE_NUMBER = re.compile(r"\x0c[ \t]*\d+[ \t]*(?:\n|$)|(?:^|\n)[ \t]*\d+[ \t]*\n?(?=\x0c)")

_TOKEN = re.compile(
    r"(?P<num>\d+\.\d*|\.\d+|\d+)"
    r"|(?P<name>[A-Za-z_][A-Za-z_0-9]*(?:\.[A-Za-z_][A-Za-z_0-9]*)?)"
    r"|(?P<op>\|\||&&|==|!=|<=|>=|[-+*/^<>?:(),])"
)
COMPARISONS = ("<", ">", "<=", ">=", "==", "!=")
ARITHMETIC = ("+", "-", "*", "/", "^", "neg")

INPUTS = ("open", "high", "low", "close", "volume", "vwap", "returns", "cap")
_ADV = re.compile(r"adv([1-9][0-9]*)")
# The operators that look back over d days: how many series each takes before d. delay and
# delta look at the day d days ago; the rest at a window of the last d days.
WINDOWED = {
    "delay": 1, "delta": 1, "sum": 1, "product": 1, "stddev": 1, "ts_min": 1, "ts_max": 1,
    "ts_argmin": 1, "ts_argmax": 1, "ts_rank": 1, "decay_linear": 1,
    "correlation": 2, "covariance": 2,
}
SHIFTS = ("delay", "delta")
# The others, by how many arguments they take.
OTHERS = {
    "rank": (1,), "abs": (1,), "log": (1,), "sign": (1,), "scale": (1, 2), "min": (2,),
    "max": (2,), "signedpower": (2,), "indneutralize": (2,),
}


class FormulaError(ValueError):
    """A formula, or the text it is read from, that this module cannot read."""


# Reading the formulas


def split_formulas(text: str) -> dict[int, str]:
    """The formulas in the text of the paper, by number, each with its spaces collapsed: the
    text from "Alpha#1:" to the heading "A.1. Functions and Operators", with the dashes read
    as minus signs and the page numbers left out. Raises FormulaError if the text lacks
    either end, or names an alpha twice."""
    text = text.translate(DASHES)
    start = _START.search(text)
    end = _END.search(text, start.start()) if start else None
    if start is None or end is None:
        raise FormulaError(
            "the text has no list of formulas from 'Alpha#1:' to 'A.1. Functions and"
            " Operators': is it the text of arXiv 1601.00991, made by pdftotext -enc UTF-8?"
        )
    region = _PAGE_NUMBER.sub("\n", text[start.start() : end.start()]).replace("\x0c", "\n")
    parts = _LABEL.split(region)
    formulas: dict[int, str] = {}
    for number, body in zip(parts[1::2], parts[2::2]):
        alpha = int(number)
        if alpha in formulas:
            raise FormulaError(f"the text gives alpha {alpha} twice")
        formulas[alpha] = " ".join(body.split())
    return formulas


def read_formulas(path: Path, fingerprints: dict[int, str] | None = None) -> dict[int, str]:
    """The 101 formulas by number, from the text of the paper at path (UTF-8, as
    scripts/extract_formulas.py writes it), each checked against its fingerprint:
    read_fingerprints() unless fingerprints are given. Raises FileNotFoundError if there is
    no text, and FormulaError, naming every alpha, if a formula is missing or does not match."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"no text of the paper at {path}: run scripts/extract_formulas.py")
    formulas = split_formulas(path.read_text(encoding="utf-8"))
    expected = read_fingerprints() if fingerprints is None else fingerprints
    problems = [f"no formula for alpha {a}" for a in expected if a not in formulas]
    problems += [f"alpha {a} is not one of the fingerprinted alphas" for a in formulas
                 if a not in expected]
    problems += [
        f"alpha {a} does not match its fingerprint"
        for a in expected
        if a in formulas and fingerprint(formulas[a]) != expected[a]
    ]
    if problems:
        raise FormulaError(
            f"{len(problems)} problems with the formulas read from {path.name}:\n  "
            + "\n  ".join(problems)
        )
    return {a: formulas[a] for a in sorted(formulas)}


def fingerprint(formula: str) -> str:
    """The first FINGERPRINT_DIGITS hex digits of the SHA-256 of the formula's tokens, as
    written and joined by single spaces, so that spacing does not change it but anything
    else does."""
    text = " ".join(value for _, value in tokens(formula))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:FINGERPRINT_DIGITS]


def read_fingerprints(path: Path | None = None) -> dict[int, str]:
    """The fingerprints in reference/formula_hashes.csv, by alpha. Raises ValueError unless
    it gives each of the 101 alphas, once, a fingerprint of FINGERPRINT_DIGITS hex digits."""
    path = FORMULA_HASHES_CSV if path is None else Path(path)
    table = pd.read_csv(path, dtype=str, keep_default_na=False)
    if list(table.columns) != ["alpha", "fingerprint"]:
        raise ValueError(f"unexpected columns in {path.name}: {list(table.columns)}")
    pattern = re.compile(f"[0-9a-f]{{{FINGERPRINT_DIGITS}}}")
    bad = [row.alpha for row in table.itertuples() if not pattern.fullmatch(row.fingerprint)]
    alphas = [int(a) for a in table["alpha"]] if table["alpha"].str.isdigit().all() else []
    if bad or sorted(alphas) != list(ALPHAS):
        raise ValueError(
            f"{path.name} must give each alpha from 1 to 101, once, a fingerprint of"
            f" {FINGERPRINT_DIGITS} hex digits" + (f"; bad rows: {', '.join(bad)}" if bad else "")
        )
    return dict(zip(alphas, table["fingerprint"]))


# Parsing


def tokens(formula: str) -> list[tuple[str, str]]:
    """The formula's tokens, each a kind, num, name or op, and its text. Raises FormulaError
    at a character that starts none."""
    text = formula.translate(DASHES)
    found, position = [], 0
    while True:
        while position < len(text) and text[position].isspace():
            position += 1
        if position == len(text):
            return found
        match = _TOKEN.match(text, position)
        if match is None:
            raise FormulaError(f"an unknown character at position {position}: {text[position]!r}")
        found.append((match.lastgroup, match.group()))
        position = match.end()


def parse(formula: str, loose_power: bool = False) -> tuple:
    """The formula's tree; see the module's notes. With loose_power, ^ binds looser than +
    and -, which only the check that no formula depends on it uses. Raises FormulaError,
    with the position of the token, if the formula is not well formed or names an unknown
    input or operator, or gives one the wrong arguments."""
    tree = _Parser(tokens(formula), loose_power).formula()
    tree = _resolve(tree)
    _check(tree)
    return tree


class _Parser:
    """A recursive-descent parser, one method per level of the order in the module's notes."""

    def __init__(self, found: list[tuple[str, str]], loose_power: bool):
        self.tokens, self.at, self.loose_power = found, 0, loose_power

    def peek(self) -> str | None:
        return self.tokens[self.at][1] if self.at < len(self.tokens) else None

    def take(self) -> tuple[str, str]:
        if self.at == len(self.tokens):
            raise FormulaError("the formula ends too soon")
        self.at += 1
        return self.tokens[self.at - 1]

    def expect(self, value: str) -> None:
        if self.peek() != value:
            raise FormulaError(f"expected {value!r} at token {self.at}, found {self.peek()!r}")
        self.at += 1

    def formula(self) -> tuple:
        if not self.tokens:
            raise FormulaError("the formula is empty")
        node = self.ternary()
        if self.at != len(self.tokens):
            raise FormulaError(f"unexpected {self.peek()!r} at token {self.at}")
        return node

    def ternary(self) -> tuple:
        condition = self.logical_or()
        if self.peek() != "?":
            return condition
        self.at += 1
        yes = self.ternary()
        self.expect(":")
        return ("if", condition, yes, self.ternary())

    def logical_or(self) -> tuple:
        node = self.logical_and()
        while self.peek() == "||":
            self.at += 1
            node = ("||", node, self.logical_and())
        return node

    def logical_and(self) -> tuple:
        node = self.comparison()
        while self.peek() == "&&":
            self.at += 1
            node = ("&&", node, self.comparison())
        return node

    def comparison(self) -> tuple:
        below = self.loose if self.loose_power else self.additive
        node = below()
        while self.peek() in COMPARISONS:
            symbol = self.take()[1]
            node = (symbol, node, below())
        return node

    def loose(self) -> tuple:
        node = self.additive()
        if self.peek() == "^":
            self.at += 1
            return ("^", node, self.loose())
        return node

    def additive(self) -> tuple:
        node = self.multiplicative()
        while self.peek() in ("+", "-"):
            symbol = self.take()[1]
            node = (symbol, node, self.multiplicative())
        return node

    def multiplicative(self) -> tuple:
        node = self.unary()
        while self.peek() in ("*", "/"):
            symbol = self.take()[1]
            node = (symbol, node, self.unary())
        return node

    def unary(self) -> tuple:
        if self.peek() in ("-", "+"):
            symbol = self.take()[1]
            node = self.unary()
            return ("neg", node) if symbol == "-" else node
        return self.power()

    def power(self) -> tuple:
        base = self.primary()
        if self.peek() == "^" and not self.loose_power:
            self.at += 1
            return ("^", base, self.unary())
        return base

    def primary(self) -> tuple:
        at = self.at
        kind, value = self.take()
        if kind == "num":
            return ("num", float(value))
        if kind == "name":
            if self.peek() != "(":
                return ("var", value.lower())
            self.at += 1
            arguments = [self.ternary()]
            while self.peek() == ",":
                self.at += 1
                arguments.append(self.ternary())
            self.expect(")")
            return ("call", value.lower(), tuple(arguments))
        if value == "(":
            node = self.ternary()
            self.expect(")")
            return node
        raise FormulaError(f"unexpected {value!r} at token {at}")


def _resolve(node: tuple) -> tuple:
    """The tree with min(x, d) and max(x, d), whose d is a number, as ts_min and ts_max."""
    if node[0] in ("num", "var"):
        return node
    if node[0] == "call":
        name, arguments = node[1], tuple(_resolve(a) for a in node[2])
        if name in ("min", "max") and len(arguments) == 2 and arguments[1][0] == "num":
            name = "ts_" + name
        return ("call", name, arguments)
    return (node[0], *(_resolve(child) for child in node[1:]))


def _check(node: tuple, indclass_allowed: bool = False) -> None:
    """Raises FormulaError at an unknown input or operator, or the wrong arguments."""
    tag = node[0]
    if tag == "num":
        return
    if tag == "var":
        name = node[1]
        level = name.split(".", 1)[1] if name.startswith("indclass.") else None
        if level is not None:
            if level not in INDCLASS_LEVELS:
                raise FormulaError(f"unknown IndClass level {level!r}")
            if not indclass_allowed:
                raise FormulaError("IndClass outside indneutralize")
        elif name not in INPUTS and not _ADV.fullmatch(name):
            raise FormulaError(f"unknown input {name!r}")
        return
    if tag != "call":
        for child in node[1:]:
            _check(child)
        return
    name, arguments = node[1], node[2]
    if name in WINDOWED:
        series = WINDOWED[name]
        if len(arguments) != series + 1:
            raise FormulaError(f"{name} takes {series + 1} arguments, not {len(arguments)}")
        window = arguments[-1]
        if window[0] != "num" or not (math.isfinite(window[1]) and window[1] >= 1):
            raise FormulaError(f"{name}'s window must be a number of days, 1 or more")
        for argument in arguments[:-1]:
            _check(argument)
        return
    if name not in OTHERS:
        raise FormulaError(f"unknown operator {name!r}")
    if len(arguments) not in OTHERS[name]:
        counts = " or ".join(map(str, OTHERS[name]))
        raise FormulaError(f"{name} takes {counts} arguments, not {len(arguments)}")
    if name == "scale" and len(arguments) == 2 and arguments[1][0] != "num":
        raise FormulaError("scale's a must be a number")
    if name == "indneutralize":
        group = arguments[1]
        if group[0] != "var" or not group[1].startswith("indclass."):
            raise FormulaError("indneutralize's second argument must be IndClass.{level}")
        _check(group, indclass_allowed=True)
        _check(arguments[0])
        return
    for argument in arguments:
        _check(argument)


# What a tree reads


def lookback(node: tuple) -> int:
    """How many trading days before today the formula reads: d for delay and delta, d - 1
    for an operator over a window of d days, with floor(d) for a non-integer d, added up down
    each path of the tree. adv{d} and returns count for nothing, since they come with the
    inputs, worked out from the full history."""
    tag = node[0]
    if tag in ("num", "var"):
        return 0
    if tag != "call":
        return max(lookback(child) for child in node[1:])
    name, arguments = node[1], node[2]
    if name in WINDOWED:
        inner = max(lookback(argument) for argument in arguments[:-1])
        days = math.floor(arguments[-1][1])
        return inner + (days if name in SHIFTS else days - 1)
    return max(lookback(argument) for argument in arguments)


def names(node: tuple) -> set[str]:
    """The inputs the formula reads, by their lower-case names."""
    tag = node[0]
    if tag == "num":
        return set()
    if tag == "var":
        return {node[1]}
    children = node[2] if tag == "call" else node[1:]
    return set().union(*(names(child) for child in children))


def calls(node: tuple) -> set[str]:
    """The operators the formula calls, by their lower-case names."""
    tag = node[0]
    if tag in ("num", "var"):
        return set()
    children = node[2] if tag == "call" else node[1:]
    found = {node[1]} if tag == "call" else set()
    return found.union(*(calls(child) for child in children))


def volume_in_dollars(node: tuple) -> tuple:
    """The tree with the dollar volume in place of volume in each comparison that sets
    volume against an adv{d} through arithmetic alone, such as volume < adv20 or
    volume / adv20 < 1. The paper gives volume in shares and adv{d} in dollars, so such a
    comparison sets shares against dollars; with the dollar volume it asks whether the day's
    trading was above its average, as the formula means. Volume anywhere else, as inside a
    rank or a correlation, is left alone."""
    tag = node[0]
    if tag in ("num", "var"):
        return node
    if tag in COMPARISONS:
        read = _plain_names(node[1]) | _plain_names(node[2])
        if "volume" in read and any(_ADV.fullmatch(name) for name in read):
            return (tag, _dollar_volume(node[1]), _dollar_volume(node[2]))
    if tag == "call":
        return ("call", node[1], tuple(volume_in_dollars(a) for a in node[2]))
    return (tag, *(volume_in_dollars(child) for child in node[1:]))


def _plain_names(node: tuple) -> set[str]:
    """The inputs a part of a formula reaches through arithmetic alone."""
    if node[0] == "var":
        return {node[1]}
    if node[0] in ARITHMETIC:
        return set().union(*(_plain_names(child) for child in node[1:]))
    return set()


def _dollar_volume(node: tuple) -> tuple:
    """The part with each volume it reaches through arithmetic alone made dollar_volume."""
    if node[0] == "var":
        return ("var", "dollar_volume") if node[1] == "volume" else node
    if node[0] in ARITHMETIC:
        return (node[0], *(_dollar_volume(child) for child in node[1:]))
    return node
