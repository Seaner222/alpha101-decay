"""Phase 2, task 2.7: the alphas set against a public implementation of the paper.

The implementation is 101Alpha_code_1.py in yli188/WorldQuant_alpha101_code on GitHub: one
commit, 3bb9918 of 7 March 2019, with no license. It computes 82 of the alphas in pandas, one
stock at a time, as methods alpha001 to alpha101 of a class Alphas, which it builds from a
table with the column names of China's Wind database. This repo neither holds nor runs that
code. Its owner downloads the file into data/crosscheck/code/ and runs scripts/run_yli188.py,
which computes its alphas on the sample that scripts/write_crosscheck_sample.py writes; then
scripts/compare_crosscheck.py sets them against this project's and writes the report.

What is compared. Their rank, and their scale, run down each stock's whole history, later
days included, where the paper's run across the stocks of one day, so no alpha that uses
either can agree; 64 of the 82 do. The other 18, COMPARED, use only operators that look down
one stock's own history, which both codes should compute alike.

The sample. SAMPLE_SIZE price files drawn at random from the constant universe, the files in
the index on every study day, among those with every price and volume from the tables' first
day, two years before the study, to the end of 2013: stored adjusted prices, so that both
codes see the same numbers. With no day missing, every window is full, and the two codes'
rules on missing days never come into play.

How each mismatch is explained. The comparison runs in STAGES, each adding one more of the
ways the two codes differ, so that each mismatch is put down to the stage that removes it:
    as written     this project's alphas: alphas.alpha_tree and operators.py
    conventions    their reading of the notation: ts_rank as a rank from 1 to d, where this
                   project's runs from 0 to 1; a non-integer window rounded to the nearest
                   day, where this project takes floor(d); adv{d} as the mean of the shares
                   traded, and the volume set against it in shares, not dollars
    their changes  what their code does differently from the formula, in THEIR_CHANGES
    running sums   pandas' rolling sum, standard deviation, covariance and correlation, which
                   keep running sums, in place of operators.py's sums over each window's own
                   days
A value that is not a finite number counts as missing on both sides, and two values agree if
they differ by no more than ATOL plus RTOL times the larger.
"""

from __future__ import annotations

import dataclasses
import hashlib
import importlib.util
import json
import math
import platform
import re
import warnings
from collections.abc import Callable, Iterable, Mapping
from datetime import datetime
from pathlib import Path
from types import ModuleType

import numpy as np
import pandas as pd

from alpha101 import operators as op
from alpha101.alphas import evaluate
from alpha101.config import CROSSCHECK_DIR, PAPER_END, STUDY_START
from alpha101.data import PRICES_START
from alpha101.formulas import OTHERS, WINDOWED, calls, names
from alpha101.inputs import Inputs

# Their code, pinned to the repository's one commit.
REPOSITORY = "https://github.com/yli188/WorldQuant_alpha101_code"
COMMIT = "3bb9918dd7b62039f41a585a9e37bfd67ce3719f"
CODE_NAME = "101Alpha_code_1.py"
CODE_URL = f"https://raw.githubusercontent.com/yli188/WorldQuant_alpha101_code/{COMMIT}/{CODE_NAME}"
CODE_PATH = CROSSCHECK_DIR / "code" / CODE_NAME
SAMPLE_DIR = CROSSCHECK_DIR / "sample"  # one CSV per price file, written by this project
THEIRS_DIR = CROSSCHECK_DIR / "theirs"  # their values, one Parquet table per alpha
RUN_RECORD = "run.json"  # in THEIRS_DIR: what ran, and what failed

# The alphas compared: of the 82 computed, those that call none of CROSS_SECTIONAL.
CROSS_SECTIONAL = ("rank", "scale", "indneutralize")
COMPARED = (6, 7, 9, 12, 21, 23, 24, 26, 35, 41, 43, 46, 49, 51, 53, 54, 84, 101)

SAMPLE_SIZE = 50
SAMPLE_SEED = 207
SAMPLE_START = PRICES_START  # two years of history before the first day compared
COMPARE_START, COMPARE_END = STUDY_START, PAPER_END  # the paper's own sample

# The columns their class reads, in Wind's units: prices; volume in lots of 100 shares; the
# day's change in percent; and the amount traded in thousands, from which it works out vwap.
WIND_COLUMNS = (
    "S_DQ_OPEN", "S_DQ_HIGH", "S_DQ_LOW", "S_DQ_CLOSE",
    "S_DQ_VOLUME", "S_DQ_PCTCHANGE", "S_DQ_AMOUNT",
)
# Their class turns Wind's units into these, with some rounding; the harness then sets them
# to this project's values exactly, which the sample also holds.
EXACT = ("volume", "returns", "vwap")

STAGES = ("as written", "conventions", "their changes", "running sums")
# What their code does differently from the formula, by alpha, as read in their file.
THEIR_CHANGES = {
    6: "a correlation that is missing or not a finite number is 0",
    21: "-1 where the first condition holds or today's volume is above its 20-day mean, and 1"
    " elsewhere: the second condition is left out and the third is turned around",
    26: "a correlation that is missing or not a finite number is 0, before the 3-day max",
    53: "a denominator of exactly 0 is 0.0001",
    54: "a factor of the denominator, low - high, of exactly 0 is -0.0001",
}
ZERO_DENOMINATORS = {53: 0.0001, 54: -0.0001}
CORRELATION_AS_ZERO = (6, 26)
RTOL, ATOL = 1e-9, 1e-12
_ADV = re.compile(r"adv([1-9][0-9]*)")
_OUR_NAMES = {"sum": "ts_sum"}


# The sample


def time_series_alphas(trees: Mapping[int, tuple]) -> list[int]:
    """The alphas among trees whose formulas call none of CROSS_SECTIONAL."""
    return sorted(alpha for alpha, tree in trees.items() if not calls(tree) & set(CROSS_SECTIONAL))


def complete_files(inputs: Inputs, files: Iterable[str], start=SAMPLE_START,
                   end=COMPARE_END) -> list[str]:
    """The files among files with an open, high, low, close and volume on every trading day
    from start to end, and a volume above 0 on each, in order."""
    days = _between(inputs.close.index, start, end)
    complete = []
    for file in sorted(files):
        prices = [getattr(inputs, name).loc[days, file]
                  for name in ("open", "high", "low", "close", "volume")]
        if all(column.notna().all() for column in prices) and (prices[-1] > 0).all():
            complete.append(file)
    return complete


def choose_sample(files: Iterable[str], size: int = SAMPLE_SIZE, seed: int = SAMPLE_SEED) -> list[str]:
    """size of files, drawn at random with seed, in order. Raises ValueError if there are
    fewer than size."""
    files = sorted(files)
    if size > len(files):
        raise ValueError(f"{size} files wanted from {len(files)}")
    picked = np.random.default_rng(seed).choice(len(files), size=size, replace=False)
    return sorted(files[i] for i in picked)


def sample_inputs(inputs: Inputs, files: Iterable[str], start=SAMPLE_START,
                  end=COMPARE_END) -> Inputs:
    """inputs cut to files and to the trading days from start to end, with nothing adjusted
    and every file in the universe on every day, since the comparison goes file by file."""
    files = list(files)
    days = _between(inputs.close.index, start, end)
    changes = {}
    for field in dataclasses.fields(inputs):
        value = getattr(inputs, field.name)
        if isinstance(value, dict):
            changes[field.name] = {d: table.loc[days, files] for d, table in value.items()}
        else:
            changes[field.name] = value.loc[days, files]
    changes["universe"] = pd.DataFrame(True, index=days, columns=pd.Index(files))
    return dataclasses.replace(inputs, **changes)


def wind_table(inputs: Inputs, file: str) -> pd.DataFrame:
    """One file's inputs as their class reads them, WIND_COLUMNS, followed by EXACT: Wind's
    volume is in lots of 100 shares, its change in percent, and its amount in thousands, set
    so that their vwap, the amount x 1000 / (the lots x 100 + 1), comes back to this one."""
    volume, vwap, returns = inputs.volume[file], inputs.vwap[file], inputs.returns[file]
    table = pd.DataFrame({
        "S_DQ_OPEN": inputs.open[file],
        "S_DQ_HIGH": inputs.high[file],
        "S_DQ_LOW": inputs.low[file],
        "S_DQ_CLOSE": inputs.close[file],
        "S_DQ_VOLUME": volume / 100,
        "S_DQ_PCTCHANGE": 100 * returns,
        "S_DQ_AMOUNT": vwap * (volume + 1) / 1000,
        "volume": volume,
        "returns": returns,
        "vwap": vwap,
    })
    table.index = pd.DatetimeIndex(inputs.close.index, name="date")
    return table


def write_sample(inputs: Inputs, folder: Path) -> list[Path]:
    """One CSV per file of inputs in folder, file.csv, as wind_table gives it, after removing
    the folder's earlier CSVs. Floats are written in full, and pandas reads them back
    exactly."""
    folder.mkdir(parents=True, exist_ok=True)
    for old in folder.glob("*.csv"):
        old.unlink()
    paths = []
    for file in inputs.close.columns:
        path = folder / f"{file}.csv"
        with path.open("w", encoding="utf-8", newline="") as stream:
            wind_table(inputs, file).to_csv(stream, date_format="%Y-%m-%d", lineterminator="\n")
        paths.append(path)
    return paths


def read_sample(folder: Path) -> dict[str, pd.DataFrame]:
    """The sample's tables by file, from the CSVs in folder. Raises FileNotFoundError if
    there are none, and ValueError if one lacks a column or the tables' days differ."""
    paths = sorted(Path(folder).glob("*.csv"))
    if not paths:
        raise FileNotFoundError(
            f"no sample in {folder}: run scripts/write_crosscheck_sample.py"
        )
    tables = {}
    for path in paths:
        table = pd.read_csv(path, index_col="date")
        table.index = pd.DatetimeIndex(pd.to_datetime(table.index, format="%Y-%m-%d"),
                                       name="date").as_unit("ns")
        missing = [c for c in WIND_COLUMNS + EXACT if c not in table.columns]
        if missing:
            raise ValueError(f"{path.name} lacks {', '.join(missing)}")
        tables[path.stem] = table.astype(float)
    first = next(iter(tables.values())).index
    if any(not table.index.equals(first) for table in tables.values()):
        raise ValueError("the sample's tables do not share their days")
    return tables


def sample_problems(tables: Mapping[str, pd.DataFrame], sample: Inputs) -> list[str]:
    """How the sample's tables differ from sample, the inputs they should hold: an empty
    list if their days, files, prices and EXACT columns are the same, to the last digit."""
    files = list(sample.close.columns)
    if sorted(tables) != sorted(files):
        return [f"the sample holds other files than the inputs' {len(files)}"]
    problems = []
    days = pd.DatetimeIndex(sample.close.index).as_unit("ns")
    for file in files:
        table = tables[file]
        if not table.index.equals(days):
            problems.append(f"{file}: other days")
            continue
        expected = wind_table(sample, file)
        for column in ("S_DQ_OPEN", "S_DQ_HIGH", "S_DQ_LOW", "S_DQ_CLOSE") + EXACT:
            ours, held = expected[column].to_numpy(), table[column].to_numpy()
            if not np.array_equal(ours, held, equal_nan=True):
                problems.append(f"{file}: {column} differs")
    return problems


# Their code, which only its owner runs (scripts/run_yli188.py)


def code_digest(path: Path) -> str:
    """The SHA-256 of the file at path, in hex."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_their_code(path: Path, name: str = "yli188_alphas") -> ModuleType:
    """Their file, imported from path as a module called name, without its folder on Python's
    path. Importing runs the file's top-level code. Raises FileNotFoundError if there is no
    file, and AttributeError if it defines no class Alphas."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"no {path.name} in {path.parent}: download it from {CODE_URL}")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not isinstance(getattr(module, "Alphas", None), type):
        raise AttributeError(f"{path.name} defines no class Alphas")
    return module


def their_alpha(module: ModuleType, table: pd.DataFrame, alpha: int) -> pd.Series:
    """alpha by their code on one file's table: a new Alphas, built from the table's
    WIND_COLUMNS, with EXACT then set to the table's own; then its method alphaNNN. A new
    object for each alpha, since one of their methods changes the close in place. Raises
    whatever their code raises, and TypeError or ValueError if the result is not one value
    for each of the table's days."""
    stock = module.Alphas(table.loc[:, list(WIND_COLUMNS)].copy())
    for name in EXACT:
        if not hasattr(stock, name):
            raise AttributeError(f"their Alphas has no {name} to set")
        setattr(stock, name, table[name].copy())
    result = getattr(stock, f"alpha{alpha:03d}")()
    if isinstance(result, pd.DataFrame):
        if result.shape[1] != 1:
            raise ValueError(f"alpha {alpha} gave a table of {result.shape[1]} columns")
        result = result.iloc[:, 0]
    if not isinstance(result, pd.Series):
        raise TypeError(f"alpha {alpha} gave a {type(result).__name__}, not a Series")
    if not result.index.equals(table.index):
        raise ValueError(f"alpha {alpha} gave values for other days than the table's")
    return pd.Series(pd.to_numeric(result).to_numpy(dtype=float), index=table.index)


def run_their_code(
    module: ModuleType,
    tables: Mapping[str, pd.DataFrame],
    alphas: Iterable[int] = COMPARED,
    progress: Callable[[int, dict], None] | None = None,
) -> tuple[dict[int, pd.DataFrame], dict[int, dict]]:
    """Each of alphas by their code on each table of the sample (their_alpha). Returns their
    values, by alpha a table with the days as rows and the files as columns, missing for a
    file on which the alpha failed; and by alpha what happened: the files it failed on, each
    with its error, and the warnings raised, each once. progress, if given, is called with
    each alpha and what happened, once it has run on every file."""
    files = sorted(tables)
    days = tables[files[0]].index
    values, outcomes = {}, {}
    for alpha in alphas:
        columns, failed, warned = {}, {}, []
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            for file in files:
                try:
                    columns[file] = their_alpha(module, tables[file], alpha)
                except Exception as error:  # their code on a newer pandas: record it, go on
                    failed[file] = _describe(error)
        for warning in caught:
            text = _first_line(f"{warning.category.__name__}: {warning.message}")
            if text not in warned:
                warned.append(text)
        values[alpha] = pd.DataFrame(columns, index=days).reindex(columns=files)
        outcomes[alpha] = {"failed": failed, "warnings": warned}
        if progress is not None:
            progress(alpha, outcomes[alpha])
    return values, outcomes


def run_record(code: Path, tables: Mapping[str, pd.DataFrame], outcomes: Mapping[int, dict]) -> dict:
    """What ran, for run.json: their file's name, SHA-256 and size, when it ran, in local
    time, the versions that ran it, the sample's files and days, and each alpha's failures
    and warnings."""
    import scipy

    code = Path(code)
    days = next(iter(tables.values())).index
    return {
        "code": code.name,
        "sha256": code_digest(code),
        "bytes": code.stat().st_size,
        "commit": COMMIT,
        "url": CODE_URL,
        "ran": datetime.now().astimezone().strftime("%Y-%m-%d %H:%M %z"),
        "python": platform.python_version(),
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "files": len(tables),
        "first_day": f"{days[0]:%Y-%m-%d}",
        "last_day": f"{days[-1]:%Y-%m-%d}",
        "alphas": {str(alpha): outcome for alpha, outcome in outcomes.items()},
    }


def write_theirs(values: Mapping[int, pd.DataFrame], record: dict, folder: Path) -> None:
    """Their values in folder, alpha_NNN.parquet for each alpha, and record in RUN_RECORD,
    after removing the folder's earlier tables."""
    folder.mkdir(parents=True, exist_ok=True)
    for old in folder.glob("alpha_*.parquet"):
        old.unlink()
    for alpha, table in values.items():
        table.to_parquet(folder / f"alpha_{alpha:03}.parquet")
    text = json.dumps(record, indent=2) + "\n"
    (folder / RUN_RECORD).write_bytes(text.encode("utf-8"))


def read_theirs(folder: Path) -> tuple[dict[int, pd.DataFrame], dict]:
    """Their values by alpha, and the run's record, from folder. Raises FileNotFoundError if
    their code has not been run."""
    folder = Path(folder)
    path = folder / RUN_RECORD
    if not path.is_file():
        raise FileNotFoundError(f"no {RUN_RECORD} in {folder}: run scripts/run_yli188.py")
    record = json.loads(path.read_text(encoding="utf-8"))
    values = {}
    for table_path in sorted(folder.glob("alpha_*.parquet")):
        table = pd.read_parquet(table_path)
        table.index = pd.DatetimeIndex(table.index, name="date").as_unit("ns")
        values[int(table_path.stem.split("_")[1])] = table
    return values, record


def _describe(error: BaseException) -> str:
    return _first_line(f"{type(error).__name__}: {error}")


def _first_line(text: str, limit: int = 200) -> str:
    line = text.strip().splitlines()[0] if text.strip() else ""
    return line if len(line) <= limit else line[: limit - 3] + "..."


# Their readings, as this project's code computes them


def nearest_day(d) -> int:
    """A window of d days as their code writes it: d rounded to the nearest whole day, a half
    up, where this project takes floor(d). Raises ValueError as operators.window_days does."""
    op.window_days(d)
    return int(math.floor(d + 0.5))


def rank_from_one(x: pd.DataFrame, d) -> pd.DataFrame:
    """ts_rank as their code gives it: the rank of today's x among the window's values, 1 for
    the lowest and d for the highest, ties averaged. operators.ts_rank gives (rank - 1) /
    (d - 1) on a full window."""
    days = nearest_day(d)
    return 1 + (days - 1) * op.ts_rank(x, days)


def convention_operators() -> dict[str, Callable]:
    """The time-series operators read their way, for alphas.evaluate: each window rounded to
    the nearest day, and ts_rank from 1 to d."""
    operators = {name: _at_nearest_day(getattr(op, _OUR_NAMES.get(name, name)))
                 for name in WINDOWED}
    operators["ts_rank"] = rank_from_one
    return operators


def rolling_sum(x: pd.DataFrame, d) -> pd.DataFrame:
    """pandas' rolling sum over the nearest whole number of days."""
    return x.rolling(nearest_day(d)).sum()


def rolling_stddev(x: pd.DataFrame, d) -> pd.DataFrame:
    """pandas' rolling standard deviation, dividing by n - 1."""
    return x.rolling(nearest_day(d)).std()


def rolling_covariance(x: pd.DataFrame, y: pd.DataFrame, d) -> pd.DataFrame:
    """pandas' rolling covariance of each column of x with the same column of y."""
    return x.rolling(nearest_day(d)).cov(y)


def rolling_correlation(x: pd.DataFrame, y: pd.DataFrame, d) -> pd.DataFrame:
    """pandas' rolling correlation of each column of x with the same column of y."""
    return x.rolling(nearest_day(d)).corr(y)


RUNNING_SUMS = {
    "sum": rolling_sum,
    "stddev": rolling_stddev,
    "covariance": rolling_covariance,
    "correlation": rolling_correlation,
}


def share_adv(volume: pd.DataFrame, windows: Iterable[int]) -> dict[int, pd.DataFrame]:
    """adv{d} as their code computes it: pandas' rolling mean of the shares traded over d
    days, missing until the window is full."""
    return {d: volume.rolling(d).mean() for d in windows}


def missing_as_zero(function: Callable) -> Callable:
    """function, with each value of its result that is missing or not a finite number made 0."""

    def as_zero(*arguments):
        table = function(*arguments)
        return table.where(np.isfinite(table.to_numpy(dtype=float)), 0.0)

    return as_zero


def guard_zero_denominators(node: tuple, value: float) -> tuple:
    """The tree with each factor of each denominator replaced by value where it is exactly 0:
    in x / (a * b), a becomes (a == 0) ? value : a, and b likewise. Their alphas 53 and 54
    divide this way, where this project's division by 0 is missing."""
    tag = node[0]
    if tag in ("num", "var"):
        return node
    if tag == "call":
        return ("call", node[1], tuple(guard_zero_denominators(a, value) for a in node[2]))
    children = tuple(guard_zero_denominators(child, value) for child in node[1:])
    if tag == "/":
        return ("/", children[0], _guard_factors(children[1], value))
    return (tag, *children)


def _guard_factors(node: tuple, value: float) -> tuple:
    if node[0] == "*":
        return ("*", _guard_factors(node[1], value), _guard_factors(node[2], value))
    return ("if", ("==", node, ("num", 0.0)), ("num", float(value)), node)


def their_alpha_21(tree: tuple) -> tuple:
    """Alpha 21's tree as their code computes it, built from the formula's own parts. The
    formula tests three conditions in turn, c1 ? v1 : (c2 ? v2 : (c3 ? v3 : v4)), where c3
    joins two comparisons with ||, the first of them strict. Their code gives v1 where c1
    holds or that strict comparison does, and v2 elsewhere: it leaves c2 out, and turns c3
    around. Raises ValueError if tree does not have that shape."""
    try:
        first, c1, v1, rest = tree
        second, _c2, v2, last = rest
        third, c3, _v3, _v4 = last
        joined, strict, _equal = c3
    except (TypeError, ValueError):
        raise ValueError("not the shape of alpha 21's formula") from None
    if (first, second, third, joined) != ("if", "if", "if", "||") or strict[0] not in ("<", ">"):
        raise ValueError("not the shape of alpha 21's formula")
    return ("if", ("||", c1, strict), v1, v2)


def their_tree(alpha: int, tree: tuple) -> tuple:
    """tree, the formula's plain tree (formulas.parse), as their code changes it for alpha."""
    if alpha in ZERO_DENOMINATORS:
        return guard_zero_denominators(tree, ZERO_DENOMINATORS[alpha])
    if alpha == 21:
        return their_alpha_21(tree)
    return tree


def their_operators(alpha: int, operators: Mapping[str, Callable]) -> dict[str, Callable]:
    """operators as their code changes them for alpha: in CORRELATION_AS_ZERO, a correlation
    that is missing or not a finite number is 0."""
    changed = dict(operators)
    if alpha in CORRELATION_AS_ZERO:
        changed["correlation"] = missing_as_zero(changed.get("correlation", op.correlation))
    return changed


def adv_windows(tree: tuple) -> list[int]:
    """The windows d of the adv{d} that the tree reads."""
    return sorted(int(match.group(1)) for name in names(tree) if (match := _ADV.fullmatch(name)))


def rounded_windows(tree: tuple) -> list[float]:
    """The windows of the tree's time-series operators that nearest_day reads otherwise than
    floor(d), in order, each once."""
    tag = tree[0]
    if tag in ("num", "var"):
        return []
    found: set[float] = set()
    if tag == "call":
        name, arguments = tree[1], tree[2]
        if name in WINDOWED:
            d = arguments[-1][1]
            if nearest_day(d) != math.floor(d):
                found.add(d)
            arguments = arguments[:-1]
        for argument in arguments:
            found.update(rounded_windows(argument))
    else:
        for child in tree[1:]:
            found.update(rounded_windows(child))
    return sorted(found)


def our_stages(alpha: int, written: tuple, plain: tuple, sample: Inputs) -> dict[str, pd.DataFrame]:
    """alpha by this project's code at each of STAGES, on sample: written is its tree as
    alphas.alpha_tree gives it, which may read the dollar volume, and plain is its tree as
    formulas.parse gives it."""
    shares = dataclasses.replace(sample, adv=share_adv(sample.volume, adv_windows(plain)))
    conventions = convention_operators()
    running = {**conventions, **RUNNING_SUMS}
    changed = their_tree(alpha, plain)
    return {
        "as written": evaluate(written, sample),
        "conventions": evaluate(plain, shares, operators=conventions),
        "their changes": evaluate(changed, shares, operators=their_operators(alpha, conventions)),
        "running sums": evaluate(changed, shares, operators=their_operators(alpha, running)),
    }


# Comparison


@dataclasses.dataclass(frozen=True)
class Agreement:
    """How two tables of one alpha's values compare, point by point (a day and a file)."""

    points: int
    agree: int  # both missing, or both present and within tolerance
    differ: int  # both present, and not within tolerance
    only_ours: int  # present in this project's values alone
    only_theirs: int  # present in theirs alone
    both: int = 0  # present in both
    equal: int = 0  # present in both, and exactly the same number
    largest: float = 0.0  # the largest difference where both are present, over the larger

    @property
    def mismatches(self) -> int:
        return self.differ + self.only_ours + self.only_theirs


def mismatches(ours: pd.DataFrame, theirs: pd.DataFrame, start=COMPARE_START, end=COMPARE_END,
               rtol: float = RTOL, atol: float = ATOL) -> pd.DataFrame:
    """True at each day from start to end, and each file, where the two disagree: one has a
    value and the other has none, or both have one and they differ by more than atol plus
    rtol times the larger. A value that is not a finite number counts as none. Raises
    ValueError unless the two have the same files and days."""
    a, b = _aligned(ours, theirs, start, end)
    present_a, present_b = np.isfinite(a), np.isfinite(b)
    both = present_a & present_b
    with np.errstate(invalid="ignore"):
        close = np.abs(a - b) <= atol + rtol * np.maximum(np.abs(a), np.abs(b))
    wrong = (present_a != present_b) | (both & ~close)
    days = _between(pd.DatetimeIndex(ours.index).as_unit("ns"), start, end)
    return pd.DataFrame(wrong, index=days, columns=ours.columns)


def agreement(ours: pd.DataFrame, theirs: pd.DataFrame, start=COMPARE_START, end=COMPARE_END,
              rtol: float = RTOL, atol: float = ATOL) -> Agreement:
    """How ours and theirs compare from start to end; see mismatches."""
    a, b = _aligned(ours, theirs, start, end)
    present_a, present_b = np.isfinite(a), np.isfinite(b)
    both = present_a & present_b
    wrong = mismatches(ours, theirs, start, end, rtol, atol).to_numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        gaps = np.abs(a - b) / np.maximum(np.abs(a), np.abs(b))
    gaps = np.where(both & (a != b), gaps, 0.0)
    return Agreement(
        points=int(a.size),
        agree=int((~wrong).sum()),
        differ=int((wrong & both).sum()),
        only_ours=int((present_a & ~present_b).sum()),
        only_theirs=int((~present_a & present_b).sum()),
        both=int(both.sum()),
        equal=int((both & (a == b)).sum()),
        largest=float(gaps.max()) if gaps.size else 0.0,
    )


def covered_operators(trees: Iterable[tuple]) -> tuple[list[str], list[str]]:
    """The operators that trees call, and those of the others, apart from CROSS_SECTIONAL,
    that none of them calls: what a comparison of their alphas can and cannot check."""
    every = set(WINDOWED) | set(OTHERS)
    used = set().union(*(calls(tree) for tree in trees)) & every
    return sorted(used), sorted(every - used - set(CROSS_SECTIONAL))


def checked_note(note: tuple[tuple[int, ...], str], counts: Iterable[int]) -> str:
    """A note written after a run, which gives the mismatch counts by stage that it explains
    and its text: the text if the counts are still those, and otherwise a line saying that
    the note needs another look, so that a note never explains counts it was not written
    for."""
    written_for, text = note
    if tuple(written_for) == tuple(counts):
        return text
    shown = ", ".join(f"{count:,}" for count in written_for)
    return f"a note was written for other counts by stage ({shown}); it needs another look."


def _aligned(ours: pd.DataFrame, theirs: pd.DataFrame, start, end) -> tuple[np.ndarray, np.ndarray]:
    our_days = pd.DatetimeIndex(ours.index).as_unit("ns")
    their_days = pd.DatetimeIndex(theirs.index).as_unit("ns")
    if sorted(ours.columns) != sorted(theirs.columns) or not our_days.equals(their_days):
        raise ValueError("the two tables must have the same files and days")
    days = _between(our_days, start, end)
    rows = our_days.get_indexer(days)
    a = ours.to_numpy(dtype=float)[rows]
    b = theirs.reindex(columns=ours.columns).to_numpy(dtype=float)[rows]
    return a, b


def _between(index: pd.Index, start, end) -> pd.DatetimeIndex:
    dates = pd.DatetimeIndex(index)
    return dates[(dates >= pd.Timestamp(start)) & (dates <= pd.Timestamp(end))]


def _at_nearest_day(function: Callable) -> Callable:
    def at_nearest_day(*arguments):
        *series, d = arguments
        return function(*series, nearest_day(d))

    return at_nearest_day
