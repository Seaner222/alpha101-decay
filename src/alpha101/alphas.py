"""Phase 2: the 101 alphas, one function per formula (alpha001 ... alpha101).

Paste each formula from Appendix A into its function's docstring. Whether an alpha is
computed exactly, with a stand-in for an input that free data lacks, or skipped is
recorded in reference/alpha_tags.csv (task 2.1), which read_alpha_tags reads.
"""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

import pandas as pd

from alpha101.config import REFERENCE_DIR

# The tag table: for each formula of the paper's Appendix A, the inputs it uses that free
# data lacks, vwap, cap and IndClass, its delay, and its adv windows. It was read off the
# paper (arXiv 1601.00991) by hand, so it lives in reference/, which git keeps.
ALPHA_TAGS_CSV = REFERENCE_DIR / "alpha_tags.csv"
ALPHA_TAG_COLUMNS = ["alpha", "vwap", "cap", "indclass", "delay", "adv", "status", "note"]
ALPHAS = range(1, 102)
INDCLASS_LEVELS = ("sector", "industry", "subindustry")
# What stands in for each input that free data lacks. cap has none.
STAND_INS = {
    "vwap": "the typical price, (high + low + close) / 3",
    "indclass": "the SIC code in each company's SEC EDGAR record: its first 2 digits for"
    " sector, 3 for industry and all 4 for subindustry (task 2.8)",
}
ALPHA_STATUSES = {
    "exact": "computed as the paper gives it: the formula uses none of vwap, cap and IndClass",
    "proxy": "computed with the stand-ins in STAND_INS for the inputs it uses",
    "skip": "not computed, for the reason in the note",
}
_NUMBER = r"[1-9][0-9]*"


def read_alpha_tags(path: Path | None = None) -> pd.DataFrame:
    """Read the hand-checked table reference/alpha_tags.csv, indexed by alpha.

    One row for each of the paper's 101 alphas:
        vwap      True if the formula uses vwap, the day's volume-weighted average price
        cap       True if it uses cap, the market capitalisation
        indclass  the IndClass levels it neutralizes against, a tuple of INDCLASS_LEVELS
                  in the order the formula names them, empty if none
        delay     0 for the four alphas the paper trades at the close of the day they are
                  computed for, 1 for the rest; here all of them trade at the next open
        adv       the windows d of the adv{d} it uses, a tuple of whole days, ascending
        status    one of ALPHA_STATUSES
        note      why, in a sentence: required for a skipped alpha
    An alpha that uses none of vwap, cap and IndClass is exact; one that uses any of them
    is a proxy if each has a stand-in in STAND_INS, and otherwise is skipped. Any alpha
    may be skipped, with a note.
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
        for column in ("vwap", "cap", "delay"):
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
        lacking = [name for name in uses if name not in STAND_INS]
        if row.status not in ALPHA_STATUSES:
            problems.append(f"{where}: unknown status {row.status!r}")
        elif row.status == "exact" and uses:
            problems.append(f"{where}: it uses {', '.join(uses)}, so it cannot be exact")
        elif row.status == "proxy" and not uses:
            problems.append(
                f"{where}: it uses none of vwap, cap and indclass, so it is exact, not a proxy"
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
        delay=table["delay"].astype(int),
        adv=[tuple(int(w) for w in text.split()) for text in table["adv"]],
    )
    return tags.set_index("alpha").sort_index()
