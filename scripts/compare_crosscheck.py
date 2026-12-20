r"""Phase 2, task 2.7: set yli188's alphas against this project's, and write the report.

Run from the project root, once scripts/run_yli188.py has run their code on the sample:
    Windows:  .venv\Scripts\python scripts\compare_crosscheck.py
    macOS:    .venv/bin/python scripts/compare_crosscheck.py

Checks that the sample still holds the stored prices, computes each alpha of
crosscheck.COMPARED by this project's code at each stage of crosscheck.STAGES, compares each
stage with their values from 4 January 2010 to 31 December 2013, and writes
reports/crosscheck.md. Sends no requests, and runs no code from outside the project.
"""

from __future__ import annotations

import argparse
import sys
from datetime import date
from pathlib import Path

import pandas as pd

from alpha101.alphas import alpha_tree, read_alpha_tags
from alpha101.config import PAPER_TEXT, PROCESSED_DIR, REPORTS_DIR
from alpha101.crosscheck import (
    COMMIT,
    COMPARE_END,
    COMPARE_START,
    COMPARED,
    REPOSITORY,
    SAMPLE_DIR,
    SAMPLE_SEED,
    STAGES,
    THEIR_CHANGES,
    THEIRS_DIR,
    adv_windows,
    agreement,
    checked_note,
    complete_files,
    covered_operators,
    our_stages,
    read_sample,
    read_theirs,
    rounded_windows,
    sample_inputs,
    sample_problems,
)
from alpha101.formulas import calls, parse, read_formulas
from alpha101.inputs import load_inputs
from alpha101.universe import CONSTANT_UNIVERSE_CSV

REPORT = REPORTS_DIR / "crosscheck.md"
# What the mismatches are, by alpha, written after the owner's run of 21 December 2026: the
# mismatch counts by stage that each note explains, and the note. A rerun that gives other
# counts prints a line that the note needs another look instead of the note.
NOTES: dict[int, tuple[tuple[int, int, int, int], str]] = {
    6: ((2, 2, 2, 0),
        "the two points are J on 10 and 20 December 2012, where the 10-day correlation is"
        " near 0. Worked out exactly from the window's ten days, it differs from this"
        " project's value by at most 2.4 × 10^-13, the rounding to 12 decimal places, and"
        " from theirs by 3 to 4 × 10^-12: rounding that pandas' running sums carried over"
        " from earlier windows, when J traded more than ten times as many shares. With the"
        " history cut to start on 1 November 2012, pandas is off by less than 2 × 10^-15."),
    21: ((34162, 34955, 0, 0),
         "reading the volume and adv20 in shares rather than dollars puts 793 points on the"
         " other side of the third condition. Their code turns that condition around, so"
         " those points go from agreeing to disagreeing; their changes then account for every"
         " mismatch."),
    23: ((50300, 50300, 50300, 50300),
         "their code sets the alpha's values with pandas' `.at`, giving it many days at once,"
         " which pandas 3 refuses: `.at` takes one row and one column. The formula uses only"
         " sum and delta, which the other alphas check."),
    53: ((1351, 1351, 0, 0),
         "the points are the 676 days on which a file closed at its low, which makes the"
         " denominator 0, and the days 9 trading days after one, through the 9-day delta."
         " This project's alpha has no value on them; theirs, dividing by 0.0001, has a"
         " median size of 3,841 on them, against 1.47 elsewhere."),
    54: ((3, 3, 0, 0),
         "the points are DVA, F and VMRK on 1 August 2012, where the stored open, high, low"
         " and close are one price, which makes the denominator 0. With ordinary volume that"
         " day (F traded 66 million shares), such a bar cannot be a day's real trading: it is"
         " a fault in the vendor's prices, which 15 of the 472 files priced that day share."),
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--processed", type=Path, default=PROCESSED_DIR,
                        help="the folder of the price tables")
    parser.add_argument("--paper", type=Path, default=PAPER_TEXT, help="the paper's text")
    parser.add_argument("--sample", type=Path, default=SAMPLE_DIR, help="the sample's folder")
    parser.add_argument("--theirs", type=Path, default=THEIRS_DIR, help="their values' folder")
    parser.add_argument("--report", type=Path, default=REPORT, help="where to write the report")
    args = parser.parse_args(argv)

    tags = read_alpha_tags()
    formulas = read_formulas(args.paper)
    written = {alpha: alpha_tree(alpha, formulas[alpha], tags) for alpha in COMPARED}
    plain = {alpha: parse(formulas[alpha]) for alpha in COMPARED}
    tables = read_sample(args.sample)
    inputs = load_inputs(args.processed)
    constant = pd.read_csv(args.processed / CONSTANT_UNIVERSE_CSV.name, dtype=str)["file"]
    complete = len(complete_files(inputs, constant))
    sample = sample_inputs(inputs, sorted(tables))
    problems = sample_problems(tables, sample)
    if problems:
        print("the sample no longer matches the stored prices: run"
              " scripts/write_crosscheck_sample.py and scripts/run_yli188.py again", file=sys.stderr)
        for problem in problems[:10]:
            print(f"  {problem}", file=sys.stderr)
        return 1
    theirs, record = read_theirs(args.theirs)

    results = {}
    for alpha in COMPARED:
        if alpha not in theirs:
            continue
        stages = our_stages(alpha, written[alpha], plain[alpha], sample)
        results[alpha] = {stage: agreement(values, theirs[alpha]) for stage, values in stages.items()}
        counts = "  ".join(f"{results[alpha][stage].mismatches:6,d}" for stage in STAGES)
        print(f"alpha {alpha:3d}: {counts}", flush=True)
    report = write_report(record, sample, complete, results, written, plain)
    args.report.write_bytes(report.encode("utf-8"))
    print(f"wrote {args.report}")
    return 0


def conventions(written: tuple, plain: tuple) -> list[str]:
    """Which of their conventions bear on an alpha, in the report's words."""
    found = []
    if "ts_rank" in calls(plain):
        found.append("ts_rank from 1 to d")
    if rounded_windows(plain):
        found.append("windows rounded")
    if adv_windows(plain):
        found.append("adv in shares")
    if written != plain:
        found.append("volume in shares")
    return found


def power_of_ten(x: float) -> str:
    """x in the report's words, such as 1.6 × 10^-15, and 0 as 0."""
    if x == 0:
        return "0"
    mantissa, exponent = f"{x:.1e}".split("e")
    return f"{mantissa} × 10^{int(exponent)}"


def operator_list(names: list[str], last: str = "and") -> str:
    """Operators' names in a sentence, with the paper's two-series min and max named so."""
    words = [name for name in names if name not in ("min", "max")]
    pair = [name for name in ("min", "max") if name in names]
    if pair:
        words.append(f"{' and '.join(pair)} of two series")
    if len(words) < 2:
        return "".join(words)
    return f"{', '.join(words[:-1])} {last} {words[-1]}"


def long_date(day) -> str:
    day = pd.Timestamp(day)
    return f"{day.day} {day:%B %Y}"


def write_report(record: dict, sample, complete: int, results: dict, written: dict,
                 plain: dict) -> str:
    """reports/crosscheck.md: what was compared, and what each stage of the comparison
    explains. complete is how many files the sample was drawn from."""
    files = list(sample.close.columns)
    days = sample.close.index
    compared = days[(days >= pd.Timestamp(COMPARE_START)) & (days <= pd.Timestamp(COMPARE_END))]
    points = len(compared) * len(files)
    outcomes = {int(alpha): outcome for alpha, outcome in record["alphas"].items()}
    failed = {alpha: outcome["failed"] for alpha, outcome in outcomes.items()
              if len(outcome["failed"]) == len(files)}
    partly = {alpha: outcome["failed"] for alpha, outcome in outcomes.items()
              if 0 < len(outcome["failed"]) < len(files)}
    last = STAGES[-1]
    agree = [alpha for alpha in results if alpha not in failed
             and results[alpha][last].mismatches == 0]
    left = [alpha for alpha in results if alpha not in failed
            and results[alpha][last].mismatches > 0]
    exact = [alpha for alpha in agree if results[alpha][last].largest == 0]
    computed = [alpha for alpha in results if alpha not in failed]
    used, unused = covered_operators(plain[alpha] for alpha in computed)
    short = record["commit"][:7]
    lines = [
        f"# The cross-check against yli188's code, {long_date(date.today())}",
        "",
        "Task 2.7 sets this project's alphas against a public implementation of the paper:"
        f" `{record['code']}` of [yli188/WorldQuant_alpha101_code]({REPOSITORY}), at its one"
        f" commit, `{short}` of 7 March 2019, whose SHA-256 is `{record['sha256']}`. The"
        " repository has no license, so this one neither holds nor runs its code: the"
        " project's owner downloaded the file and, on"
        f" {long_date(record['ran'][:10])}, ran it with `scripts/run_yli188.py`, on Python"
        f" {record['python']}, pandas {record['pandas']}, numpy {record['numpy']} and scipy"
        f" {record['scipy']}."
        " `scripts/compare_crosscheck.py` then computed the same alphas with this project's"
        " code and wrote this report.",
        "",
        "## What was compared",
        "",
        f"- The sample: {len(files)} price files drawn at random (seed {SAMPLE_SEED}) from the"
        f" {complete} files of the constant universe with every price and volume from"
        f" {long_date(days[0])} to {long_date(days[-1])}, the stored adjusted prices, so both"
        f" codes saw the same numbers: {', '.join(files)}.",
        f"- The days: {len(compared):,} trading days, {long_date(compared[0])} to"
        f" {long_date(compared[-1])}, the paper's own sample, so {points:,} points (a day and"
        " a file) for each alpha. The two years before give every window its history.",
        f"- The alphas: the {len(COMPARED)} of the 82 computed that use no rank, scale or"
        " indneutralize, which their code computes one stock at a time:"
        f" {', '.join(map(str, COMPARED))}. Their code ranks and scales each stock's values"
        " against that stock's whole history, later days included, where the paper ranks"
        " and scales across the stocks of one day, so the 64 alphas that rank or scale"
        " cannot agree and were not compared.",
        f"- The operators: together, the {len(computed)} alphas their code computed use"
        f" {operator_list(used)}. None uses {operator_list(unused, 'or')}, so this check"
        " leaves those untested, as it does rank, scale and indneutralize.",
        "",
        "## Result",
        "",
    ]
    summary = (f"After the last stage, {len(agree)} of the {len(results)} alphas agree with"
               f" theirs on every point, {len(exact)} of them exactly")
    if failed:
        summary += (f"; their code could not compute Alpha"
                    f" {', '.join(map(str, sorted(failed)))}")
    if left:
        summary += f"; Alpha {', '.join(map(str, left))} still differ, as the notes explain"
    lines += [summary + ".", ""]
    lines += [
        "Each column counts the points at which the two codes disagree: one has a value and"
        " the other none, or both have one and they differ by more than 10^-12 plus 10^-9"
        " times the larger. Each stage keeps the changes of the stages before it. The last"
        " column gives the largest difference left after the last stage, over the larger of"
        " the two values; 0 means that on every point the two codes give exactly the same"
        " number.",
        "",
        "| Alpha | Their conventions that bear on it | "
        + " | ".join(stage.capitalize() for stage in STAGES) + " | Largest difference left |",
        "|---:|---|" + "---:|" * (len(STAGES) + 1),
    ]
    for alpha in sorted(results):
        uses = ", ".join(conventions(written[alpha], plain[alpha])) or "none"
        if alpha in failed:
            counts = ["their code failed"] * len(STAGES) + ["-"]
        else:
            counts = [f"{results[alpha][stage].mismatches:,}" for stage in STAGES]
            counts.append(power_of_ten(results[alpha][last].largest))
        lines.append(f"| {alpha} | {uses} | " + " | ".join(counts) + " |")
    lines += [
        "",
        "## The stages",
        "",
        "- **As written**: this project's alphas, as `build_alphas.py` computes them, but on"
        " the stored prices and with every file in the universe.",
        "- **Conventions**: this project's code with their reading of the notation. ts_rank"
        " gives the rank of today's value from 1 to d, where this project's runs from 0 to 1;"
        " a window of a non-integer number of days is rounded to the nearest day, where this"
        " project takes the whole days in it; adv{d} is the mean of the shares traded, where"
        " the paper defines it in dollars; and Alphas 7 and 21 set the volume against it in"
        " shares. To read ts_rank their way, this project's rank, which runs from 0 to 1 in"
        " steps of 1/(d - 1), is multiplied by d - 1 and has 1 added. Unless d - 1 is a power"
        " of 2, that can leave a whole number off in its last binary digits, so the alphas"
        " that use ts_rank can differ from theirs in the last digits even after the last"
        " stage.",
        "- **Their changes**: what their code does that the formula does not:",
    ]
    for alpha, change in THEIR_CHANGES.items():
        lines.append(f"    - Alpha {alpha}: {change}.")
    lines += [
        "- **Running sums**: pandas' rolling sum, standard deviation, covariance and"
        " correlation, which their code calls, in place of this project's, which add up each"
        " window from its own days. Running sums carry rounding from one window into the"
        " next.",
    ]
    if failed or partly:
        lines += ["", "## What their code could not compute", ""]
        for alpha, errors in sorted({**failed, **partly}.items()):
            first = next(iter(errors.values()))
            where = "every file" if alpha in failed else f"{len(errors)} of {len(files)} files"
            lines.append(f"- Alpha {alpha} failed on {where}: `{first}`.")
    warned = {alpha: outcome["warnings"] for alpha, outcome in outcomes.items()
              if outcome["warnings"]}
    if warned:
        lines += ["", "## Warnings their code raised", ""]
        for alpha, texts in sorted(warned.items()):
            lines.append(f"- Alpha {alpha}: " + "; ".join(f"`{text}`" for text in texts) + ".")
    notes = {alpha: note for alpha, note in NOTES.items() if alpha in results}
    if notes:
        lines += ["", "## Notes", ""]
        for alpha, note in sorted(notes.items()):
            counts = [results[alpha][stage].mismatches for stage in STAGES]
            lines.append(f"- Alpha {alpha}: {checked_note(note, counts)}")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    sys.exit(main())
