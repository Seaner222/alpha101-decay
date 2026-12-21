r"""Phase 2, task 2.6: compute the alphas, one trading day at a time.

Run from the project root, once scripts/build_prices.py has saved the tables and
scripts/extract_formulas.py the text of the paper:
    Windows:  .venv\Scripts\python scripts\build_alphas.py
    macOS:    .venv/bin/python scripts/build_alphas.py

Reads each formula from the paper's text and checks it against its fingerprint and its tags,
then computes its alpha on every study day from the inputs as they stood after that day's
close (alphas.compute_alphas). It saves one table per alpha in data/processed/alphas/,
alpha_001.parquet and so on, with the study days as rows and the price files as columns and
values only on the days a file's company was in the index, and writes reports/alphas.md.
Alpha 56 is skipped (reference/alpha_tags.csv). The 18 alphas that use IndClass take their
groups from data/processed/industry.csv, which scripts/build_industry.py saves; without it,
they wait. A full run takes about 45 minutes. Sends no requests.
"""

from __future__ import annotations

import argparse
import sys
import time
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from alpha101.alphas import (
    alpha_tree,
    computable,
    compute_alphas,
    cut_rows,
    evaluate,
    read_alpha_tags,
)
from alpha101.config import PAPER_TEXT, PROCESSED_DIR, REPORTS_DIR, STUDY_END, STUDY_START
from alpha101.formulas import lookback, read_formulas
from alpha101.industry import read_groups
from alpha101.inputs import Inputs, load_inputs

REPORT = REPORTS_DIR / "alphas.md"
# The days on which each alpha is also computed from the stored prices, to see what the
# prices as they stood change: the first trading day of every other year, and the last day.
SAMPLE_YEARS = range(2010, 2027, 2)
# Why an alpha has a value on fewer than 97% of member-days, where the reason is known.
LOW_COVERAGE = {
    84: "it raises a ts_rank, which is 0 when today's value is the lowest in its window, to"
    " a power that is negative when the close has fallen, and 0 to a negative power is"
    " missing",
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--processed", type=Path, default=PROCESSED_DIR,
                        help="the folder of the price tables; the alphas go in its alphas/")
    parser.add_argument("--paper", type=Path, default=PAPER_TEXT, help="the paper's text")
    parser.add_argument("--alphas", type=int, nargs="+", help="only these alphas")
    parser.add_argument("--report", type=Path, help="where to write the report: by default"
                        " reports/alphas.md, or nowhere with --alphas")
    parser.add_argument("--batch", type=int, default=21,
                        help="alphas computed together, which share each day's inputs")
    parser.add_argument("--industry", type=Path, help="the industry labels: by default"
                        " industry.csv in the folder of the price tables")
    args = parser.parse_args(argv)

    started = time.perf_counter()
    tags = read_alpha_tags()
    formulas = read_formulas(args.paper)
    trees = {alpha: alpha_tree(alpha, text, tags) for alpha, text in formulas.items()}
    industry = args.industry or args.processed / "industry.csv"
    groups = read_groups(industry) if industry.is_file() else None
    ready = computable(tags, groups)
    wanted = ready if args.alphas is None else args.alphas
    unknown = sorted(set(wanted) - set(ready))
    if unknown:
        print(f"cannot compute {unknown}: skipped, or waiting for {industry}"
              " (scripts/build_industry.py)", file=sys.stderr)
        return 1
    inputs = load_inputs(args.processed)
    index = inputs.close.index
    days = index[(index >= pd.Timestamp(STUDY_START)) & (index <= pd.Timestamp(STUDY_END))]
    member = inputs.universe.loc[days].to_numpy()
    folder = args.processed / "alphas"
    folder.mkdir(parents=True, exist_ok=True)
    print(f"{len(wanted)} alphas on {len(days):,} days, {days[0]:%Y-%m-%d} to {days[-1]:%Y-%m-%d}",
          flush=True)

    order = sorted(wanted, key=lambda alpha: (lookback(trees[alpha]), alpha))
    batches = [order[k : k + args.batch] for k in range(0, len(order), args.batch)]
    coverage, tables = {}, {}
    samples = sample_days(days)
    for number, batch in enumerate(batches, 1):
        label = f"batch {number} of {len(batches)}"
        clock = time.perf_counter()

        def progress(done: int, total: int) -> None:
            if done % 500 == 0 or done == total:
                minutes = (time.perf_counter() - clock) / 60
                print(f"  {label}: {done:,} of {total:,} days, {minutes:.1f} min", flush=True)

        print(f"{label}: alphas {', '.join(map(str, batch))}", flush=True)
        built = compute_alphas({alpha: trees[alpha] for alpha in batch}, inputs, days,
                               groups=groups, progress=progress)
        for alpha, table in built.items():
            values = table.notna().to_numpy()
            if (values & ~member).any():
                raise RuntimeError(f"alpha {alpha} has values outside the universe")
            table.to_parquet(folder / f"alpha_{alpha:03}.parquet")
            coverage[alpha] = (values & member).sum() / member.sum()
            tables[alpha] = table.loc[samples]
    minutes = (time.perf_counter() - started) / 60
    print(f"saved {len(wanted)} tables in {folder} in {minutes:.0f} min", flush=True)
    path = args.report or (REPORT if args.alphas is None else None)
    if path is None:
        return 0
    stored = {alpha: stored_agreement(trees[alpha], inputs, tables[alpha], groups)
              for alpha in wanted}
    report = write_report(tags, trees, wanted, coverage, stored, len(samples), days, member,
                          minutes, groups)
    path.write_bytes(report.encode("utf-8"))
    print(f"wrote {path}")
    return 0


def sample_days(days: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """The first study day of every other year from 2010, and the last."""
    first = [days[days.searchsorted(pd.Timestamp(f"{year}-01-01"))] for year in SAMPLE_YEARS]
    return pd.DatetimeIndex(sorted({*first, days[-1]}))


def stored_agreement(tree: tuple, inputs: Inputs, point_in_time: pd.DataFrame,
                     groups: dict[str, pd.Series] | None = None) -> float:
    """The lowest rank correlation, over the sample days, between the alpha as built and the
    alpha computed from the stored prices, which are adjusted for later dividends and splits."""
    reach = lookback(tree) + 1
    lowest = 1.0
    for day, built in point_in_time.iterrows():
        end = inputs.close.index.get_loc(day) + 1
        stored = evaluate(tree, cut_rows(inputs, slice(max(0, end - reach), end)),
                          groups).iloc[-1]
        both = built.notna() & stored.notna()
        if both.sum() >= 3:
            with np.errstate(invalid="ignore", divide="ignore"):
                rho = np.corrcoef(built[both].rank(), stored[both].rank())[0, 1]
            lowest = min(lowest, rho) if np.isfinite(rho) else lowest
    return lowest


def long_date(day) -> str:
    return f"{day.day} {day:%B %Y}"


def write_report(tags, trees, built, coverage, stored, samples, days, member, minutes,
                 groups=None) -> str:
    """reports/alphas.md: what was built, and each alpha's coverage."""
    indclass = [alpha for alpha, row in tags.iterrows() if row["indclass"]]
    waiting = [] if groups else indclass
    skipped = [alpha for alpha, row in tags.iterrows() if row["status"] == "skip"]
    per_day = member.sum(axis=1)
    changed = [alpha for alpha in built if stored[alpha] < 0.9999]
    far = [alpha for alpha in built if stored[alpha] < 0.9]
    low = {alpha: share for alpha, share in coverage.items() if share < 0.97}
    lines = [
        f"# The alphas, built on {long_date(date.today())}",
        "",
        f"`scripts/build_alphas.py` computed {len(built)} of the paper's 101 alphas on each of"
        f" the {len(days):,} study days, {long_date(days[0])} to {long_date(days[-1])}, and"
        " saved one table per alpha in `data/processed/alphas/`, with the study days as rows"
        f" and the price files as columns. It took {minutes:.0f} minutes. A day has"
        f" {per_day.min()} to {per_day.max()} members, and an alpha has a value only on a"
        " member's days.",
        "",
        f"Not computed: Alpha {', '.join(map(str, skipped))}, which uses the market cap (see"
        " `reference/alpha_tags.csv`)"
        + (f", and the {len(waiting)} alphas that neutralize against IndClass, which wait for"
           f" the industry groups of `scripts/build_industry.py`: {', '.join(map(str, waiting))}"
           if waiting else "") + ".",
        "",
        "## How each value is computed",
        "",
        "- The formulas come from the paper's text in `data/paper/`, which git ignores, since"
        " WorldQuant keeps the copyright in them. Each matched its fingerprint in"
        " `reference/formula_hashes.csv` and its tags in `reference/alpha_tags.csv` before it"
        " was used.",
        "- Each day's value comes from `Inputs.as_of(day)`: the trading days up to that day,"
        " with prices and volume adjusted for the dividends and splits up to it and none after."
        " So no value sees a later day, and the alphas trade at the next open.",
        f"- The prices as they stood matter. Computed from the stored prices instead, which are"
        f" adjusted for later dividends and splits, {len(changed)} of the {len(built)} alphas"
        f" change on at least one of {samples} sample days (a rank correlation"
        f" below 0.9999 with the values built), and {len(far)} fall below 0.9.",
        "- Every sum over a window comes from that window's own days, so a day's value is the"
        " same whatever history precedes it. A correlation over a window in which either series"
        " is flat is 0, and correlations are rounded to 12 decimal places, so that correlations"
        " equal in exact arithmetic tie (`operators.py`).",
        "- Alphas 7 and 21 set volume against adv20, which the paper defines in dollars; they"
        " are computed with the dollar volume there: set against shares, adv20 is larger on"
        " almost every day, so the comparison would almost always come out the same way.",
        "- A value that is not a finite number, such as a division by zero, is missing.",
        *([f"- The {len(indclass)} alphas that neutralize against IndClass take each file's"
           " group from its SIC code at SEC (`reports/industry.md`): the code's first 2 digits"
           " for the sector, 3 for the industry and 4 for the subindustry. A file without a"
           " code has no value in them."] if groups else []),
        "",
        "## Coverage",
        "",
        "The share of study member-days on which each alpha has a value, how many trading days"
        " before today its formula reads, and the lowest rank correlation over the sample days"
        " with the alpha computed from the stored prices.",
        "",
        "| Alpha | Status | Days read before today | Member-days with a value"
        " | Against stored prices |",
        "|---:|---|---:|---:|---:|",
    ]
    for alpha in sorted(built):
        lines.append(
            f"| {alpha} | {tags.loc[alpha, 'status']} | {lookback(trees[alpha])} |"
            f" {100 * coverage[alpha]:.2f}% | {stored[alpha]:.4f} |"
        )
    lines += ["", "Below 97% of member-days: " + (
        ", ".join(f"Alpha {a} ({100 * s:.1f}%)" for a, s in sorted(low.items()))
        if low else "none") + "."]
    for alpha in sorted(low):
        if alpha in LOW_COVERAGE:
            lines += ["", f"Alpha {alpha}: {LOW_COVERAGE[alpha]}."]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    sys.exit(main())
