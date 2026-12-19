r"""Phase 2, task 2.7: write the cross-check's sample, which scripts/run_yli188.py reads.

Run from the project root, once scripts/build_prices.py has saved the tables and
scripts/build_universe.py the constant universe:
    Windows:  .venv\Scripts\python scripts\write_crosscheck_sample.py
    macOS:    .venv/bin/python scripts/write_crosscheck_sample.py

Draws 50 price files at random, with a fixed seed, from the constant universe's files that
have every price and volume from the tables' first day, 2 January 2008, to 31 December 2013,
and writes each one's stored adjusted prices over those days to data/crosscheck/sample/, one
CSV per file, in the column names that their code reads (crosscheck.wind_table). Sends no
requests.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from alpha101.config import PROCESSED_DIR
from alpha101.crosscheck import (
    SAMPLE_DIR,
    SAMPLE_SEED,
    SAMPLE_SIZE,
    choose_sample,
    complete_files,
    sample_inputs,
    write_sample,
)
from alpha101.inputs import load_inputs
from alpha101.universe import CONSTANT_UNIVERSE_CSV


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--processed", type=Path, default=PROCESSED_DIR,
                        help="the folder of the price tables and the constant universe")
    parser.add_argument("--out", type=Path, default=SAMPLE_DIR, help="the sample's folder")
    parser.add_argument("--size", type=int, default=SAMPLE_SIZE, help="how many files")
    parser.add_argument("--seed", type=int, default=SAMPLE_SEED, help="the draw's seed")
    args = parser.parse_args(argv)

    inputs = load_inputs(args.processed)
    constant = pd.read_csv(args.processed / CONSTANT_UNIVERSE_CSV.name, dtype=str)["file"]
    complete = complete_files(inputs, constant)
    files = choose_sample(complete, args.size, args.seed)
    sample = sample_inputs(inputs, files)
    paths = write_sample(sample, args.out)
    days = sample.close.index
    print(f"{len(constant)} constant files, {len(complete)} of them with every price and volume"
          f" from {days[0]:%Y-%m-%d} to {days[-1]:%Y-%m-%d}")
    print(f"wrote {len(paths)} of them, {len(days):,} days each, to {args.out}:")
    print("  " + " ".join(files))
    return 0


if __name__ == "__main__":
    sys.exit(main())
