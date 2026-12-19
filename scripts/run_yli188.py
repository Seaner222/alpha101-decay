r"""Phase 2, task 2.7: run yli188's alphas on the cross-check's sample.

This script runs code from outside the project: 101Alpha_code_1.py of
github.com/yli188/WorldQuant_alpha101_code at commit 3bb9918, which has no license. Read the
file before running it. Download it into data/crosscheck/code/, from the address in
crosscheck.CODE_URL; then, once scripts/write_crosscheck_sample.py has written the sample,
run from the project root:
    Windows:  .venv\Scripts\python -I scripts\run_yli188.py
    macOS:    .venv/bin/python -I scripts/run_yli188.py
-I keeps Python from importing modules from the current folder or the script's.

Imports the file as a module, without putting its folder on Python's path, and computes the
18 alphas of crosscheck.COMPARED on each sample file: a new object of their class Alphas for
each alpha and file, built from the file's table in Wind's column names, with volume, returns
and vwap then set to the sample's own values exactly. An alpha that fails is recorded with its
error, and the run goes on. Saves one table per alpha in data/crosscheck/theirs/,
alpha_006.parquet and so on, and run.json: the file's SHA-256, the versions of Python,
pandas, numpy and scipy, and each alpha's failures and warnings. Sends no requests; takes a
minute or two.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from alpha101.crosscheck import (
    CODE_PATH,
    COMPARED,
    RUN_RECORD,
    SAMPLE_DIR,
    THEIRS_DIR,
    code_digest,
    load_their_code,
    read_sample,
    run_record,
    run_their_code,
    write_theirs,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--code", type=Path, default=CODE_PATH, help="their file")
    parser.add_argument("--sample", type=Path, default=SAMPLE_DIR, help="the sample's folder")
    parser.add_argument("--out", type=Path, default=THEIRS_DIR, help="where their values go")
    parser.add_argument("--alphas", type=int, nargs="+", default=list(COMPARED),
                        help="the alphas to run")
    args = parser.parse_args(argv)

    tables = read_sample(args.sample)
    try:
        module = load_their_code(args.code)
    except FileNotFoundError as error:
        print(error, file=sys.stderr)
        return 1
    print(f"{args.code.name}: SHA-256 {code_digest(args.code)}")
    print(f"running {len(args.alphas)} alphas on {len(tables)} files", flush=True)
    started = time.perf_counter()

    def progress(alpha: int, outcome: dict) -> None:
        failed = outcome["failed"]
        if failed:
            first = next(iter(failed.values()))
            status = f"failed on {len(failed)} of {len(tables)} files: {first}"
        else:
            status = "ran on every file"
        print(f"  alpha {alpha}: {status}", flush=True)

    values, outcomes = run_their_code(module, tables, args.alphas, progress)
    write_theirs(values, run_record(args.code, tables, outcomes), args.out)
    minutes = (time.perf_counter() - started) / 60
    print(f"saved {len(values)} tables and {RUN_RECORD} in {args.out} in {minutes:.1f} min")
    return 0


if __name__ == "__main__":
    sys.exit(main())
