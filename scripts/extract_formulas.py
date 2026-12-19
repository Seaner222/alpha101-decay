r"""Phase 2, task 2.6: make the text of the paper that the formulas are read from.

Run from the project root, with your copy of the paper (arXiv 1601.00991) saved as
data/paper/1601.00991.pdf:
    Windows:  .venv\Scripts\python scripts\extract_formulas.py
    macOS:    .venv/bin/python scripts/extract_formulas.py

It runs pdftotext -raw -enc UTF-8 on the PDF, saves the text as data/paper/1601.00991.txt,
and checks that the 101 formulas read from it match their fingerprints in
reference/formula_hashes.csv. data/ stays local, so the formulas never reach git: WorldQuant
keeps the copyright in them. pdftotext comes with Git for Windows, in its mingw64\bin folder,
and on macOS with Poppler (brew install poppler). The fingerprints were made with the
pdftotext 4.00 that comes with Git for Windows; if another version's text does not match,
the check names the formulas that differ. Sends no requests.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

from alpha101.config import PAPER_PDF, PAPER_TEXT
from alpha101.formulas import FormulaError, read_formulas


def find_pdftotext() -> str | None:
    """pdftotext on the PATH, or else the one that comes with Git for Windows."""
    found = shutil.which("pdftotext")
    if found:
        return found
    for root in (os.environ.get("ProgramFiles"), os.environ.get("ProgramW6432")):
        if root:
            candidate = Path(root) / "Git" / "mingw64" / "bin" / "pdftotext.exe"
            if candidate.is_file():
                return str(candidate)
    return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--pdf", type=Path, default=PAPER_PDF, help="the paper's PDF")
    parser.add_argument("--text", type=Path, default=PAPER_TEXT, help="where to save its text")
    parser.add_argument("--pdftotext", help="the pdftotext program, if it is not on the PATH")
    args = parser.parse_args(argv)

    if not args.pdf.is_file():
        print(f"no paper at {args.pdf}: save the PDF of arXiv 1601.00991 there", file=sys.stderr)
        return 1
    program = args.pdftotext or find_pdftotext()
    if program is None:
        print(
            "no pdftotext: it comes with Git for Windows and, on macOS, with Poppler"
            " (brew install poppler); or give its path with --pdftotext",
            file=sys.stderr,
        )
        return 1
    args.text.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([program, "-raw", "-enc", "UTF-8", str(args.pdf), str(args.text)], check=True)
    try:
        formulas = read_formulas(args.text)
    except FormulaError as error:
        print(error, file=sys.stderr)
        return 1
    print(f"saved {args.text}: all {len(formulas)} formulas match their fingerprints")
    return 0


if __name__ == "__main__":
    sys.exit(main())
