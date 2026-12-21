r"""Phase 2, task 2.8: download SEC's submissions.zip, the records of every filer.

Run from the project root once .env holds SEC_USER_AGENT, a name and an email (SEC refuses
scripts that do not name themselves; see .env.example):
    Windows:  .venv\Scripts\python scripts\download_edgar.py --go
    macOS:    .venv/bin/python scripts/download_edgar.py --go

Sends one request, to SEC, and only with --go; without it, it prints what it would do.
Saves data/raw/edgar/submissions.zip (about 1.5 GB in 2026) and, beside it,
submissions.json with the day it was saved, its size and its SHA-256. A saved copy is never
replaced: delete both files to download a new one.
"""

from __future__ import annotations

import argparse
import sys
import time

from alpha101.config import MissingUserAgentError, get_sec_user_agent
from alpha101.edgar import (
    MOST_BYTES,
    SUBMISSIONS_URL,
    SUBMISSIONS_ZIP,
    DownloadError,
    download_submissions,
)

STEP = 100_000_000  # print progress every 100 MB


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--go", action="store_true",
                        help="send the request; without it, only print the plan")
    args = parser.parse_args(argv)

    try:
        agent = get_sec_user_agent()
    except MissingUserAgentError as error:
        print(error, file=sys.stderr)
        return 1
    print(f"from  {SUBMISSIONS_URL}")
    print(f"to    {SUBMISSIONS_ZIP}")
    print(f"User-Agent: set in SEC_USER_AGENT ({len(agent.split())} words)")
    if SUBMISSIONS_ZIP.exists():
        print("already saved: delete it and its .json to download a new copy", file=sys.stderr)
        return 1
    if not args.go:
        print("nothing sent: add --go to download")
        return 0

    started = time.perf_counter()
    shown = [0]

    def progress(size: int, expected: int | None) -> None:
        if size - shown[0] >= STEP:
            shown[0] = size
            whole = f" of {expected / 1e6:,.0f} MB" if expected else ""
            print(f"  {size / 1e6:,.0f} MB{whole}, {time.perf_counter() - started:.0f} s", flush=True)

    try:
        record = download_submissions(
            agent, SUBMISSIONS_ZIP, most_bytes=MOST_BYTES, progress=progress
        )
    except DownloadError as error:
        print(f"not saved: {error}", file=sys.stderr)
        return 1
    print(f"saved {record['bytes']:,} bytes in {time.perf_counter() - started:.0f} s;"
          f" SEC's copy of {record['last_modified']}; SHA-256 {record['sha256']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
