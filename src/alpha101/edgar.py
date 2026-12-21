"""Phase 2, task 2.8: SEC's records of the companies that file with it.

SEC's EDGAR system keeps a record of every filer under a number, its CIK. Every night SEC
rebuilds submissions.zip: one JSON file per CIK with the filer's name, its former names,
the tickers it trades under today, its SIC industry code and its filings. This module
downloads that file with one request, sending the User-Agent that SEC asks scripts for
(config.get_sec_user_agent), and reads from it every filer with an industry code or a
ticker.
"""

from __future__ import annotations

import hashlib
import json
import re
import zipfile
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

from alpha101.config import EDGAR_DIR

SUBMISSIONS_URL = "https://www.sec.gov/Archives/edgar/daily-index/bulkdata/submissions.zip"
SUBMISSIONS_ZIP = EDGAR_DIR / "submissions.zip"
# A reply larger than this is refused unread: the file was about 1.5 GB in 2026.
MOST_BYTES = 4_000_000_000

# The periodic reports a listed company files: annual and quarterly reports, and the annual
# reports of foreign companies. Each also counts as an amendment, with /A.
REPORT_FORMS = frozenset(
    {"10-K", "10-K405", "10-KSB", "10-KT", "10-Q", "10-QSB", "10-QT", "20-F", "40-F"}
)
FILER_COLUMNS = [
    "cik", "name", "entity_type", "sic", "sic_description", "tickers", "exchanges",
    "first_filed", "last_filed", "last_report",
]
NAME_COLUMNS = ["cik", "name", "start", "end"]
_MAIN_MEMBER = re.compile(r"CIK(\d{10})\.json")
# The first bytes of a filer's JSON, enough to see that it has neither an industry code nor
# a ticker, as a person who files ownership forms has not; such a filer is skipped unread.
_HEAD_BYTES = 1024
_NO_SIC = re.compile(rb'"sic"\s*:\s*""')
_NO_TICKERS = re.compile(rb'"tickers"\s*:\s*\[\s*\]')


class DownloadError(RuntimeError):
    """Raised when SEC's reply cannot be saved as submissions.zip."""


def download_submissions(
    user_agent: str,
    path: Path = SUBMISSIONS_ZIP,
    session: requests.Session | None = None,
    most_bytes: int = MOST_BYTES,
    chunk: int = 1 << 20,
    progress: Callable[[int, int | None], None] | None = None,
) -> dict:
    """Save SEC's submissions.zip at path with one request, and return a record of it.

    The reply goes to a .part file beside path, hashed as it arrives, and becomes path only
    if SEC answered 200, the size matches the Content-Length SEC announced, and the file
    opens as a zip; otherwise the part file is deleted and DownloadError raised. A reply
    announced as larger than most_bytes is refused before its body is read, and one that
    grows past it is stopped. A saved copy is never replaced. The record (url, saved,
    last_modified, bytes, sha256) is also written beside the zip, as path with .json; it
    holds nothing of the User-Agent. progress, if given, is called after each block with
    the bytes so far and the bytes announced.
    """
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"{path} is already saved; delete it to download a new copy")
    session = session if session is not None else requests.Session()
    part = path.with_name(path.name + ".part")
    path.parent.mkdir(parents=True, exist_ok=True)
    headers = {"User-Agent": user_agent, "Accept-Encoding": "identity"}
    digest, size = hashlib.sha256(), 0
    try:
        with session.get(SUBMISSIONS_URL, headers=headers, stream=True, timeout=60) as reply:
            if reply.status_code != 200:
                hint = (
                    "; SEC refuses scripts it cannot identify, so check SEC_USER_AGENT"
                    if reply.status_code == 403
                    else ""
                )
                raise DownloadError(f"SEC answered {reply.status_code}{hint}")
            announced = reply.headers.get("Content-Length")
            expected = int(announced) if announced is not None else None
            if expected is not None and expected > most_bytes:
                raise DownloadError(
                    f"SEC announced {expected:,} bytes, more than the {most_bytes:,} allowed"
                )
            encoded = reply.headers.get("Content-Encoding", "identity") != "identity"
            last_modified = reply.headers.get("Last-Modified")
            with open(part, "wb") as out:
                for block in reply.iter_content(chunk):
                    out.write(block)
                    digest.update(block)
                    size += len(block)
                    if size > most_bytes:
                        raise DownloadError(f"the reply grew past the {most_bytes:,} bytes allowed")
                    if progress is not None:
                        progress(size, expected)
        if expected is not None and not encoded and size != expected:
            raise DownloadError(f"got {size:,} bytes of the {expected:,} announced")
        if not zipfile.is_zipfile(part):
            raise DownloadError("the reply is not a zip file")
        part.replace(path)
    finally:
        part.unlink(missing_ok=True)
    record = {
        "url": SUBMISSIONS_URL,
        "saved": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "last_modified": last_modified,
        "bytes": size,
        "sha256": digest.hexdigest(),
    }
    path.with_suffix(".json").write_bytes((json.dumps(record, indent=2) + "\n").encode("utf-8"))
    return record


def _sic(value) -> str:
    """An industry code as four digits, or "" when the filer has none."""
    text = str(value or "").strip()
    return text.zfill(4) if text.isdigit() else ""


def _day(text) -> pd.Timestamp:
    """The day of a date or a timestamp such as 2007-01-04T00:00:00.000Z; NaT if none."""
    return pd.Timestamp(str(text)[:10]) if text else pd.NaT


def filer_record(data: dict) -> tuple[dict, list[dict]] | None:
    """One filer's row and its names, from the JSON of its record.

    The row: its CIK, name, kind of entity, industry code as four digits, the code's
    description, its tickers and exchanges today (separated by spaces), and three days: its
    first filing, its last filing, and its last periodic report (REPORT_FORMS, or one of
    them amended). The first filing counts the older filings that SEC keeps in further
    files. The names: each former name with the days it was used, and the current name
    from the day the last former name ended. None for a filer with neither an industry
    code nor a ticker.
    """
    sic = _sic(data.get("sic"))
    tickers = [str(ticker) for ticker in data.get("tickers") or [] if ticker]
    if not sic and not tickers:
        return None
    cik = int(data["cik"])
    filings = data.get("filings") or {}
    recent = filings.get("recent") or {}
    dates = [day for day in recent.get("filingDate") or [] if day]
    forms = recent.get("form") or []
    older = filings.get("files") or []
    first = [day for day in dates + [part.get("filingFrom") for part in older] if day]
    last = [day for day in dates + [part.get("filingTo") for part in older] if day]
    reports = [
        day for day, form in zip(dates, forms) if str(form).removesuffix("/A") in REPORT_FORMS
    ]
    name = str(data.get("name") or "")
    row = {
        "cik": cik,
        "name": name,
        "entity_type": str(data.get("entityType") or ""),
        "sic": sic,
        "sic_description": str(data.get("sicDescription") or ""),
        "tickers": " ".join(tickers),
        "exchanges": " ".join(str(place) for place in data.get("exchanges") or [] if place),
        "first_filed": _day(min(first)) if first else pd.NaT,
        "last_filed": _day(max(last)) if last else pd.NaT,
        "last_report": _day(max(reports)) if reports else pd.NaT,
    }
    names = [
        {"cik": cik, "name": str(old.get("name") or ""), "start": _day(old.get("from")),
         "end": _day(old.get("to"))}
        for old in data.get("formerNames") or []
        if old.get("name")
    ]
    ends = [entry["end"] for entry in names if pd.notna(entry["end"])]
    names.append({"cik": cik, "name": name, "start": max(ends) if ends else pd.NaT, "end": pd.NaT})
    return row, names


def _skippable(head: bytes) -> bool:
    """Whether the start of a record shows neither an industry code nor a ticker."""
    return bool(_NO_SIC.search(head) and _NO_TICKERS.search(head))


def read_filers(path: Path = SUBMISSIONS_ZIP) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read every filer with an industry code or a ticker from submissions.zip.

    Returns two tables: the filers (FILER_COLUMNS, one row per CIK, sorted by CIK) and their
    names (NAME_COLUMNS, former and current). Only the main file of each CIK is read; the
    further files of older filings are not, since the main file gives their dates. A record
    whose first bytes show no industry code and no ticker is skipped without being parsed.
    """
    rows, names = [], []
    with zipfile.ZipFile(path) as archive:
        for info in archive.infolist():
            if not _MAIN_MEMBER.fullmatch(info.filename):
                continue
            with archive.open(info) as member:
                head = member.read(_HEAD_BYTES)
                if _skippable(head):
                    continue
                data = json.loads(head + member.read())
            found = filer_record(data)
            if found is not None:
                rows.append(found[0])
                names.extend(found[1])
    filers = pd.DataFrame(rows, columns=FILER_COLUMNS).sort_values("cik", ignore_index=True)
    for column in ("first_filed", "last_filed", "last_report"):
        filers[column] = pd.to_datetime(filers[column])
    table = pd.DataFrame(names, columns=NAME_COLUMNS)
    for column in ("start", "end"):
        table[column] = pd.to_datetime(table[column])
    return filers, table.sort_values(["cik", "start"], ignore_index=True, na_position="first")
