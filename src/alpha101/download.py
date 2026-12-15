"""Phase 1, task 1.4: ask Tiingo for every label's prices within the free plan's limits.

The free plan allows 50 requests an hour, 1,000 a day and, reportedly, 500 different
tickers a month. Every request goes in a ledger, data/raw/tiingo/requests.csv, which is
read again before each request, so neither a long run nor a rerun can overspend. Each
label's prices are saved once, to data/raw/tiingo/prices/; a rerun skips saved labels,
labels Tiingo did not know (HTTP 404) and labels it had no prices for.

The hour and the day are counted back from each request. The month is the calendar month
in UTC. Tiingo does not say which clock its month follows, so a run on the first of a
month is safest after 05:00 UTC, which is midnight in New York.
"""

from __future__ import annotations

import csv
import time
from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import pandas as pd
import requests

from alpha101 import data

LEDGER_CSV = data.TIINGO_DIR / "requests.csv"
LEDGER_COLUMNS = ["time", "label", "request", "status", "rows", "bytes", "note"]
_TIME_FORMAT = "%Y-%m-%dT%H:%M:%SZ"
PAUSE = 75.0  # seconds between requests: 48 an hour, under the limit of 50
ERRORS_IN_A_ROW = 3  # stop after this many failed requests in a row
OUTCOMES = (
    "sent", "saved", "empty", "not found", "error", "no reply", "refused", "not prices", "held"
)
# Tiingo answers [] for some labels in its list that it holds no prices for.
EMPTY_NOTE = "no prices: Tiingo answered []"


@dataclass(frozen=True)
class Limits:
    """The free plan's limits."""

    per_hour: int = 50
    per_day: int = 1000
    tickers_per_month: int = 500


class Room(NamedTuple):
    """What the ledger leaves of the limits at one moment."""

    hour: int  # requests left in the hour before now
    day: int  # requests left in the day before now
    tickers: int  # new tickers left this month
    this_month: frozenset  # labels asked for this month: asking again costs no new ticker


def now_utc() -> pd.Timestamp:
    return pd.Timestamp.now(tz="UTC").floor("s")


def read_ledger(path: Path | None = None) -> pd.DataFrame:
    """The ledger of requests, oldest first: time in UTC, status as an integer (0 when no
    reply came), and the rest as text. Empty if nothing has been logged yet."""
    path = LEDGER_CSV if path is None else Path(path)
    if not path.exists():
        table = pd.DataFrame({column: pd.Series(dtype=str) for column in LEDGER_COLUMNS})
    else:
        table = pd.read_csv(path, dtype=str, keep_default_na=False)
        if list(table.columns) != LEDGER_COLUMNS:
            raise ValueError(f"{path.name} has unexpected columns: {list(table.columns)}")
    table["time"] = pd.to_datetime(table["time"], format=_TIME_FORMAT, utc=True)
    table["status"] = table["status"].astype("int64")
    return table.sort_values("time", kind="stable", ignore_index=True)


def log_request(entry: dict, path: Path | None = None) -> None:
    """Append one request to the ledger, writing the header first if the ledger is new.
    entry maps LEDGER_COLUMNS to values; time is a timestamp in UTC."""
    path = LEDGER_CSV if path is None else Path(path)
    row = {**entry, "time": pd.Timestamp(entry["time"]).tz_convert("UTC").strftime(_TIME_FORMAT)}
    new = not path.exists()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        if new:
            writer.writerow(LEDGER_COLUMNS)
        writer.writerow([row.get(column, "") for column in LEDGER_COLUMNS])


def room(ledger: pd.DataFrame, now: pd.Timestamp, limits: Limits = Limits()) -> Room:
    """How much of each limit the ledger leaves at the moment now (a UTC timestamp)."""
    times = ledger["time"]
    month_start = pd.Timestamp(year=now.year, month=now.month, day=1, tz="UTC")
    this_month = frozenset(ledger.loc[times >= month_start, "label"])
    return Room(
        hour=limits.per_hour - int((times > now - pd.Timedelta(hours=1)).sum()),
        day=limits.per_day - int((times > now - pd.Timedelta(days=1)).sum()),
        tickers=limits.tickers_per_month - len(this_month),
        this_month=this_month,
    )


def to_ask(labels: Iterable[str], ledger: pd.DataFrame) -> list[str]:
    """The labels still to ask for, in order and without repeats: those whose prices are
    not saved, that Tiingo has not answered with HTTP 404 (it does not know them), and that
    it has not answered with no prices at all."""
    prices = ledger[ledger["request"] == "prices"]
    unknown = set(prices.loc[prices["status"] == 404, "label"])
    unknown |= set(prices.loc[(prices["status"] == 200) & (prices["rows"] == "0"), "label"])
    return [
        label
        for label in dict.fromkeys(labels)
        if label not in unknown and not data.tiingo_prices_path(label).exists()
    ]


def _price_rows(text: str) -> int:
    return max(sum(1 for line in text.splitlines() if line.strip()) - 1, 0)


def download_prices(
    labels: Iterable[str],
    key: str,
    *,
    session=None,
    limits: Limits = Limits(),
    pause: float = PAUSE,
    most: int | None = None,
    ledger_path: Path | None = None,
    clock: Callable[[], pd.Timestamp] = now_utc,
    sleep: Callable[[float], None] = time.sleep,
    say: Callable[[str], None] = print,
) -> dict:
    """Ask Tiingo for each label's prices, in the order given, until done or out of room.

    Skips the labels to_ask leaves out. Before each request it reads the ledger: it waits
    for room when the last hour is full, stops when the last day's requests are used, and
    holds back labels new this month once the month's tickers are used. It leaves `pause`
    seconds between requests, counting from the ledger's last one, and sends at most
    `most`. It stops at the first refusal (a bad key or a limit, logged with its status),
    at a reply that is not prices (which may be a message about a limit), and after
    ERRORS_IN_A_ROW failed requests in a row. A reply of [] is logged as no prices, and the
    run goes on. Each request is logged before its prices
    are saved. Returns a count for each of OUTCOMES, and "stopped": why the run ended
    early, or "" if it did not.
    """
    path = LEDGER_CSV if ledger_path is None else Path(ledger_path)
    ledger = read_ledger(path)
    todo = to_ask(labels, ledger)
    outcome: Counter = Counter()
    stopped = ""
    errors = 0

    def log(when, label, status, rows="", size="", note=""):
        log_request(
            {"time": when, "label": label, "request": "prices", "status": status,
             "rows": rows, "bytes": size, "note": note},
            path,
        )
        return read_ledger(path)

    for number, label in enumerate(todo, start=1):
        if most is not None and outcome["sent"] >= most:
            stopped = f"sent {most} request{'' if most == 1 else 's'}, the most allowed this run"
            break
        now = clock()
        left = room(ledger, now, limits)
        if left.day <= 0:
            stopped = "the day's requests are used: rerun tomorrow"
            break
        if label not in left.this_month and left.tickers <= 0:
            outcome["held"] += 1  # a new ticker: it waits for next month
            continue
        if left.hour <= 0:
            recent = ledger.loc[ledger["time"] > now - pd.Timedelta(hours=1), "time"]
            wake = recent.min() + pd.Timedelta(hours=1, seconds=1)
            say(f"  the last hour's {limits.per_hour} requests are used: waiting until"
                f" {wake:%H:%M:%S} UTC")
            sleep((wake - now).total_seconds())
            now = clock()
        if len(ledger):
            wait = (ledger["time"].max() + pd.Timedelta(seconds=pause) - now).total_seconds()
            if wait > 0:
                sleep(wait)
                now = clock()

        outcome["sent"] += 1
        heading = f"  [{number}/{len(todo)}] {now:%Y-%m-%d %H:%M:%S} UTC  {label}:"
        try:
            response = data.request_tiingo_prices(label, key, session=session)
        except data.TiingoRefusal as err:
            ledger = log(now, label, err.status or 0, note=str(err))
            outcome["refused"] += 1
            stopped = str(err)
            say(f"{heading} refused, HTTP {err.status}")
            break
        except requests.RequestException as err:
            ledger = log(now, label, 0, note=f"no reply: {type(err).__name__}")
            outcome["no reply"] += 1
            errors += 1
            say(f"{heading} no reply ({type(err).__name__})")
        else:
            status = response.status_code
            if status == 404:
                ledger = log(now, label, status, note="Tiingo does not know this label")
                outcome["not found"] += 1
                errors = 0
                say(f"{heading} not found")
            elif status >= 400:
                ledger = log(now, label, status, note=response.text[:80])
                outcome["error"] += 1
                errors += 1
                say(f"{heading} HTTP {status}")
            elif response.text.strip() == "[]":
                ledger = log(now, label, status, 0, len(response.content), EMPTY_NOTE)
                outcome["empty"] += 1
                errors = 0
                say(f"{heading} no prices (Tiingo answered [])")
            elif not response.text.startswith("date,"):
                ledger = log(now, label, status, note=f"not prices: {response.text[:80]}")
                outcome["not prices"] += 1
                stopped = f"the reply for {label} is not prices: {response.text[:80]!r}"
                say(f"{heading} not prices")
                break
            else:
                rows = _price_rows(response.text)
                note = "" if rows else "no prices from the start day to the end day"
                ledger = log(now, label, status, rows, len(response.content), note)
                data.save_tiingo_prices(label, response)
                outcome["saved"] += 1
                errors = 0
                say(f"{heading} {rows:,} days saved")
        if errors >= ERRORS_IN_A_ROW:
            stopped = f"{errors} failed requests in a row"
            break
    if outcome["held"] and not stopped:
        held = outcome["held"]
        stopped = (
            f"this month's {limits.tickers_per_month} tickers are used:"
            f" {held} label{' waits' if held == 1 else 's wait'} for next month"
        )
    return {**{name: outcome[name] for name in OUTCOMES}, "stopped": stopped}
