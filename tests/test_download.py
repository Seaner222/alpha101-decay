"""Task 1.4: the vendor-label table, the request list, the ledger and the download loop.

Every test runs offline: a fake session stands in for Tiingo, and a fake clock for time,
so the waits between requests cost nothing.
"""

import pandas as pd
import pytest
import requests

from alpha101 import data, download

KEY = "k" * 40
API = data.TIINGO_API
PRICES_CSV = (
    "date,close,high,low,open,volume,"
    "adjClose,adjHigh,adjLow,adjOpen,adjVolume,divCash,splitFactor\n"
    "2008-01-02,10.0,10.5,9.5,9.8,1000,5.0,5.25,4.75,4.9,2000,0.0,1.0\n"
    "2008-01-03,11.0,11.5,10.5,10.8,1100,5.5,5.75,5.25,5.4,2200,0.0,1.0\n"
)
EMPTY_CSV = PRICES_CSV.splitlines()[0] + "\n"


def day(value):
    return "" if pd.isna(value) else f"{value:%Y-%m-%d}"


def master(*rows):
    """Master-list rows from (ticker, first_day, last_day, symbol)."""
    frame = pd.DataFrame(
        [(t, 1, pd.Timestamp(a), pd.Timestamp(b), 0, "", "", s, "", False) for t, a, b, s in rows],
        columns=data.MASTER_COLUMNS,
    )
    frame["spell"] = frame["spell"].astype("Int64")
    return frame


def files(*rows):
    """Tiingo's list from (ticker, start, end)."""
    frame = pd.DataFrame(rows, columns=["ticker", "start", "end"])
    frame.insert(1, "exchange", "NYSE")
    frame.insert(2, "asset_type", "Stock")
    for column in ("start", "end"):
        frame[column] = pd.to_datetime(frame[column])
    return frame


def write_labels(tmp_path, lines):
    path = tmp_path / "vendor_labels.csv"
    path.write_text("ticker,first_day,kind,vendor,note\n" + "".join(f"{x}\n" for x in lines))
    return path


# The vendor-label table.


def test_vendor_labels_read_back_sorted(tmp_path):
    path = write_labels(
        tmp_path,
        [
            "SIVB,2018-03-19,relabel,SIVBQ,its label after the failure",
            "CAM,2010-01-04,relabel,CAM-RETIRED-514,a retired file",
            "CEG,2010-01-04,reused,,the label passed to another company",
        ],
    )
    table = data.read_vendor_labels(path)
    assert list(table.columns) == data.VENDOR_LABEL_COLUMNS
    assert table["ticker"].tolist() == ["CAM", "CEG", "SIVB"]
    assert table["first_day"].dtype.kind == "M"


def test_vendor_labels_name_every_broken_rule(tmp_path):
    path = write_labels(
        tmp_path,
        [
            "AAA,2010-01-04,renamed,AAB,an unknown kind",
            "BBB,2010-01-04,relabel,,a relabel with no label",
            "CCC,2010-01-04,missing,CCCQ,a missing company with a label",
            "DDD,2010-01-04,relabel,ddd q,a label Tiingo would not spell",
            "EEE,2010-01-04,another,,",
            "FFF,2010-01-04,missing,,once",
            "FFF,2010-01-04,missing,,twice",
            "GGG,2010-01-04,checked,,a checked row with no label",
            "HHH,2010-01-04,checked,HHH,a checked row with its label",
        ],
    )
    with pytest.raises(ValueError) as err:
        data.read_vendor_labels(path)
    message = str(err.value)
    assert "7 problems" in message
    for part in ("unknown kind 'renamed'", "BBB from 2010-01-04: relabel, check and checked",
                 "CCC from 2010-01-04: relabel, check and checked", "'ddd q' is not a label",
                 "EEE from 2010-01-04: the note", "FFF from 2010-01-04: comes more than once",
                 "GGG from 2010-01-04: relabel, check and checked"):
        assert part in message
    assert "HHH" not in message


def test_the_vendor_label_table_in_reference_keeps_its_rules():
    # The table in reference/ passes the format checks; scripts/download_prices.py
    # checks it against the master list and Tiingo's list, which need the downloaded data.
    table = data.read_vendor_labels()
    assert len(table) > 80
    assert set(table["kind"]) == set(data.VENDOR_LABEL_KINDS)


# Which file Tiingo serves, and which label each row asks for.

LIST = files(
    ("AAA", "2001-01-02", "2026-12-11"),
    ("BRK-B", "1996-05-09", "2026-12-11"),
    ("REU", "1989-06-22", "2015-03-20"),  # the label's first holder
    ("REU", "2015-03-17", "2026-12-11"),  # its last holder: the file Tiingo serves
    ("TIE", "2000-01-03", "2020-06-30"),
    ("TIE", "2005-01-03", "2020-06-30"),  # ends on the same day and starts later
    ("ZZZQ", "1990-03-26", "2021-05-17"),  # a company's label after its bankruptcy
)


def test_the_served_file_is_the_one_that_ends_last():
    served = data.served_files(LIST)
    assert served.index.tolist() == ["AAA", "BRK-B", "REU", "TIE", "ZZZQ"]
    assert [day(x) for x in served.loc[["REU", "TIE"], "start"]] == ["2015-03-17", "2005-01-03"]


ROWS = master(
    ("AAA", "2010-01-04", "2026-08-18", "AAA"),
    ("BRK.B", "2010-02-16", "2026-08-18", "BRK.B"),
    ("DUP", "2010-01-04", "2010-03-31", ""),  # a duplicate needs no prices
    ("OLD", "2010-01-04", "2015-03-16", "REU"),  # the label's first holder
    ("REU", "2015-03-17", "2020-05-11", "REU"),
    ("ZZZ", "2010-01-04", "2012-06-29", "ZZZ"),  # filed under ZZZQ
    ("GON", "2010-01-04", "2011-06-30", "GON"),  # not in Tiingo's list
)
TABLE = pd.DataFrame(
    [
        ("GON", "2010-01-04", "missing", "", "bought in 2011"),
        ("OLD", "2010-01-04", "reused", "", "the label passed to a later company"),
        ("REU", "2015-03-17", "check", "REU", "the file may hold two companies' prices"),
        ("ZZZ", "2010-01-04", "relabel", "ZZZQ", "its label after the bankruptcy"),
    ],
    columns=data.VENDOR_LABEL_COLUMNS,
).astype({"first_day": "datetime64[ns]"})


def test_each_row_asks_for_its_own_label_unless_the_table_decides_it():
    sources = data.price_sources(ROWS, LIST, TABLE)
    assert list(sources.columns) == data.SOURCE_COLUMNS
    found = [(r.ticker, r.kind, r.vendor, day(r.start), day(r.end)) for r in sources.itertuples()]
    assert found == [
        ("AAA", "label", "AAA", "2001-01-02", "2026-12-11"),
        ("BRK.B", "label", "BRK-B", "1996-05-09", "2026-12-11"),
        ("OLD", "reused", "", "", ""),
        ("REU", "check", "REU", "2015-03-17", "2026-12-11"),
        ("ZZZ", "relabel", "ZZZQ", "1990-03-26", "2021-05-17"),
        ("GON", "missing", "", "", ""),
    ]
    note = sources.loc[sources["ticker"] == "ZZZ", "note"].item()
    assert note == "its label after the bankruptcy"


def test_the_table_must_decide_every_row_tiingo_cannot_serve_by_label():
    table = pd.concat(
        [
            TABLE[TABLE["ticker"] == "REU"],
            pd.DataFrame(
                [("ZZZ", pd.Timestamp("2010-01-04"), "relabel", "NOPE", "a label not listed"),
                 ("XXX", pd.Timestamp("2011-01-03"), "missing", "", "names no master row")],
                columns=data.VENDOR_LABEL_COLUMNS,
            ),
        ]
    )
    with pytest.raises(ValueError) as err:
        data.price_sources(ROWS, LIST, table)
    message = str(err.value)
    assert "4 problems" in message
    assert "XXX from 2011-01-03: the table names no master row" in message
    assert "OLD from 2010-01-04: the file Tiingo serves under REU (2015-03-17.." in message
    assert "ZZZ from 2010-01-04: Tiingo's list has no NOPE" in message
    assert "GON from 2010-01-04: Tiingo's list has no GON" in message


def test_the_request_list_asks_for_the_papers_window_first():
    weekdays = pd.bdate_range("2009-01-01", "2016-12-30")
    sources = pd.DataFrame(
        [
            # ticker, first_day, last_day, kind, vendor, start, end
            ("LATE", "2014-01-02", "2015-12-31", "label", "LATE", "2000-01-03", "2026-12-11"),
            ("FULL", "2010-01-04", "2015-12-31", "label", "FULL", "2000-01-03", "2026-12-11"),
            ("TWO1", "2010-01-04", "2010-12-31", "label", "TWO", "2000-01-03", "2026-12-11"),
            ("TWO2", "2011-01-03", "2011-12-30", "check", "TWO", "2000-01-03", "2026-12-11"),
            # PART's prices were checked: it is asked for, and needs no check
            ("PART", "2012-01-02", "2013-12-31", "checked", "PART", "2013-01-02", "2026-12-11"),
            ("NONE", "2010-01-04", "2013-12-31", "missing", "", None, None),
        ],
        columns=["ticker", "first_day", "last_day", "kind", "vendor", "start", "end"],
    )
    for column in ("first_day", "last_day", "start", "end"):
        sources[column] = pd.to_datetime(sources[column])
    plan = data.request_list(sources, weekdays)
    assert list(plan.columns) == data.REQUEST_COLUMNS

    def count(a, b):
        return len(pd.bdate_range(a, b))

    window = count("2010-01-04", "2013-12-31")
    assert [tuple(r) for r in plan.itertuples(index=False)] == [
        ("FULL", 1, window, count("2010-01-04", "2015-12-31"), False),
        ("TWO", 2, count("2010-01-04", "2011-12-30"), count("2010-01-04", "2011-12-30"), True),
        ("PART", 1, count("2013-01-02", "2013-12-31"), count("2013-01-02", "2013-12-31"), False),
        ("LATE", 1, 0, count("2014-01-02", "2015-12-31"), False),
    ]


# The ledger.

NOW = pd.Timestamp("2026-12-15 12:00:00", tz="UTC")


def test_the_ledger_appends_and_reads_back(tmp_path):
    path = tmp_path / "requests.csv"
    empty = download.read_ledger(path)
    assert list(empty.columns) == download.LEDGER_COLUMNS and empty.empty
    download.log_request({"time": NOW, "label": "AAA", "request": "prices", "status": 200,
                          "rows": 2, "bytes": 120, "note": ""}, path)
    download.log_request({"time": NOW + pd.Timedelta(seconds=75), "label": "GON",
                          "request": "prices", "status": 404, "note": "not known, sadly"}, path)
    ledger = download.read_ledger(path)
    assert ledger["label"].tolist() == ["AAA", "GON"]
    assert ledger["status"].tolist() == [200, 404]
    assert ledger["time"].tolist() == [NOW, NOW + pd.Timedelta(seconds=75)]
    assert ledger["note"].tolist() == ["", "not known, sadly"]
    text = path.read_bytes()
    assert text.startswith(b"time,label,") and text.count(b"time,label,") == 1
    assert b"\r" not in text and b"2026-12-15T12:00:00Z" in text


def test_room_counts_the_last_hour_the_last_day_and_this_months_tickers():
    ledger = pd.DataFrame(
        {
            "time": [NOW - pd.Timedelta(days=15), NOW - pd.Timedelta(hours=23),
                     NOW - pd.Timedelta(hours=2), NOW - pd.Timedelta(minutes=30)],
            "label": ["NOV", "AAA", "BBB", "AAA"],
        }
    )
    left = download.room(ledger, NOW, download.Limits(per_hour=50, per_day=1000,
                                                      tickers_per_month=500))
    assert (left.hour, left.day, left.tickers) == (49, 997, 498)
    assert left.this_month == {"AAA", "BBB"}  # November's NOV does not count


# The download loop.


class FakeTime:
    """A clock that moves only when something sleeps."""

    def __init__(self, start=NOW):
        self.now, self.slept = start, []

    def clock(self):
        return self.now

    def sleep(self, seconds):
        self.slept.append(seconds)
        self.now += pd.Timedelta(seconds=seconds)


class FakeResponse:
    def __init__(self, status, text):
        self.status_code, self.text, self.content = status, text, text.encode()


class FakeTiingo:
    """Answers each label's prices from a dict of label to (status, text), or raises."""

    def __init__(self, replies):
        self.replies, self.calls = replies, []

    def get(self, url, params=None, headers=None, timeout=None):
        self.calls.append({"url": url, "params": params, "headers": headers})
        reply = self.replies[url.removeprefix(f"{API}/").removesuffix("/prices")]
        if isinstance(reply, Exception):
            raise reply
        return FakeResponse(*reply)


@pytest.fixture
def folders(tmp_path, monkeypatch):
    monkeypatch.setattr(data, "TIINGO_PRICES_DIR", tmp_path / "prices")
    return tmp_path


def run(folders, labels, replies, **options):
    fake, time = FakeTiingo(replies), FakeTime(options.pop("start", NOW))
    said = []
    result = download.download_prices(
        labels, KEY, session=fake, ledger_path=folders / "requests.csv",
        clock=time.clock, sleep=time.sleep, say=said.append, **options,
    )
    return result, fake, time, download.read_ledger(folders / "requests.csv")


def test_each_label_is_asked_for_once_logged_and_paced(folders):
    replies = {"AAA": (200, PRICES_CSV), "BBB": (200, EMPTY_CSV), "GON": (404, "{}")}
    result, fake, time, ledger = run(folders, ["AAA", "BBB", "GON", "AAA"], replies)
    assert result["sent"] == 3 and result["saved"] == 2 and result["not found"] == 1
    assert result["stopped"] == ""
    assert ledger["label"].tolist() == ["AAA", "BBB", "GON"]
    assert ledger["status"].tolist() == [200, 200, 404]
    assert ledger["rows"].tolist() == ["2", "0", ""]
    assert ledger["time"].diff().dropna().tolist() == [pd.Timedelta(seconds=download.PAUSE)] * 2
    assert data.read_tiingo_prices("AAA")["adjClose"].tolist() == [5.0, 5.5]
    prices = folders / "prices"
    assert (prices / "BBB.csv").exists() and not (prices / "GON.csv").exists()
    assert not list((folders / "prices").glob("*.part"))
    for call in fake.calls:
        assert call["headers"]["Authorization"] == f"Token {KEY}"
        assert KEY not in call["url"] and KEY not in str(call["params"])
        assert call["params"] == {"startDate": data.PRICES_START, "endDate": data.STUDY_END,
                                  "format": "csv"}

    # A rerun asks for nothing: two labels are saved, and Tiingo does not know the third.
    again, fake, _, _ = run(folders, ["AAA", "BBB", "GON"], replies, start=time.now)
    assert again["sent"] == 0 and fake.calls == []


@pytest.mark.parametrize("status", [401, 403, 429])
def test_a_refusal_stops_the_run_and_is_logged(folders, status):
    replies = {"AAA": (status, "{}"), "BBB": (200, PRICES_CSV)}
    result, fake, _, ledger = run(folders, ["AAA", "BBB"], replies)
    assert result["refused"] == 1 and str(status) in result["stopped"]
    assert len(fake.calls) == 1
    assert ledger["status"].tolist() == [status]
    assert not (folders / "prices").exists()


def test_a_reply_that_is_not_prices_stops_the_run(folders):
    replies = {"AAA": (200, '{"detail": "You have run over your monthly allocation"}'),
               "BBB": (200, PRICES_CSV)}
    result, fake, _, ledger = run(folders, ["AAA", "BBB"], replies)
    assert result["not prices"] == 1 and "not prices" in result["stopped"]
    assert len(fake.calls) == 1
    assert ledger["note"].item().startswith("not prices: {")
    assert not (folders / "prices" / "AAA.csv").exists()
    assert download.to_ask(["AAA", "BBB"], ledger) == ["AAA", "BBB"]  # both asked again


def test_an_empty_reply_is_logged_as_no_prices_and_the_run_goes_on(folders):
    # Tiingo answered [] for NYX, which its list says it has prices for (December 2026).
    replies = {"AAA": (200, "[]"), "BBB": (200, PRICES_CSV)}
    result, fake, time, ledger = run(folders, ["AAA", "BBB"], replies)
    assert result["empty"] == 1 and result["saved"] == 1 and result["stopped"] == ""
    assert len(fake.calls) == 2
    assert ledger["rows"].tolist() == ["0", "2"]
    assert ledger["note"].tolist()[0] == download.EMPTY_NOTE
    assert not (folders / "prices" / "AAA.csv").exists()

    # A rerun asks for neither: one is saved, and Tiingo has no prices for the other.
    again, fake, _, _ = run(folders, ["AAA", "BBB"], replies, start=time.now)
    assert again["sent"] == 0 and fake.calls == []


def test_three_failures_in_a_row_stop_the_run(folders):
    replies = {
        "AAA": (500, "server error"),
        "BBB": (200, PRICES_CSV),  # a success between failures resets the count
        "CCC": requests.ConnectionError("no network"),
        "DDD": (503, "busy"),
        "EEE": requests.Timeout("too slow"),
        "FFF": (200, PRICES_CSV),
    }
    result, fake, _, ledger = run(folders, list(replies), replies)
    assert ledger["status"].tolist() == [500, 200, 0, 503, 0]
    assert result["error"] == 2 and result["no reply"] == 2 and result["saved"] == 1
    assert result["stopped"] == "3 failed requests in a row"
    assert ledger["note"].tolist()[2] == "no reply: ConnectionError"
    # The failed labels are asked for again on a rerun; the saved one is not.
    assert download.to_ask(list(replies), ledger) == ["AAA", "CCC", "DDD", "EEE", "FFF"]


def test_a_full_hour_makes_the_run_wait(folders):
    replies = {label: (200, PRICES_CSV) for label in ("AAA", "BBB", "CCC")}
    limits = download.Limits(per_hour=2)
    result, _, time, ledger = run(folders, list(replies), replies, limits=limits, pause=0)
    assert result["saved"] == 3
    assert time.slept == [3601.0]
    assert ledger["time"].tolist() == [NOW, NOW, NOW + pd.Timedelta(seconds=3601)]


def test_a_used_day_stops_the_run(folders):
    replies = {label: (200, PRICES_CSV) for label in ("AAA", "BBB", "CCC")}
    result, fake, _, _ = run(folders, list(replies), replies, limits=download.Limits(per_day=2))
    assert result["saved"] == 2 and len(fake.calls) == 2
    assert result["stopped"] == "the day's requests are used: rerun tomorrow"


def test_a_used_month_holds_back_new_tickers_only(folders):
    # OLD was asked for this month and failed, so asking again costs no new ticker.
    download.log_request({"time": NOW - pd.Timedelta(days=1), "label": "OLD",
                          "request": "prices", "status": 500}, folders / "requests.csv")
    replies = {label: (200, PRICES_CSV) for label in ("AAA", "BBB", "CCC", "OLD")}
    limits = download.Limits(tickers_per_month=3)
    result, fake, _, ledger = run(folders, ["AAA", "BBB", "CCC", "OLD"], replies, limits=limits)
    assert result["saved"] == 3 and result["held"] == 1
    assert [call["url"].split("/")[-2] for call in fake.calls] == ["AAA", "BBB", "OLD"]
    assert result["stopped"] == "this month's 3 tickers are used: 1 label waits for next month"


def test_a_run_sends_at_most_the_number_asked(folders):
    replies = {label: (200, PRICES_CSV) for label in ("AAA", "BBB")}
    result, fake, _, _ = run(folders, list(replies), replies, most=1)
    assert len(fake.calls) == 1
    assert result["stopped"] == "sent 1 request, the most allowed this run"
