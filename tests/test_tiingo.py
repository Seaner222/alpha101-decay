"""Tests for task 1.3: Tiingo's list of files, and the master list checked against it."""

import json
import zipfile

import pandas as pd
import pytest
import requests

from alpha101 import data


def day(value):
    return "" if pd.isna(value) else f"{value:%Y-%m-%d}"


TICKER_LIST = """ticker,exchange,assetType,priceCurrency,startDate,endDate
AAA,NYSE,Stock,USD,2019-01-02,2026-12-11
AAA,SHE,Stock,CNY,2007-01-04,2026-12-11
BRK-B,NYSE,Stock,USD,1996-05-09,2026-12-11
FFF,NASDAQ,Stock,USD,2022-02-02,2026-12-11
FFF,NYSE,Stock,USD,2001-01-02,2015-03-20
FUND,NMFQS,Mutual Fund,USD,2001-01-02,2026-12-11
GGG,BATS,ETF,USD,2025-06-26,2026-12-11
"""


def zipped(tmp_path, text=TICKER_LIST, name="supported_tickers.csv"):
    path = tmp_path / "supported_tickers.zip"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(name, text)
    return path


def test_ticker_list_keeps_us_stocks_one_row_per_file(tmp_path):
    files = data.read_tiingo_tickers(zipped(tmp_path))
    assert list(files.columns) == ["ticker", "exchange", "asset_type", "start", "end"]
    found = [(r.ticker, r.asset_type, day(r.start), day(r.end)) for r in files.itertuples()]
    assert found == [
        ("AAA", "Stock", "2019-01-02", "2026-12-11"),
        ("BRK-B", "Stock", "1996-05-09", "2026-12-11"),
        # a label that passed between companies: one file each, sorted by start
        ("FFF", "Stock", "2001-01-02", "2015-03-20"),
        ("FFF", "Stock", "2022-02-02", "2026-12-11"),
        # ETFs stay, since the list files some companies as ETFs
        ("GGG", "ETF", "2025-06-26", "2026-12-11"),
    ]


@pytest.mark.parametrize(
    "text, name, message",
    [
        (TICKER_LIST.replace("assetType", "type"), "supported_tickers.csv", "unexpected columns"),
        (TICKER_LIST, "tickers.csv", "supported_tickers.csv alone"),
    ],
    ids=["header", "member"],
)
def test_ticker_list_rejects_an_unexpected_file(tmp_path, text, name, message):
    with pytest.raises(ValueError, match=message):
        data.read_tiingo_tickers(zipped(tmp_path, text, name))


def test_vendor_symbol_spells_share_classes_with_a_hyphen():
    assert data.vendor_symbol("BRK.B") == "BRK-B"
    assert data.vendor_symbol("AAPL") == "AAPL"


def master(*rows):
    """Master-list rows from (ticker, first_day, last_day, symbol)."""
    frame = pd.DataFrame(
        [(t, 1, pd.Timestamp(a), pd.Timestamp(b), 0, "", "", s, "", False) for t, a, b, s in rows],
        columns=data.MASTER_COLUMNS,
    )
    frame["spell"] = frame["spell"].astype("Int64")
    return frame


def test_ticker_master_reads_back_what_was_saved(tmp_path):
    rows = master(
        ("AAA", "2020-01-06", "2020-03-31", "AAA"),
        ("HID", "2020-01-06", "2020-01-10", "REU"),
    )
    rows.loc[1, "spell"] = pd.NA  # a missing company has no spell
    rows.loc[1, "shared_symbol"] = True
    path = tmp_path / "ticker_master.csv"
    rows.to_csv(path, index=False, date_format="%Y-%m-%d", lineterminator="\n")
    back = data.read_ticker_master(path)
    pd.testing.assert_frame_equal(back, rows, check_dtype=False)
    assert str(back["spell"].dtype) == "Int64"
    assert back["shared_symbol"].dtype == bool


FILES = pd.DataFrame(
    [
        ("AAA", "NYSE", "2019-01-02", "2026-12-11"),
        ("BBB", "NYSE", "2020-01-10", "2026-12-11"),  # four days late: inside the slack
        ("BRK-B", "NYSE", "1996-05-09", "2026-12-11"),
        ("CCC", "NYSE", "2020-02-03", "2026-12-11"),
        ("DDD", "NYSE", "2010-01-04", "2020-03-02"),
        ("EEE", "NYSE", "2020-02-03", "2020-03-02"),
        ("FFF", "NYSE", "2001-01-02", "2015-03-20"),
        ("FFF", "NASDAQ", "2022-02-02", "2026-12-11"),
        ("REU", "NYSE", "1989-06-22", "2015-03-20"),
        ("REU", "NYSE", "2015-03-17", "2026-12-11"),
    ],
    columns=["ticker", "exchange", "start", "end"],
)
FILES.insert(2, "asset_type", "Stock")
FILES.loc[FILES["ticker"] == "BBB", "asset_type"] = "ETF"  # a company filed as an ETF
FILES["start"] = pd.to_datetime(FILES["start"])
FILES["end"] = pd.to_datetime(FILES["end"])


def test_vendor_coverage_gives_each_row_a_verdict():
    rows = master(
        ("AAA", "2020-01-06", "2020-03-31", "AAA"),
        ("BBB", "2020-01-06", "2020-03-31", "BBB"),
        ("BRK.B", "2020-01-06", "2020-03-31", "BRK.B"),
        ("CCC", "2020-01-06", "2020-03-31", "CCC"),
        ("DDD", "2020-01-06", "2020-03-31", "DDD"),
        ("DUP", "2020-01-06", "2020-03-31", ""),  # a duplicate needs no prices
        ("EEE", "2020-01-06", "2020-03-31", "EEE"),
        ("FFF", "2020-01-06", "2020-03-31", "FFF"),
        ("GGG", "2020-01-06", "2020-03-31", "GGG"),
        ("OLD", "2010-01-04", "2015-03-16", "REU"),  # each company finds its own file
        ("REU", "2015-03-17", "2020-05-11", "REU"),
    )
    coverage = data.vendor_coverage(rows, FILES)
    assert list(coverage.columns) == data.COVERAGE_COLUMNS
    assert set(coverage["verdict"]) <= set(data.COVERAGE_VERDICTS)
    assert coverage.loc[coverage["ticker"] == "BBB", "asset_type"].tolist() == ["ETF"]
    assert coverage.loc[coverage["ticker"] == "GGG", "asset_type"].tolist() == [""]
    found = [
        (r.ticker, r.vendor, r.files, day(r.start), day(r.end), r.verdict)
        for r in coverage.itertuples()
    ]
    assert found == [
        ("AAA", "AAA", 1, "2019-01-02", "2026-12-11", "covers"),
        ("BBB", "BBB", 1, "2020-01-10", "2026-12-11", "covers"),
        ("BRK.B", "BRK-B", 1, "1996-05-09", "2026-12-11", "covers"),
        ("CCC", "CCC", 1, "2020-02-03", "2026-12-11", "starts late"),
        ("DDD", "DDD", 1, "2010-01-04", "2020-03-02", "ends early"),
        ("EEE", "EEE", 1, "2020-02-03", "2020-03-02", "partial"),
        ("FFF", "FFF", 2, "", "", "other dates"),
        ("GGG", "GGG", 0, "", "", "no file"),
        ("OLD", "REU", 2, "1989-06-22", "2015-03-20", "covers"),
        ("REU", "REU", 2, "2015-03-17", "2026-12-11", "covers"),
    ]


# The API: a fake session answers from a dict of URL to (status, text), so no test
# goes online, and records each call so the tests can see where the key went.
class FakeResponse:
    def __init__(self, status, text):
        self.status_code, self.text, self.content = status, text, text.encode()

    def json(self):
        return json.loads(self.text)

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"HTTP {self.status_code}")


class FakeTiingo:
    def __init__(self, replies):
        self.replies, self.calls = replies, []

    def get(self, url, params=None, headers=None, timeout=None):
        self.calls.append({"url": url, "params": params, "headers": headers})
        return FakeResponse(*self.replies[url])


KEY = "k" * 40
API = data.TIINGO_API


@pytest.fixture
def tiingo_dirs(tmp_path, monkeypatch):
    monkeypatch.setattr(data, "TIINGO_META_DIR", tmp_path / "meta")
    monkeypatch.setattr(data, "TIINGO_PRICES_DIR", tmp_path / "prices")
    return tmp_path


def test_meta_is_saved_once_and_the_key_goes_only_in_the_header(tiingo_dirs):
    reply = '{"ticker": "BRK-B", "name": "Berkshire Hathaway", "startDate": "1996-05-09"}'
    fake = FakeTiingo({f"{API}/BRK-B": (200, reply)})
    path = data.download_tiingo_meta("BRK.B", KEY, session=fake)
    assert path == tiingo_dirs / "meta" / "BRK-B.json"
    assert data.read_tiingo_meta("BRK.B")["name"] == "Berkshire Hathaway"
    data.download_tiingo_meta("BRK.B", KEY, session=fake)  # saved, so no second request
    assert len(fake.calls) == 1
    call = fake.calls[0]
    assert call["headers"]["Authorization"] == f"Token {KEY}"
    assert KEY not in call["url"] and KEY not in json.dumps(call["params"])
    assert b"\r\n" not in path.read_bytes()


def test_an_unknown_symbol_is_saved_as_not_found(tiingo_dirs):
    fake = FakeTiingo({f"{API}/EKDKQ": (404, '{"detail": "Error: Ticker EKDKQ not found"}')})
    data.download_tiingo_meta("EKDKQ", KEY, session=fake)
    meta = data.read_tiingo_meta("EKDKQ")
    assert meta["status"] == 404 and "not found" in meta["detail"]
    assert data.read_tiingo_meta("XYZ") is None  # never asked for


PRICES_CSV = (
    "date,close,high,low,open,volume,"
    "adjClose,adjHigh,adjLow,adjOpen,adjVolume,divCash,splitFactor\n"
    "2008-01-02,10.0,10.5,9.5,9.8,1000,5.0,5.25,4.75,4.9,2000,0.0,1.0\n"
    "2008-01-03,11.0,11.5,10.5,10.8,1100,5.5,5.75,5.25,5.4,2200,0.0,1.0\n"
)


def test_prices_ask_for_the_study_window_as_csv_and_are_saved_once(tiingo_dirs):
    fake = FakeTiingo({f"{API}/XLNX/prices": (200, PRICES_CSV)})
    path = data.download_tiingo_prices("XLNX", KEY, session=fake)
    assert path == tiingo_dirs / "prices" / "XLNX.csv"
    assert fake.calls[0]["params"] == {
        "startDate": data.PRICES_START,
        "endDate": data.STUDY_END,
        "format": "csv",
    }
    prices = data.read_tiingo_prices("XLNX")
    assert list(prices.index.strftime("%Y-%m-%d")) == ["2008-01-02", "2008-01-03"]
    assert prices.loc["2008-01-03", "adjClose"] == 5.5
    data.download_tiingo_prices("XLNX", KEY, session=fake)
    assert len(fake.calls) == 1


def test_prices_of_an_unknown_symbol_are_none_and_a_strange_reply_is_an_error(tiingo_dirs):
    fake = FakeTiingo(
        {f"{API}/GONE/prices": (404, "{}"), f"{API}/ODD/prices": (200, '{"detail": "?"}')}
    )
    assert data.download_tiingo_prices("GONE", KEY, session=fake) is None
    with pytest.raises(ValueError, match="not a CSV"):
        data.download_tiingo_prices("ODD", KEY, session=fake)
    assert not (tiingo_dirs / "prices" / "ODD.csv").exists()


@pytest.mark.parametrize("status", [401, 403, 429])
def test_a_bad_key_or_the_hourly_limit_stops_everything(tiingo_dirs, status):
    fake = FakeTiingo({f"{API}/AAPL": (status, "{}")})
    with pytest.raises(data.TiingoRefusal, match=str(status)):
        data.download_tiingo_meta("AAPL", KEY, session=fake)
    assert not (tiingo_dirs / "meta" / "AAPL.json").exists()


def test_frozen_days_are_those_on_which_no_price_moved():
    prices = pd.DataFrame(
        [
            (10.0, 10.8, 9.9, 10.5),  # the first day has no day before it
            (10.5, 11.2, 10.4, 11.0),
            (11.0, 11.0, 11.0, 11.0),  # frozen: every price is the day before's close
            (9.0, 9.0, 9.0, 9.0),  # one price all day, but a new one: something traded
            (9.0, 9.0, 9.0, 9.0),  # frozen
            (9.5, 9.8, 8.9, 9.0),  # closes where it closed the day before, but it traded
        ],
        columns=["open", "high", "low", "close"],
        index=pd.bdate_range("2023-03-08", periods=6, name="date"),
    )
    frozen = data.frozen_days(prices)
    assert frozen.index.equals(prices.index)
    assert frozen.tolist() == [False, False, True, False, True, False]
