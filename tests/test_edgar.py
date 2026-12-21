"""Task 2.8: downloading SEC's submissions.zip and reading its filers.

Every test runs offline: a fake session stands in for SEC, and the zip files are built in
the tests from made-up records.
"""

import hashlib
import io
import json
import zipfile

import pandas as pd
import pytest

from alpha101 import edgar

AGENT = "Jane Doe jane@example.com"
MODIFIED = "Mon, 21 Dec 2026 08:00:00 GMT"


def zip_bytes(members: dict) -> bytes:
    """A zip holding each member, a dict written as compact JSON like SEC's."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, content in members.items():
            text = content if isinstance(content, str) else json.dumps(content, separators=(",", ":"))
            archive.writestr(name, text)
    return buffer.getvalue()


BODY = zip_bytes({"CIK0000000001.json": {"cik": "1", "sic": "3571", "tickers": ["AAA"]}})


class FakeReply:
    """A streamed reply, handed out in blocks of 7 bytes whatever size is asked for."""

    def __init__(self, status=200, body=BODY, headers=None):
        self.status_code = status
        self.body = body
        self.headers = (
            {"Content-Length": str(len(body)), "Last-Modified": MODIFIED} if headers is None else headers
        )
        self.read = False

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def iter_content(self, size):
        self.read = True
        for start in range(0, len(self.body), 7):
            yield self.body[start:start + 7]


class FakeSEC:
    def __init__(self, reply):
        self.reply, self.calls = reply, []

    def get(self, url, **kwargs):
        self.calls.append((url, kwargs))
        return self.reply


@pytest.fixture
def target(tmp_path):
    return tmp_path / "edgar" / "submissions.zip"


def saved(target):
    return sorted(path.name for path in target.parent.iterdir()) if target.parent.exists() else []


# The download.


def test_the_zip_is_saved_with_a_record_of_it(target):
    sec = FakeSEC(FakeReply())
    record = edgar.download_submissions(AGENT, target, session=sec)
    assert target.read_bytes() == BODY
    assert record == {
        "url": edgar.SUBMISSIONS_URL,
        "saved": record["saved"],
        "last_modified": MODIFIED,
        "bytes": len(BODY),
        "sha256": hashlib.sha256(BODY).hexdigest(),
    }
    written = target.with_suffix(".json").read_text(encoding="utf-8")
    assert json.loads(written) == record
    assert "jane" not in written.lower()
    assert saved(target) == ["submissions.json", "submissions.zip"]


def test_one_request_names_the_sender_and_asks_for_the_file_unencoded(target):
    sec = FakeSEC(FakeReply())
    edgar.download_submissions(AGENT, target, session=sec)
    [(url, kwargs)] = sec.calls
    assert url == edgar.SUBMISSIONS_URL
    assert kwargs["headers"] == {"User-Agent": AGENT, "Accept-Encoding": "identity"}
    assert kwargs["stream"] is True


@pytest.mark.parametrize("status", [403, 404, 500])
def test_a_refusal_saves_nothing(target, status):
    reply = FakeReply(status=status, body=b"<html>no</html>")
    with pytest.raises(edgar.DownloadError, match=f"SEC answered {status}") as caught:
        edgar.download_submissions(AGENT, target, session=FakeSEC(reply))
    assert ("SEC_USER_AGENT" in str(caught.value)) == (status == 403)
    assert not reply.read
    assert saved(target) == []


def test_a_reply_announced_as_too_large_is_refused_unread(target):
    reply = FakeReply(headers={"Content-Length": str(len(BODY))})
    with pytest.raises(edgar.DownloadError, match="announced"):
        edgar.download_submissions(AGENT, target, session=FakeSEC(reply), most_bytes=len(BODY) - 1)
    assert not reply.read
    assert saved(target) == []


def test_a_reply_that_grows_too_large_is_stopped(target):
    reply = FakeReply(headers={})
    with pytest.raises(edgar.DownloadError, match="grew past"):
        edgar.download_submissions(AGENT, target, session=FakeSEC(reply), most_bytes=len(BODY) - 1)
    assert saved(target) == []


def test_a_reply_of_exactly_the_most_bytes_is_saved(target):
    edgar.download_submissions(AGENT, target, session=FakeSEC(FakeReply()), most_bytes=len(BODY))
    assert target.read_bytes() == BODY


def test_a_short_reply_is_not_saved(target):
    reply = FakeReply(headers={"Content-Length": str(len(BODY) + 1)})
    with pytest.raises(edgar.DownloadError, match="got"):
        edgar.download_submissions(AGENT, target, session=FakeSEC(reply))
    assert saved(target) == []


def test_an_encoded_reply_is_not_held_to_the_announced_size(target):
    # requests undoes a Content-Encoding, so the bytes no longer match the announced count.
    reply = FakeReply(headers={"Content-Length": "5", "Content-Encoding": "gzip"})
    edgar.download_submissions(AGENT, target, session=FakeSEC(reply))
    assert target.read_bytes() == BODY


def test_a_reply_that_is_not_a_zip_is_not_saved(target):
    reply = FakeReply(body=b"<html>Undeclared automated tool</html>")
    with pytest.raises(edgar.DownloadError, match="not a zip"):
        edgar.download_submissions(AGENT, target, session=FakeSEC(reply))
    assert saved(target) == []


def test_a_saved_copy_is_never_replaced(target):
    target.parent.mkdir(parents=True)
    target.write_bytes(b"old")
    sec = FakeSEC(FakeReply())
    with pytest.raises(FileExistsError):
        edgar.download_submissions(AGENT, target, session=sec)
    assert sec.calls == []
    assert target.read_bytes() == b"old"


def test_progress_counts_the_bytes_so_far(target):
    seen = []
    edgar.download_submissions(
        AGENT, target, session=FakeSEC(FakeReply()), progress=lambda size, whole: seen.append((size, whole))
    )
    sizes = [size for size, _ in seen]
    assert sizes == sorted(sizes) and sizes[-1] == len(BODY) and len(sizes) > 1
    assert {whole for _, whole in seen} == {len(BODY)}


# Reading the filers.


COMPANY = {
    "cik": "11",
    "entityType": "operating",
    "sic": "3571",
    "sicDescription": "Electronic Computers",
    "name": "Made Up Devices Inc.",
    "tickers": ["MUD", "MUD-P"],
    "exchanges": ["Nasdaq", None],
    "formerNames": [
        {"name": "MADE UP COMPUTER CORP", "from": "2001-01-01T00:00:00.000Z", "to": "2007-01-04T00:00:00.000Z"},
        {"name": "MADE UP LABS INC", "from": "1994-01-26T00:00:00.000Z", "to": "2001-01-01T00:00:00.000Z"},
    ],
    "filings": {
        "recent": {
            "filingDate": ["2026-11-01", "2026-10-30", "2026-10-02", "2010-05-01"],
            "form": ["4", "10-Q", "8-K", "10-K/A"],
        },
        "files": [{"name": "CIK0000000011-submissions-001.json", "filingFrom": "1994-01-26",
                   "filingTo": "2010-04-01"}],
    },
}
PERSON = {"cik": "22", "entityType": "other", "sic": "", "sicDescription": "", "name": "DOE JANE",
          "tickers": [], "exchanges": [], "formerNames": [],
          "filings": {"recent": {"filingDate": ["2020-01-02"], "form": ["4"]}, "files": []}}
# A person whose record names its ticker list only after the first bytes, so it is parsed.
LATE_PERSON = {"cik": "33", "description": "x" * 2000, "sic": "", "tickers": [], "name": "ROE RICHARD"}
FUND = {"cik": "44", "entityType": "other", "sic": "", "name": "Made Up Fund", "tickers": ["MUFX"],
        "exchanges": [""], "filings": {"recent": {"filingDate": [], "form": []}}}
FARM = {"cik": "55", "entityType": "operating", "sic": "100", "name": "Made Up Farms"}


@pytest.fixture
def archive(tmp_path):
    path = tmp_path / "submissions.zip"
    path.write_bytes(zip_bytes({
        "CIK0000000011.json": COMPANY,
        "CIK0000000022.json": PERSON,
        "CIK0000000033.json": LATE_PERSON,
        "CIK0000000044.json": FUND,
        "CIK0000000055.json": FARM,
        # Further files of older filings hold no record of the filer, and are never opened:
        # this one would fail to parse.
        "CIK0000000011-submissions-001.json": '{"filingDate": ["2001-02-03"], "form": [',
    }))
    return path


def test_filers_with_an_industry_code_or_a_ticker_are_read(archive):
    filers, _ = edgar.read_filers(archive)
    assert list(filers.columns) == edgar.FILER_COLUMNS
    assert filers["cik"].tolist() == [11, 44, 55]
    company = filers.iloc[0]
    assert company["name"] == "Made Up Devices Inc."
    assert company["entity_type"] == "operating"
    assert (company["sic"], company["sic_description"]) == ("3571", "Electronic Computers")
    assert (company["tickers"], company["exchanges"]) == ("MUD MUD-P", "Nasdaq")
    assert filers.iloc[1][["sic", "tickers"]].tolist() == ["", "MUFX"]


def test_an_industry_code_is_given_four_digits(archive):
    filers, _ = edgar.read_filers(archive)
    assert filers.set_index("cik").loc[55, "sic"] == "0100"


def test_the_three_days_come_from_the_filings(archive):
    filers, _ = edgar.read_filers(archive)
    days = filers.set_index("cik").loc[11, ["first_filed", "last_filed", "last_report"]]
    # The first filing is in the further file; the last report is the 10-Q, not the 8-K or 4.
    assert days.tolist() == [pd.Timestamp("1994-01-26"), pd.Timestamp("2026-11-01"),
                             pd.Timestamp("2026-10-30")]
    assert filers.set_index("cik").loc[55, ["first_filed", "last_filed", "last_report"]].isna().all()


@pytest.mark.parametrize(
    "form, counts",
    [("10-K", True), ("10-K/A", True), ("10-K405", True), ("20-F", True), ("40-F", True),
     ("10-QSB", True), ("8-K", False), ("10-K/A/A", False), ("S-1", False)],
)
def test_the_last_report_counts_periodic_reports_and_their_amendments(form, counts):
    data = {"cik": "1", "sic": "3571", "filings": {"recent": {"filingDate": ["2012-03-01"], "form": [form]}}}
    row, _ = edgar.filer_record(data)
    assert (row["last_report"] == pd.Timestamp("2012-03-01")) == counts
    assert pd.isna(row["last_report"]) != counts


def test_names_hold_the_former_ones_with_their_days(archive):
    _, names = edgar.read_filers(archive)
    assert list(names.columns) == edgar.NAME_COLUMNS
    company = names[names["cik"] == 11]
    assert company["name"].tolist() == ["MADE UP LABS INC", "MADE UP COMPUTER CORP", "Made Up Devices Inc."]
    assert company["start"].tolist() == [pd.Timestamp("1994-01-26"), pd.Timestamp("2001-01-01"),
                                         pd.Timestamp("2007-01-04")]
    assert company["end"].iloc[:2].tolist() == [pd.Timestamp("2001-01-01"), pd.Timestamp("2007-01-04")]
    assert pd.isna(company["end"].iloc[2])
    fund = names[names["cik"] == 44]
    assert fund["name"].tolist() == ["Made Up Fund"] and fund[["start", "end"]].isna().all(axis=None)


def test_a_record_is_skipped_unread_only_when_its_start_shows_no_code_and_no_ticker():
    assert edgar._skippable(b'{"cik":"22","sic":"","sicDescription":"","tickers":[],"name"')
    assert edgar._skippable(b'{"cik": "22", "sic": "", "tickers": [ ]}')
    assert not edgar._skippable(b'{"cik":"22","sic":"6022","tickers":[]')
    assert not edgar._skippable(b'{"cik":"22","sic":"","tickers":["ABC"]')
    assert not edgar._skippable(b'{"cik":"22","sic":"","descr')
