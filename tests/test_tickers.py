"""Phase 1, task 1.2: each ticker's spells, its unbroken runs of membership."""

import pandas as pd
import pytest

from alpha101 import data

# Two weeks of weekdays, Monday 4 Jan to Friday 15 Jan 2010; 1 marks a member.
DAYS = pd.bdate_range("2010-01-04", "2010-01-15", name="date")
ROLL = {
    #       MTWTF MTWTF
    "AAA": "11111 11111",  # a member every day: one spell
    "BBB": "11100 01111",  # leaves on Thu 7 Jan and is back on Tue 12 Jan
    "CCC": "00001 10000",  # Fri 8 and Mon 11 Jan: a weekend does not break a spell
    "DDD": "00000 00000",  # never a member: no spells
    "EEE": "10100 00001",  # one-day spells, one on each of the table's end days
}


def table_from(roll, days=DAYS):
    marks = {ticker: [c == "1" for c in row.replace(" ", "")] for ticker, row in roll.items()}
    return pd.DataFrame(marks, index=days)


def test_spells_list_each_unbroken_run():
    spells = data.membership_spells(table_from(ROLL))
    assert list(spells.columns) == data.SPELL_COLUMNS
    rows = [
        (ticker, spell, f"{first:%Y-%m-%d}", f"{last:%Y-%m-%d}", days)
        for ticker, spell, first, last, days in spells.itertuples(index=False)
    ]
    assert rows == [
        ("AAA", 1, "2010-01-04", "2010-01-15", 10),
        ("BBB", 1, "2010-01-04", "2010-01-06", 3),
        ("BBB", 2, "2010-01-12", "2010-01-15", 4),
        ("CCC", 1, "2010-01-08", "2010-01-11", 2),
        ("EEE", 1, "2010-01-04", "2010-01-04", 1),
        ("EEE", 2, "2010-01-06", "2010-01-06", 1),
        ("EEE", 3, "2010-01-15", "2010-01-15", 1),
    ]


def test_spells_rebuild_the_table():
    table = table_from(ROLL)
    rebuilt = pd.DataFrame(False, index=table.index, columns=table.columns)
    for spell in data.membership_spells(table).itertuples():
        rebuilt.loc[spell.first_day : spell.last_day, spell.ticker] = True
    pd.testing.assert_frame_equal(rebuilt, table)


def test_columns_need_not_be_sorted():
    table = table_from(ROLL)
    shuffled = table[["EEE", "BBB", "AAA", "CCC"]]
    pd.testing.assert_frame_equal(
        data.membership_spells(shuffled), data.membership_spells(table)
    )


@pytest.mark.parametrize(
    "dates",
    [DAYS[::-1], DAYS[[0, 1, 1, 2, 3, 4, 5, 6, 7, 8]]],
    ids=["descending", "repeated"],
)
def test_dates_out_of_order_raise(dates):
    table = table_from(ROLL).set_axis(dates, axis="index")
    with pytest.raises(ValueError, match="ascending order"):
        data.membership_spells(table)


def test_values_other_than_true_false_raise():
    table = table_from(ROLL).astype(int)
    with pytest.raises(ValueError, match="only True and False"):
        data.membership_spells(table)


# The second source: two Wikipedia pages, pinned to revisions and read offline here.
CHANGES_HTML = """<table class="wikitable sortable" id="changes"><tbody>
<tr><th rowspan="2">Effective Date</th><th colspan="2">Added</th><th colspan="2">Removed</th>
<th rowspan="2">Reason</th><th rowspan="2">Refs</th></tr>
<tr><th>Ticker</th><th>Security</th><th>Ticker</th><th>Security</th></tr>
<tr><td>March 3, 2020</td><td>IR</td><td><a href="#">Ingersoll Rand</a></td>
<td>XEC</td><td>Cimarex Energy</td><td>First reason.</td><td><sup>[1]</sup></td></tr>
<tr><td>December 2, 2013</td><td>ALLE |</td><td>Allegion</td><td>JCP |</td><td>JCPenney</td>
<td>Second reason.</td><td><sup>[2]</sup></td></tr>
<tr><td>March 19, 2019</td><td>FOXA</td><td>Fox Corporation</td><td></td><td></td>
<td></td><td></td></tr>
</tbody></table>
<table id="navbox"><tr><th>Sector</th></tr><tr><td>Energy</td></tr></table>"""

LIST_HTML = """<table class="wikitable sortable" id="constituents"><tbody>
<tr><th>Symbol</th><th>Security</th><th>GICS Sector</th><th>Date added</th><th>CIK</th></tr>
<tr><td><a href="#">META</a></td><td>Meta Platforms</td><td>Communication Services</td>
<td>2013-12-23</td><td>1326801</td></tr>
<tr><td>BRK.B</td><td>Berkshire Hathaway</td><td>Financials</td><td>2010-02-16</td>
<td>1067983</td></tr>
</tbody></table>"""


def save(tmp_path, name, text):
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return path


def test_changes_table_reads_oldest_first_with_clean_tickers(tmp_path):
    changes = data.read_wikipedia_changes(save(tmp_path, "changes.html", CHANGES_HTML))
    assert list(changes.columns) == data.CHANGE_COLUMNS
    rows = [
        (f"{r.date:%Y-%m-%d}", r.added, r.added_name, r.removed, r.removed_name)
        for r in changes.itertuples()
    ]
    assert rows == [
        ("2013-12-02", "ALLE", "Allegion", "JCP", "JCPenney"),  # the stray " |" is gone
        ("2019-03-19", "FOXA", "Fox Corporation", "", ""),  # an addition with no removal
        ("2020-03-03", "IR", "Ingersoll Rand", "XEC", "Cimarex Energy"),
    ]


def test_changes_table_with_other_columns_raises(tmp_path):
    html = CHANGES_HTML.replace("Effective Date", "Date")
    with pytest.raises(ValueError, match="unexpected columns"):
        data.read_wikipedia_changes(save(tmp_path, "changes.html", html))


def test_list_table_reads_ticker_name_and_join_date(tmp_path):
    members = data.read_wikipedia_list(save(tmp_path, "list.html", LIST_HTML))
    assert list(members.columns) == ["ticker", "name", "added"]
    assert [(r.ticker, r.name, f"{r.added:%Y-%m-%d}") for r in members.itertuples()] == [
        ("BRK.B", "Berkshire Hathaway", "2010-02-16"),
        ("META", "Meta Platforms", "2013-12-23"),
    ]


def test_list_table_gives_each_members_sec_number_and_sector(tmp_path):
    codes = data.read_wikipedia_codes(save(tmp_path, "list.html", LIST_HTML))
    assert list(codes.columns) == ["ticker", "cik", "sector"]
    assert codes.values.tolist() == [
        ["BRK.B", 1067983, "Financials"],
        ["META", 1326801, "Communication Services"],
    ]


def test_list_table_without_sec_numbers_raises(tmp_path):
    html = LIST_HTML.replace("<th>CIK</th>", "<th>Founded</th>")
    with pytest.raises(ValueError, match="unexpected columns"):
        data.read_wikipedia_codes(save(tmp_path, "list.html", html))


def test_wikipedia_pages_are_pinned_to_revisions():
    # A page's title alone would let a rerun read a later edit; a revision cannot change.
    for page, (title, revision) in data.WIKIPEDIA_PAGES.items():
        assert isinstance(revision, int) and revision > 0
        assert data.wikipedia_path(page).name == f"wikipedia_sp500_{page}_{revision}.html"


def test_wikipedia_download_asks_for_the_pinned_revision(tmp_path, monkeypatch):
    asked = []

    class Response:
        content = b"<html></html>"

        def raise_for_status(self):
            pass

    def fake_get(url, params, headers, timeout):
        asked.append(params)
        return Response()

    monkeypatch.setattr(data, "RAW_DIR", tmp_path)
    monkeypatch.setattr(data.requests, "get", fake_get)
    path = data.download_wikipedia("changes")
    assert path.parent == tmp_path and path.read_bytes() == b"<html></html>"
    title, revision = data.WIKIPEDIA_PAGES["changes"]
    assert asked == [{"title": title, "oldid": revision, "action": "render"}]


def test_wikipedia_download_reuses_a_saved_copy(tmp_path, monkeypatch):
    monkeypatch.setattr(data, "RAW_DIR", tmp_path)
    saved = save(tmp_path, data.wikipedia_path("list").name, LIST_HTML)

    def no_network(*args, **kwargs):
        raise AssertionError("downloaded although a copy was saved")

    monkeypatch.setattr(data.requests, "get", no_network)
    assert data.download_wikipedia("list") == saved


# Checking spells against Wikipedia: eight weeks of weekdays and eight tickers.
WEEKS = pd.bdate_range("2010-01-04", "2010-02-26", name="date")
RUNS = {
    "AAA": ("2010-01-04", "2010-02-26"),  # a member throughout, joined long ago
    "BBB": ("2010-01-11", "2010-02-26"),  # joins; a row and the list page agree
    "CCC": ("2010-01-04", "2010-01-29"),  # leaves on Mon 1 Feb; a row agrees
    "DDD": ("2010-01-04", "2010-01-08"),  # leaves, but the row removes DD1: another label
    "EEE": ("2010-01-04", "2010-02-26"),  # unbroken, but a new company took the ticker
    "FFF": ("2010-02-01", "2010-02-26"),  # a rename: the company joined years earlier
    "GGG": ("2010-01-04", "2010-02-26"),  # left after the table ends
    "HHH": ("2010-01-04", "2010-02-26"),  # left after the table ends, but no row says so
}
ROWS = [
    ("2010-01-11", "BBB", "Bee Corp", "DD1", "Dee Corp"),
    ("2010-02-01", "", "", "CCC", "Cee Corp"),
    ("2010-02-15", "EEE", "New Eee", "ZZZ", "Zed Corp"),  # ZZZ is not in the file
    ("2010-03-15", "", "", "GGG", "Gee Inc"),
]
MEMBERS = [
    ("AAA", "Aaa Inc", "2000-01-03"),
    ("BBB", "Bee Corp", "2010-01-11"),
    ("EEE", "New Eee", "2010-02-15"),
    ("FFF", "Eff Group", "2005-06-01"),
]


@pytest.fixture
def evidence():
    table = pd.DataFrame(False, index=WEEKS, columns=list(RUNS))
    for ticker, (first, last) in RUNS.items():
        table.loc[first:last, ticker] = True
    changes = pd.DataFrame(
        [(pd.Timestamp(d), *rest, "") for d, *rest in ROWS], columns=data.CHANGE_COLUMNS
    )
    members = pd.DataFrame(
        [(t, n, pd.Timestamp(d)) for t, n, d in MEMBERS], columns=["ticker", "name", "added"]
    )
    spells = data.membership_spells(table)
    return data.spell_evidence(spells, WEEKS, changes, members), changes


def test_evidence_finds_each_spells_rows(evidence):
    found, _ = evidence
    found = found.set_index("ticker")
    assert found.loc["BBB", "start_date"] == pd.Timestamp("2010-01-11")
    assert found.loc["BBB", "start_name"] == "Bee Corp"
    assert found.loc["CCC", "end_name"] == "Cee Corp"
    assert found.loc["GGG", "end_date"] == pd.Timestamp("2010-03-15")  # after the table
    assert found.loc["AAA", "list_name"] == "Aaa Inc"
    assert pd.isna(found.loc["AAA", "start_date"])  # began before the table: not looked up


def test_evidence_says_what_does_not_fit(evidence):
    found, _ = evidence
    assert dict(zip(found["ticker"], found["check"])) == {
        "AAA": "",
        "BBB": "",
        "CCC": "",
        "DDD": "no row removes it; rows nearby remove DD1 (Dee Corp)",
        "EEE": "a row adds it on 2010-02-15 (New Eee), inside the spell; "
        "the list page says it joined on 2010-02-15",
        "FFF": "no row adds it; the list page says it joined on 2005-06-01",
        "GGG": "",
        "HHH": "not on the list page, and no row removes it after the study",
    }


def test_unmatched_rows_are_listed_with_the_side_that_failed(evidence):
    found, changes = evidence
    unmatched = data.unmatched_changes(changes, found, WEEKS)
    assert [(f"{r.date:%Y-%m-%d}", r.unmatched) for r in unmatched.itertuples()] == [
        ("2010-01-11", "removed"),  # DD1 ends no spell
        ("2010-02-15", "both"),  # EEE starts no spell, and ZZZ is not in the file
    ]


# The change table and the master list: three weeks of weekdays and six labels.
WEEKDAYS = pd.bdate_range("2020-01-06", periods=15, name="date")
LABELS = {
    #       MTWTF MTWTF MTWTF
    "AAA": "11111 11111 11111",  # nothing to change
    "OLD": "11111 11000 00000",  # renamed NEW on Wed 15 Jan
    "NEW": "00000 00111 11111",
    "REU": "11111 11111 11111",  # Second Co takes the label on Mon 13 Jan
    "DUP": "00111 11000 00000",  # the file lists OLD's company twice
    "GAP": "11110 00011 11111",  # leaves and comes back: one company, two spells
}
FLAGGED = {"OLD", "NEW", "REU", "DUP"}  # the spells the Wikipedia check would flag
NEW_CO = "New Co (Old Co until 2020)"
TICKER_CHANGES_CSV = f"""ticker,first_day,last_day,kind,company,symbol,alt_symbols,source,note
OLD,2020-01-06,2020-01-14,rename,{NEW_CO},NEW,OLD,list,"renamed NEW on 15 Jan, a Wednesday"
NEW,2020-01-15,2020-01-24,rename,{NEW_CO},NEW,OLD,list,continues OLD
REU,2020-01-06,2020-01-10,reuse,First Co,REU,,changes 2020-01-13,the first company
REU,2020-01-13,2020-01-24,reuse,Second Co,REU,HID,changes 2020-01-13,took the label
HID,2020-01-06,2020-01-10,missing,Second Co,REU,HID,changes 2020-01-13,hidden under REU
DUP,2020-01-08,2020-01-14,duplicate,{NEW_CO},,,own knowledge,repeats OLD
"""


@pytest.fixture
def labelled():
    spells = data.membership_spells(table_from(LABELS, WEEKDAYS))
    return spells.assign(check=["flagged" if t in FLAGGED else "" for t in spells["ticker"]])


def read_changes(tmp_path, text=TICKER_CHANGES_CSV):
    return data.read_ticker_changes(save(tmp_path, "ticker_changes.csv", text))


def test_change_table_reads_sorted_with_dates_and_quoted_notes(tmp_path):
    changes = read_changes(tmp_path)
    assert list(changes.columns) == data.TICKER_CHANGE_COLUMNS
    assert [(r.ticker, f"{r.first_day:%Y-%m-%d}") for r in changes.itertuples()] == [
        ("DUP", "2020-01-08"),
        ("HID", "2020-01-06"),
        ("NEW", "2020-01-15"),
        ("OLD", "2020-01-06"),
        ("REU", "2020-01-06"),
        ("REU", "2020-01-13"),
    ]
    assert changes.loc[3, "note"] == "renamed NEW on 15 Jan, a Wednesday"  # the comma survives
    assert (changes.loc[0, "symbol"], changes.loc[0, "alt_symbols"]) == ("", "")


@pytest.mark.parametrize(
    "old, new, message",
    [
        ("ticker,first_day", "label,first_day", "unexpected columns"),
        (",rename,", ",renamed,", "unknown kind"),
        ("OLD,2020-01-06,2020-01-14", "OLD,2020-01-14,2020-01-06", "comes before"),
        ("REU,2020-01-13", "REU,2020-01-10", "overlaps"),
        (",First Co,", ",,", "must not be empty"),
        (f",duplicate,{NEW_CO},,", f",duplicate,{NEW_CO},NEW,", "only a duplicate"),
        (",reuse,First Co,REU,", ",reuse,First Co,,", "only a duplicate"),
        (",HID,changes", ",hid,changes", "not tickers"),
    ],
    ids=["header", "kind", "dates", "overlap", "company", "duplicate", "symbol", "label"],
)
def test_change_table_rejects_bad_rows(tmp_path, old, new, message):
    assert old in TICKER_CHANGES_CSV
    with pytest.raises(ValueError, match=message):
        read_changes(tmp_path, TICKER_CHANGES_CSV.replace(old, new, 1))


def test_committed_change_table_is_valid():
    # The table in reference/ passes the format checks; scripts/build_tickers.py checks
    # it against the spells, which need the downloaded data.
    changes = data.read_ticker_changes()
    assert len(changes) > 100
    assert set(changes["kind"]) == set(data.TICKER_CHANGE_KINDS)


def test_master_list_splits_spells_and_adds_missing_companies(tmp_path, labelled):
    master = data.master_list(labelled, read_changes(tmp_path), WEEKDAYS)
    assert list(master.columns) == data.MASTER_COLUMNS
    rows = [
        (
            r.ticker,
            None if pd.isna(r.spell) else int(r.spell),
            f"{r.first_day:%Y-%m-%d}",
            f"{r.last_day:%Y-%m-%d}",
            r.days,
            r.kind,
            r.company,
            r.symbol,
            r.alt_symbols,
            bool(r.shared_symbol),
        )
        for r in master.itertuples()
    ]
    assert rows == [
        ("AAA", 1, "2020-01-06", "2020-01-24", 15, "", "", "AAA", "", False),
        ("DUP", 1, "2020-01-08", "2020-01-14", 5, "duplicate", NEW_CO, "", "", False),
        # one company in two spells keeps one label: its symbol is not shared
        ("GAP", 1, "2020-01-06", "2020-01-09", 4, "", "", "GAP", "", False),
        ("GAP", 2, "2020-01-16", "2020-01-24", 7, "", "", "GAP", "", False),
        # a missing company has no spell, and shares REU with First Co
        ("HID", None, "2020-01-06", "2020-01-10", 5, "missing", "Second Co", "REU", "HID", True),
        # a rename: two labels, one company, one symbol
        ("NEW", 1, "2020-01-15", "2020-01-24", 8, "rename", NEW_CO, "NEW", "OLD", False),
        ("OLD", 1, "2020-01-06", "2020-01-14", 7, "rename", NEW_CO, "NEW", "OLD", False),
        # a reuse: one spell, split where the label passed to another company
        ("REU", 1, "2020-01-06", "2020-01-10", 5, "reuse", "First Co", "REU", "", True),
        ("REU", 1, "2020-01-13", "2020-01-24", 10, "reuse", "Second Co", "REU", "HID", True),
    ]


REU_ROWS = (
    "REU,2020-01-06,2020-01-10,reuse,First Co,REU,,changes 2020-01-13,the first company\n"
    "REU,2020-01-13,2020-01-24,reuse,Second Co,REU,HID,changes 2020-01-13,took the label\n"
)


@pytest.mark.parametrize(
    "old, new, message",
    [
        (REU_ROWS, "", "REU#1: flagged, but the change table has no row"),
        ("REU,2020-01-13,2020-01-24", "REU,2020-01-14,2020-01-24", "do not cover the spell"),
        ("NEW,2020-01-15,2020-01-24", "NEW,2020-01-14,2020-01-24", "not inside one spell"),
        ("HID,2020-01-06", "GAP,2020-01-06", "marked missing, but the file lists GAP"),
        (f",duplicate,{NEW_CO},,", f",checked,{NEW_CO},NEW,", "holds OLD and DUP at once"),
        ("REU,2020-01-06,2020-01-10", "REU,2020-01-06,2020-01-11", "lacks"),  # a Saturday
    ],
    ids=["flag", "gap", "outside", "missing", "twice", "day"],
)
def test_master_list_rejects_a_change_table_that_does_not_fit(
    tmp_path, labelled, old, new, message
):
    assert old in TICKER_CHANGES_CSV
    changes = read_changes(tmp_path, TICKER_CHANGES_CSV.replace(old, new, 1))
    with pytest.raises(ValueError, match=message):
        data.master_list(labelled, changes, WEEKDAYS)
