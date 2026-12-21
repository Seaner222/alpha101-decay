"""Phase 2, task 2.8: matching price files to SEC records, and the industry groups."""

import pandas as pd
import pytest

from alpha101 import industry
from alpha101.edgar import FILER_COLUMNS, NAME_COLUMNS
from alpha101.industry import (
    alike,
    gics_check,
    group_sizes,
    industry_groups,
    match_files,
    name_key,
    read_edgar_ciks,
    read_groups,
    ticker_key,
)

D = pd.Timestamp
NEWEST = D("2026-12-11")


@pytest.mark.parametrize(
    "name, key",
    [
        ("ABERCROMBIE & FITCH CO /DE/", "abercrombie and fitch"),
        ("PLANET FITNESS INC \\MD\\", "planet fitness"),
        ("Target Corp/MN", "target"),
        ("Viavi Solutions (JDS Uniphase until 2015)", "viavi solutions"),
        ("The Kroger Co.", "kroger"),
        ("Kohl's Corporation", "kohls"),
        ("Lowe\u2019s Companies, Inc.", "lowes"),
        ("Smith & Co", "smith"),
        ("AT&T INC.", "at and t"),
        ("E*TRADE Financial Corp", "e trade financial"),
        ("Theravance Holdings", "theravance"),
        ("", ""),
    ],
)
def test_name_key_drops_marks_punctuation_and_suffixes(name, key):
    assert name_key(name) == key


def test_ticker_key_writes_a_class_as_sec_and_tiingo_do():
    assert ticker_key(" brk.b ") == "BRK-B"
    assert ticker_key("BF-B") == "BF-B"


@pytest.mark.parametrize(
    "ours, theirs, same",
    [
        (["VF Corporation"], ["V F CORP /PA/"], True),  # the same letters
        (["Kohl's"], ["KOHLS Corp"], True),
        (["Molson Coors"], ["COORS ADOLPH CO"], True),  # a shared word
        (["Aimco"], ["APARTMENT INVESTMENT & MANAGEMENT CO"], False),
        (["First Solar"], ["FIRST HORIZON CORP"], False),  # only a generic word
        ([], ["ANY CORP"], False),
    ],
)
def test_alike_needs_a_word_that_is_not_generic(ours, theirs, same):
    assert alike(ours, theirs) is same


def write(path, text):
    path.write_bytes(text.encode("utf-8"))
    return path


def test_hand_table_reads_blank_numbers_as_missing(tmp_path):
    path = write(tmp_path / "hand.csv", "file,cik,note\nAAA,320193,checked\nBBB,,no record\n")
    hand = read_edgar_ciks(path)
    assert hand["file"].tolist() == ["AAA", "BBB"]
    assert str(hand["cik"].dtype) == "Int64"
    assert hand["cik"].iloc[0] == 320193 and pd.isna(hand["cik"].iloc[1])


def test_hand_table_absent_is_empty(tmp_path):
    hand = read_edgar_ciks(tmp_path / "none.csv")
    assert list(hand.columns) == industry.HAND_COLUMNS and hand.empty


@pytest.mark.parametrize(
    "text, problem",
    [
        ("file,cik\nAAA,1\n", "columns"),
        ("file,cik,note\nAAA,1,a\nAAA,2,b\n", "twice"),
        ("file,cik,note\nAAA,1, \n", "note"),
        ("file,cik,note\nAAA,12a,a\n", "digits"),
    ],
)
def test_hand_table_with_a_problem_raises(tmp_path, text, problem):
    with pytest.raises(ValueError, match=problem):
        read_edgar_ciks(write(tmp_path / "hand.csv", text))


# A small made-up world: price files, their membership rows, SEC's records and names.


def source(file, company=None, first="2012-01-03", last="2016-06-30", end=NEWEST,
           kind="label", symbol=None):
    return {"vendor": file, "symbol": symbol or file, "company": company, "kind": kind,
            "first_day": D(first), "last_day": D(last), "end": D(end)}


def filer(cik, name, sic="2834", tickers="", first="2000-01-03", report="2026-11-02"):
    row = dict.fromkeys(FILER_COLUMNS, "")
    row.update(cik=cik, name=name, sic=sic, sic_description=f"code {sic}", tickers=tickers,
               first_filed=D(first), last_filed=D(report), last_report=D(report))
    return row


def name(cik, text, start=None, end=None):
    return {"cik": cik, "name": text, "start": D(start) if start else pd.NaT,
            "end": D(end) if end else pd.NaT}


SOURCES = pd.DataFrame([
    source("AAA", "Alpha Corp"),
    source("BBB", "Beta Inc"),
    source("CCC", "Gamma Foods"),
    source("DDD", "Delta Air"),
    source("EEE", "Epsilon Labs", end="2016-07-01"),  # no longer trades
    source("FFF", "Phi Group"),
    source("GGG", "Gemini"),
    source("HHH", "Eta Stores"),
    source("III", "Iota Mines"),
    source("JJJ", "Kappa Holdings", kind="checked"),
    source("KKK", "Lambda"),
    source("LLL", None, last="2015-03-20", end="2015-03-27"),
    source("MMM", "Mu"),
    {"vendor": None, "symbol": "ZZZ", "company": "Never priced", "kind": "missing",
     "first_day": D("2012-01-03"), "last_day": D("2013-01-02"), "end": pd.NaT},
])
FILERS = pd.DataFrame([
    filer(1, "ALPHA CORP", "3571", "AAA"),
    filer(2, "BETA INC", "2834", "BBB"),
    filer(3, "GAMMA FOODS CO", "2000", "CCC"),
    filer(4, "OMEGA SHIPPING", "4400", "DDD"),
    filer(5, "EPSILON LABS INC", "2836", report="2016-05-01"),
    filer(6, "NEW EPSILON", "7372", "EEE"),  # took the label after the company left
    filer(7, "PHI GROUP", "6021", first="1999-01-04"),
    filer(8, "GEMINI CORP", "1311"),
    filer(9, "GEMINI INC", "1381"),
    filer(10, "ETA STORES INC", "5311"),
    filer(11, "OLD ETA", "5331"),
    filer(12, "IOTA MINES", "1000", report="2005-03-01"),
    filer(13, "KAPPA HOLDINGS", "6331", "JJJ"),
    filer(14, "LAMBDA", "4911", "KKK"),
    filer(15, "NU PARTNERS", "3674"),
    filer(16, "MU", "2086", "MMM"),
    filer(17, "OTHER", "9999", "MMM"),
    filer(18, "EPSILON LABS INC", "8731"),  # took the name after EEE's company left
])
NAMES = pd.DataFrame([
    name(1, "ALPHA CORP"),
    name(2, "BETA INC"),
    name(3, "GAMMA FOODS CO"),
    name(4, "OMEGA SHIPPING"),
    name(5, "EPSILON LABS INC"),
    name(6, "NEW EPSILON"),
    name(7, "PHI GROUP"),
    name(8, "GEMINI CORP"),
    name(9, "GEMINI INC"),
    name(10, "ETA STORES INC", start="2012-01-02"),
    name(11, "ETA STORES", end="2011-12-30"),  # its name until the day before the spell
    name(11, "OLD ETA", start="2011-12-30"),
    name(12, "IOTA MINES"),
    name(13, "KAPPA HOLDINGS"),
    name(14, "LAMBDA"),
    name(15, "NU PARTNERS"),
    name(16, "MU"),
    name(17, "OTHER"),
    name(18, "ZETA RESEARCH", end="2016-12-31"),
    name(18, "EPSILON LABS INC", start="2016-12-31"),
])
CHANGES = pd.DataFrame([
    {"date": D("2015-03-23"), "added": "XYZ", "added_name": "Xyz", "removed": "LLL",
     "removed_name": "Nu Partners"},
    {"date": D("2010-05-03"), "added": "LLL", "added_name": "Someone Earlier", "removed": "",
     "removed_name": ""},
    {"date": D("2005-06-01"), "added": "", "added_name": "", "removed": "LLL",
     "removed_name": "Gemini"},  # an earlier holder of the label
])
LISTED = pd.DataFrame({"ticker": ["AAA", "BBB", "FFF", "MMM"], "cik": [1, 20, 7, 16]})
FILES = ["AAA", "BBB", "CCC", "DDD", "EEE", "FFF", "GGG", "HHH", "III", "JJJ", "KKK", "LLL",
         "MMM"]


def hand_table(rows=()):
    table = pd.DataFrame(list(rows), columns=industry.HAND_COLUMNS)
    table["cik"] = table["cik"].astype("Int64")
    return table


def match(hand=None, files=FILES, sources=SOURCES):
    labels = match_files(files, sources, FILERS, NAMES, CHANGES, LISTED,
                         hand if hand is not None else hand_table())
    return labels.set_index("file")


def test_each_way_finds_the_right_record():
    labels = match()
    found = {file: (row["how"], None if pd.isna(row["cik"]) else int(row["cik"]))
             for file, row in labels.iterrows()}
    assert found == {
        "AAA": ("ticker", 1),  # the list agrees
        "BBB": ("", None),  # the list gives another record
        "CCC": ("ticker", 3),  # not on the list, and the names are alike
        "DDD": ("", None),  # not on the list, and the names are not alike
        "EEE": ("name", 5),  # a dead label is not looked up by ticker, and 18 took the
        # company's name only after the company left the index
        "FFF": ("listed", 7),  # no record lists the label
        "GGG": ("", None),  # two records with the name
        "HHH": ("name", 10),  # the other record dropped the name before the spell
        "III": ("", None),  # its record filed no report during the spell
        "JJJ": ("", None),  # found under a later company's label
        "KKK": ("ticker", 14),
        "LLL": ("name", 15),  # by the name Wikipedia gives when it left, not an earlier
        # holder's
        "MMM": ("listed", 16),  # two records list the label; the list picks one
    }


def test_undecided_files_say_why():
    notes = match()["note"]
    assert "Wikipedia gives 20" in notes["BBB"]
    assert "are not like" in notes["DDD"]
    assert notes["GGG"].startswith("2 records (8, 9)")
    assert notes["III"].startswith("no record")
    assert "task 1.4" in notes["JJJ"]
    assert (match()["note"][["AAA", "EEE", "FFF"]] == "").all()


def test_a_decided_file_carries_its_record():
    labels = match()
    row = labels.loc["AAA"]
    assert (row["sec_name"], row["sic"], row["sic_description"]) == ("ALPHA CORP", "3571",
                                                                      "code 3571")
    assert row["listed_cik"] == 1 and pd.isna(labels.loc["CCC", "listed_cik"])
    assert labels.loc["BBB", "sic"] == "" and labels.loc["BBB", "sec_name"] == ""
    assert str(labels["cik"].dtype) == "Int64" and str(labels["listed_cik"].dtype) == "Int64"
    assert list(labels.reset_index().columns) == industry.LABEL_COLUMNS


def test_the_hand_table_comes_first():
    hand = hand_table([("AAA", 2, "checked by hand"), ("BBB", pd.NA, "no record at SEC")])
    labels = match(hand)
    assert (labels.loc["AAA", "how"], labels.loc["AAA", "cik"]) == ("hand", 2)
    assert labels.loc["AAA", "note"] == "checked by hand"
    assert labels.loc["BBB", "how"] == "hand" and pd.isna(labels.loc["BBB", "cik"])
    assert labels.loc["BBB", "sic"] == ""


def test_a_hand_row_for_no_price_file_raises():
    with pytest.raises(ValueError, match="not price files"):
        match(hand_table([("QQQ", 1, "typo")]))


def test_a_hand_row_without_a_record_raises():
    with pytest.raises(ValueError, match="has no record"):
        match(hand_table([("AAA", 99, "no such record")]))


@pytest.mark.parametrize("days, found", [(7, ("ticker", 6)), (8, ("name", 5))])
def test_a_label_is_live_within_a_week_of_the_newest_file(days, found):
    # A file that ends within a week of the newest still trades, so its label is looked up
    # by ticker: EEE's finds the record that took it, whose names share Epsilon.
    sources = SOURCES.copy()
    sources.loc[sources["vendor"] == "EEE", "end"] = NEWEST - pd.Timedelta(days=days)
    row = match(sources=sources).loc["EEE"]
    assert (row["how"], int(row["cik"])) == found


def test_groups_cut_the_code_at_each_level():
    labels = pd.DataFrame({"file": ["A", "B", "C", "D"], "sic": ["2834", "2836", "0100", ""]})
    groups = industry_groups(labels)
    assert groups["sector"].to_dict() == {"A": "28", "B": "28", "C": "01"}
    assert groups["industry"].to_dict() == {"A": "283", "B": "283", "C": "010"}
    assert groups["subindustry"].to_dict() == {"A": "2834", "B": "2836", "C": "0100"}


def test_saved_groups_keep_leading_zeros(tmp_path):
    path = write(tmp_path / "industry.csv", "file,cik,sic\nA,1,0100\nB,2,\n")
    assert read_groups(path)["sector"].to_dict() == {"A": "01"}


def test_group_sizes_count_member_days():
    member = pd.DataFrame(
        [[True, True, True, True], [True, False, True, False], [True, True, False, False]],
        columns=["A", "B", "C", "D"],
    )
    groups = pd.Series({"A": "x", "B": "x", "C": "y"})  # D has no label
    sizes = group_sizes(groups, member)
    assert sizes == {"groups": 2.0, "per_group": 1.5, "alone": 3 / 8, "unlabelled": 1 / 8}


def test_gics_check_finds_each_sic_sectors_usual_gics_sector():
    labels = pd.DataFrame({
        "file": ["A", "B", "C", "D", "E", "BRK-B", "T1", "T2"],
        "sic": ["2834", "2836", "2833", "6021", "", "6331", "7389", "7372"],
    })
    codes = pd.DataFrame({
        "ticker": ["A", "B", "C", "D", "E", "BRK.B", "T1", "T2", "Z"],
        "sector": ["Health Care", "Health Care", "Materials", "Financials", "Energy",
                   "Financials", "Information Technology", "Financials", "Utilities"],
    })
    check = gics_check(labels, codes).set_index("file")
    assert list(check.index) == ["A", "B", "C", "D", "BRK-B", "T1", "T2"]
    assert check["sic_sector"].tolist() == ["28", "28", "28", "60", "63", "73", "73"]
    assert check.loc["C", "usual"] == "Health Care"
    assert check.loc["BRK-B", "gics"] == "Financials"
    assert check.loc["T1", "usual"] == "Financials"  # a tie goes to the first alphabetically
