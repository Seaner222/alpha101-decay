"""Phase 1, task 1.1: the membership file expands into a dates x tickers table."""

import re

import pandas as pd
import pytest

from alpha101 import data

# Five change rows. ZZZ leaves before the span starts, and 9 Jan 2010 is a Saturday.
CSV = """date,tickers
2009-12-28,"AAA,BBB,ZZZ"
2009-12-30,"AAA,BBB,CCC"
2010-01-06,"AAA,BBB,DDD"
2010-01-09,"AAA,DDD,EEE"
2010-01-13,"AAA,DDD,EEE,FFF"
"""
SPAN = pd.bdate_range("2010-01-04", "2010-01-13")  # Monday 4 Jan to Wednesday 13 Jan


@pytest.fixture
def changes(tmp_path):
    path = tmp_path / "membership.csv"
    path.write_text(CSV, encoding="utf-8")
    return data.read_membership(path)


def members_by_day(table):
    return {f"{day:%Y-%m-%d}": set(table.columns[row.to_numpy()]) for day, row in table.iterrows()}


def test_read_gives_one_member_list_per_change_date(changes):
    expected_dates = ["2009-12-28", "2009-12-30", "2010-01-06", "2010-01-09", "2010-01-13"]
    assert list(changes.index) == list(pd.to_datetime(expected_dates))
    assert changes.loc[pd.Timestamp("2010-01-06")] == ["AAA", "BBB", "DDD"]


def test_each_day_takes_the_latest_row_on_or_before_it(changes):
    table = data.membership_table(changes, SPAN)
    assert members_by_day(table) == {
        "2010-01-04": {"AAA", "BBB", "CCC"},  # Mon: the 30 Dec row, from before the span
        "2010-01-05": {"AAA", "BBB", "CCC"},
        "2010-01-06": {"AAA", "BBB", "DDD"},  # Wed: a change counts from its own date
        "2010-01-07": {"AAA", "BBB", "DDD"},
        "2010-01-08": {"AAA", "BBB", "DDD"},
        "2010-01-11": {"AAA", "DDD", "EEE"},  # Mon: Saturday's row counts from here
        "2010-01-12": {"AAA", "DDD", "EEE"},
        "2010-01-13": {"AAA", "DDD", "EEE", "FFF"},
    }


def test_table_is_true_false_with_one_column_per_member(changes):
    table = data.membership_table(changes, SPAN)
    assert (table.dtypes == bool).all()
    assert list(table.columns) == ["AAA", "BBB", "CCC", "DDD", "EEE", "FFF"]  # no ZZZ


@pytest.mark.parametrize(
    "start, end",
    [("2009-12-24", "2010-01-05"), ("2010-01-04", "2010-01-14")],
    ids=["before-first-row", "after-last-row"],
)
def test_days_outside_the_file_raise(changes, start, end):
    with pytest.raises(ValueError, match="membership is known only"):
        data.membership_table(changes, pd.bdate_range(start, end))


def test_download_is_pinned_to_a_commit():
    # A branch name would let a rerun fetch a different file; a commit cannot.
    assert re.fullmatch(r"[0-9a-f]{40}", data.MEMBERSHIP_COMMIT)
    assert f"/{data.MEMBERSHIP_COMMIT}/" in data.MEMBERSHIP_URL


def test_download_reuses_a_saved_copy(tmp_path, monkeypatch):
    saved = tmp_path / "membership.csv"
    saved.write_text(CSV, encoding="utf-8")

    def no_network(*args, **kwargs):
        raise AssertionError("downloaded although a copy was saved")

    monkeypatch.setattr(data.requests, "get", no_network)
    assert data.download_membership(saved) == saved
