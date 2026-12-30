"""Task 1.6: the rows' coverage, the member-days by period, the missing names and the
constant universe; and task 3.7's random picks of a universe. Every test runs offline on
small made-up tables."""

import numpy as np
import pandas as pd
import pytest

from alpha101 import config, universe

# Six trading days across two years.
DAYS = pd.DatetimeIndex(
    ["2013-12-30", "2013-12-31", "2014-01-02", "2014-01-03", "2014-01-06", "2014-01-07"],
    name="date",
)


def source(ticker, first, last, kind="label", vendor=None, company="", note=""):
    return {
        "ticker": ticker,
        "first_day": pd.Timestamp(first),
        "last_day": pd.Timestamp(last),
        "company": company,
        "kind": kind,
        "vendor": ticker.replace(".", "-") if vendor is None else vendor,
        "note": note,
    }


def sources_of(*rows):
    return pd.DataFrame(list(rows))


def years(days=DAYS):
    return pd.Series(days.year, index=days)


# Each row's part.


def test_a_row_has_prices_only_if_its_kind_is_priced_and_its_file_is_in_the_tables():
    sources = sources_of(
        source("AAA", "2013-12-30", "2014-01-07"),
        source("BBB", "2013-12-30", "2014-01-07", kind="relabel", vendor="BBX"),
        source("CCC", "2013-12-30", "2014-01-07", kind="check", vendor="AAA"),
        source("DDD", "2013-12-30", "2014-01-07"),
        source("EEE", "2013-12-30", "2014-01-07"),
        source("FFF", "2013-12-30", "2014-01-07", kind="reused", vendor=""),
        source("GGG", "2013-12-30", "2014-01-07", kind="check", vendor="GGG"),
    )
    status = universe.row_status(sources, files=["AAA", "BBX"], waiting=["AAA", "DDD", "GGG"])
    # CCC asks for a file in the tables, but whose prices it holds on CCC's days is still
    # to check, so CCC waits; EEE's label is neither in the tables nor waiting: Tiingo gave
    # nothing.
    assert list(status) == ["prices", "prices", "waiting", "waiting", "none", "none", "waiting"]


# Member-days by period.


def test_member_days_split_each_row_by_period_and_count_empty_cells_as_none():
    sources = sources_of(
        source("AAA", "2013-12-31", "2014-01-06"),
        source("BBB", "2013-12-30", "2014-01-02", kind="missing", vendor=""),
        source("CCC", "2014-01-03", "2014-01-07"),
    )
    status = pd.Series(["prices", "none", "waiting"])
    close = pd.DataFrame({"AAA": [1.0, 2.0, np.nan, 4.0, 5.0, 6.0]}, index=DAYS)
    counts = universe.member_days(sources, status, close, years())
    got = {(r.row, r.period, r.part): r.days for r in counts.itertuples()}
    assert got == {
        (0, 2013, "prices"): 1,
        (0, 2014, "prices"): 2,
        (0, 2014, "none"): 1,  # the empty cell on 2 Jan
        (1, 2013, "none"): 2,
        (1, 2014, "none"): 1,
        (2, 2014, "waiting"): 3,
    }
    assert list(dict.fromkeys(counts["period"])) == [2013, 2014]


def test_member_days_count_only_the_periods_days_and_skip_rows_outside_them():
    sources = sources_of(
        source("AAA", "2013-12-02", "2014-01-02"),  # starts before the first day counted
        source("BBB", "2014-01-04", "2014-01-05"),  # a weekend: no trading day
        source("CCC", "2014-02-03", "2014-03-03"),  # after the last day counted
    )
    status = pd.Series(["prices", "prices", "none"])
    close = pd.DataFrame({"AAA": 1.0, "BBB": 1.0}, index=DAYS)
    counts = universe.member_days(sources, status, close, years()[1:])
    assert counts[["row", "period", "part", "days"]].values.tolist() == [
        [0, 2013, "prices", 1],
        [0, 2014, "prices", 1],
    ]


def test_coverage_gives_each_periods_parts_and_shares():
    counts = pd.DataFrame(
        [(0, 2013, "prices", 6), (1, 2013, "none", 2), (0, 2014, "prices", 3), (2, 2014, "waiting", 1)],
        columns=universe.COUNT_COLUMNS,
    )
    table = universe.coverage(counts)
    assert list(table.index) == [2013, 2014]
    assert list(table["member_days"]) == [8, 4]
    assert list(table["waiting"]) == [0, 1]
    assert table.loc[2013, "share_prices"] == pytest.approx(0.75)
    assert table.loc[2014, "share_waiting"] == pytest.approx(0.25)
    shares = table[[f"share_{part}" for part in universe.COVERAGE_PARTS]].sum(axis=1)
    assert shares.to_numpy() == pytest.approx([1.0, 1.0])


def test_a_company_counts_once_a_period_and_has_prices_if_any_of_its_days_do():
    sources = sources_of(
        source("OLD", "2013-12-30", "2013-12-31", company="Renamed Co"),
        source("NEW", "2014-01-02", "2014-01-07", vendor="OLD", company="Renamed Co"),
        source("XXX", "2013-12-30", "2014-01-07", kind="missing", vendor=""),
        source("YYY", "2013-12-30", "2013-12-31"),
        source("YYY", "2014-01-06", "2014-01-07"),  # the same company, back in the index
    )
    status = pd.Series(["prices", "prices", "none", "prices", "prices"])
    close = pd.DataFrame(
        {"OLD": 1.0, "YYY": [np.nan, np.nan, np.nan, np.nan, 1.0, 1.0]}, index=DAYS
    )
    counts = universe.member_days(sources, status, close, years())
    table = universe.names_with_prices(counts, sources)
    assert table.loc[2013].to_dict() == {"names": 3, "with_prices": 1}  # YYY's days are empty
    assert table.loc[2014].to_dict() == {"names": 3, "with_prices": 2}


def test_members_a_day_counts_the_rows_in_the_index_each_day():
    sources = sources_of(
        source("AAA", "2013-12-30", "2014-01-07"),
        source("BBB", "2013-12-31", "2014-01-02"),
        source("CCC", "2014-01-04", "2014-01-06"),  # starts on a weekend
        source("DDD", "2013-01-02", "2013-12-30"),  # ends on the first day counted
    )
    counts = universe.members_a_day(sources, DAYS)
    assert counts.tolist() == [2, 2, 2, 1, 2, 1]


def test_window_of_names_each_days_window_and_refuses_overlaps():
    windows = {"first": ("2013-12-30", "2013-12-31"), "second": ("2014-01-03", "2014-01-06")}
    label = universe.window_of(DAYS, windows)
    assert label.to_dict() == {
        DAYS[0]: "first", DAYS[1]: "first", DAYS[3]: "second", DAYS[4]: "second"
    }
    with pytest.raises(ValueError, match="shares days"):
        universe.window_of(DAYS, {"a": ("2013-12-30", "2014-01-02"), "b": ("2014-01-02", "2014-01-07")})


def test_the_windows_cover_the_study_without_gaps_or_overlaps():
    days = pd.bdate_range(config.STUDY_START, config.STUDY_END)
    label = universe.window_of(days, config.WINDOWS)
    assert len(label) == len(days)
    assert list(dict.fromkeys(label)) == list(config.WINDOWS)


# The missing names.


def test_missing_names_list_rows_without_prices_with_their_reason_and_days():
    sources = sources_of(
        source("AAA", "2013-12-30", "2014-01-07"),
        source("BBB", "2013-12-30", "2014-01-02", kind="reused", vendor="", note="sold"),
        source("CCC", "2014-01-02", "2014-01-07"),
        source("DDD", "2013-12-30", "2013-12-31", kind="check", vendor="DDD"),
        source("EEE", "2013-12-30", "2014-01-07", kind="check", vendor="EEE"),
        source("FFF", "2013-12-30", "2014-01-07"),
        source("GGG", "2014-01-04", "2014-01-05", kind="missing", vendor=""),  # no trading day
    )
    status = pd.Series(["prices", "none", "waiting", "waiting", "waiting", "none", "none"])
    close = pd.DataFrame({"AAA": 1.0}, index=DAYS)
    counts = universe.member_days(sources, status, close, years())
    table = universe.missing_names(sources, status, counts, saved=["EEE"])
    assert list(table["ticker"]) == ["FFF", "BBB", "EEE", "CCC", "DDD"]
    assert list(table["status"]) == ["none", "none", "waiting", "waiting", "waiting"]
    reasons = dict(zip(table["ticker"], table["reason"]))
    assert reasons == {
        "FFF": "Tiingo has no prices under its label",
        "BBB": universe.SOURCE_KINDS["reused"],
        "EEE": "saved, its prices still to check",
        "CCC": "still to download",
        "DDD": "still to download, then to check",
    }
    assert table.loc[table["ticker"] == "BBB", ["days_2013", "days_2014", "note"]].values.tolist() == [
        [2, 1, "sold"]
    ]


# The constant universe.


def test_a_constant_file_is_a_member_on_every_day_of_the_span():
    member = pd.DataFrame(
        {
            "ALL": True,
            "LATE": [False, True, True, True, True, True],
            "GAP": [True, True, False, True, True, True],
            "EARLY": [True, True, True, True, True, False],
        },
        index=DAYS,
    )
    assert universe.constant_files(member, DAYS[0], DAYS[-1]) == ["ALL"]
    assert universe.constant_files(member, DAYS[1], DAYS[-2]) == ["ALL", "LATE", "EARLY"]
    with pytest.raises(ValueError, match="no days"):
        universe.constant_files(member, "2015-01-01", "2015-12-31")


def test_the_constant_universe_names_each_files_tickers_company_and_empty_days():
    sources = sources_of(
        source("OLD", "2013-12-30", "2014-01-02", vendor="NEW", company="Renamed Co"),
        source("NEW", "2014-01-03", "2014-01-07", company="Renamed Co"),
        source("AAA", "2013-12-30", "2014-01-07"),
        source("DD", "2013-12-30", "2013-12-31"),  # a ticker that comes back
        source("DWDP", "2014-01-02", "2014-01-03", kind="checked", vendor="DD"),
        source("DD", "2014-01-06", "2014-01-07"),
    )
    close = pd.DataFrame(
        {"NEW": 1.0, "AAA": [1.0, np.nan, 1.0, 1.0, np.nan, 1.0], "DD": 1.0}, index=DAYS
    )
    table = universe.constant_universe(["NEW", "AAA", "DD"], sources, close, DAYS[0], DAYS[-1])
    assert table.values.tolist() == [
        ["NEW", "OLD NEW", "Renamed Co", 0],
        ["AAA", "AAA", "", 2],
        ["DD", "DD DWDP DD", "", 0],
    ]


def test_constant_holders_join_a_companys_rows_whatever_their_files():
    sources = sources_of(
        source("OLD", "2013-12-30", "2014-01-02", kind="reused", vendor="", company="Joined Co"),
        source("NEW", "2014-01-03", "2014-01-07", company="Joined Co"),
        source("AAA", "2013-12-30", "2014-01-07"),
        source("BBB", "2013-12-31", "2014-01-07"),
    )
    status = pd.Series(["none", "prices", "prices", "prices"])
    table = universe.constant_holders(sources, status, DAYS)
    # Joined Co was always in the index, but Tiingo has prices for its second row only.
    assert table.values.tolist() == [["AAA", "AAA", "AAA", 0], ["Joined Co", "OLD NEW", "NEW", 3]]


# Task 3.7: random picks of a universe.


def picked_from() -> pd.DataFrame:
    """Twelve files on the six days: K and L join on the third day, and C leaves on the
    fifth."""
    table = pd.DataFrame(True, index=DAYS, columns=list("ABCDEFGHIJKL"))
    table.loc[: DAYS[1], ["K", "L"]] = False
    table.loc[DAYS[4] :, "C"] = False
    return table


def test_each_pick_holds_size_files_of_each_days_universe():
    table = picked_from()
    runs = universe.random_picks(table, size=5, picks=40, seed=1)
    # One run for each stretch of days with the same files.
    assert [(rows.start, rows.stop) for rows, _ in runs] == [(0, 2), (2, 4), (4, 6)]
    for rows, held in runs:
        assert held.shape == (12, 40) and held.dtype == bool
        assert (held.sum(axis=0) == 5).all()
        assert not held[~table.iloc[rows.start].to_numpy()].any()


def test_a_pick_changes_only_as_far_as_the_universe_does():
    runs = universe.random_picks(picked_from(), size=5, picks=40, seed=1)
    before, joined, left = (held for _, held in runs)
    # K and L join: a pick can only take them in, each for a file it held.
    came, went = joined & ~before, before & ~joined
    assert came[10:].any() and not came[:10].any()
    assert (came.sum(axis=0) == went.sum(axis=0)).all()
    # C leaves: a pick that held it takes one file in its place, and the others stay as
    # they were.
    held_c = joined[2]
    assert 0 < held_c.sum() < 40
    assert (left[:, ~held_c] == joined[:, ~held_c]).all()
    came, went = left & ~joined, joined & ~left
    assert (came[:, held_c].sum(axis=0) == 1).all()
    assert went[2, held_c].all() and (went[:, held_c].sum(axis=0) == 1).all()


def test_every_file_and_every_pair_can_be_picked_alike():
    table = pd.DataFrame(True, index=DAYS[:1], columns=list("ABCDEFGH"))
    ((_, held),) = universe.random_picks(table, size=2, picks=4000, seed=3)
    # 2 of 8 files: each is in a quarter of the picks, give or take 0.007, and each of the
    # 28 pairs is 143 of the 4,000 picks, give or take 12.
    np.testing.assert_allclose(held.mean(axis=1), 0.25, atol=0.03)
    _, counts = np.unique(held, axis=1, return_counts=True)
    assert len(counts) == 28 and counts.min() > 90 and counts.max() < 200


def test_random_picks_follow_their_seed():
    table = picked_from()
    one, again, other = (universe.random_picks(table, 5, 40, seed=s) for s in (1, 1, 2))
    assert all((a == b).all() for (_, a), (_, b) in zip(one, again))
    assert any((a != b).any() for (_, a), (_, b) in zip(one, other))
    # As many files as a day has: the pick is the day's universe.
    held = universe.random_picks(table, 10, 3)[0][1]
    assert (held == table.iloc[0].to_numpy()[:, None]).all()


def test_random_picks_check_their_numbers():
    table = picked_from()
    for size, picks in ((0, 1), (1, 0)):
        with pytest.raises(ValueError, match="1 or more"):
            universe.random_picks(table, size, picks)
    with pytest.raises(ValueError, match="fewer than 11 files"):
        universe.random_picks(table, 11, 1)  # the first two days have 10
