"""Task 1.5: the trading calendar, the rebuilt adjustment, the fix table, the screen and
the tables. Every test runs offline on small made-up price files."""

import numpy as np
import pandas as pd
import pytest

from alpha101 import clean, config


def prices(closes, dividends=None, splits=None, start="2024-01-02", days=None):
    """A price file from its closes, on consecutive weekdays unless days are given. Open,
    high and low sit around the close, so that no day is frozen by accident."""
    closes = np.asarray(closes, dtype=float)
    n = len(closes)
    index = pd.DatetimeIndex(days if days is not None else pd.bdate_range(start, periods=n),
                             name="date")
    frame = pd.DataFrame(
        {
            "close": closes,
            "high": closes * 1.02,
            "low": closes * 0.97,
            "open": closes * 0.99,
            "volume": np.arange(1, n + 1) * 1000.0,
            "divCash": dividends if dividends is not None else np.zeros(n),
            "splitFactor": splits if splits is not None else np.ones(n),
        },
        index=index,
    )
    return frame


def adjusted_returns(frame, factor):
    adjusted = frame["close"] * factor
    return (adjusted / adjusted.shift() - 1).to_numpy()[1:]


# The rebuilt adjustment.


def test_an_event_changes_the_adjusted_return_of_its_own_day_alone():
    # A 2-for-1 split on day 2 and a $1 dividend on day 3, at unchanged values.
    frame = prices([100, 102, 51, 50, 49.5], dividends=[0, 0, 0, 1, 0], splits=[1, 1, 2, 1, 1])
    factor = clean.price_factor(frame["close"], frame["divCash"], frame["splitFactor"])
    assert factor.iloc[-1] == 1.0
    assert factor.to_numpy() == pytest.approx([25 / 51, 25 / 51, 50 / 51, 1, 1])
    # The day's adjusted return is (close + dividend) x split / close before - 1.
    assert adjusted_returns(frame, factor) == pytest.approx([0.02, 0.0, 0.0, -0.01])


def test_the_factor_steps_by_the_rule_from_each_day_to_the_next():
    frame = prices([40, 41, 20.6, 20, 21, 7.1], dividends=[0, 0.3, 0, 0.5, 0, 0],
                   splits=[1, 1, 2, 1, 1, 3])
    factor = clean.price_factor(frame["close"], frame["divCash"], frame["splitFactor"])
    step = (factor.shift() / factor).to_numpy()[1:]
    rule = frame["close"] / (frame["close"] + frame["divCash"]) / frame["splitFactor"]
    assert step == pytest.approx(rule.to_numpy()[1:])
    assert factor.iloc[-1] == 1.0


def test_volume_is_adjusted_for_splits_alone():
    factor = clean.volume_factor(pd.Series([1, 1, 2, 1, 1.5, 1.0]))
    assert factor.tolist() == pytest.approx([3, 3, 1.5, 1.5, 1, 1])


def test_rule_misses_finds_an_unapplied_dividend_and_a_jump_without_an_event():
    frame = prices([30, 31, 32, 33, 34, 35], dividends=[0, 0, 0.4, 0, 0, 0])
    factor = clean.price_factor(frame["close"], frame["divCash"], frame["splitFactor"])
    assert clean.rule_misses(frame.assign(adjClose=frame["close"] * factor)).empty
    broken = factor.copy()
    broken.iloc[:2] = factor.iloc[2]  # the dividend on day 2 is listed but not applied
    broken.iloc[4] = broken.iloc[4] * 1.001  # and day 4's factor jumps with no event
    misses = clean.rule_misses(frame.assign(adjClose=frame["close"] * broken))
    assert [f"{d:%Y-%m-%d}" for d in misses["date"]] == ["2024-01-04", "2024-01-08", "2024-01-09"]
    assert misses.loc[0, "dividend"] == 0.4


# The trading calendar.


def test_the_calendar_is_the_union_of_the_files_days():
    a = prices([1, 2, 3, 4, 5])  # Tuesday 2 Jan 2024 to Monday 8 Jan
    b = prices([1, 2, 3, 4], days=a.index.delete(2))  # no row on Thursday 4 Jan
    days = clean.trading_days({"A": a, "B": b}, start="2024-01-01", end="2024-12-31")
    assert days.equals(a.index)
    assert days.name == "date"
    # Days outside the span are left out.
    assert len(clean.trading_days({"A": a, "B": b}, start="2024-01-03", end="2024-01-05")) == 3


def test_the_calendar_refuses_a_weekend_or_a_stray_day():
    a = prices([1, 2, 3, 4, 5])
    saturday = prices([1, 2], days=pd.DatetimeIndex(["2024-01-05", "2024-01-06"]))
    with pytest.raises(ValueError, match="2024-01-06 is a weekend day"):
        clean.trading_days({"A": a, "S": saturday}, start="2024-01-01", end="2024-12-31")
    # Three files span Thursday 4 Jan, and only one has a row for it.
    b = prices([1, 2, 3, 4], days=a.index.delete(2))
    c = prices([1, 2, 3, 4], days=a.index.delete(2))
    with pytest.raises(ValueError, match="2024-01-04: only 1 of the 3 files"):
        clean.trading_days({"A": a, "B": b, "C": c}, start="2024-01-01", end="2024-12-31")


# The fix table.

HEADER = "file,date,fix,dividend,split,was_dividend,was_split,note\n"


def write_fixes(tmp_path, lines):
    path = tmp_path / "price_fixes.csv"
    path.write_text(HEADER + "".join(f"{line}\n" for line in lines))
    return path


def test_the_fix_table_reads_back_sorted_with_numbers(tmp_path):
    path = write_fixes(
        tmp_path,
        [
            'ZZZ,2024-01-03,keep,,,0.5,1,"a real dividend"',
            'BRK-B,2024-01-05,set,1.25,1,0,1,"cash the file leaves out"',
            'AAA,2024-01-04,spinoff,,,0,1.2,"a spin-off filed as a split"',
            'AAA,2024-01-04,blank,,,0,1.2,"its value is unknown"',
            'AAA,2024-01-02,drop,,,7,1,"never paid"',
        ],
    )
    table = clean.read_price_fixes(path)
    assert table[["file", "fix"]].values.tolist() == [
        ["AAA", "drop"], ["AAA", "blank"], ["AAA", "spinoff"], ["BRK-B", "set"], ["ZZZ", "keep"]
    ]
    assert table["date"].dtype.kind == "M"
    assert table.loc[3, ["dividend", "split"]].tolist() == [1.25, 1.0]
    assert table["dividend"].isna().sum() == 4


def test_the_fix_table_names_every_bad_row(tmp_path):
    path = write_fixes(
        tmp_path,
        [
            'AAA,2024-01-02,mend,,,0,1,"unknown fix"',
            'BBB,2024-01-02,set,,,0,1,"no numbers"',
            'CCC,2024-01-02,keep,1,1,0.5,1,"numbers on a keep"',
            'DDD,2024-01-02,drop,,,0,1,"nothing listed"',
            'EEE,2024-01-02,spinoff,,,0.5,1,"no split"',
            'FFF,2024-01-02,keep,,,0.5,1," "',
            'GGG,2024-01-02,keep,,,0.5,1,"once"',
            'GGG,2024-01-02,drop,,,0.5,1,"twice"',
            'hhh q,2024-01-02,keep,,,0.5,1,"not a label"',
            'III,2024-01-02,keep,,,x,1,"not a number"',
            'JJJ,2024-01-02,keep,,,,1,"no was_dividend"',
            'KKK,2024-01-02,set,-1,1,0,1,"negative"',
            'LLL,2024-01-02,keep,,,0.5,1,"fine"',
            'LLL,2024-01-02,blank,,,0.5,1,"also fine: one event decision and one blank"',
        ],
    )
    with pytest.raises(ValueError) as error:
        clean.read_price_fixes(path)
    message = str(error.value)
    assert "12 problems" in message
    for part in (
        "AAA on 2024-01-02: unknown fix 'mend'",
        "BBB on 2024-01-02: set rows, and only those",
        "CCC on 2024-01-02: set rows, and only those",
        "DDD on 2024-01-02: the file lists no event to drop",
        "EEE on 2024-01-02: a spinoff row needs a listed split",
        "FFF on 2024-01-02: the note must not be empty",
        "GGG on 2024-01-02: decided more than once",
        "'hhh q' is not a label",
        "III on 2024-01-02: was_dividend 'x' is not a number",
        "JJJ on 2024-01-02: was_dividend and was_split must be given",
        "KKK on 2024-01-02: a dividend must not be negative",
    ):
        assert part in message
    assert "LLL" not in message


def test_the_fix_table_in_reference_keeps_its_rules():
    # The table in reference/ passes the format checks; scripts/build_prices.py checks it
    # against the saved price files, which need the downloaded data.
    table = clean.read_price_fixes()
    assert len(table) > 90
    assert set(table["fix"]) == set(clean.PRICE_FIX_KINDS)


def fixes(*rows):
    """Fix-table rows from (date, fix, dividend, split, was_dividend, was_split)."""
    frame = pd.DataFrame(
        [("AAA", pd.Timestamp(d), fix, div, s, wd, ws, "a note") for d, fix, div, s, wd, ws in rows],
        columns=clean.PRICE_FIX_COLUMNS,
    )
    return frame


def test_fixes_change_the_events_and_mark_the_days_to_blank():
    frame = prices([50, 51, 52, 40, 41, 42], dividends=[0, 8, 0, 0, 0, 0],
                   splits=[1, 1, 1, 1.3, 1, 1])
    events, blank = clean.fixed_events(
        frame,
        fixes(
            ("2024-01-03", "drop", np.nan, np.nan, 8, 1),
            ("2024-01-04", "set", 2.5, 1, 0, 1),
            ("2024-01-05", "spinoff", np.nan, np.nan, 0, 1.3),
            ("2024-01-05", "blank", np.nan, np.nan, 0, 1.3),
            ("2024-01-08", "keep", np.nan, np.nan, 0, 1),
        ),
    )
    assert events["dividend"].tolist() == pytest.approx([0, 0, 2.5, 40 * 0.3, 0, 0])
    assert events["split"].tolist() == [1, 1, 1, 1, 1, 1]
    assert blank.tolist() == [False, False, False, True, False, False]


def test_a_spinoff_keeps_the_prices_and_stops_scaling_volume():
    frame = prices([90, 91, 78, 79], dividends=[0, 0, 0.25, 0], splits=[1, 1, 1.153, 1])
    events, _ = clean.fixed_events(frame, fixes(("2024-01-04", "spinoff", np.nan, np.nan, 0.25, 1.153)))
    before = clean.price_factor(frame["close"], frame["divCash"], frame["splitFactor"])
    after = clean.price_factor(frame["close"], events["dividend"], events["split"])
    assert after.to_numpy() == pytest.approx(before.to_numpy())
    assert clean.volume_factor(frame["splitFactor"]).iloc[0] == pytest.approx(1.153)
    assert clean.volume_factor(events["split"]).tolist() == [1, 1, 1, 1]


def test_fixes_must_fit_the_file():
    frame = prices([50, 51, 52], dividends=[0, 0.5, 0])
    with pytest.raises(ValueError) as error:
        clean.fixed_events(
            frame,
            fixes(
                ("2024-01-03", "drop", np.nan, np.nan, 0.6, 1),  # the file lists 0.5
                ("2024-01-06", "keep", np.nan, np.nan, 0, 1),  # a Saturday: no such day
            ),
        )
    message = str(error.value)
    assert "AAA on 2024-01-03: the file lists dividend 0.5 and split 1, not 0.6 and 1" in message
    assert "AAA on 2024-01-06: the file has no such day" in message


# One file's cleaned fields.


def test_a_cleaned_file_adjusts_prices_and_volume_and_empties_bad_days():
    frame = prices([20, 21, 10.6, 10.8, 11, 11.2], splits=[1, 1, 2, 1, 1, 1])
    frame.iloc[3, :4] = frame["close"].iloc[2]  # day 3 is frozen: every price is day 2's close
    frame["volume"] = [100, 200, 300, 400, 500, 600.0]
    events, _ = clean.fixed_events(frame, fixes())
    blank = pd.Series([False, False, False, False, True, False], index=frame.index)
    cleaned = clean.clean_file(frame, events, blank)

    factor = clean.price_factor(frame["close"], events["dividend"], events["split"])
    assert cleaned["close"].iloc[0] == pytest.approx(20 * factor.iloc[0])
    assert cleaned["high"].iloc[1] == pytest.approx(21 * 1.02 / 2)
    assert cleaned["volume"].tolist()[:3] == [200, 400, 300]  # earlier shares doubled
    assert cleaned["dollar_volume"].iloc[1] == pytest.approx(21 * 200)  # as traded that day
    assert cleaned["frozen"].tolist() == [False, False, False, True, False, False]
    assert cleaned["empty"].tolist() == [False, False, False, True, True, False]
    assert cleaned.loc[cleaned["empty"], clean.EMPTIED].isna().all().all()
    assert cleaned[["price_factor", "volume_factor"]].notna().all().all()


# Membership on the trading calendar.


def sources(*rows):
    """price_sources rows from (ticker, first_day, last_day, kind, vendor)."""
    frame = pd.DataFrame(
        [(t, 1, pd.Timestamp(a), pd.Timestamp(b), "", t, k, v) for t, a, b, k, v in rows],
        columns=["ticker", "spell", "first_day", "last_day", "company", "symbol", "kind", "vendor"],
    )
    return frame


def test_the_member_table_marks_each_rows_trading_days():
    dates = pd.DatetimeIndex(["2024-01-02", "2024-01-03", "2024-01-05", "2024-01-08", "2024-01-09"])
    rows = sources(
        ("AAA", "2024-01-02", "2024-01-03", "label", "AAA"),
        ("NEW", "2024-01-04", "2024-01-08", "relabel", "AAA"),  # starts on a closed day
        ("BBB", "2024-01-03", "2024-01-09", "checked", "BBB"),
        ("CCC", "2024-01-02", "2024-01-09", "check", "CCC"),  # waits for its check
        ("DDD", "2024-01-02", "2024-01-09", "label", "DDD"),  # no file among the columns
    )
    member = clean.member_table(rows, dates, ["AAA", "BBB", "CCC"])
    assert member.index.name == "date" and member.columns.name == "file"
    assert member["AAA"].tolist() == [True, True, True, True, False]
    assert member["BBB"].tolist() == [False, True, True, True, True]
    assert not member["CCC"].any()


def test_rows_that_share_a_file_must_not_overlap():
    dates = pd.bdate_range("2024-01-02", periods=5)
    rows = sources(
        ("AAA", "2024-01-02", "2024-01-04", "label", "AAA"),
        ("NEW", "2024-01-04", "2024-01-08", "relabel", "AAA"),
    )
    with pytest.raises(ValueError, match="AAA from 2024-01-04"):
        clean.member_table(rows, dates, ["AAA"])


# The screen.


def test_the_screen_flags_each_rule_on_the_days_that_matter():
    n = 300
    dates = pd.bdate_range("2023-01-02", periods=n)
    closes = np.full(n, 100.0)
    dividends, splits = np.zeros(n), np.ones(n)
    first, last = 270, 285
    dividends[5] = 8  # R1, but long before the look-back: not flagged
    dividends[100] = 8  # R1 in the look-back: an 8% dividend, and the close did not fall
    splits[200], closes[200:] = 2, 60  # R2 in the look-back: a split with a +20% day
    closes[272:] = 42  # R3: -30% without an event, on the row's third day
    splits[275], closes[275:] = 1.487, 42 / 1.487  # R4: a spin-off filed as a split
    closes[287:] = 55  # R3 after: +31% on the second day after the row's last
    frame = prices(closes, dividends=dividends, splits=splits, days=dates)
    rows = pd.DataFrame({"first_day": [dates[first]], "last_day": [dates[last]]})
    flagged = clean.screen_events("AAA", frame, rows, dates)
    found = [(f"{d:%Y-%m-%d}", r, w) for d, r, w in zip(flagged["date"], flagged["rules"], flagged["where"])]
    assert found == [
        (f"{dates[100]:%Y-%m-%d}", "R1", "look-back"),
        (f"{dates[200]:%Y-%m-%d}", "R2", "look-back"),
        (f"{dates[272]:%Y-%m-%d}", "R3", "member"),
        (f"{dates[275]:%Y-%m-%d}", "R4", "member"),
        (f"{dates[287]:%Y-%m-%d}", "R3", "after"),
    ]
    assert list(flagged.columns) == clean.SCREEN_COLUMNS
    assert flagged.loc[1, "adjusted"] == pytest.approx(0.2)


def test_the_screen_looks_two_days_past_a_rows_last_day():
    # The forward returns of a row's last two days reach the opens of the next two days.
    n = 300
    dates = pd.bdate_range("2023-01-02", periods=n)
    closes = np.full(n, 100.0)
    dividends, splits = np.zeros(n), np.ones(n)
    last = 285
    dividends[last + 1] = 12  # R1 and R2: a 12% dividend, and the close did not fall
    splits[last + 2], closes[last + 2:] = 1.487, 100 / 1.487  # R4: a spin-off filed as a split
    dividends[last + 3] = 12  # the third day after: no forward return reaches it
    frame = prices(closes, dividends=dividends, splits=splits, days=dates)
    rows = pd.DataFrame({"first_day": [dates[270]], "last_day": [dates[last]]})
    flagged = clean.screen_events("AAA", frame, rows, dates)
    found = list(zip(flagged["date"], flagged["rules"], flagged["where"]))
    assert found == [(dates[last + 1], "R1+R2", "after"), (dates[last + 2], "R4", "after")]
    assert clean.AHEAD == 2


# The tables.


def test_wide_tables_put_the_files_side_by_side_on_the_calendar():
    a = prices([10, 11, 12])
    b = prices([20, 21], days=a.index[1:])
    dates = a.index
    cleaned = {}
    for label, frame in (("B", b), ("A", a)):
        events, blank = clean.fixed_events(frame, fixes())
        cleaned[label] = clean.clean_file(frame, events, blank)
    tables = clean.wide_tables(cleaned, dates)
    assert list(tables) == clean.FIELDS
    close = tables["close"]
    assert close.columns.tolist() == ["B", "A"]
    assert close.index.equals(pd.DatetimeIndex(dates, name="date"))
    assert np.isnan(close.loc[dates[0], "B"])
    assert close.loc[dates[2], "A"] == pytest.approx(12)


def test_each_table_has_its_own_parquet_file(tmp_path):
    assert clean.table_path("close") == config.PROCESSED_DIR / "close.parquet"
    assert clean.table_path("close", tmp_path) == tmp_path / "close.parquet"
    assert len(set(clean.FIELDS + [clean.MEMBER])) == 9
