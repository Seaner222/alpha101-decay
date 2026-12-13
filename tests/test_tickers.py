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


def table_from(roll):
    marks = {ticker: [c == "1" for c in row.replace(" ", "")] for ticker, row in roll.items()}
    return pd.DataFrame(marks, index=DAYS)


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
