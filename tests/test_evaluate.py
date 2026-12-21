"""Phase 3, task 3.1: the forward returns. Every test runs offline on small made-up tables."""

import numpy as np
import pandas as pd
import pytest

from alpha101.evaluate import (
    FWD_REASONS,
    MISSING_COLUMNS,
    forward_returns,
    missing_forward_returns,
)

DAYS = pd.bdate_range("2024-01-01", periods=8, name="date")
OPENS = [10, 20, 25, 30, 24, 12, 18, 9]


def table(columns: dict) -> pd.DataFrame:
    return pd.DataFrame(columns, index=DAYS, dtype=float)


def everyone(frame: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(True, index=frame.index, columns=frame.columns)


def test_the_forward_return_runs_from_the_next_open_to_the_one_after():
    open_ = table({"AAA": OPENS})
    fwd = forward_returns(open_, everyone(open_))
    # fwd(0) = 25 / 20 - 1; the last two days have no later opens.
    expected = [0.25, 0.2, -0.2, -0.5, 0.5, -0.5, np.nan, np.nan]
    np.testing.assert_allclose(fwd["AAA"].to_numpy(), expected)
    assert fwd.index.equals(open_.index) and fwd.columns.equals(open_.columns)


def test_day_ts_own_open_plays_no_part_in_its_forward_return():
    # The trade follows day t's signal, made after day t's close, so day t's prices must
    # not reach fwd(t): changing day 3's open changes fwd(1) and fwd(2) and nothing else.
    open_ = table({"AAA": OPENS})
    before = forward_returns(open_, everyone(open_))["AAA"]
    moved = open_.copy()
    moved.iloc[3, 0] = 99.0
    after = forward_returns(moved, everyone(moved))["AAA"]
    changed = (after != before) & before.notna()
    assert changed.tolist() == [False, True, True, False, False, False, False, False]


def test_the_universe_of_day_t_decides():
    open_ = table({"AAA": OPENS, "BBB": [5.0] * 8})
    universe = everyone(open_)
    universe.loc[DAYS[2]:, "AAA"] = False  # AAA leaves the index after day 1
    universe.loc[:DAYS[4], "BBB"] = False  # BBB joins it on day 5
    fwd = forward_returns(open_, universe)
    # Day 1's return is kept, though AAA is out of the index on days 2 and 3.
    assert fwd.loc[DAYS[1], "AAA"] == pytest.approx(0.2)
    assert fwd.loc[DAYS[2]:, "AAA"].isna().all()
    assert fwd.loc[:DAYS[4], "BBB"].isna().all()
    assert fwd.loc[DAYS[5], "BBB"] == 0.0


def test_a_missing_open_leaves_the_two_returns_that_reach_it_missing():
    open_ = table({"AAA": [10, 20, 25, np.nan, 24, 12, 18, 9]})
    fwd = forward_returns(open_, everyone(open_))
    assert fwd["AAA"].isna().tolist() == [False, True, True, False, False, False, True, True]


def test_a_return_that_is_not_a_finite_number_is_missing():
    open_ = table({"AAA": [10, 20, 0, 30, 24, 12, 18, 9]})
    fwd = forward_returns(open_, everyone(open_))
    assert np.isnan(fwd.loc[DAYS[1], "AAA"])  # 30 / 0
    assert fwd.loc[DAYS[0], "AAA"] == -1.0  # 0 / 20 - 1, a finite number
    assert not np.isinf(fwd.to_numpy()).any()


def test_a_dividend_counts_and_a_split_does_not():
    # As traded: a $2 dividend comes off the price on day 3, and a 2-for-1 split halves it on
    # day 5. Adjusted to the last day, each earlier price is multiplied by 98 / 100 for the
    # dividend and halved for the split, so the holder's return is 0 throughout.
    traded = np.array([100, 100, 100, 98, 98, 49, 49, 49], dtype=float)
    factor = np.array([0.98 / 2] * 3 + [1 / 2] * 2 + [1.0] * 3)
    fwd = forward_returns(table({"AAA": traded * factor}), everyone(table({"AAA": traded})))
    np.testing.assert_allclose(fwd["AAA"].iloc[:6].to_numpy(), 0.0, atol=1e-15)
    as_traded = forward_returns(table({"AAA": traded}), everyone(table({"AAA": traded})))
    assert as_traded["AAA"].iloc[1] == pytest.approx(-0.02)
    assert as_traded["AAA"].iloc[3] == pytest.approx(-0.5)


def test_forward_returns_check_their_tables():
    open_ = table({"AAA": OPENS})
    universe = everyone(open_)
    with pytest.raises(ValueError, match="same days and files"):
        forward_returns(open_, universe.iloc[1:])
    with pytest.raises(ValueError, match="same days and files"):
        forward_returns(open_, universe.rename(columns={"AAA": "BBB"}))
    with pytest.raises(ValueError, match="in order"):
        forward_returns(open_.iloc[::-1], universe.iloc[::-1])
    with pytest.raises(ValueError, match="True and False"):
        forward_returns(open_, universe.astype(float))
    with pytest.raises(ValueError, match="floats"):
        forward_returns(open_.astype(object), universe)


def test_missing_forward_returns_say_why():
    nan = np.nan
    open_ = table({
        "AAA": [10, 11, 12, 13, 14, 15, 16, 17],  # only the tables' end
        "BBB": [10, 11, 12, 13, nan, nan, nan, nan],  # the file ends on day 3
        "CCC": [10, 11, nan, 13, 14, 15, 16, 17],  # a gap on day 2
        "DDD": [10, 11, 12, 0, 14, 15, 16, 17],  # an open of 0 on day 3
        "EEE": [nan] * 8,  # a file without prices
    })
    universe = everyone(open_)
    universe.loc[DAYS[0], "CCC"] = False  # its missing return on day 0 is not listed
    universe.loc[DAYS[2]:, "EEE"] = False
    found = missing_forward_returns(open_, universe)
    expected = [
        (0, "EEE", "file ends"),
        (1, "CCC", "gap"),  # day 2's own missing open leaves fwd(2) alone
        (1, "EEE", "file ends"),
        (2, "BBB", "file ends"),
        (2, "DDD", "not finite"),  # 14 / 0; fwd(1) = 0 / 12 - 1 is a number
        (3, "BBB", "file ends"),
        (4, "BBB", "file ends"),
        (5, "BBB", "file ends"),
    ]
    expected += [(day, file, "end") for day in (6, 7) for file in ("AAA", "BBB", "CCC", "DDD")]
    assert list(found.columns) == MISSING_COLUMNS
    assert list(zip(found["date"], found["file"], found["reason"])) == [
        (DAYS[day], file, reason) for day, file, reason in expected
    ]
    assert set(found["reason"]) == set(FWD_REASONS)
    fwd = forward_returns(open_, universe)
    assert len(found) == int((universe & fwd.isna()).to_numpy().sum())


def test_missing_forward_returns_of_full_tables_are_the_last_two_days():
    open_ = table({"AAA": OPENS, "BBB": OPENS[::-1]})
    found = missing_forward_returns(open_, everyone(open_))
    assert list(zip(found["date"], found["file"])) == [
        (DAYS[6], "AAA"), (DAYS[6], "BBB"), (DAYS[7], "AAA"), (DAYS[7], "BBB")
    ]
    assert (found["reason"] == "end").all()
