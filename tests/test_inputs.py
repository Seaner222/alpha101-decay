"""Phase 2, task 2.2: the formulas' inputs, loaded from the tables of task 1.5."""

import numpy as np
import pandas as pd
import pytest

from alpha101.alphas import read_alpha_tags
from alpha101.clean import FIELDS, MEMBER, table_path
from alpha101.inputs import (
    ADV_WINDOWS,
    daily_returns,
    fill_warm_up,
    load_inputs,
    mean_dollar_volume,
    typical_price,
)

nan = np.nan
# Ten trading days around the study's first day, 4 January 2010, which is day 4.
DAYS = pd.DatetimeIndex(
    ["2009-12-28", "2009-12-29", "2009-12-30", "2009-12-31", "2010-01-04",
     "2010-01-05", "2010-01-06", "2010-01-07", "2010-01-08", "2010-01-11"],
    name="date",
)
FILES = pd.Index(["AAA", "BBB", "CCC"], name="file")
# Three files, with what they traded at and the factors task 1.5 builds from their events:
#   AAA  splits 2-for-1 on days 2 and 6
#   BBB  pays a $1 dividend on day 2, when it closes at 99
#   CCC  starts on day 1, has an empty day (3) and no row on day 6, and splits 2-for-1 on day 8
# On an empty day the prices are empty and the factors kept; without a row, both are empty.
RAW_CLOSE = {
    "AAA": [100, 102, 51, 52, 53, 54, 27, 28, 29, 30],
    "BBB": [100, 101, 99, 100, 101, 102, 103, 104, 105, 106],
    "CCC": [nan, 40, 41, nan, 42, 43, nan, 44, 22, 23],
}
RAW_VOLUME = {
    "AAA": [1000, 1000, 2000, 2000, 2000, 2000, 4000, 4000, 4000, 4000],
    "BBB": [500] * 10,
    "CCC": [nan, 300, 300, nan, 300, 300, nan, 300, 600, 600],
}
PRICE_FACTOR = {
    "AAA": [0.25, 0.25, 0.5, 0.5, 0.5, 0.5, 1, 1, 1, 1],
    "BBB": [0.99, 0.99, 1, 1, 1, 1, 1, 1, 1, 1],
    "CCC": [nan, 0.5, 0.5, 0.5, 0.5, 0.5, nan, 0.5, 1, 1],
}
VOLUME_FACTOR = {
    "AAA": [4, 4, 2, 2, 2, 2, 1, 1, 1, 1],
    "BBB": [1] * 10,
    "CCC": [nan, 2, 2, 2, 2, 2, nan, 2, 1, 1],
}
# AAA is a member from day 4, BBB on days 4 to 6 and CCC from day 7.
MEMBERS = {
    "AAA": [False] * 4 + [True] * 6,
    "BBB": [False] * 4 + [True] * 3 + [False] * 3,
    "CCC": [False] * 7 + [True] * 3,
}


def table(values, dtype=float):
    frame = pd.DataFrame({file: values[file] for file in FILES}, index=DAYS, dtype=dtype)
    return frame.rename_axis(columns="file")


def stored_tables():
    """The nine tables as scripts/build_prices.py saves them: a price is what the file
    traded at times its price factor, and the volume is the shares traded times the volume
    factor. Each day's high is 2 above its close, its low 1 below and its open 0.5 below."""
    raw_close, price_factor = table(RAW_CLOSE), table(PRICE_FACTOR)
    raw_volume, volume_factor = table(RAW_VOLUME), table(VOLUME_FACTOR)
    return {
        "open": (raw_close - 0.5) * price_factor,
        "high": (raw_close + 2) * price_factor,
        "low": (raw_close - 1) * price_factor,
        "close": raw_close * price_factor,
        "volume": raw_volume * volume_factor,
        "dollar_volume": raw_close * raw_volume,
        "price_factor": price_factor,
        "volume_factor": volume_factor,
        MEMBER: table(MEMBERS, dtype=bool),
    }


def save(tables, folder):
    folder.mkdir(parents=True, exist_ok=True)
    for name, frame in tables.items():
        frame.to_parquet(table_path(name, folder))
    return folder


@pytest.fixture
def inputs(tmp_path):
    return load_inputs(save(stored_tables(), tmp_path), adv_windows=(2, 4))


def test_load_inputs_keeps_the_stored_tables(inputs):
    tables = stored_tables()
    for name in ("open", "high", "low", "close", "volume", "dollar_volume"):
        pd.testing.assert_frame_equal(getattr(inputs, name), tables[name])
    assert list(tables) == FIELDS + [MEMBER]
    assert repr(inputs) == "Inputs(10 days x 3 files, 2009-12-28 to 2010-01-11, adv [2, 4])"


def test_a_day_without_a_row_takes_the_factors_of_the_day_before(inputs):
    # No event can fall on a day the file has no row for, so CCC's factors on day 6 are
    # day 5's. Before the file starts, there are none.
    assert inputs.price_factor["CCC"].tolist()[1:] == [0.5] * 7 + [1, 1]
    assert inputs.volume_factor["CCC"].tolist()[1:] == [2] * 7 + [1, 1]
    assert np.isnan(inputs.price_factor.at[DAYS[0], "CCC"])
    pd.testing.assert_frame_equal(
        inputs.price_factor[["AAA", "BBB"]], stored_tables()["price_factor"][["AAA", "BBB"]]
    )


def test_returns_count_dividends_and_splits(inputs):
    returns = inputs.returns
    # BBB's $1 dividend on day 2: it closed at 99 after 101 the day before
    assert returns.at[DAYS[2], "BBB"] == pytest.approx((99 + 1) / 101 - 1)
    # AAA's 2-for-1 split on day 2: 51 after 102 is no loss
    assert returns.at[DAYS[2], "AAA"] == 0
    assert returns.at[DAYS[3], "AAA"] == pytest.approx(52 / 51 - 1)
    assert returns.at[DAYS[8], "CCC"] == 0


def test_a_return_needs_both_closes(inputs):
    # CCC has no return on its first day, on its empty day 3 and the day after, and on
    # day 6, which has no row, and the day after
    missing = [True, True, False, True, True, False, True, True, False, False]
    assert inputs.returns["CCC"].isna().tolist() == missing
    assert np.isnan(inputs.returns.at[DAYS[0], "AAA"])
    pd.testing.assert_frame_equal(daily_returns(inputs.close), inputs.returns)


def test_vwap_is_the_typical_price(inputs):
    expected = typical_price(inputs.high, inputs.low, inputs.close)
    pd.testing.assert_frame_equal(inputs.vwap, expected)
    assert inputs.vwap.at[DAYS[9], "AAA"] == pytest.approx((32 + 29 + 30) / 3)


def test_adv_is_the_mean_dollar_volume_as_traded(inputs):
    # AAA traded every day: its adv4 on day 3 is the mean of days 0 to 3, as traded,
    # whatever its splits did to the adjusted prices
    assert inputs.adv[4].at[DAYS[3], "AAA"] == pytest.approx(
        (100 * 1000 + 102 * 1000 + 51 * 2000 + 52 * 2000) / 4
    )


def test_adv_needs_three_quarters_of_its_days(inputs):
    # A 4-day window needs 3 days with a dollar volume, a 2-day window both
    adv4 = [nan, nan, nan, nan, 12300, 12600, nan, 12900, 13100, 13400]
    adv2 = [nan, nan, 12150, nan, nan, 12750, nan, nan, 13200, 13500]
    np.testing.assert_allclose(inputs.adv[4]["CCC"], adv4)
    np.testing.assert_allclose(inputs.adv[2]["CCC"], adv2)
    # The formulas' windows: adv20 needs 15 of its 20 days
    days = pd.date_range("2010-01-04", periods=20, freq="B")
    volumes = pd.DataFrame(
        {"A": [1.0] * 20, "B": [nan] * 5 + [1.0] * 15, "C": [nan] * 6 + [1.0] * 14}, index=days
    )
    last = mean_dollar_volume(volumes, 20).iloc[-1]
    assert last["A"] == 1 and last["B"] == 1 and np.isnan(last["C"])
    with pytest.raises(ValueError, match="a window must be a whole number of days"):
        mean_dollar_volume(volumes, 0)


def test_adv_windows_are_the_formulas_windows(tmp_path):
    tags = read_alpha_tags()
    assert list(ADV_WINDOWS) == sorted({d for windows in tags["adv"] for d in windows})
    assert sorted(load_inputs(save(stored_tables(), tmp_path)).adv) == list(ADV_WINDOWS)


def test_the_warm_up_takes_the_first_study_days_members(inputs):
    universe = inputs.universe
    assert universe.dtypes.eq(bool).all()
    # days 0 to 3 come before 4 January 2010, when AAA and BBB were members and CCC not
    assert universe.iloc[:5].to_numpy().tolist() == [[True, True, False]] * 5
    pd.testing.assert_frame_equal(universe.iloc[4:], stored_tables()[MEMBER].iloc[4:])


def test_fill_warm_up_starts_from_the_first_trading_day_on_or_after_the_start():
    member = stored_tables()[MEMBER]
    filled = fill_warm_up(member, "2010-01-02")  # a Saturday
    assert filled.iloc[:4].to_numpy().tolist() == [[True, True, False]] * 4
    pd.testing.assert_frame_equal(fill_warm_up(member, "2009-12-28"), member)
    with pytest.raises(ValueError, match="no trading day falls on or after 2010-02-01"):
        fill_warm_up(member, "2010-02-01")


def test_as_of_gives_the_prices_as_they_stood_on_the_day(inputs):
    # As of day 3, AAA's prices are adjusted for its split on day 2 and not for the one on
    # day 6, and day 3's are the prices it traded at. Nothing after day 3 is kept.
    day3 = inputs.as_of(DAYS[3])
    assert day3.close.index.equals(DAYS[:4])
    assert day3.close["AAA"].tolist() == [50, 51, 51, 52]
    assert day3.volume["AAA"].tolist() == [2000] * 4
    assert day3.open.at[DAYS[3], "AAA"] == 51.5
    assert day3.high.at[DAYS[3], "AAA"] == 54 and day3.low.at[DAYS[3], "AAA"] == 51
    assert day3.vwap.at[DAYS[3], "AAA"] == pytest.approx((54 + 51 + 52) / 3)
    # Before either split, AAA's prices are the ones it traded at
    assert inputs.as_of(DAYS[1]).close["AAA"].tolist() == [100, 102]
    assert inputs.as_of(DAYS[1]).volume["AAA"].tolist() == [1000, 1000]
    # BBB's $1 dividend on day 2 lowers the earlier prices from day 2 on
    assert inputs.as_of(DAYS[1]).close["BBB"].tolist() == pytest.approx([100, 101])
    assert inputs.as_of(DAYS[2]).close["BBB"].tolist() == pytest.approx([99, 99.99, 99])
    # CCC as of day 6, a day without a row: what it traded at, as its split comes later
    np.testing.assert_allclose(
        inputs.as_of(DAYS[6]).close["CCC"], [nan, 40, 41, nan, 42, 43, nan]
    )
    # Before a file starts it has no prices
    assert inputs.as_of(DAYS[0]).close["CCC"].isna().all()


def test_as_of_can_be_applied_again(inputs):
    day6 = inputs.as_of(DAYS[6])
    assert day6.price_factor.iloc[-1].tolist() == [1, 1, 1]
    assert day6.volume_factor.iloc[-1].tolist() == [1, 1, 1]
    again, once = day6.as_of(DAYS[3]), inputs.as_of(DAYS[3])
    for name in ("open", "high", "low", "close", "volume", "vwap", "price_factor", "volume_factor"):
        pd.testing.assert_frame_equal(getattr(again, name), getattr(once, name))


def test_as_of_keeps_returns_adv_and_the_universe_from_the_full_history(inputs):
    short = inputs.as_of(DAYS[5], days=2)
    assert short.close.index.equals(DAYS[4:6])
    # day 4's return and adv4 reach back before the slice, and keep their values
    assert short.returns.at[DAYS[4], "AAA"] == pytest.approx(53 / 52 - 1)
    assert short.adv[4].at[DAYS[4], "CCC"] == pytest.approx(12300)
    pd.testing.assert_frame_equal(short.dollar_volume, inputs.dollar_volume.iloc[4:6])
    pd.testing.assert_frame_equal(short.universe, inputs.universe.iloc[4:6])
    assert sorted(short.adv) == [2, 4]
    # a window longer than the history keeps all of it
    assert inputs.as_of(DAYS[2], days=50).close.index.equals(DAYS[:3])


def test_as_of_needs_one_of_the_trading_days(inputs):
    with pytest.raises(ValueError, match="2010-01-01 is not one of the tables' trading days"):
        inputs.as_of("2010-01-01")
    with pytest.raises(ValueError, match="days must be 1 or more, not 0"):
        inputs.as_of(DAYS[5], days=0)


def test_load_inputs_names_the_missing_tables(tmp_path):
    tables = stored_tables()
    del tables["volume"], tables[MEMBER]
    with pytest.raises(FileNotFoundError, match=r"no volume\.parquet, member\.parquet in .*build_prices\.py"):
        load_inputs(save(tables, tmp_path))


def test_load_inputs_names_tables_that_do_not_fit(tmp_path):
    tables = stored_tables()
    tables["open"] = tables["open"].iloc[:-1]
    tables["volume"] = tables["volume"].rename(columns={"CCC": "DDD"})
    tables[MEMBER] = tables[MEMBER].astype(float)
    tables["dollar_volume"] = tables["dollar_volume"].fillna(0).astype(int)
    with pytest.raises(ValueError) as error:
        load_inputs(save(tables, tmp_path / "misfits"))
    assert str(error.value).splitlines()[1:] == [
        "  open: its days are not close's",
        "  volume: its files are not close's",
        "  dollar_volume: its values are not all floats",
        "  member: its values are not all True or False",
    ]

    backwards = {name: frame.iloc[::-1] for name, frame in stored_tables().items()}
    with pytest.raises(ValueError, match="close: its days are not in order, each once"):
        load_inputs(save(backwards, tmp_path / "backwards"))
    with pytest.raises(ValueError, match="the study's first day, 2011-01-03, is not within"):
        load_inputs(save(stored_tables(), tmp_path / "late"), study_start="2011-01-03")
