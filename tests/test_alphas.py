"""Phase 2, task 2.1: the tag table of the 101 formulas."""

import pandas as pd
import pytest

from alpha101.alphas import ALPHA_TAG_COLUMNS, ALPHAS, INDCLASS_LEVELS, read_alpha_tags

# What the paper (arXiv 1601.00991) says, which the table must keep: footnote 11 names the
# delay-0 alphas, and Appendix A's formulas name the inputs.
DELAY_0 = [42, 48, 53, 54]
INDCLASS = [48, 58, 59, 63, 67, 69, 70, 76, 79, 80, 82, 87, 89, 90, 91, 93, 97, 100]
ADV_WINDOWS = [5, 10, 15, 20, 30, 40, 50, 60, 81, 120, 150, 180]


def plain_rows():
    """The rows of a valid table: every alpha exact, using nothing that free data lacks."""
    return [
        {"alpha": str(a), "vwap": "0", "cap": "0", "indclass": "", "delay": "1", "adv": "",
         "status": "exact", "note": ""}
        for a in ALPHAS
    ]


def save(rows, path, columns=ALPHA_TAG_COLUMNS):
    pd.DataFrame(rows).reindex(columns=columns).to_csv(path, index=False)
    return path


def test_the_table_keeps_what_the_paper_says():
    tags = read_alpha_tags()
    uses_indclass = tags["indclass"].map(bool)
    assert list(tags.index) == list(ALPHAS)
    assert list(tags.index[tags["delay"] == 0]) == DELAY_0
    assert list(tags.index[tags["cap"]]) == [56]
    assert list(tags.index[uses_indclass]) == INDCLASS
    assert {level for levels in tags["indclass"] for level in levels} == set(INDCLASS_LEVELS)
    assert tags.loc[67, "indclass"] == ("sector", "subindustry")
    assert int(tags["vwap"].sum()) == 43
    assert int((tags["vwap"] & uses_indclass).sum()) == 13
    assert sorted({w for windows in tags["adv"] for w in windows}) == ADV_WINDOWS
    assert int(tags["adv"].map(bool).sum()) == 45
    assert tags.loc[98, "adv"] == (5, 15)


def test_the_table_skips_only_the_cap_alpha():
    tags = read_alpha_tags()
    assert tags["status"].value_counts().to_dict() == {"exact": 52, "proxy": 48, "skip": 1}
    assert tags.loc[56, "status"] == "skip" and tags.loc[56, "note"]
    assert set(tags.index[tags["status"] == "proxy"]) == set(
        tags.index[tags["vwap"] | tags["indclass"].map(bool)]
    )


def test_read_alpha_tags_types_the_columns(tmp_path):
    rows = plain_rows()
    rows[66].update(vwap="1", indclass="sector subindustry", adv="20 81", status="proxy")
    rows[55].update(cap="1", status="skip", note="no market cap")
    rows[41].update(delay="0")
    tags = read_alpha_tags(save(rows, tmp_path / "tags.csv"))
    assert tags["vwap"].dtype == bool and tags["cap"].dtype == bool
    assert list(tags.index[tags["vwap"]]) == [67] and list(tags.index[tags["cap"]]) == [56]
    assert tags.loc[67, "indclass"] == ("sector", "subindustry")
    assert tags.loc[67, "adv"] == (20, 81)
    assert tags.loc[1, "indclass"] == () and tags.loc[1, "adv"] == ()
    assert list(tags.index[tags["delay"] == 0]) == [42]
    assert tags.loc[56, "note"] == "no market cap" and tags.loc[1, "note"] == ""


def test_read_alpha_tags_names_every_bad_row(tmp_path):
    rows = plain_rows()
    rows[0].update(vwap="1")
    rows[1].update(status="proxy")
    rows[2].update(cap="1", vwap="1", status="proxy")
    rows[3].update(cap="1", status="skip")
    rows[4].update(status="later")
    rows[5].update(indclass="sector sector", status="proxy")
    rows[6].update(indclass="subsector", status="proxy")
    rows[7].update(adv="20 5")
    rows[8].update(adv="x")
    rows[9].update(delay="2")
    rows[10].update(alpha="12")
    rows.append(dict(rows[11], alpha="102"))
    with pytest.raises(ValueError) as error:
        read_alpha_tags(save(rows, tmp_path / "tags.csv"))
    message = str(error.value)
    expected = [
        "alpha 1: it uses vwap, so it cannot be exact",
        "alpha 2: it uses none of vwap, cap and indclass, so it is exact, not a proxy",
        "alpha 3: cap has no stand-in, so it cannot be a proxy",
        "alpha 4: a skipped alpha needs a note",
        "alpha 5: unknown status 'later'",
        "alpha 6: indclass 'sector sector' must name levels from sector, industry, subindustry",
        "alpha 7: indclass 'subsector' must name levels",
        "alpha 8: adv '20 5' must list whole days, each once, ascending",
        "alpha 9: adv 'x' must list whole days",
        "alpha 10: delay must be 0 or 1",
        "alpha 12: comes more than once",
        "alpha 102: the paper's alphas run from 1 to 101",
        "no row for alpha 11",
    ]
    for text in expected:
        assert text in message
    assert message.startswith(f"tags.csv has {len(expected)} problems")


def test_read_alpha_tags_checks_the_columns(tmp_path):
    path = save(plain_rows(), tmp_path / "tags.csv", columns=ALPHA_TAG_COLUMNS[:-1])
    with pytest.raises(ValueError, match="unexpected columns"):
        read_alpha_tags(path)
