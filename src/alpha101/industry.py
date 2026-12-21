"""Phase 2, task 2.8: an industry for each price file, from its company's SEC record.

The paper's IndClass levels become the SIC code in each company's SEC record: its first 2
digits for sector, 3 for industry and all 4 for subindustry (reference/alpha_tags.csv).
match_files finds each price file's record, its CIK, in one of four ways, tried in order:

    hand     reference/edgar_ciks.csv, checked by hand, decides the file
    ticker   the file's label still trades, and exactly one record lists it today; if the
             label is on Wikipedia's list of today's members, the list gives the same CIK,
             and if not, the record's names are like a name we know for the company
    listed   no single record lists the label, but Wikipedia's list of today's members
             gives a CIK under which SEC has a record
    name     exactly one record that went by a name we know for the company while the
             company was in the index, and filed a periodic report then

The names we know for a company are those the master list and Wikipedia give it. A file
that task 1.4 found under a later company's label (kind "checked" in price_sources.csv) is
left for the hand table, since a label's owner today can be another legal entity, and so is
a file that no way settles. SEC keeps one SIC code per company, the one it has today (or
had last), so a file's label holds on every day of the study.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from alpha101.config import PROCESSED_DIR, REFERENCE_DIR
from alpha101.formulas import INDCLASS_LEVELS

INDUSTRY_CSV = PROCESSED_DIR / "industry.csv"
EDGAR_CIKS_CSV = REFERENCE_DIR / "edgar_ciks.csv"

# The digits of the SIC code that make each IndClass level's groups.
DIGITS = {"sector": 2, "industry": 3, "subindustry": 4}
assert tuple(DIGITS) == INDCLASS_LEVELS

LABEL_COLUMNS = ["file", "cik", "how", "sec_name", "sic", "sic_description", "listed_cik", "note"]
HAND_COLUMNS = ["file", "cik", "note"]
WAYS = ("hand", "ticker", "listed", "name")
# Wikipedia's dates differ from the membership file's by up to six days (data.py).
SLACK = pd.Timedelta(days=10)
# A file that ends within this of the newest end in Tiingo's list still trades.
LIVE = pd.Timedelta(days=7)

_SUFFIXES = frozenset({
    "inc", "incorporated", "corp", "corporation", "co", "cos", "company", "companies",
    "ltd", "limited", "plc", "llc", "lp", "holdings", "holding", "sa", "nv", "ag", "se", "and",
})
# Words too common in company names to show that two names belong to one company.
_GENERIC = frozenset({
    "of", "and", "the", "a", "group", "international", "american", "national", "united", "first",
    "general", "new", "us", "global", "financial", "energy", "bank", "bancorp", "bancshares",
    "trust", "systems", "technologies", "technology", "services", "industries", "resources",
    "communications", "brands", "foods", "products", "health", "care", "capital", "partners",
    "enterprises", "properties", "realty", "investment", "investments", "management", "solutions",
})


def name_key(name) -> str:
    """A company name reduced for matching: case and punctuation dropped (an apostrophe
    without a space, so Kohl's is kohls), & read as and, EDGAR's state marks such as /DE/
    or a closing /MN removed, and so is anything in brackets; a leading The goes, and so do
    trailing words such as Inc, Corp and Holdings."""
    text = re.sub(r"[/\\][^/\\]*[/\\]", " ", str(name))
    text = re.sub(r"[/\\]\s*\w{0,6}\s*$", " ", text)
    text = re.sub(r"\([^)]*\)", " ", text)
    text = re.sub(r"['\u2019]", "", text.casefold()).replace("&", " and ")
    words = re.sub(r"[^\w\s]|_", " ", text).split()
    while words and words[-1] in _SUFFIXES:
        words.pop()
    if words and words[0] == "the":
        words = words[1:]
    return " ".join(words)


def ticker_key(ticker) -> str:
    """A ticker as SEC and Tiingo write it: BRK-B for Wikipedia's BRK.B."""
    return str(ticker).strip().upper().replace(".", "-")


def read_edgar_ciks(path: Path = EDGAR_CIKS_CSV) -> pd.DataFrame:
    """The hand-checked table: file, cik and note, one row per file it decides. A blank cik
    leaves the file without a label; every row says why in its note."""
    if not Path(path).exists():
        return pd.DataFrame({"file": pd.Series(dtype=str), "cik": pd.Series(dtype="Int64"),
                             "note": pd.Series(dtype=str)})
    table = pd.read_csv(path, dtype=str, keep_default_na=False)
    if list(table.columns) != HAND_COLUMNS:
        raise ValueError(f"{path}: the columns must be {', '.join(HAND_COLUMNS)}")
    if table["file"].duplicated().any():
        raise ValueError(f"{path}: a file appears twice")
    if (table["note"].str.strip() == "").any():
        raise ValueError(f"{path}: every row needs a note")
    bad = ~table["cik"].str.fullmatch(r"\d*")
    if bad.any():
        raise ValueError(
            f"{path}: a cik must be digits or blank, not {table.loc[bad, 'cik'].tolist()}"
        )
    table["cik"] = pd.to_numeric(table["cik"].replace("", None)).astype("Int64")
    return table


def alike(ours, theirs) -> bool:
    """Whether two lists of names could be one company's: once reduced by name_key, they
    share a word that is not a generic one such as group or financial, or two are the same
    letters once spaces are dropped (VF and V F)."""
    def keys(names) -> set[str]:
        return {name_key(name) for name in names} - {""}

    def words(names) -> set[str]:
        return {word for key in keys(names) for word in key.split()} - _GENERIC

    joined = {key.replace(" ", "") for key in keys(ours)}
    return bool(joined & {key.replace(" ", "") for key in keys(theirs)}) or bool(
        words(ours) & words(theirs)
    )


def _wikipedia_names(mine: pd.DataFrame, changes: pd.DataFrame) -> set[str]:
    """The names Wikipedia's table of changes gives a file's company: on the day it left the
    index under one of the file's symbols, and on the day it joined."""
    removed = changes["removed"].map(ticker_key)
    added = changes["added"].map(ticker_key)
    found: set[str] = set()
    for row in mine.itertuples():
        symbol = ticker_key(row.symbol)
        near_end = (changes["date"] - row.last_day).abs() <= SLACK
        near_start = (changes["date"] - row.first_day).abs() <= SLACK
        found |= set(changes.loc[(removed == symbol) & near_end, "removed_name"])
        found |= set(changes.loc[(added == symbol) & near_start, "added_name"])
    return {name for name in found if name}


def _filed_during(record: pd.Series, spells: list[tuple]) -> bool:
    """Whether a record's filings span part of a spell: a first filing before the spell
    ended, and a periodic report after it began."""
    first, last = record["first_filed"], record["last_report"]
    if pd.isna(first) or pd.isna(last):
        return False
    return any(first <= end and last >= start for start, end in spells)


def _used_during(start, end, spells: list[tuple]) -> bool:
    """Whether a name used from start to end (either missing when SEC gives none) was in use
    during part of a spell. No slack: a name dropped the day before a spell began belongs to
    another company, as Kraft Foods Inc's did when it became Mondelez the day before Kraft
    Foods Group joined the index."""
    return any(
        (pd.isna(start) or start <= last) and (pd.isna(end) or end >= first)
        for first, last in spells
    )


def match_files(
    files: list[str],
    sources: pd.DataFrame,
    filers: pd.DataFrame,
    names: pd.DataFrame,
    changes: pd.DataFrame,
    listed: pd.DataFrame,
    hand: pd.DataFrame,
) -> pd.DataFrame:
    """Find each price file's SEC record (see the module's docstring), and its industry code.

    files     the price files, by name
    sources   data/processed/price_sources.csv: each membership row's file (vendor), its
              symbol, company name, spell (first_day, last_day) and the file's end
    filers    edgar.read_filers' first table; names its second
    changes   data.read_wikipedia_changes
    listed    Wikipedia's list of today's members, its ticker and cik
    hand      read_edgar_ciks

    Returns LABEL_COLUMNS, one row per file in order: how is one of WAYS, or "" for a file
    left undecided, with the reason in note.
    """
    record = filers.set_index("cik")
    by_ticker: dict[str, set[int]] = {}
    for cik, tickers in zip(filers["cik"], filers["tickers"]):
        for ticker in str(tickers).split():
            by_ticker.setdefault(ticker_key(ticker), set()).add(int(cik))
    keyed = names.assign(key=names["name"].map(name_key))
    by_name: dict[str, list[tuple]] = {}
    for key, cik, start, end in zip(keyed["key"], keyed["cik"], keyed["start"], keyed["end"]):
        by_name.setdefault(key, []).append((int(cik), start, end))
    names_of = keyed.groupby("cik")["name"].agg(list).to_dict()
    listed_cik = {ticker_key(t): int(c) for t, c in zip(listed["ticker"], listed["cik"])}
    decided = hand.set_index("file")
    unknown = sorted(set(decided.index) - set(files))
    if unknown:
        raise ValueError(f"the hand table names files that are not price files: {unknown}")
    newest = sources["end"].max()

    rows = []
    for file in files:
        mine = sources[sources["vendor"] == file]
        label = ticker_key(file)
        spells = list(zip(mine["first_day"], mine["last_day"]))
        known = set(mine["company"].dropna()) | _wikipedia_names(mine, changes)
        # A label that no longer trades may have passed to another company, so only a live
        # label is looked up by ticker.
        live = bool(len(mine)) and mine["end"].max() >= newest - LIVE
        on_ticker = by_ticker.get(label, set()) if live else set()
        on_list = listed_cik.get(label)
        cik, how, note = pd.NA, "", ""
        if file in decided.index:
            cik, how, note = decided.loc[file, "cik"], "hand", decided.loc[file, "note"]
            if pd.notna(cik) and cik not in record.index:
                raise ValueError(f"the hand table gives {file} CIK {cik}, which has no record")
        elif (mine["kind"] == "checked").any():
            note = "task 1.4 found this company's prices under a later company's label"
        elif len(on_ticker) == 1:
            only = next(iter(on_ticker))
            if on_list is not None and on_list != only:
                note = f"SEC lists {label} under CIK {only}; Wikipedia gives {on_list}"
            elif on_list is None and not alike(known, names_of.get(only, [])):
                note = f"SEC lists {label} under CIK {only}, whose names {names_of.get(only, [])}" \
                       f" are not like {sorted(known)}"
            else:
                cik, how = only, "ticker"
        elif on_list is not None and on_list in record.index:
            cik, how = on_list, "listed"
        else:
            keys = {name_key(name) for name in known} - {""}
            found = {cik for key in keys for cik, start, end in by_name.get(key, [])
                     if _used_during(start, end, spells)}
            active = sorted(c for c in found
                            if c in record.index and _filed_during(record.loc[c], spells))
            if len(active) == 1:
                cik, how = active[0], "name"
            else:
                ciks = ", ".join(map(str, active))
                why = f"{len(active)} records ({ciks})" if active else "no record"
                note = f"{why} by ticker or by the names {sorted(known)}"
        row = {"file": file, "cik": cik, "how": how, "sec_name": "", "sic": "",
               "sic_description": "", "listed_cik": on_list if on_list is not None else pd.NA,
               "note": note}
        if pd.notna(cik):
            row.update(sec_name=record.loc[cik, "name"], sic=record.loc[cik, "sic"],
                       sic_description=record.loc[cik, "sic_description"])
        rows.append(row)
    table = pd.DataFrame(rows, columns=LABEL_COLUMNS)
    for column in ("cik", "listed_cik"):
        table[column] = table[column].astype("Int64")
    return table


def industry_groups(labels: pd.DataFrame) -> dict[str, pd.Series]:
    """Each IndClass level's groups, a label by file cut from its four-digit SIC code; a file
    without one is left out, so indneutralize gives it no value."""
    sic = labels.set_index("file")["sic"].fillna("").astype(str)
    sic = sic[sic.str.fullmatch(r"\d{4}")]
    return {level: sic.str[:digits].rename(level) for level, digits in DIGITS.items()}


def read_groups(path: Path = INDUSTRY_CSV) -> dict[str, pd.Series]:
    """industry_groups from the saved labels."""
    return industry_groups(pd.read_csv(path, dtype=str, keep_default_na=False))


def group_sizes(groups: pd.Series, member: pd.DataFrame) -> dict[str, float]:
    """How a level's groups fall on the member-days (days by files, True for a member):
    groups on a median day, members per group on a median day, and the shares of
    member-days alone in their group or without a label."""
    codes, labels = pd.factorize(groups.reindex(member.columns))
    on = member.to_numpy(dtype=bool)
    counts = np.stack([on[:, codes == g].sum(axis=1) for g in range(len(labels))], axis=1)
    alone = sum(on[:, codes == g][counts[:, g] == 1].sum() for g in range(len(labels)))
    days = (counts > 0).sum(axis=1)
    total = on.sum()
    return {
        "groups": float(np.median(days)),
        "per_group": float(np.median(counts.sum(axis=1) / np.maximum(days, 1))),
        "alone": alone / total,
        "unlabelled": on[:, codes == -1].sum() / total,
    }


def gics_check(labels: pd.DataFrame, codes: pd.DataFrame) -> pd.DataFrame:
    """Set the labels against GICS, the classification of S&P and MSCI, for the labelled files
    on Wikipedia's list of today's members (codes, from data.read_wikipedia_codes, gives each
    one's GICS sector). One row per such file: file, sic_sector (its code's first two
    digits), gics (its GICS sector) and usual, the most common GICS sector among the files of
    its sic_sector (a tie goes to the first in alphabetical order)."""
    sic = labels.set_index("file")["sic"].fillna("").astype(str)
    table = pd.DataFrame({"file": codes["ticker"].map(ticker_key), "gics": codes["sector"]})
    table = table[table["file"].map(sic).fillna("").str.fullmatch(r"\d{4}")]
    table = table.reset_index(drop=True)
    table.insert(1, "sic_sector", table["file"].map(sic).str[:2])
    counts = table.groupby(["sic_sector", "gics"]).size().rename("files").reset_index()
    counts = counts.sort_values(["sic_sector", "files", "gics"], ascending=[True, False, True])
    usual = counts.drop_duplicates("sic_sector").set_index("sic_sector")["gics"]
    table["usual"] = table["sic_sector"].map(usual)
    return table
