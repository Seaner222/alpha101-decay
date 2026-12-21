r"""Phase 2, task 2.8: an industry for each price file, from its company's SEC record.

Run from the project root, once scripts/download_edgar.py has saved SEC's submissions.zip
and scripts/build_prices.py the price tables:
    Windows:  .venv\Scripts\python scripts\build_industry.py
    macOS:    .venv/bin/python scripts/build_industry.py

Reads every filer's record in the zip (about half a minute), finds each price file's record
(industry.match_files, which takes reference/edgar_ciks.csv first) and saves
data/processed/industry.csv: each file's CIK, how it was found, SEC's name for it and its
SIC code, whose first 2, 3 and 4 digits are the alphas' sector, industry and subindustry.
Writes reports/industry.md. If a file is left undecided, it lists the files, saves nothing
and exits with 1: decide them in reference/edgar_ciks.csv. Sends no requests.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import date
from pathlib import Path

import pandas as pd

from alpha101 import data
from alpha101.clean import MEMBER, table_path
from alpha101.config import PROCESSED_DIR, PROJECT_ROOT, REPORTS_DIR, STUDY_END, STUDY_START
from alpha101.edgar import SUBMISSIONS_ZIP, read_filers
from alpha101.industry import (
    DIGITS,
    EDGAR_CIKS_CSV,
    WAYS,
    gics_check,
    group_sizes,
    industry_groups,
    match_files,
    read_edgar_ciks,
)

REPORT = REPORTS_DIR / "industry.md"
# How many labelled files were outside the usual GICS sector of their SIC sector when each
# was checked by hand, and on which day: each was the right company.
CHECKED = (69, "21 December 2026")
# How many of the largest SIC sectors the report's GICS table shows.
SHOWN = 8
WAY_TEXT = {
    "hand": "`reference/edgar_ciks.csv` gives it, with a note on why",
    "ticker": "the file's label still trades and exactly one record lists it; Wikipedia's"
    " list of today's members gives the same record, or, for a company not on it, the"
    " record's names are like the company's",
    "listed": "no single record lists the label, but Wikipedia's list gives one",
    "name": "exactly one record went by one of the company's names while it was in the"
    " index, and filed reports then",
}


def relative(path) -> str:
    try:
        return Path(path).resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return str(path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--zip", type=Path, default=SUBMISSIONS_ZIP, help="SEC's submissions.zip")
    parser.add_argument("--processed", type=Path, default=PROCESSED_DIR,
                        help="the folder of the price tables; industry.csv goes in it too")
    parser.add_argument("--hand", type=Path, default=EDGAR_CIKS_CSV,
                        help="the hand-checked table")
    parser.add_argument("--report", type=Path, default=REPORT, help="where to write the report")
    args = parser.parse_args(argv)

    if not args.zip.is_file():
        print(f"no {args.zip}: run scripts/download_edgar.py first", file=sys.stderr)
        return 1
    member = pd.read_parquet(table_path(MEMBER, args.processed))
    member = member.loc[pd.Timestamp(STUDY_START) : pd.Timestamp(STUDY_END)]
    sources = pd.read_csv(args.processed / "price_sources.csv",
                          parse_dates=["first_day", "last_day", "start", "end"])
    codes = data.read_wikipedia_codes()
    changes = data.read_wikipedia_changes()
    started = time.perf_counter()
    print(f"reading {relative(args.zip)}", flush=True)
    filers, names = read_filers(args.zip)
    print(f"  {len(filers):,} filers with a SIC code or a ticker,"
          f" {time.perf_counter() - started:.0f} s", flush=True)

    try:
        hand = read_edgar_ciks(args.hand)
        labels = match_files(list(member.columns), sources, filers, names, changes, codes, hand)
    except ValueError as error:
        print(error, file=sys.stderr)
        return 1
    undecided = labels[labels["how"] == ""]
    if len(undecided):
        print(f"{len(undecided)} files undecided: decide them in {relative(args.hand)}",
              file=sys.stderr)
        for row in undecided.itertuples():
            print(f"  {row.file}: {row.note}", file=sys.stderr)
        return 1
    path = args.processed / "industry.csv"
    labels.to_csv(path, index=False, lineterminator="\n")
    print(f"saved {relative(path)}: {labels['how'].value_counts().to_dict()}")

    record_path = args.zip.with_suffix(".json")
    record = json.loads(record_path.read_text(encoding="utf-8")) if record_path.is_file() else None
    report = write_report(labels, record, len(filers), member, gics_check(labels, codes))
    args.report.write_bytes(report.encode("utf-8"))
    print(f"wrote {relative(args.report)}")
    return 0


def percent(share: float) -> str:
    return f"{100 * share:.1f}%"


def write_report(labels: pd.DataFrame, record: dict | None, filers: int,
                 member: pd.DataFrame, check: pd.DataFrame) -> str:
    """reports/industry.md: where the labels come from, their groups, and their limits."""
    days = pd.Series(member.to_numpy().sum(axis=0), index=member.columns)
    total = days.sum()
    by_file = labels.set_index("file")
    labelled = by_file["sic"].fillna("").astype(str).str.fullmatch(r"\d{4}")
    groups = industry_groups(labels)
    lines = [
        f"# Industry labels, built on {long_date(date.today())}",
        "",
        f"`scripts/build_industry.py` gave {labelled.sum()} of the {len(labels)} price files"
        " an industry: the SIC code (Standard Industrial Classification) in the record that"
        " SEC keeps of its company. The paper leaves the classification behind IndClass open"
        " and names SIC among its examples. Here a code's first 2 digits are the sector, its"
        " first 3 the industry and all 4 the subindustry. The labels are in"
        " `data/processed/industry.csv`, which git ignores; the"
        f" {(~labelled).sum()} files without one are listed below.",
        "",
        "## Where the codes come from",
        "",
    ]
    if record:
        lines.append(
            f"- SEC's `submissions.zip`, its copy of {record['last_modified']}, saved on"
            f" {long_date(pd.Timestamp(record['saved']))} by `scripts/download_edgar.py`:"
            f" {record['bytes']:,}"
            f" bytes, SHA-256 `{record['sha256']}`."
        )
    else:
        lines.append("- SEC's `submissions.zip`; no record of its download was beside it.")
    lines += [
        f"- The zip holds a record of each of SEC's filers; {filers:,} of them have a SIC"
        " code or a ticker. A record has one SIC code, the one SEC gives the company now or"
        " gave it last, so each file has one label for every day of the study.",
        "",
        "Each file's record was found in one of four ways, tried in order"
        " (`src/alpha101/industry.py`):",
        "",
        "| Way | When | Files | Member-days |",
        "|---|---|---:|---:|",
    ]
    for way in WAYS:
        files = by_file.index[by_file["how"] == way]
        lines.append(f"| {way} | {WAY_TEXT[way]} | {len(files)} |"
                     f" {percent(days.reindex(files).sum() / total)} |")
    lines += [
        "",
        "## The groups",
        "",
        "indneutralize sets each member against the mean of its group that day, so a member"
        " alone in its group gets 0, and a member without a label gets no value.",
        "",
        "| Level | Digits | Groups | Groups a day | Members per group | Member-days alone"
        " | Member-days without a label |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    alone = {}
    for level, digits in DIGITS.items():
        sizes = group_sizes(groups[level], member)
        alone[level] = sizes["alone"]
        lines.append(
            f"| {level} | {digits} | {groups[level].nunique()} | {sizes['groups']:.0f} |"
            f" {sizes['per_group']:.1f} | {percent(sizes['alone'])} |"
            f" {percent(sizes['unlabelled'])} |"
        )
    lines += [
        "",
        "Groups a day and members per group are medians over the study days. With about 500"
        " members, many four-digit codes have one company: on"
        f" {percent(alone['subindustry'])} of member-days a member is alone in its"
        " subindustry, and its value there is 0.",
        "",
        *gics_section(check, labels),
        "",
        "## Files without a label",
        "",
        "| File | Member-days | Why |",
        "|---|---:|---|",
    ]
    for file in by_file.index[~labelled]:
        lines.append(f"| {file} | {days.get(file, 0):,} | {by_file.loc[file, 'note']} |")
    lines += [
        "",
        f"They hold {percent(days.reindex(by_file.index[~labelled]).sum() / total)} of"
        " member-days, and the 18 alphas that use IndClass give them no value.",
        "",
        "## Decided by hand",
        "",
        "`reference/edgar_ciks.csv` decides the files that the other ways leave undecided:"
        " a record whose names are not like the company's, a file that task 1.4 found under"
        " a later company's label, a name that two records carried, or no record found at"
        " all. Each row has a note on why.",
        "",
        "| File | CIK | SEC's name | SIC |",
        "|---|---:|---|---|",
    ]
    hand = by_file[(by_file["how"] == "hand") & labelled]
    for file, row in hand.iterrows():
        lines.append(f"| {file} | {row['cik']} | {row['sec_name']} | {row['sic']}"
                     f" {row['sic_description']} |")
    lines += [
        "",
        "## Limits",
        "",
        "- A company carries today's code, or its last, back to 2010, even if its business"
        " has changed since.",
        "- Two files hold two companies each (`reports/clean_prices.md`), and each has the"
        " code of the one with more member-days. In DD the old DuPont, a member until August"
        " 2017, has SIC code 2820 where DuPont de Nemours has 2821: the same industry, but"
        " another subindustry. In CCEP both Coca-Cola Enterprises have 2086.",
    ]
    return "\n".join(lines) + "\n"


def gics_section(check: pd.DataFrame, labels: pd.DataFrame) -> list[str]:
    """The report's check of the SIC sectors against the GICS sectors on Wikipedia's list."""
    outside = check[check["gics"] != check["usual"]]
    sic = labels.set_index("file")[["sic", "sic_description"]]
    lines = [
        "## A check against GICS",
        "",
        "Wikipedia's list gives each of today's members its GICS sector, the classification"
        f" that S&P and MSCI keep. Of the {len(check)} labelled files on the list,"
        f" {len(check) - len(outside)} ({percent(1 - len(outside) / len(check))}) are in the"
        " GICS sector most common among the files of their SIC sector. The two schemes cut"
        " some lines of business differently, as the largest SIC sectors show:",
        "",
        "| SIC sector | Most common code | Files | Their GICS sectors |",
        "|---|---|---:|---|",
    ]
    sizes = check["sic_sector"].value_counts()
    largest = sorted(sizes.index, key=lambda code: (-sizes[code], code))[:SHOWN]
    for code in largest:
        mine = check[check["sic_sector"] == code]
        codes = sic.loc[mine["file"]].value_counts().sort_index()
        top = codes.sort_values(ascending=False, kind="stable").index[0]
        spread = mine["gics"].value_counts()
        spread = sorted(spread.items(), key=lambda pair: (-pair[1], pair[0]))
        lines.append(f"| {code} | {top[0]} {top[1]} | {len(mine)} |"
                     f" {', '.join(f'{sector} {n}' for sector, n in spread)} |")
    count, day = CHECKED
    lines.append("")
    if len(outside) == count:
        lines.append(
            f"On {day} each of the {count} files outside their SIC sector's most common GICS"
            " sector was checked by hand: each is the right company, in a line of business"
            " that the two schemes place apart, such as health insurers (SIC insurance, GICS"
            " Health Care) or card networks (SIC business services, GICS Financials)."
        )
    else:
        lines.append(
            f"{len(outside)} files are outside their SIC sector's most common GICS sector."
            f" When {count} were, on {day}, each was checked by hand and found to be the right"
            " company; check the others: "
            + ", ".join(sorted(outside["file"])) + "."
        )
    return lines


def long_date(day) -> str:
    return f"{day.day} {day:%B %Y}"


if __name__ == "__main__":
    sys.exit(main())
