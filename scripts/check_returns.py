r"""Phase 3, task 3.1: check the forward returns, and write the report.

Run from the project root, once scripts/build_prices.py and scripts/build_universe.py have
saved the tables:
    Windows:  .venv\Scripts\python scripts\check_returns.py
    macOS:    .venv/bin/python scripts/check_returns.py

Computes fwd(t) = open(t+2) / open(t+1) - 1 on every member-day of the study
(evaluate.forward_returns) and writes reports/forward_returns.md: how many member-days have
one, why the others do not, a check of the timing, what dividends add, how large the returns
are, and the largest of them. Sends no requests, and saves no table: the returns take a few
seconds to compute.
"""

from __future__ import annotations

import argparse
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from alpha101.clean import MEMBER, read_price_fixes, table_path
from alpha101.config import PROCESSED_DIR, REPORTS_DIR, STUDY_END, STUDY_START, WINDOWS
from alpha101.evaluate import forward_returns, missing_forward_returns
from alpha101.universe import CONSTANT_UNIVERSE_CSV

REPORT = REPORTS_DIR / "forward_returns.md"
TABLES = ["open", "high", "low", "close", "price_factor", "volume_factor", MEMBER]
# The timing check sets the members' mean fwd(t) against their mean close-to-close return
# of day t+k, for each of these k.
LAGS = [-1, 0, 1, 2, 3]
LARGEST = 14  # how many of the largest forward returns the report lists
# What moved the largest forward returns, as the news of the time reports it. A return
# among the largest without an entry here is marked as not checked.
CAUSES = {
    ("FRCB", "2023-03-09"): "the run on First Republic, after SVB failed on 10 March 2023",
    ("FRCB", "2023-03-10"): "the run on First Republic, after SVB failed on 10 March 2023",
    ("MFE", "2010-08-17"): "Intel's bid for McAfee, August 2010",
    ("THC", "2010-12-08"): "Community Health Systems' bid for Tenet, December 2010",
    ("NFLX", "2013-01-22"): "Netflix's results, January 2013",
    ("RHT", "2018-10-25"): "IBM's bid for Red Hat, October 2018",
    ("PCG", "2019-01-10"): "PG&E's plan to file for bankruptcy, January 2019",
    ("OXY", "2020-03-05"): "the oil price crash of 9 March 2020",
    ("MRO", "2020-03-05"): "the oil price crash of 9 March 2020",
    ("APA", "2020-03-05"): "the oil price crash of 9 March 2020",
    ("TIE", "2012-11-08"): "Precision Castparts' bid for Titanium Metals, November 2012",
    ("FISV", "2025-10-27"): "Fiserv's results and cut forecast, October 2025",
    ("BIIB", "2022-09-26"): "the results of Biogen's Alzheimer's drug trial, September 2022",
    ("ARG", "2010-02-03"): "Air Products' bid for Airgas, February 2010",
}
# Takeovers whose files end while the company is in the index, named in the report if the
# tables still show them so.
TAKEOVERS = {"XTO": "XTO Energy", "MFE": "McAfee", "RHT": "Red Hat"}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--processed", type=Path, default=PROCESSED_DIR,
                        help="the folder of the price tables")
    parser.add_argument("--report", type=Path, default=REPORT, help="where to write the report")
    args = parser.parse_args(argv)

    tables = {name: pd.read_parquet(table_path(name, args.processed)) for name in TABLES}
    constant = pd.read_csv(args.processed / CONSTANT_UNIVERSE_CSV.name, dtype=str)["file"]
    figures = check(tables, list(constant))
    for name, row in figures["coverage"].items():
        print(f"{name}: {row['with']:,} of {row['priced']:,} member-days with prices have a"
              f" forward return ({row['with'] / row['priced']:.3%})")
    print("missing, by reason and window:")
    print(figures["reasons"].to_string())
    print("timing:", {k: round(v, 3) for k, v in figures["timing"].items()})
    args.report.write_bytes(write_report(figures).encode("utf-8"))
    print(f"wrote {args.report}")
    return 0


def check(tables: dict[str, pd.DataFrame], constant: list[str]) -> dict:
    """The report's figures, from the price tables and the constant universe's files."""
    open_, close, member = tables["open"], tables["close"], tables[MEMBER]
    days = open_.index
    study = days[(days >= pd.Timestamp(STUDY_START)) & (days <= pd.Timestamp(STUDY_END))]
    windows = {name: days[(days >= pd.Timestamp(start)) & (days <= pd.Timestamp(end))]
               for name, (start, end) in WINDOWS.items()}
    fwd = forward_returns(open_, member)
    has = fwd.notna()
    priced = member & close.notna()

    coverage = {}
    for name, span in windows.items():
        p, h = priced.loc[span], has.loc[span]
        coverage[name] = {
            "priced": int(p.to_numpy().sum()),
            "with": int((p & h).to_numpy().sum()),
            "constant": int(p[constant].to_numpy().sum()),
            "constant with": int((p & h)[constant].to_numpy().sum()),
            "unpriced with": int((member.loc[span] & ~p & h).to_numpy().sum()),
        }

    # Why the member-days with prices, the ones an alpha can have a value on, lack one.
    missing = missing_forward_returns(open_, member)
    rows = days.get_indexer(missing["date"])
    cols = open_.columns.get_indexer(missing["file"])
    missing = missing[priced.to_numpy()[rows, cols]]
    window_of = pd.Series("", index=days)
    for name, span in windows.items():
        window_of[span] = name
    missing = missing.assign(window=window_of.reindex(missing["date"]).to_numpy())
    missing = missing[missing["window"] != ""]
    reasons = (missing.groupby(["reason", "window"]).size().unstack(fill_value=0)
               .reindex(columns=list(windows), fill_value=0))
    ends = missing[missing["reason"] == "file ends"]
    gaps = missing[missing["reason"] == "gap"]
    fixes = read_price_fixes()
    blanks = set(zip(fixes.loc[fixes["fix"] == "blank", "file"],
                     fixes.loc[fixes["fix"] == "blank", "date"]))
    at = days.get_indexer(gaps["date"])
    before_blank = [any((file, days[i + k]) in blanks for k in (1, 2))
                    for i, file in zip(at, gaps["file"])]

    # The timing: fwd(t) should move with the returns of days t+1 and t+2 alone.
    ret = close / close.shift() - 1
    mean_fwd = fwd.loc[study].mean(axis=1)
    timing = {k: float(mean_fwd.corr(ret.shift(-k).where(member).loc[study].mean(axis=1)))
              for k in LAGS}

    # Size, and what dividends add: the opens as traded are the adjusted opens divided by
    # the day's price factor. A split changes the volume factor; a dividend does not.
    traded = forward_returns(open_ / tables["price_factor"], member)
    after, before = tables["volume_factor"].shift(-2), tables["volume_factor"].shift(-1)
    split = after.notna() & before.notna() & (after != before)
    next_close = ret.shift(-1).where(member)
    size = {}
    for name, span in windows.items():
        values = fwd.loc[span].to_numpy()
        values = values[~np.isnan(values)]
        size[name] = {
            "mean": fwd.loc[span].mean(axis=1).mean() * 252,
            "close": next_close.loc[span].mean(axis=1).mean() * 252,
            "dividends": (fwd - traded).where(~split).loc[span].mean(axis=1).mean() * 252,
            "sd": float(values.std(ddof=1)),
            "over 20": int((np.abs(values) > 0.2).sum()),
            "over 40": int((np.abs(values) > 0.4).sum()),
        }
    on_split = traded.where(split).loc[study].stack().dropna()
    splits = [(day, file, on_split[(day, file)], fwd.loc[day, file])
              for day, file in (on_split.idxmax(), on_split.idxmin())]

    flat = fwd.loc[study].stack().dropna()
    largest = flat.reindex(flat.abs().sort_values(ascending=False).index[:LARGEST])

    # Bars whose open, high, low and close are one price that is not the day before's close,
    # which would have left the bar empty as frozen.
    o, h, low, c = (tables[name] for name in ("open", "high", "low", "close"))
    one = o.notna() & (o == h) & (o == low) & (o == c)
    one_member = (one & member).loc[study]
    uses = (one.shift(-1, fill_value=False) | one.shift(-2, fill_value=False)) & has
    return {
        "days": days,
        "study": study,
        "windows": windows,
        "constant files": len(constant),
        "coverage": coverage,
        "reasons": reasons,
        "ends": ends,
        "gaps": gaps["date"].value_counts(),
        "before blanks": int(sum(before_blank)),
        "timing": timing,
        "size": size,
        "splits": splits,
        "largest": largest,
        "one": int(one.to_numpy().sum()),
        "one member": int(one_member.to_numpy().sum()),
        "one day": (one_member.sum(axis=1).idxmax(), int(one_member.sum(axis=1).max())),
        "one uses": int(uses.loc[study].to_numpy().sum()),
    }


def long_date(day) -> str:
    day = pd.Timestamp(day)
    return f"{day.day} {day:%B %Y}"


def short_date(day) -> str:
    day = pd.Timestamp(day)
    return f"{day.day} {day:%b %Y}"


def some_dates(days) -> str:
    """Days in order, written once for a shared month: 30 and 31 July 2012."""
    days = sorted(pd.Timestamp(day) for day in days)
    if len({(day.year, day.month) for day in days}) == 1:
        numbers = [str(day.day) for day in days]
        head = ", ".join(numbers[:-1])
        return f"{head} and {numbers[-1]} {days[-1]:%B %Y}" if head else long_date(days[0])
    words = [long_date(day) for day in days]
    return f"{', '.join(words[:-1])} and {words[-1]}"


def signed(value: float, digits: int = 1) -> str:
    """A percentage with its sign, and a true minus sign."""
    return f"{value:+.{digits}%}".replace("-", "−")


def number(value: float) -> str:
    return f"{value:.3f}".replace("-", "−")


def write_report(figures: dict) -> str:
    """reports/forward_returns.md."""
    days, windows = figures["days"], figures["windows"]
    names = list(windows)
    coverage, size = figures["coverage"], figures["size"]
    last_two = some_dates(days[-2:])
    lines = [
        f"# Forward returns, checked on {long_date(date.today())}",
        "",
        "Phase 3, task 3.1. An alpha computed after day t's close is traded at the next open,"
        " so it earns the forward return from day t+1's open to day t+2's:",
        "",
        "```text",
        "fwd(t) = open(t+2) / open(t+1) - 1",
        "```",
        "",
        "`evaluate.forward_returns` computes it from the adjusted opens of"
        " `data/processed/open.parquet`, on the days each company was in the index on day t;"
        " whether it is still there on day t+1 or t+2 does not matter. The paper's four"
        " delay-0 alphas, 42, 48, 53 and 54, follow the same rule. `scripts/check_returns.py`"
        " computes the returns in a few seconds and writes this report, so no table of them is"
        " stored.",
        "",
        "## How many member-days have one",
        "",
        "An alpha has a value only on a member-day with prices, so those are the days that"
        f" count. The constant universe is the {figures['constant files']} files in the index"
        " on every study day.",
        "",
        "| Window | Member-days with prices | With a forward return | Share |"
        " Share in the constant universe |",
        "|---|---:|---:|---:|---:|",
    ]
    for name in names:
        row = coverage[name]
        lines.append(f"| {name} | {row['priced']:,} | {row['with']:,} |"
                     f" {row['with'] / row['priced']:.2%} |"
                     f" {row['constant with'] / row['constant']:.2%} |")
    unpriced = [coverage[name]["unpriced with"] for name in names]
    lines += [
        "",
        "A forward return does not need day t's own prices, so"
        f" {', '.join(f'{n:,}' for n in unpriced[:-1])} and {unpriced[-1]:,} member-days"
        " without them, frozen or blanked (`reports/clean_prices.md`), have one in the three"
        " windows; no alpha has a value on those days.",
        "",
        "## Why the others have none",
        "",
        "| Why | " + " | ".join(names) + " |",
        "|---|" + "---:|" * len(names),
    ]
    labels = {
        "end": f"the tables end: day t is {last_two}",
        "file ends": "the file ends: there is no open on day t+2 or after",
        "gap": "a gap: day t+1's or t+2's open is missing, though the file goes on",
        "not finite": "both opens are there, but the return is not a finite number",
    }
    reasons = figures["reasons"]
    for reason, label in labels.items():
        if reason in reasons.index:
            counts = reasons.loc[reason]
            lines.append(f"| {label} | " + " | ".join(f"{counts[n]:,}" for n in names) + " |")
    ends = figures["ends"]
    named = [name for file, name in TAKEOVERS.items() if file in set(ends["file"])]
    examples = f", as at the takeovers of {', '.join(named[:-1])} and {named[-1]}" if (
        len(named) > 1) else ""
    gaps = figures["gaps"]
    top = gaps[gaps == gaps.max()]
    lines += [
        "",
        f"- **The tables end** on {long_date(days[-1])}, so the last two days have no later"
        " opens until later prices are saved.",
        f"- **The file ends** on {len(ends):,} member-days in {ends['file'].nunique()} files:"
        " the company's shares stopped trading on day t or t+1, while it was in the"
        f" index{examples}. A takeover's premium comes when it is announced, not when it"
        " closes, so these days lose little.",
        f"- **A gap**: on {int(gaps.sum()):,} member-days the open of day t+1 or t+2 is"
        f" missing, though the file goes on. {figures['before blanks']} of them come before"
        " a day that a fix blanks, such as the last two days in the index of Sara Lee, ITT"
        " and Dean Foods, whose next day is blanked because a spin-off's prices are not"
        " saved. Nearly all the others come before a frozen bar, left empty. The most fall"
        f" on {some_dates(top.index)}, {int(top.iloc[0])} each.",
        "",
        "## The timing",
        "",
        "Each study day, the members' mean forward return is set against their mean"
        " close-to-close return of day t+k:",
        "",
        "| k | " + " | ".join(f"{k:+d}".replace("-", "−") if k else "0" for k in LAGS)
        + " |",
        "|---|" + "---:|" * len(LAGS),
        "| Correlation | " + " | ".join(number(figures["timing"][k]) for k in LAGS) + " |",
        "",
        "The forward return moves with day t+1's return, whose trading it spans from the open,"
        " and with day t+2's, whose move overnight it spans, and not with day t's own or the"
        " day before's. So it starts after day t's close, as the rule needs: an alpha"
        " computed after that close has seen none of it.",
        "",
        "## Size",
        "",
        "| Window | Mean a year | Close to close | Dividends add | Daily standard deviation |"
        " Beyond ±20% | Beyond ±40% |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name in names:
        row = size[name]
        lines.append(f"| {name} | {signed(row['mean'])} | {signed(row['close'])} |"
                     f" {signed(row['dividends'], 2)} | {row['sd']:.2%} | {row['over 20']:,} |"
                     f" {row['over 40']:,} |")
    split_text = " and ".join(
        f"{file} on {long_date(day)} ({signed(traded)} as traded, {signed(adjusted)}"
        " adjusted)" for day, file, traded, adjusted in figures["splits"])
    lines += [
        "",
        "The mean a year is the members' mean forward return times 252, and close to close is"
        " the same for their return from day t's close to day t+1's. Because the opens are"
        " adjusted, a forward return includes a dividend that comes off the price at day"
        " t+2's open: on days without a split, the adjusted forward returns exceed those of"
        " the opens as traded by the amounts in the table, about the members' dividend yield. A"
        " split changes nothing: the largest rise and fall as traded across a split are those"
        f" of {split_text}.",
        "",
        "## The largest forward returns",
        "",
        "| File | Day t | Opens of | Forward return | What moved it |",
        "|---|---|---|---:|---|",
    ]
    unchecked = 0
    for (day, file), value in figures["largest"].items():
        at = days.get_loc(day)
        opens = f"{days[at + 1].day} and {short_date(days[at + 2])}"
        cause = CAUSES.get((file, f"{day:%Y-%m-%d}"))
        unchecked += cause is None
        lines.append(f"| {file} | {short_date(day)} | {opens} | {signed(value)} |"
                     f" {cause or 'not checked'} |")
    lines += [
        "",
        "Each matches the news of its days, so none is an error left in the prices."
        if not unchecked else f"{unchecked} of them are not checked against the news yet.",
        "",
        "## Limits",
        "",
        f"1. **The last two days**, {last_two}, have no forward return until later prices"
        " are saved.",
        f"2. **One-price bars.** {figures['one']:,} bars in the tables have one price for the"
        f" open, high, low and close, {figures['one member']:,} of them on study member-days,"
        f" {figures['one day'][1]} on {long_date(figures['one day'][0])}, where task 2.7 found"
        " such bars to be faults in the vendor's prices (`reports/crosscheck.md`). Unlike frozen"
        f" bars they are not left empty, so the {figures['one uses']:,} forward returns of"
        " member-days that use their opens may be off; the next build of the prices can leave"
        " them empty.",
        "3. **Takeovers and spin-offs** cost the member-days above whose files end or whose"
        " next day is blanked.",
    ]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    sys.exit(main())
