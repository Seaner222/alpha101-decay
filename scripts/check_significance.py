r"""Phase 3, task 3.3: test each alpha's mean IC in each window, and write the report.

Run from the project root, once scripts/build_ic.py has saved the daily ICs:
    Windows:  .venv\Scripts\python scripts\check_significance.py
    macOS:    .venv/bin/python scripts/check_significance.py

Regresses each window's daily ICs in data/processed/ic.parquet on a constant with Newey and
West's standard errors, their rule of thumb setting the lags (evaluate.window_tests), and
writes reports/significance.md: how much the correction changes the standard errors, how
many alphas clear t > 3 in each window, the counts under other lags, and every alpha's mean
and t. Takes a few seconds. Sends no requests, and saves no table.
"""

from __future__ import annotations

import argparse
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from alpha101.clean import table_path
from alpha101.config import PROCESSED_DIR, REPORTS_DIR, WINDOWS
from alpha101.evaluate import window_tests
from alpha101.universe import window_of

REPORT = REPORTS_DIR / "significance.md"
HURDLE = 3.0  # the t an alpha must clear: Harvey, Liu and Zhu's hurdle (task 3.5)
OTHER_LAGS = {21: "about a month", 63: "about a quarter"}  # the check's lags, in trading days
SEED = 33  # the shuffles of the check on what long lags add


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--processed", type=Path, default=PROCESSED_DIR,
                        help="the folder that holds ic.parquet")
    parser.add_argument("--report", type=Path, default=REPORT, help="where to write the report")
    args = parser.parse_args(argv)

    ic = pd.read_parquet(table_path("ic", args.processed))
    figures = check(ic)
    for name in WINDOWS:
        row = figures["windows"][name]
        print(f"{name}: {row['over']} alphas with t > {HURDLE:g} and {row['under']} with"
              f" t < -{HURDLE:g}, {row['lags']} lags; standard error over the plain one,"
              f" median alpha {row['ratio']:.3f}")
    args.report.write_bytes(write_report(figures).encode("utf-8"))
    print(f"wrote {args.report}")
    return 0


def wide(tests: pd.DataFrame, column: str) -> pd.DataFrame:
    """One column of window_tests' table, the alphas as rows and the windows as columns."""
    return tests[column].unstack("window")[list(WINDOWS)]


def check(ic: pd.DataFrame) -> dict:
    """The report's figures, from the daily ICs: study days as rows, alphas as columns."""
    names = list(WINDOWS)
    tests = window_tests(ic)
    plain = window_tests(ic, lags=0)
    t, means, se = wide(tests, "t"), wide(tests, "mean"), wide(tests, "se")
    ratio = se / wide(plain, "se")
    label = window_of(ic.index, WINDOWS)
    spans = {name: label.index[label == name] for name in names}
    windows = {}
    for name in names:
        autocorrelation = ic.loc[spans[name]].apply(lambda s: s.dropna().autocorr(1))
        windows[name] = {
            "days": int(wide(tests, "days")[name].median()),
            "lags": int(wide(tests, "lags")[name].median()),
            "autocorrelation": float(autocorrelation.median()),
            "ratio": float(ratio[name].median()),
            "largest": (int(ratio[name].idxmax()), float(ratio[name].max())),
            "over": int((t[name] > HURDLE).sum()),
            "under": int((t[name] < -HURDLE).sum()),
            "over 2": int((t[name].abs() > 2).sum()),
            "needs": HURDLE * float(se[name].median()),
        }
    counts = {"plain": plain, "rule": tests}
    counts |= {lags: window_tests(ic, lags=lags) for lags in OTHER_LAGS}
    counts = {key: {name: (int((wide(found, "t")[name] > HURDLE).sum()),
                           int((wide(found, "t")[name] < -HURDLE).sum())) for name in names}
              for key, found in counts.items()}

    # What long lags add: each alpha's first-window ICs shuffled into a random order, which
    # leaves no streaks, and their standard errors set against the plain one.
    first = {names[0]: WINDOWS[names[0]]}
    rng = np.random.default_rng(SEED)
    shuffled = ic.loc[spans[names[0]]].copy()
    for alpha in shuffled.columns:
        values = shuffled[alpha].to_numpy(copy=True)
        has = np.isfinite(values)
        values[has] = rng.permutation(values[has])
        shuffled[alpha] = values
    flat = window_tests(shuffled, first, lags=0)["se"].to_numpy()
    noise = {}
    for key, lags in (("rule", None), (max(OTHER_LAGS), max(OTHER_LAGS))):
        spread = window_tests(shuffled, first, lags=lags)["se"].to_numpy() / flat
        noise[key] = (float(np.quantile(spread, 0.05)), float(np.quantile(spread, 0.95)))

    start, end = names[0], names[-1]
    strong_first = t.index[t[start] > HURDLE]
    strong_last = t.index[t[end] > HURDLE]
    return {
        "tests": tests,
        "t": t,
        "means": means,
        "windows": windows,
        "counts": counts,
        "noise": noise,
        "first strong": t.loc[strong_first].sort_values(start, ascending=False),
        "last strong": (len(strong_last), int((t.loc[strong_last, start] > 2).sum()),
                        int((means.loc[strong_last, start] < 0).sum())),
        "under": [(int(alpha), name, float(t.loc[alpha, name]))
                  for name in names for alpha in t.index[t[name] < -HURDLE]],
    }


def long_date(day) -> str:
    day = pd.Timestamp(day)
    return f"{day.day} {day:%B %Y}"


def signed(value: float, digits: int) -> str:
    """A number with its sign and a true minus sign."""
    return f"{value:+.{digits}f}".replace("-", "−")


def in_words(items: list[str]) -> str:
    return items[0] if len(items) == 1 else f"{', '.join(items[:-1])} and {items[-1]}"


def t_text(value: float) -> str:
    """A t-statistic to two decimals, or to more where two would round it onto the hurdle it
    does not clear, and in bold beyond the hurdle."""
    digits = 2
    while abs(value) <= HURDLE and round(abs(value), digits) >= HURDLE and digits < 6:
        digits += 1
    shown = signed(value, digits)
    return f"**{shown}**" if abs(value) > HURDLE else shown


def count(pair: tuple[int, int]) -> str:
    """A count of t > 3, with the count of t < -3 in brackets if there is one."""
    return f"{pair[0]}" + (f" ({pair[1]})" if pair[1] else "")


def write_report(figures: dict) -> str:
    """reports/significance.md."""
    names = list(WINDOWS)
    start, end = names[0], names[-1]
    windows, counts = figures["windows"], figures["counts"]
    t, means = figures["t"], figures["means"]
    hurdle = f"{HURDLE:g}"
    lines = [
        f"# Significance, checked on {long_date(date.today())}",
        "",
        "Phase 3, task 3.3. Each alpha's mean IC in each window (`reports/ic.md`) is tested"
        " against zero: `evaluate.window_tests` regresses the window's daily ICs on a"
        " constant, whose estimate is their mean, with Newey and West's standard error"
        " (statsmodels' `cov_type=\"HAC\"`), and the t-statistic is the mean over its standard"
        " error. A plain standard error assumes that each day's IC has nothing to do with the"
        " day before's. A persistent signal holds much the same positions for days, so its"
        " good and bad days come in streaks, which carry less information than as many"
        " separate days, and a plain standard error would make its t too large. Newey and"
        " West's adds the covariances of ICs up to a number of days apart, the lags, weighted"
        " down with the distance, so that streaks widen it. The lags follow Newey and West's"
        " rule of thumb, floor(4 (T/100)^(2/9)) for T days (`evaluate.newey_west_lags`). Days"
        " without an IC are left out, and the p-values, which task 3.5 uses, come from the"
        " normal distribution. `scripts/check_significance.py` reads"
        " `data/processed/ic.parquet` and writes this report in a few seconds, so no table of"
        " the tests is stored.",
        "",
        "## How much the correction matters",
        "",
        "| Window | Days | Lags | A day's IC against the day before's, median alpha |"
        " Standard error over the plain one, median alpha | Largest |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for name in names:
        row = windows[name]
        alpha, largest = row["largest"]
        lines.append(f"| {name} | {row['days']:,} | {row['lags']} |"
                     f" {signed(row['autocorrelation'], 3)} | {row['ratio']:.3f} |"
                     f" {largest:.3f} (Alpha {alpha}) |")
    ratios = [windows[name]["ratio"] for name in names]
    largest = max(windows[name]["largest"][1] for name in names)
    lines += [
        "",
        "A day's IC against the day before's is the correlation of an alpha's daily ICs with"
        " those of the day before, and the plain standard error is Newey and West's with no"
        " lags. A day's IC"
        " barely moves with the day before's, since each day's forward return runs from one"
        " open to the next, so no two overlap, and only signals that change slowly link them."
        " So the correction moves the median alpha's standard error by at most"
        f" {max(abs(r - 1) for r in ratios):.1%}, and widens the most persistent alpha's by"
        f" {largest - 1:.0%}.",
        "",
        f"## How many alphas clear t > {hurdle}",
        "",
        f"| Window | Days | t > {hurdle} | t < −{hurdle} | \\|t\\| > 2 |"
        f" Mean IC that t = {hurdle} needs |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name in names:
        row = windows[name]
        lines.append(f"| {name} | {row['days']:,} | {row['over']} | {row['under']} |"
                     f" {row['over 2']} | {row['needs']:.4f} |")
    growth = np.sqrt(windows[end]["days"] / windows[start]["days"])
    needs = in_words([f"{windows[name]['needs']:.4f} in {name}" for name in names])
    lines += [
        "",
        f"The last column is {hurdle} times the median alpha's standard error. A t-statistic"
        " grows with the square root of the days: with the same mean IC and the same daily"
        f" spread, an alpha's t over the {windows[end]['days']:,} days of {end} is"
        f" {growth:.2f} times its t over the {windows[start]['days']:,} of {start}. The"
        f" windows' spreads differ too, so t = {hurdle} needs a mean IC of {needs}. The counts"
        " cannot be compared as they stand, then: the decay regression of task 3.4 compares"
        " the mean ICs themselves.",
        "",
    ]
    strong = figures["first strong"]
    total, then_two, then_negative = figures["last strong"]
    later = names[1:]
    cleared_later = int((strong[later] > HURDLE).any(axis=1).sum())
    text = (f"The alphas that clear it change from window to window. The {len(strong)} that"
            f" clear t > {hurdle} in {start}, "
            + ("Alpha " if len(strong) == 1 else "Alphas ")
            + in_words([str(alpha) for alpha in strong.index])
            + (", clear it in neither later window" if cleared_later == 0 else
               f": {cleared_later} of them clear it in a later window too")
            + f". Of the {total} that clear it in {end}, {then_two or 'none'} had a t above 2"
            f" in {start}, and {then_negative or 'none'} had a negative mean there.")
    under = figures["under"]
    if under:
        text += (f" {'One alpha falls' if len(under) == 1 else f'{len(under)} fall'} below"
                 f" t = −{hurdle}: "
                 + in_words([f"Alpha {a} in {name} ({signed(v, 2)})" for a, name, v in under])
                 + ", which predicts returns in reverse there; each alpha keeps the sign the"
                 " paper gives it.")
    lines += [text, "", "## Other lags", ""]
    lags_rule = in_words([str(windows[name]["lags"]) for name in names])
    labels = {"plain": "None: the plain standard error", "rule": f"The rule's {lags_rule}"}
    labels |= {lags: f"{lags}, {words}" for lags, words in OTHER_LAGS.items()}
    lines += [
        f"Alphas with t > {hurdle}, and in brackets any with t < −{hurdle}:",
        "",
        "| Lags | " + " | ".join(names) + " |",
        "|---|" + "---:|" * len(names),
    ]
    for key, label in labels.items():
        lines.append(f"| {label} | " + " | ".join(count(counts[key][n]) for n in names) + " |")
    move = max(abs(counts[key][n][0] - counts["rule"][n][0]) for key in counts for n in names)
    low, high = figures["noise"]["rule"]
    low_long, high_long = figures["noise"][max(OTHER_LAGS)]
    lines += [
        "",
        f"No count moves by more than {move} from the rule's, so the counts do not turn on the"
        " lags. Longer lags would catch slower streaks, but each covariance they add is itself"
        f" an estimate, so they add noise. With each alpha's {start} ICs shuffled into a"
        " random order, which leaves no streaks at all, the standard error with"
        f" {max(OTHER_LAGS)} lags still ranges from {low_long:.2f} to {high_long:.2f} times the"
        f" plain one across the alphas, from the 5th percentile to the 95th, against"
        f" {low:.2f} to {high:.2f} with the rule's {windows[start]['lags']}.",
        "",
        "## Each alpha's mean IC and t",
        "",
        f"With the rule's lags; a t beyond ±{hurdle} is in bold.",
        "",
        "| Alpha | " + " | ".join(f"{n} mean | t" for n in names) + " |",
        "|---|" + "---:|---:|" * len(names),
    ]
    for alpha in t.index:
        cells = []
        for name in names:
            cells += [signed(means.loc[alpha, name], 4), t_text(t.loc[alpha, name])]
        lines.append(f"| {alpha} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "## Limits",
        "",
        f"1. **Luck.** With {len(t)} alphas tested in each window, a few clear any bar by"
        " chance. Task 3.5 counts them against Harvey, Liu and Zhu's hurdle and with Benjamini"
        " and Hochberg's method.",
        "2. **The windows' lengths**, as above: compare their mean ICs, not their counts.",
        f"3. **{end} rests on fewer stocks** until January's download (`reports/ic.md`).",
    ]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    sys.exit(main())
