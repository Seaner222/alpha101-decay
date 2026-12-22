r"""Phase 3, tasks 3.3 and 3.5: test each alpha's mean IC in each window, set the counts
against luck, and write the report.

Run from the project root, once scripts/build_ic.py has saved the daily ICs:
    Windows:  .venv\Scripts\python scripts\check_significance.py
    macOS:    .venv/bin/python scripts/check_significance.py

Regresses each window's daily ICs in data/processed/ic.parquet on a constant with Newey and
West's standard errors, their rule of thumb setting the lags (evaluate.window_tests), and
writes reports/significance.md: how much the correction changes the standard errors, how
many alphas clear t > 3 in each window, the counts under other lags, what luck alone gives
when the alphas move together (evaluate.luck_t), how many alphas pass Benjamini and
Hochberg's correction (evaluate.multiple_testing), and every alpha's mean and t. Takes about
half a minute. Sends no requests, and saves no table.
"""

from __future__ import annotations

import argparse
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binom, norm

from alpha101.clean import table_path
from alpha101.config import PROCESSED_DIR, REPORTS_DIR, WINDOWS
from alpha101.evaluate import MULTIPLE_TESTING, luck_t, multiple_testing, window_tests
from alpha101.universe import window_of

REPORT = REPORTS_DIR / "significance.md"
HURDLE = 3.0  # the t an alpha must clear: Harvey, Liu and Zhu's hurdle
OTHER_LAGS = {21: "about a month", 63: "about a quarter"}  # the check's lags, in trading days
SEED = 33  # the shuffles of the check on what long lags add
LUCK = {"resamples": 2000, "block": 20, "seed": 35}  # luck's histories (evaluate.luck_t)
CHECK_BLOCKS = {1: "single days", 63: "blocks of 63 days"}  # other block lengths, as a check
CHECK_RESAMPLES = 1000
RATE = 0.05  # the bound the multiple-testing corrections keep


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
        luck, passes = figures["luck"][name], figures["corrections"][name]["passes"]
        print(f"  luck gives as many above t > {HURDLE:g} in {luck['share']:.1%} of histories;"
              f" Benjamini-Hochberg passes {passes['fdr_bh']}")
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
    longer = (wide(counts[min(OTHER_LAGS)], "se") / se).median()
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

    # What luck gives: each alpha's ICs less their mean, redrawn in blocks of days.
    luck = luck_t(ic, **LUCK)
    checks = {block: luck_t(ic, resamples=CHECK_RESAMPLES, block=block, seed=LUCK["seed"])
              for block in CHECK_BLOCKS}
    chance = {}
    for name in names:
        found, row = luck.loc[name], windows[name]
        over = (found > HURDLE).sum(axis=1)
        both = (found.abs() > HURDLE).sum(axis=1)
        two = (found.abs() > 2).sum(axis=1)
        best = float(np.percentile(found.max(axis=1), 95))
        chance[name] = {
            "mean": float(over.mean()),
            "share": float((over >= row["over"]).mean()),
            "both share": float((both >= row["over"] + row["under"]).mean()),
            "any": float((over > 0).mean()),
            "checks": {block: float(((other.loc[name] > HURDLE).sum(axis=1)
                                     >= row["over"]).mean())
                       for block, other in checks.items()},
            "sd": float(np.nanstd(found.to_numpy())),
            "check sd": {block: float(np.nanstd(other.loc[name].to_numpy()))
                         for block, other in checks.items()},
            "two mean": float(two.mean()),
            "two 95th": float(np.percentile(two, 95)),
            "two share": float((two >= row["over 2"]).mean()),
            "best": best,
            "clear best": int((t[name] > best).sum()),
        }
    tests_a_window = int(t.notna().sum().max())
    independent = {
        "over": tests_a_window * norm.sf(HURDLE),
        "two mean": tests_a_window * 2 * norm.sf(2),
        "two 95th": float(binom.ppf(0.95, tests_a_window, 2 * norm.sf(2))),
        "one-sided": float(norm.isf(RATE / tests_a_window)),
        "two-sided": float(norm.isf(RATE / 2 / tests_a_window)),
    }
    p = wide(tests, "p")
    corrections = {}
    for name in names:
        passes = {method: multiple_testing(p[name], RATE, method) for method in MULTIPLE_TESTING}
        bh = passes["fdr_bh"].to_numpy()
        corrections[name] = {
            "passes": {method: int(found.sum()) for method, found in passes.items()},
            "smallest": float(t.loc[bh, name].abs().min()) if bh.any() else np.nan,
            "negative": [int(alpha) for alpha in t.index[bh & (t[name] < 0).to_numpy()]],
        }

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
        "longer": {name: float(longer[name]) for name in names},
        "luck": chance,
        "independent": independent,
        "tests a window": tests_a_window,
        "corrections": corrections,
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


def in_words(items: list[str], joiner: str = "and") -> str:
    return items[0] if len(items) == 1 else f"{', '.join(items[:-1])} {joiner} {items[-1]}"


def t_text(value: float) -> str:
    """A t-statistic to two decimals, or to more where two would round it onto the hurdle it
    does not clear, and in bold beyond the hurdle."""
    digits = 2
    while abs(value) <= HURDLE and round(abs(value), digits) >= HURDLE and digits < 6:
        digits += 1
    shown = signed(value, digits)
    return f"**{shown}**" if abs(value) > HURDLE else shown


def share_text(share: float, histories: int) -> str:
    """How often luck gives a count: a percentage, to two decimals below 1%, or 0 of the
    histories."""
    if share == 0:
        return f"0 of {histories:,}"
    return f"{share:.2%}" if share < 0.01 else f"{share:.1%}"


def noise_text(figures: dict) -> str:
    """How far the borderline shares of luck's histories could move with other draws, by two
    standard errors."""
    histories = LUCK["resamples"]
    near = [(f"{name}'s {row['share']:.1%}", row["share"])
            for name, row in figures["luck"].items() if 0.01 <= row["share"] < 0.1]
    near = near or [("a share of 3.0%", 0.03)]
    return in_words([f"{text} could be off by"
                     f" {200 * np.sqrt(share * (1 - share) / histories):.1f} points either way"
                     for text, share in near]) + " (two standard errors)"


def plural(n: int, word: str) -> str:
    """The word, with an s unless n is 1."""
    return word if n == 1 else word + "s"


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
        "Phase 3, tasks 3.3 and 3.5. Each alpha's mean IC in each window (`reports/ic.md`) is"
        " tested"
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
        " without an IC are left out, and the p-values come from the normal distribution. With"
        " 100 alphas tested in each window, a few clear any bar by luck: the sections on luck"
        " and on Benjamini and Hochberg's method ask how far the counts go beyond it."
        " `scripts/check_significance.py` reads `data/processed/ic.parquet` and writes this"
        " report in about half a minute, most of it spent on luck's histories, so no table of"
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
    ]
    lines += luck_section(figures)
    lines += [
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
        "1. **What beyond luck means.** Luck's histories assume that no alpha has any true IC,"
        " so a count beyond luck says that some of the alphas that clear the bar are real, not"
        " which ones or how many. Benjamini and Hochberg's method speaks to that, as the"
        " expected share of false finds among the alphas it accepts.",
        f"2. **Luck's histories** are drawn from each window's own days, in blocks of"
        f" {LUCK['block']}, so they keep no streak longer than a block. Their shares carry the"
        f" noise of {LUCK['resamples']:,} draws: {noise_text(figures)}.",
        "3. **The windows' lengths**, as above: compare their mean ICs, not their counts.",
        f"4. **{end} rests on fewer stocks** until January's download (`reports/ic.md`).",
    ]
    return "\n".join(lines) + "\n"


def luck_section(figures: dict) -> list[str]:
    """The report's sections on luck and on Benjamini and Hochberg's correction."""
    names = list(WINDOWS)
    windows, chance, independent = figures["windows"], figures["luck"], figures["independent"]
    corrections, tests = figures["corrections"], figures["tests a window"]
    hurdle, histories, blocks = f"{HURDLE:g}", LUCK["resamples"], list(CHECK_BLOCKS)
    lines = [
        "## Luck",
        "",
        "[Harvey, Liu and Zhu](https://www.nber.org/papers/w20592) argue that, with hundreds of"
        f" factors already tried, a new one should clear t > {hurdle} rather than 2. If no"
        " alpha predicted anything, each t would be close to a draw from the normal"
        f" distribution, and out of {tests} independent draws about {independent['over']:.2f}"
        f" would land above {hurdle}. The alphas are not independent, though: on a given day"
        " their ICs rise and fall together (`reports/decay.md`), so a lucky stretch of days"
        " lifts many of them at once, and luck's counts come in clusters. `evaluate.luck_t`"
        " keeps that. In each window it takes each alpha's mean out of its daily ICs, so that"
        f" no alpha has any true IC, and draws {histories:,} histories of the window's length"
        f" from blocks of {LUCK['block']} consecutive days, each day keeping all the alphas'"
        " ICs together. Each history gets the t-statistics of the tables above, and the counts"
        f" below are luck's. As a check, {CHECK_RESAMPLES:,} more histories are drawn from"
        f" {in_words(list(CHECK_BLOCKS.values()))}, the longer about a quarter.",
        "",
        f"| Window | Alphas with t > {hurdle} | Luck's average | Luck gives as many or more |"
        + "".join(f" With {CHECK_BLOCKS[block]} |" for block in blocks),
        "|---|---:|---:|---:|" + "---:|" * len(blocks),
    ]
    for name in names:
        row = chance[name]
        lines.append(f"| {name} | {windows[name]['over']} | {row['mean']:.2f} |"
                     f" {share_text(row['share'], histories)} |"
                     + "".join(f" {share_text(row['checks'][block], CHECK_RESAMPLES)} |"
                               for block in blocks))
    shares = {name: [chance[name]["share"], *chance[name]["checks"].values()] for name in names}
    beyond = [name for name in names if max(shares[name]) < 0.01]
    near = [name for name in names if name not in beyond and chance[name]["share"] < 0.1]
    text = []
    if beyond:
        text.append(f"The {plural(len(beyond), 'count')} of {in_words(beyond)}"
                    f" {'is' if len(beyond) == 1 else 'are'} beyond luck, which gives as many in"
                    " fewer than 1 history in 100 with any of the blocks.")
    for name in names:
        if name in beyond:
            continue
        found = windows[name]["over"]
        share = share_text(chance[name]["share"], histories)
        if name in near:
            checks = in_words([f"{share_text(value, CHECK_RESAMPLES)} with {CHECK_BLOCKS[block]}"
                               for block, value in chance[name]["checks"].items()])
            text.append(f"{name}'s {found} {'is' if found == 1 else 'are'} borderline: luck"
                        f" gives as many in {share} of histories, {checks}.")
        else:
            text.append(f"{name}'s {found} {'is' if found == 1 else 'are'} within luck, which"
                        f" gives as many in {share} of histories.")
    single, month, longer = min(CHECK_BLOCKS), min(OTHER_LAGS), figures["longer"]
    for name in names:
        sd, single_sd = chance[name]["sd"], chance[name]["check sd"][single]
        if sd - single_sd > 0.02:
            others = in_words([f"{signed(100 * (longer[other] - 1), 1)}%" for other in names
                               if other != name])
            text.append(f"In {name}, luck's t-statistics spread with a standard deviation of"
                        f" {sd:.2f}, against {single_sd:.2f} with {CHECK_BLOCKS[single]}. Its"
                        f" ICs run in streaks that its {windows[name]['lags']} lags, with their"
                        f" falling weights, do not fully allow for: with {month} lags, its"
                        " median alpha's standard error changes by"
                        f" {signed(100 * (longer[name] - 1), 1)}%, against {others} in the other"
                        f" windows. {CHECK_BLOCKS[single].capitalize()} break the streaks up, so"
                        " they give luck less room.")
    expected = in_words([f"{chance[name]['mean']:.2f} of {name}'s {windows[name]['over']}"
                         f" ({chance[name]['mean'] / max(windows[name]['over'], 1):.0%})"
                         for name in names])
    both = in_words([f"{share_text(chance[name]['both share'], histories)} in {name}"
                     for name in names])
    anyone = [chance[name]["any"] for name in names]
    lines += [
        "",
        " ".join(text),
        "",
        f"Luck's average caps the expected number of false finds among the alphas above"
        f" t = {hurdle}: at most {expected}. Counting the alphas below t = −{hurdle} too, as"
        f" |t| > {hurdle}, the share of histories with as many is {both}. Luck puts at least"
        f" one alpha above t = {hurdle} in {min(anyone):.0%} to {max(anyone):.0%} of"
        " histories.",
        "",
        "| Window | Alphas with \\|t\\| > 2 | Luck's average | Luck's 95th percentile |"
        " Luck gives as many or more |",
        "|---|---:|---:|---:|---:|",
    ]
    for name in names:
        row = chance[name]
        lines.append(f"| {name} | {windows[name]['over 2']} | {row['two mean']:.1f} |"
                     f" {row['two 95th']:.0f} | {share_text(row['two share'], histories)} |")
    averages = [chance[name]["two mean"] for name in names]
    tops = [chance[name]["two 95th"] for name in names]
    loose = [f"the {windows[name]['over 2']} of {name}" for name in names
             if chance[name]["two share"] >= 0.05]
    within = f", so {in_words(loose)} are within luck at that level" if loose else ""
    bars = in_words([f"{chance[name]['best']:.2f} in {name}" for name in names], "or")
    clear = in_words([f"{chance[name]['clear best']} in {name}" for name in names])
    lines += [
        "",
        f"At the 5% level, |t| > 2, luck's average is {min(averages):.1f} to"
        f" {max(averages):.1f} alphas, close to the {independent['two mean']:.1f} that {tests}"
        " independent tests would give. But because the alphas move together, its 95th"
        f" percentile is {min(tops):.0f} to {max(tops):.0f} alphas, against"
        f" {independent['two 95th']:.0f} for independent tests{within}.",
        "",
        f"In only 5% of histories does luck take even the best of the {tests} alphas above"
        f" {bars}. So an alpha above its window's bar is unlikely to be luck, even allowing"
        f" for the {tests} tries and for how the alphas move together. The alphas above these"
        f" bars number {clear}. Bonferroni's bar for {tests} independent tests at {RATE:.0%},"
        f" one-sided, is {independent['one-sided']:.2f}, and Harvey, Liu and Zhu's {hurdle}"
        " sits a little below these.",
        "",
        "## Benjamini and Hochberg",
        "",
        "Bonferroni's and Holm's methods keep the chance of even one false find among the"
        f" {tests} tests at {RATE:.0%}. Bonferroni's accepts an alpha only if its |t| is above"
        f" {independent['two-sided']:.2f}, and Holm's lowers that bar a little for each alpha it"
        " accepts. Benjamini and Hochberg's keeps the expected share of false finds among the"
        f" alphas it accepts at {RATE:.0%} instead: it sorts the {tests} two-sided p-values of"
        " the tables above and accepts the k smallest, k the largest rank whose p-value is at"
        f" most k / {tests} × {RATE:.0%} (`evaluate.multiple_testing`). Its guarantee is proven"
        " for independent tests and for some kinds of positive dependence; Benjamini and"
        " Yekutieli's holds under any dependence, at a stricter bar.",
        "",
        "| Window | Benjamini-Hochberg | Smallest \\|t\\| it accepts | Benjamini-Yekutieli |"
        " Holm |",
        "|---|---:|---:|---:|---:|",
    ]
    for name in names:
        row = corrections[name]
        smallest = "" if np.isnan(row["smallest"]) else f"{row['smallest']:.2f}"
        lines.append(f"| {name} | {row['passes']['fdr_bh']} | {smallest} |"
                     f" {row['passes']['fdr_by']} | {row['passes']['holm']} |")
    most = max(names, key=lambda name: corrections[name]["passes"]["fdr_bh"])
    text = (f"Its bar falls as more alphas clear it: in {most}, where"
            f" {windows[most]['over']} alphas clear t = {hurdle}, it accepts"
            f" {corrections[most]['passes']['fdr_bh']}, down to a |t| of"
            f" {corrections[most]['smallest']:.2f}.")
    negative = [(name, alpha) for name in names for alpha in corrections[name]["negative"]]
    if negative:
        text += (" Among those it accepts, "
                 + in_words([f"Alpha {alpha} in {name}" for name, alpha in negative])
                 + (" has a negative t" if len(negative) == 1 else " have negative t's")
                 + ", predicting returns in reverse.")
    lines += ["", text, ""]
    return lines


if __name__ == "__main__":
    sys.exit(main())
