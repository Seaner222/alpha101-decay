r"""Phase 3, tasks 3.4 and 3.5: fit the decay regression, per alpha and pooled, and write the
report.

Run from the project root, once scripts/build_ic.py has saved the daily ICs:
    Windows:  .venv\Scripts\python scripts\check_decay.py
    macOS:    .venv/bin/python scripts/check_decay.py

Fits IC_t = a + b OOS_t + c POST_t + e_t to each alpha's daily ICs in
data/processed/ic.parquet (evaluate.decay_regression), and to all the alphas at once with a
separate a for each (evaluate.pooled_decay), and writes reports/decay.md: the average
alpha's changes, how much allowing for alphas that move together matters, how many alphas
rose or fell, also after Benjamini and Hochberg's correction for testing 100 of them
(evaluate.multiple_testing), the pooled regression on groups of alphas, and every alpha's
changes. Takes a few seconds. Sends no requests, and saves no table.
"""

from __future__ import annotations

import argparse
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from alpha101.alphas import read_alpha_tags
from alpha101.clean import table_path
from alpha101.config import PROCESSED_DIR, REPORTS_DIR, WINDOWS
from alpha101.evaluate import (
    DECAY_TERMS,
    POOLED_TERMS,
    decay_regression,
    multiple_testing,
    pooled_decay,
    window_means,
    window_tests,
)
from alpha101.universe import window_of

REPORT = REPORTS_DIR / "decay.md"
HURDLE = 3.0  # the t an alpha must clear: Harvey, Liu and Zhu's hurdle
RATE = 0.05  # the expected share of false finds that Benjamini and Hochberg's method keeps
OTHER_LAGS = {21: "about a month", 63: "about a quarter"}  # the check's lags, in trading days
# McLean and Pontiff (2016), across 97 published predictors: returns 26% lower out of sample
# and 58% lower after publication.
MCLEAN_PONTIFF = (-0.26, -0.58)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--processed", type=Path, default=PROCESSED_DIR,
                        help="the folder that holds ic.parquet")
    parser.add_argument("--report", type=Path, default=REPORT, help="where to write the report")
    args = parser.parse_args(argv)

    ic = pd.read_parquet(table_path("ic", args.processed))
    figures = check(ic, read_alpha_tags()["status"])
    pooled = figures["pooled"]
    for term in POOLED_TERMS:
        print(f"pooled {term}: {pooled.loc[term, 'estimate']:+.5f}, t {pooled.loc[term, 't']:+.2f}")
    print(f"taken as independent, c's t would be {figures['independent'].loc['c', 't']:+.2f}")
    args.report.write_bytes(write_report(figures).encode("utf-8"))
    print(f"wrote {args.report}")
    return 0


def check(ic: pd.DataFrame, status: pd.Series) -> dict:
    """The report's figures, from the daily ICs (study days as rows, alphas as columns) and
    each alpha's status, exact or proxy."""
    names = list(WINDOWS)
    per = decay_regression(ic)
    estimate = per["estimate"].unstack("term")[DECAY_TERMS]
    t = per["t"].unstack("term")[DECAY_TERMS]
    p = per["p"].unstack("term")[DECAY_TERMS]
    tested = estimate.index[estimate["a"].notna()]
    pooled = pooled_decay(ic)
    lags = {"plain": pooled_decay(ic, lags=0), "rule": pooled}
    lags |= {k: pooled_decay(ic, lags=k) for k in OTHER_LAGS}

    label = window_of(ic.index, WINDOWS)
    together = {}
    for name in names:
        corr = ic.loc[label.index[label == name], tested].corr().to_numpy()
        n = len(corr)
        rho = float(np.nanmean(corr[~np.eye(n, dtype=bool)]))
        together[name] = (rho, n / (1 + (n - 1) * rho))

    first = window_tests(ic).xs(names[0], level="window")
    means = window_means(ic)["mean"].unstack("window")[names]
    groups = {
        "All": list(tested),
        "Exact": [a for a in tested if status.get(a) == "exact"],
        "Proxy": [a for a in tested if status.get(a) == "proxy"],
        f"{names[0]} mean above 0": [a for a in tested if means.loc[a, names[0]] > 0],
        f"{names[0]} t above 2": [a for a in tested if first.loc[a, "t"] > 2],
    }
    pairs = [(names[0], names[1]), (names[0], names[2]), (names[1], names[2])]
    return {
        "per": per,
        "estimate": estimate,
        "t": t,
        "found": {term: multiple_testing(p[term], RATE) for term in POOLED_TERMS},
        "pooled": pooled,
        "lags": lags,
        "independent": pooled_decay(ic, independent=True),
        "alpha-days": int(np.isfinite(ic.loc[label.index, tested].to_numpy()).sum()),
        "together": together,
        "groups": {title: (len(cols), float(estimate.loc[cols, "a"].mean()),
                           pooled_decay(ic[cols])) for title, cols in groups.items()},
        "picked": groups[f"{names[0]} t above 2"],
        "luck": (float(np.sqrt((first.loc[tested, "se"] ** 2).mean())),
                 float(means.loc[tested, names[0]].std())),
        "order": [(x, y, float(means.loc[tested, x].corr(means.loc[tested, y])))
                  for x, y in pairs],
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


def term_text(term: str) -> str:
    """A term with a true minus sign."""
    return term.replace("-", "−")


def about(low: float, high: float) -> str:
    """A range of counts, or one count if both round to it."""
    return f"{low:.0f}" if round(low) == round(high) else f"{low:.0f} to {high:.0f}"


def alphas_text(alphas: list) -> str:
    return ("Alpha " if len(alphas) == 1 else "Alphas ") + in_words([str(a) for a in alphas])


def higher(share: float) -> str:
    return f"{abs(share):.0%} {'higher' if share > 0 else 'lower'}"


def write_report(figures: dict) -> str:
    """reports/decay.md."""
    names = list(WINDOWS)
    start, middle, end = names
    pooled, estimate, t = figures["pooled"], figures["estimate"], figures["t"]
    per = figures["per"]
    hurdle = f"{HURDLE:g}"
    alphas = len(estimate.index[estimate["a"].notna()])
    days, lags = int(pooled["days"].iloc[0]), int(pooled["lags"].iloc[0])
    alpha_lags = sorted(set(per["lags"]))
    changes = {
        "b": f"b, {middle} against {start}",
        "c": f"c, {end} against {start}",
        "c - b": f"c − b, {end} against {middle}",
    }
    lines = [
        f"# Decay regression, checked on {long_date(date.today())}",
        "",
        "Phase 3, tasks 3.4 and 3.5: does an alpha's IC fall after 2013? The decay regression,"
        f" IC_t = a + b OOS_t + c POST_t + e_t with OOS = 1 in {middle} and POST = 1 in {end},"
        " is fitted to each alpha's daily ICs (`evaluate.decay_regression`). With only these"
        f" two switches, its estimates are the window means of `reports/ic.md`: a is the {start}"
        f" mean IC, and b and c are the changes from it to the {middle} mean and to the {end}"
        " mean. What the regression adds is a standard error for each change: Newey and"
        " West's, as in `reports/significance.md`, from one fit to all of an alpha's days, with"
        f" {in_words([str(k) for k in alpha_lags])} lags by their rule of thumb. The tables add"
        f" c − b, the change from {middle} to {end}. {middle} is already out of sample, so c − b"
        " separates the effect of publication from the fall that an alpha picked for its"
        f" {start} results would show afterwards anyway, the comparison McLean and Pontiff make."
        " `evaluate.pooled_decay` fits the regression to all the alphas at once, each with its"
        " own a (alpha fixed effects) and b and c shared, so that b and c are the average"
        " alpha's changes. `scripts/check_decay.py` writes this report in a few seconds, so no"
        " table of the regressions is stored.",
        "",
        "## The average alpha",
        "",
        "| Change | Estimate | Standard error | t |",
        "|---|---:|---:|---:|",
    ]
    for term in POOLED_TERMS:
        row = pooled.loc[term]
        lines.append(f"| {changes[term]} | {signed(row['estimate'], 4)} | {row['se']:.4f} |"
                     f" {t_text(row['t'])} |")
    base = figures["groups"]["All"][1]
    b, c = pooled.loc["b", "estimate"], pooled.loc["c", "estimate"]
    over_two = int((pooled["t"].abs() > 2).sum())
    lines += [
        "",
        f"The {alphas} alphas' {start} means average {signed(base, 4)}; adding b and c gives"
        f" {signed(base + b, 4)} for {middle} and {signed(base + c, 4)} for {end}. So the average"
        f" alpha's IC is {higher(b / base)} out of sample and {higher(c / base)} after"
        f" publication, where McLean and Pontiff found the returns of 97 published predictors"
        f" {higher(MCLEAN_PONTIFF[0])} out of sample and {higher(MCLEAN_PONTIFF[1])} after"
        " publication. "
        + ("No change clears t = 2: across the alphas, the IC has not fallen." if over_two == 0
           else f"{over_two} of the 3 changes clear |t| = 2."),
        "",
        "## Alphas that move together",
        "",
        "| Window | Correlation of two alphas' daily ICs, on average |"
        " Independent alphas it amounts to |",
        "|---|---:|---:|",
    ]
    for name in names:
        rho, worth = figures["together"][name]
        lines.append(f"| {name} | {signed(rho, 3)} | {worth:.1f} |")
    rhos = [figures["together"][name][0] for name in names]
    worths = [figures["together"][name][1] for name in names]
    independent = figures["independent"].loc["c"]
    lines += [
        "",
        "On any day the alphas' ICs rise and fall together, since many of them hold much the"
        f" same positions. Two alphas' daily ICs correlate {signed(min(rhos), 2)} to"
        f" {signed(max(rhos), 2)} on average, so the {alphas} alphas carry about as much"
        f" independent information as {about(min(worths), max(worths))} would, by the usual"
        " count, N / (1 + (N − 1) ρ) for N alphas whose ICs correlate ρ. Taken as"
        f" independent, the {figures['alpha-days']:,} alpha-days would give c a standard error"
        f" of {independent['se']:.5f} and a t of {signed(independent['t'], 2)}"
        " (`evaluate.pooled_decay` with `independent=True`, White's standard error). Driscoll"
        " and Kraay's standard error, which the pooled regression uses, applies Newey and"
        " West's to the sum of each day's contributions across the alphas, so that a day counts"
        f" once however many alphas it holds: {pooled.loc['c', 'se']:.5f} for c, whose t is"
        f" then {signed(pooled.loc['c', 't'], 2)}. In effect, the pooled regression is the"
        " regression of the average alpha's daily IC.",
        "",
        "With other lags, the pooled t-statistics are:",
        "",
        "| Lags | " + " | ".join(f"t of {term_text(term)}" for term in POOLED_TERMS) + " |",
        "|---|" + "---:|" * len(POOLED_TERMS),
    ]
    labels = {"plain": "None", "rule": f"The rule's {lags}"}
    labels |= {k: f"{k}, {words}" for k, words in OTHER_LAGS.items()}
    for key, label in labels.items():
        found = figures["lags"][key]
        lines.append(f"| {label} | "
                     + " | ".join(signed(found.loc[term, "t"], 2) for term in POOLED_TERMS) + " |")
    spread = max(abs(figures["lags"][key].loc[term, "t"] - pooled.loc[term, "t"])
                 for key in figures["lags"] for term in POOLED_TERMS)
    lines += [
        "",
        f"No t moves by more than {spread:.2f} from the rule's: daily ICs barely depend on the"
        " day before's (`reports/significance.md`).",
        "",
        "## Each alpha",
        "",
        f"| Change | Below 0 | t < −{hurdle} | t < −2 | t > 2 | t > {hurdle} |"
        f" Benjamini-Hochberg at {RATE:.0%} |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    found = figures["found"]
    for term in POOLED_TERMS:
        e, s = estimate[term].dropna(), t[term].dropna()
        lines.append(f"| {changes[term]} | {(e < 0).sum()} | {(s < -HURDLE).sum()} |"
                     f" {(s < -2).sum()} | {(s > 2).sum()} | {(s > HURDLE).sum()} |"
                     f" {found[term].sum()} |")
    beyond = []
    for term in POOLED_TERMS:
        low = list(t.index[t[term] < -HURDLE])
        high = list(t.index[t[term] > HURDLE])
        parts = ([f"falls below −{hurdle} for {alphas_text(low)}"] if low else []) + (
            [f"rises above {hurdle} for {alphas_text(high)}"] if high else [])
        if parts:
            beyond.append(f"{term_text(term)} {in_words(parts)}")
    accepted = []
    for term in POOLED_TERMS:
        passed = estimate.index[found[term].to_numpy()]
        up = [a for a in passed if estimate.loc[a, term] > 0]
        down = [a for a in passed if estimate.loc[a, term] < 0]
        parts = ([f"{alphas_text(up)}, which rose"] if up else []) + (
            [f"{alphas_text(down)}, which fell"] if down else [])
        if parts:
            accepted.append(f"{term_text(term)} for {', and '.join(parts)}")
    quiet = [term_text(term) for term in POOLED_TERMS if not found[term].any()]
    lines += [
        "",
        (f"Beyond t = ±{hurdle}, {'; '.join(beyond)}." if beyond else
         f"No change clears t = ±{hurdle}.")
        + f" With {alphas} alphas tested, a few clear any bar by chance. Benjamini and"
        f" Hochberg's method keeps the expected share of false finds among the changes it"
        f" accepts at {RATE:.0%} (`reports/significance.md`). "
        + (f"It accepts {'; '.join(accepted)}" if accepted else "It accepts no change")
        + (f"; no alpha's {' or '.join(quiet)} passes." if accepted and quiet else "."),
        "",
        "## Groups of alphas",
        "",
        "The pooled regression on groups of alphas, with t in brackets:",
        "",
        f"| Group | Alphas | {start} mean, average | b | c | c − b |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for title, (count, average, found) in figures["groups"].items():
        cells = [f"{signed(found.loc[term, 'estimate'], 4)} ({signed(found.loc[term, 't'], 2)})"
                 for term in POOLED_TERMS]
        lines.append(f"| {title} | {count} | {signed(average, 4)} | " + " | ".join(cells) + " |")
    picked = figures["picked"]
    title = f"{start} t above 2"
    count, average, found = figures["groups"][title]
    fell = int((estimate.loc[picked, "c"] < 0).sum())
    se_mean, spread_means = figures["luck"]
    lines += [
        "",
        "Exact alphas are computed as the paper gives them, and proxies with the stand-ins that"
        " the README's Formulas section lists (`reference/alpha_tags.csv`).",
        "",
        f"The alphas that did best in {start} fell. Of the {count} with a t above 2 there"
        f" (`reports/significance.md`), {'all' if fell == count else fell} have a lower IC in"
        f" {end}, and pooled they lose"
        f" {abs(found.loc['b', 'estimate'] / average):.0%} of their {start} IC in {middle}"
        f" and {abs(found.loc['c', 'estimate'] / average):.0%} in {end}"
        f" (t {signed(found.loc['c', 't'], 2)}). But picking alphas for their {start}"
        f" results also picks their luck there. The typical standard error of a {start} mean,"
        f" {se_mean:.4f}, is nearly as large as the spread of those means across the alphas,"
        f" {spread_means:.4f}, so much of that spread is luck, which does not repeat, and"
        " alphas picked for high means fall back even if nothing changed. The pick does not"
        f" touch {middle}, which is out of sample for them too: measured from there, their"
        f" change after publication, c − b, is {signed(found.loc['c - b', 'estimate'], 4)}"
        f" (t {signed(found.loc['c - b', 't'], 2)}).",
        "",
        "## How the alphas' order changed",
        "",
    ]
    order = {(x, y): r for x, y, r in figures["order"]}
    lines += [
        f"Across the alphas, the {start} means correlate {signed(order[(start, middle)], 2)} with"
        f" the {middle} means and {signed(order[(start, end)], 2)} with the {end} means, and the"
        f" {middle} means {signed(order[(middle, end)], 2)} with the {end} ones. With about"
        f" {min(worths):.0f} independent alphas' worth of information, a correlation across"
        " the alphas is a pattern, not proof.",
        "",
        "## Each alpha's changes",
        "",
        f"A t beyond ±{hurdle} is in bold.",
        "",
        f"| Alpha | {start} mean | b | t | c | t | c − b | t |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for alpha in estimate.index:
        if np.isnan(estimate.loc[alpha, "a"]):
            lines.append(f"| {alpha} | no test |" + " |" * 6)
            continue
        cells = [signed(estimate.loc[alpha, "a"], 4)]
        for term in POOLED_TERMS:
            cells += [signed(estimate.loc[alpha, term], 4), t_text(t.loc[alpha, term])]
        lines.append(f"| {alpha} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "## Limits",
        "",
        "1. **Luck.** Picking alphas for their results in one window makes them look worse in"
        f" the next, and among {alphas} alphas a few clear any bar by chance; Benjamini and"
        " Hochberg's method, above, allows for the second.",
        f"2. **Few independent alphas.** The {alphas} alphas carry about as much information"
        f" as {min(worths):.0f} independent ones.",
        f"3. **Long windows.** c is the average change over {end}; it does not show when, within"
        " those years, an IC changed.",
        f"4. **{end} rests on fewer stocks** until January's download (`reports/ic.md`).",
    ]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    sys.exit(main())
