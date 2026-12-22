r"""Phase 3, task 3.2: each alpha's daily IC, saved, and the report.

Run from the project root, once scripts/build_alphas.py has saved the alphas:
    Windows:  .venv\Scripts\python scripts\build_ic.py
    macOS:    .venv/bin/python scripts/build_ic.py

Sets each alpha in data/processed/alphas/ against the forward returns (evaluate.daily_ic):
each study day, the Spearman correlation across that day's members with both, on the days
with at least evaluate.MIN_STOCKS of them. Saves the daily ICs to data/processed/ic.parquet
and the number of stocks behind each to data/processed/ic_stocks.parquet, with the study
days as rows and the alphas as columns, for the tests of tasks 3.3 to 3.7. Writes
reports/ic.md: how many stocks a day the ICs rest on, the days without one, each alpha's
mean IC in each window, the paper's own timing for its four delay-0 alphas, and a check that
ties decided by rounding leave the means alone. Takes about a minute. Sends no requests.
"""

from __future__ import annotations

import argparse
import sys
import time
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from alpha101.alphas import read_alpha_tags
from alpha101.clean import MEMBER, table_path
from alpha101.config import (
    ALPHAS_DIR,
    PROCESSED_DIR,
    REPORTS_DIR,
    STUDY_END,
    STUDY_START,
    WINDOWS,
)
from alpha101.data import TICKER_MASTER_CSV, read_ticker_master
from alpha101.evaluate import (
    MIN_STOCKS,
    daily_ic,
    forward_returns,
    same_close_returns,
    window_means,
)
from alpha101.universe import members_a_day, window_of

REPORT = REPORTS_DIR / "ic.md"
# The rounding check: each alpha's values are rounded to this many significant digits before
# ranking, so that values equal in exact arithmetic tie even where rounding errors part them.
DIGITS = 10
FALL_DAYS = 5  # the thin days are shown with the members' mean return over this many days
LISTED = 20  # the most days without enough stocks that the report lists one by one


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--processed", type=Path, default=PROCESSED_DIR,
                        help="the folder of the price tables and the alphas; the ICs go there")
    parser.add_argument("--report", type=Path, default=REPORT, help="where to write the report")
    args = parser.parse_args(argv)

    started = time.perf_counter()
    folder = args.processed / ALPHAS_DIR.name
    paths = sorted(folder.glob("alpha_*.parquet"))
    if not paths:
        print(f"no alphas in {folder}: run scripts/build_alphas.py first", file=sys.stderr)
        return 1
    tables = {name: pd.read_parquet(table_path(name, args.processed))
              for name in ("open", "close", MEMBER)}
    master = read_ticker_master(args.processed / TICKER_MASTER_CSV.name)
    figures = compute(tables, paths, master, read_alpha_tags())
    figures["ic"].to_parquet(table_path("ic", args.processed))
    figures["stocks"].to_parquet(table_path("ic_stocks", args.processed))
    seconds = time.perf_counter() - started
    print(f"{len(paths)} alphas on {len(figures['days']):,} days in {seconds:.0f} s; saved"
          f" {table_path('ic', args.processed)} and {table_path('ic_stocks', args.processed)}")
    summary = figures["summary"]
    for name in WINDOWS:
        row = summary.loc[name]
        print(f"  {name}: median mean IC {row['median']:+.4f}, {int(row['positive'])} of"
              f" {len(paths)} positive, a day's IC spread {row['sd']:.3f}")
    args.report.write_bytes(write_report(figures, seconds).encode("utf-8"))
    print(f"wrote {args.report}")
    return 0


def compute(tables: dict[str, pd.DataFrame], paths: list[Path], master: pd.DataFrame,
            tags: pd.DataFrame) -> dict:
    """The daily ICs and the report's figures, from the price tables, the alphas' files, the
    master list and the alphas' tags."""
    open_, close, member = tables["open"], tables["close"], tables[MEMBER]
    index = member.index
    days = index[(index >= pd.Timestamp(STUDY_START)) & (index <= pd.Timestamp(STUDY_END))]
    universe = member.loc[days]
    fwd = forward_returns(open_, member).loc[days]
    same = same_close_returns(close, member).loc[days]
    delay_0 = set(tags.index[tags["delay"] == 0])

    ic, stocks, rounded, unfloored, same_ic = {}, {}, {}, {}, {}
    for path in paths:
        alpha = int(path.stem.split("_")[1])
        values = pd.read_parquet(path)
        if not (values.index.equals(days) and values.columns.equals(member.columns)):
            raise ValueError(f"{path.name} does not have the study days and the price files")
        found = daily_ic(values, fwd, universe)
        ic[alpha], stocks[alpha] = found["ic"], found["stocks"]
        if found["stocks"].between(2, MIN_STOCKS - 1).any():
            unfloored[alpha] = daily_ic(values, fwd, universe, min_stocks=2)["ic"]
        rounded[alpha] = daily_ic(round_significant(values, DIGITS), fwd, universe)["ic"]
        if alpha in delay_0:
            same_ic[alpha] = daily_ic(values, same, universe)["ic"]
    ic, stocks, rounded = (pd.DataFrame(d).rename_axis(columns="alpha")
                           for d in (ic, stocks, rounded))

    label = window_of(days, WINDOWS)
    spans = {name: label.index[label == name] for name in WINDOWS}
    means = wide(window_means(ic), "mean")
    counts = wide(window_means(ic), "days")
    sd = pd.DataFrame({name: ic.loc[span].std() for name, span in spans.items()})
    autocorrelation = pd.DataFrame({name: ic.loc[span].apply(lambda s: s.autocorr(1))
                                    for name, span in spans.items()})
    summary = pd.DataFrame({
        "median": means.median(),
        "positive": (means > 0).sum(),
        "above": (means > 0.01).sum(),
        "below": (means < -0.01).sum(),
        "sd": sd.median(),
        "days": counts.median(),
        "autocorrelation": autocorrelation.median(),
    })

    # How many stocks a day: in the index, with a forward return, and in an alpha's IC.
    in_index = members_a_day(master, days)
    with_fwd = (universe & fwd.notna()).sum(axis=1)
    open_days = with_fwd >= MIN_STOCKS  # the days on which an alpha can have an IC
    in_ic = stocks.where(ic.notna())
    coverage = {}
    for name, span in spans.items():
        span = span[open_days[span].to_numpy()]
        mean_in_ic = in_ic.loc[span].mean()
        coverage[name] = {"days": len(span), "index": in_index[span].mean(),
                          "with": with_fwd[span].mean(), "in ic": mean_in_ic.median(),
                          "fewest": (mean_in_ic.idxmin(), mean_in_ic.min())}

    # Days without an IC on which enough members have a forward return.
    thin = frame_like(stocks, (stocks.to_numpy() < MIN_STOCKS) & open_days.to_numpy()[:, None])
    flat = (stocks >= MIN_STOCKS) & ic.isna()
    five = (close / close.shift(FALL_DAYS) - 1).where(member).mean(axis=1)
    thin_days = [(alpha, day, int(stocks.loc[day, alpha]), int(with_fwd[day]), five[day])
                 for alpha in ic.columns for day in days[thin[alpha].to_numpy()]]
    floors = {}
    for alpha in sorted({alpha for alpha, *_ in thin_days}):
        floors[alpha] = (means.loc[alpha], wide(window_means(unfloored[alpha].to_frame(alpha)),
                                                "mean").loc[alpha])
    # The floor considered instead: half the members with a forward return.
    half = frame_like(ic, open_days.to_numpy()[:, None]
                      & (stocks.to_numpy() < with_fwd.to_numpy()[:, None] / 2))
    half_means = wide(window_means(ic.where(~half)), "mean")

    # The paper's timing for its delay-0 alphas, and the rounding check.
    same_means = wide(window_means(pd.DataFrame(same_ic).rename_axis(columns="alpha")), "mean")
    rounded_means = wide(window_means(rounded), "mean")
    changed = ~((rounded == ic) | (rounded.isna() & ic.isna()))
    shift = (rounded_means - means).abs() / (sd / np.sqrt(counts))
    worst = shift.stack().idxmax()
    return {
        "days": days,
        "spans": spans,
        "tags": tags,
        "ic": ic,
        "stocks": stocks,
        "means": means,
        "counts": counts,
        "summary": summary,
        "coverage": coverage,
        "thin days": thin_days,
        "floors": floors,
        "half": half.sum()[half.sum() > 0],
        "half over floor": (half & (stocks >= MIN_STOCKS)).sum(),
        "half means": half_means,
        "flat": flat.sum()[flat.sum() > 0],
        "same means": same_means,
        "changed": (int(changed.to_numpy().sum()), int(ic.notna().to_numpy().sum()),
                    float(np.nanmax((rounded - ic).abs().to_numpy()))),
        "rounding": (worst, float(shift.loc[worst]),
                     float(abs(rounded_means.loc[worst] - means.loc[worst]))),
    }


def frame_like(table: pd.DataFrame, values: np.ndarray) -> pd.DataFrame:
    return pd.DataFrame(values, index=table.index, columns=table.columns)


def wide(stats: pd.DataFrame, column: str) -> pd.DataFrame:
    """One column of window_means' table, the alphas as rows and the windows as columns."""
    table = stats[column].unstack("window")
    return table[[name for name in WINDOWS if name in table.columns]]


def round_significant(values: pd.DataFrame, digits: int) -> pd.DataFrame:
    """values rounded to digits significant digits; 0, missing values and infinities stay."""
    x = values.to_numpy(dtype=float)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        exponent = np.floor(np.log10(np.abs(x)))
        scale = 10.0 ** (digits - 1 - np.where(np.isfinite(exponent), exponent, 0))
        rounded = np.round(x * scale) / scale
    # A value so close to 0 that its scale overflows stays as it is.
    rounded = np.where(np.isfinite(rounded) | ~np.isfinite(x), rounded, x)
    return pd.DataFrame(rounded, index=values.index, columns=values.columns)


def long_date(day) -> str:
    day = pd.Timestamp(day)
    return f"{day.day} {day:%B %Y}"


def short_date(day) -> str:
    day = pd.Timestamp(day)
    return f"{day.day} {day:%b %Y}"


def ic_number(value: float) -> str:
    """An IC with its sign, four decimals and a true minus sign."""
    return f"{value:+.4f}".replace("-", "−")


def percent(value: float) -> str:
    return f"{value:+.1%}".replace("-", "−")


def minutes(seconds: float) -> str:
    return "a minute" if seconds < 90 else f"{round(seconds / 60)} minutes"


def in_words(items: list[str]) -> str:
    return items[0] if len(items) == 1 else f"{', '.join(items[:-1])} and {items[-1]}"


def write_report(figures: dict, seconds: float) -> str:
    """reports/ic.md."""
    names = list(WINDOWS)
    days, coverage, summary = figures["days"], figures["coverage"], figures["summary"]
    means, tags = figures["means"], figures["tags"]
    count = len(means)
    last = coverage[names[-1]]
    lines = [
        f"# Daily IC, built on {long_date(date.today())}",
        "",
        "Phase 3, task 3.2. Each study day, `evaluate.daily_ic` ranks the day's members that"
        " have both an alpha value and a forward return (`reports/forward_returns.md`) twice,"
        " once by each, and takes the correlation of the two rankings: Spearman's rank"
        " correlation, the alpha's IC that day, from −1 to +1. Tied values share their average"
        " rank. Ranks are used rather than the values, so that one stock's extreme return"
        " counts for no more than any other stock's. A day needs at least"
        f" {MIN_STOCKS} such stocks (`evaluate.MIN_STOCKS`): below that, chance alone moves a"
        " day's IC by about 0.1, as much as the daily ICs' whole spread. A day on which the"
        " stocks all share one alpha value or one return has no IC either. The paper's four"
        " delay-0 alphas, 42, 48, 53 and 54, are traded at the next open like the rest, and"
        " each alpha keeps the sign the paper gives it: one whose IC is negative is not"
        " flipped.",
        "",
        f"`scripts/build_ic.py` computes the daily ICs of the {count} alphas in about"
        f" {minutes(seconds)} and saves them to `data/processed/ic.parquet`, with the number"
        " of stocks behind each in"
        " `data/processed/ic_stocks.parquet`, the study days as rows and the alphas as"
        " columns. A window's IC is the mean of its daily ICs. Whether a mean differs from zero"
        " is the question of task 3.3.",
        "",
        "## How many stocks a day",
        "",
        "| Window | Days | Members in the index | With a forward return |"
        " In the median alpha's IC |",
        "|---|---:|---:|---:|---:|",
    ]
    for name in names:
        row = coverage[name]
        lines.append(f"| {name} | {row['days']:,} | {row['index']:.0f} | {row['with']:.0f} |"
                     f" {row['in ic']:.0f} |")
    fewest = [coverage[name]["fewest"] for name in names]
    few_text = ""
    if len({alpha for alpha, _ in fewest}) == 1:
        few_text = (f"Alpha {fewest[0][0]} has the fewest:"
                    f" {in_words([f'{n:.0f}' for _, n in fewest])} a day in the three windows.")
    lines += [
        "",
        "The members in the index are the master list's (`reports/coverage.md`), and those"
        " with a forward return are the ones whose company's prices are in the tables. The"
        " days are those with a forward return, so the last two, "
        f"{days[-2].day} and {long_date(days[-1])}, have no IC. In {names[-1]},"
        f" {1 - last['with'] / last['index']:.0%} of the members have no forward return, nearly"
        " all of them companies whose labels are still to download in January"
        f" (`reports/coverage.md`), so that window's ICs rest on {last['with']:.0f} stocks a"
        f" day until then, against {coverage[names[0]]['with']:.0f} in {names[0]}. {few_text}",
        "",
        "## Days without an IC",
        "",
    ]
    thin_days, floors = figures["thin days"], figures["floors"]
    if not thin_days:
        lines.append(f"**Under {MIN_STOCKS} stocks.** No alpha has such a day.")
    else:
        alphas = sorted({alpha for alpha, *_ in thin_days})
        lines += [
            f"**Under {MIN_STOCKS} stocks.** {len(thin_days)} alpha-days have fewer than"
            f" {MIN_STOCKS} stocks with both values, though at least as many members have a"
            " forward return, all of them "
            + in_words([f"Alpha {alpha}'s" for alpha in alphas]) + ":",
            "",
        ]
        if len(thin_days) <= LISTED:
            lines += [
                f"| Alpha | Day | Stocks | Members with a forward return |"
                f" Members' return over the {FALL_DAYS} days to that day |",
                "|---|---|---:|---:|---:|",
            ]
            lines += [f"| {alpha} | {short_date(day)} | {n} | {members} | {percent(fall)} |"
                      for alpha, day, n, members, fall in thin_days]
            lines.append("")
        falls = [fall for *_, fall in thin_days]
        if alphas == [84]:
            lines += [
                "Alpha 84 raises a ts_rank, which is 0 when today's value is the lowest of its"
                " window, to a power that is negative when the close has fallen, and 0 to a"
                " negative power is missing (`reports/alphas.md`). So after a sharp fall most"
                " members have no value: on each of these days the members' mean return over"
                f" the last {FALL_DAYS} days was between {percent(min(falls))} and"
                f" {percent(max(falls))}.",
                "",
            ]
        for alpha, (kept, every) in floors.items():
            move = float((kept - every).abs().max())
            lines.append(
                f"The floor moves Alpha {alpha}'s window means by at most {move:.4f}: they are"
                f" {in_words([ic_number(v) for v in kept])} with it, and"
                f" {in_words([ic_number(v) for v in every])} with every day of 2 stocks or more."
            )
        half = figures["half"]
        if len(half):
            dropped = in_words([f"{n:,} of Alpha {a}'s days,"
                                f" {figures['half over floor'][a]:,} of them with at least"
                                f" {MIN_STOCKS} stocks" for a, n in half.items()])
            first, start = half.index[0], names[0]
            before = ic_number(means.loc[first, start])
            after = ic_number(figures["half means"].loc[first, start])
            lines += [
                "",
                "The floor is a number of stocks rather than a share of the members, because"
                " the noise in a day's IC depends on how many stocks it rests on. A floor of"
                f" half the members with a forward return would instead drop {dropped}, and"
                f" move Alpha {first}'s {start} mean from {before} to {after}.",
            ]
    flat = figures["flat"]
    lines += [
        "",
        "**Values all tied.** "
        + (f"On {int(flat.sum())} alpha-days the stocks all share one alpha value, so there"
           f" is no IC: {in_words([f'Alpha {a} on {n}' for a, n in flat.items()])} days."
           if len(flat) else "No alpha has a day on which its stocks all share one value."),
        "",
        "## The means",
        "",
        f"| Window | Days with an IC, median alpha | Median alpha's mean IC | Positive of {count} |"
        " Above +0.01 | Below −0.01 | A day's IC, standard deviation |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name in names:
        row = summary.loc[name]
        lines.append(f"| {name} | {row['days']:,.0f} | {ic_number(row['median'])} |"
                     f" {int(row['positive'])} | {int(row['above'])} | {int(row['below'])} |"
                     f" {row['sd']:.3f} |")
    lines += [
        "",
        "The standard deviation is that of an alpha's daily ICs in the window, for the median"
        " alpha. The means are small next to it, as daily ICs are for any signal: what counts is"
        " whether a mean stays above zero over hundreds of days, which its standard error"
        " measures."
        " Task 3.3 computes that with Newey and West's correction for autocorrelation; the"
        " median alpha's daily ICs have a correlation with the day before's of "
        + in_words([f"{summary.loc[n, 'autocorrelation']:+.3f}".replace("-", "−")
                    for n in names])
        + " in the three windows.",
        "",
        "## Each alpha's mean IC",
        "",
        "Inputs: exact, or with stand-ins (`reference/alpha_tags.csv`). Alpha 56 is skipped.",
        "",
        "| Alpha | Inputs | " + " | ".join(names) + " |",
        "|---|---|" + "---:|" * len(names),
    ]
    for alpha in means.index:
        lines.append(f"| {alpha} | {tags.loc[alpha, 'status']} | "
                     + " | ".join(ic_number(means.loc[alpha, n]) for n in names) + " |")
    same = figures["same means"]
    higher = int((same[names[0]] > means.loc[same.index, names[0]]).sum())
    lines += [
        "",
        "## The paper's timing for its delay-0 alphas",
        "",
        "The paper trades its four delay-0 alphas at the close that computes them, which this"
        " project does not: an alpha computed from day t's close is known only once that close"
        " is past. For comparison, here are their mean ICs against the return from day t's"
        " close to day t+1's as well (`evaluate.same_close_returns`):",
        "",
        "| Alpha | Traded at | " + " | ".join(names) + " |",
        "|---|---|" + "---:|" * len(names),
    ]
    for alpha in same.index:
        lines.append(f"| {alpha} | the next open | "
                     + " | ".join(ic_number(means.loc[alpha, n]) for n in names) + " |")
        lines.append(f"| {alpha} | the same close | "
                     + " | ".join(ic_number(same.loc[alpha, n]) for n in names) + " |")
    lines += [
        "",
        f"In {names[0]} the same close gives the higher mean for"
        f" {f'all {len(same)}' if higher == len(same) else f'{higher} of the {len(same)}'}."
        " Part of what the paper's timing adds is the move from day t's close"
        " to day t+1's open, which a trade at the next open cannot earn.",
        "",
        "## Ties decided by rounding",
        "",
    ]
    changed, total, largest = figures["changed"]
    (alpha, name), ratio, move = figures["rounding"]
    lines += [
        "Task 3.1 found that when two members' prices are equal, rounding decides whether they"
        " tie in a rank (`reports/clean_prices.md`). To see whether such ties move the ICs,"
        f" each alpha's values are rounded to {DIGITS} significant digits before ranking, so"
        " that values equal but for rounding tie. The daily ICs then"
        f" change on {changed:,} of the {total:,} alpha-days with an IC, by at most"
        f" {largest:.4f}, and no window mean moves by more than {move:.6f} (Alpha {alpha} in"
        f" {name}), {ratio:.1%} of that mean's standard error, the daily ICs' standard"
        " deviation over the square root of their number. "
        + ("So the ICs do not turn on ties." if ratio < 0.1 else
           "So the ICs turn on ties, and the alphas should round their prices."),
        "",
        "## Limits",
        "",
        "1. **Significance comes next.** A mean IC of a few thousandths against a daily spread"
        " of about 0.1 cannot be judged without its standard error, which task 3.3 computes.",
        f"2. **{names[-1]} rests on fewer stocks** until January's download, as above.",
        "3. **The forward returns' own limits** carry over (`reports/forward_returns.md`):"
        " the one-price bars, whose opens some forward returns use, and the member-days lost"
        " where a file ends or a fix blanks the next day.",
    ]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    sys.exit(main())
