r"""Phase 3, task 3.8: draw the headline chart and write the report on it.

Run from the project root, once scripts/build_ic.py, scripts/build_portfolios.py and
scripts/check_survivorship.py have saved their tables:
    Windows:  .venv\Scripts\python scripts\build_chart.py
    macOS:    .venv/bin/python scripts/build_chart.py

Draws reports/headline.png: a row per alpha, sorted by its mean IC in 2010-13, with a dot
for its mean IC in each window; above the rows, the study's table for both universes; and
behind them, a band that shows where the dots for 2016-26 would fall if no alpha had
changed (evaluate.shuffled_calendars). Writes reports/headline.md: how to read the chart,
its table as text, what the shuffled calendars say, and the limits. The chart's title makes
two claims; if the numbers no longer support them, the script says why and writes nothing.
Takes a few seconds. Sends no requests.
"""

from __future__ import annotations

import argparse
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from alpha101.clean import table_path
from alpha101.config import PROCESSED_DIR, REPORTS_DIR, STUDY_END, WINDOWS
from alpha101.evaluate import (
    pooled_decay,
    shuffled_band,
    shuffled_calendars,
    window_costs,
    window_tests,
)
from alpha101.universe import CONSTANT_UNIVERSE_CSV

PICTURE = REPORTS_DIR / "headline.png"
REPORT = REPORTS_DIR / "headline.md"
# title_fails checks both halves of this against the numbers.
TITLE = "After publication the average alpha held up, but the best ones were no longer the same"
# The tables behind each universe's results, and the script that saves each.
TABLES = {
    "full": {"ic": "ic", "gross": "portfolio_gross", "traded": "portfolio_traded"},
    "constant": {"ic": "ic_constant", "gross": "portfolio_gross_constant",
                 "traded": "portfolio_traded_constant"},
}
SAVED_BY = {"ic": "build_ic.py", "portfolio_gross": "build_portfolios.py",
            "portfolio_traded": "build_portfolios.py"}
HURDLE = 3.0  # the t an alpha must clear: Harvey, Liu and Zhu's hurdle
MOVED = 2.0  # a mean, or its change, is more than noise if its t is beyond this
SHARE = 0.95  # of the shuffles: what the band and the ranges in the report hold
TOP = 10  # the rows at either end whose average change the report gives
SHUFFLES = {"shuffles": 4000, "seed": 38}
BLOCK = 20  # the days a shuffled calendar keeps together, about a month
BLOCKS = {1: "1", BLOCK: f"{BLOCK}, about a month", 63: "63, about a quarter",
          252: "252, about a year"}

# The chart's inks are those of reports/coverage.png. The windows run from black to blue,
# colours that colour-blind readers and a black-and-white print keep apart.
INK, SECONDARY, GRID, AXIS, SURFACE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#ffffff"
COLORS = dict(zip(WINDOWS, ("#191919", "#84b9f3", "#2370cd")))
# A thin veil of the ink, so that the gridlines show through the band.
BAND = {"color": INK, "alpha": 0.09, "linewidth": 0}
MEANING = dict(zip(WINDOWS, ("in the paper's sample", "after it, before publication",
                             "after publication")))
# The table's columns, with their decimals.
SUMMARY = {"over": (f"Alphas with t > {HURDLE:g}", 0), "ic": ("Median IC", 4),
            "breakeven": ("Median break-even cost, bps", 2)}
# The chart's sizes in inches.
WIDTH, MARGIN, ROW, ABOVE, BELOW = 9.6, 0.25, 0.088, 2.95, 1.05


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--processed", type=Path, default=PROCESSED_DIR,
                        help="the folder of the daily ICs and the portfolios")
    parser.add_argument("--picture", type=Path, default=PICTURE, help="where to save the chart")
    parser.add_argument("--report", type=Path, default=REPORT, help="where to write the report")
    args = parser.parse_args(argv)

    survivors = args.processed / CONSTANT_UNIVERSE_CSV.name
    needed = {survivors: "build_universe.py"}
    for names in TABLES.values():
        needed |= {table_path(name, args.processed): SAVED_BY.get(name, "check_survivorship.py")
                   for name in names.values()}
    for path, script in needed.items():
        if not path.exists():
            print(f"no {path.name} in {args.processed}: run scripts/{script} first",
                  file=sys.stderr)
            return 1
    tables = {universe: {kind: pd.read_parquet(table_path(name, args.processed))
                         for kind, name in names.items()} for universe, names in TABLES.items()}
    figures = compute(tables, companies=len(pd.read_csv(survivors)))
    for universe in TABLES:
        found = figures[universe]
        real, shares = found["order"]["real"], found["order"]["share"]
        print(f"{universe} universe: {real['outside']:.0f} dots outside the band, as many in"
              f" {shares['outside']:.2%} of the shuffles; correlation {real['correlation']:+.2f},"
              f" as low in {shares['correlation']:.2%}; the average alpha's change c, t"
              f" {found['pooled'].loc['c', 't']:+.2f}")
    failures = title_fails(figures)
    if failures:
        print("the chart's title no longer fits the numbers, so nothing is written; choose"
              " another in scripts/build_chart.py, with its checks in title_fails:",
              file=sys.stderr)
        for failure in failures:
            print(f"  {failure}", file=sys.stderr)
        return 1
    draw(figures, args.picture)
    args.report.write_bytes(write_report(figures).encode("utf-8"))
    print(f"saved {args.picture} and {args.report}")
    return 0


def compute(tables: dict[str, dict[str, pd.DataFrame]], companies: int) -> dict:
    """The chart's and the report's figures, from each universe's daily ICs, gross returns
    and traded fractions, and the number of companies in the constant universe."""
    shape = tables["full"]["ic"]
    for universe, held in tables.items():
        for kind, table in held.items():
            if not (table.index.equals(shape.index) and table.columns.equals(shape.columns)):
                raise ValueError(f"{TABLES[universe][kind]}.parquet does not hold the days and"
                                 " the alphas of ic.parquet: run scripts/build_ic.py,"
                                 " scripts/build_portfolios.py and"
                                 " scripts/check_survivorship.py again")
    names = list(WINDOWS)
    figures = {"alphas": shape.shape[1], "companies": companies,
               "days": int(shape.notna().any(axis=1).sum())}
    for universe, held in tables.items():
        tests = window_tests(held["ic"])
        breakeven = window_costs(held["gross"], held["traded"])["breakeven"]
        # A row per alpha, from the highest mean IC in the first window to the lowest.
        means = tests["mean"].unstack("window")[names].sort_values(
            names[0], ascending=False, kind="stable")
        t = tests["t"].unstack("window")[names].loc[means.index]
        figures[universe] = {
            "means": means,
            "t": t,
            "table": pd.DataFrame({"over": (t > HURDLE).sum(), "ic": means.median(),
                                   "breakeven": breakeven.unstack("window")[names].median()}),
            "average": window_tests(held["ic"].mean(axis=1).to_frame("average")).loc["average"],
            "pooled": pooled_decay(held["ic"]),
            "blocks": {block: compare_order(held["ic"], means, block) for block in BLOCKS},
        }
        figures[universe]["order"] = figures[universe]["blocks"][BLOCK]
        dots, band = means[names[-1]].to_numpy(), figures[universe]["order"]["band"]
        left, right = dots < band["low"].to_numpy(), dots > band["high"].to_numpy()
        filled = (t[names[-1]] > HURDLE).to_numpy()
        figures[universe]["outside"] = {"all": int((left | right).sum()), "left": int(left.sum()),
                                        "filled": int(((left | right) & filled).sum())}
    lengths = figures["full"]["average"]["days"]
    figures["longer"] = lengths[names[-1]] / lengths[names[0]]
    return figures


def compare_order(ic: pd.DataFrame, means: pd.DataFrame, block: int) -> dict:
    """How the alphas' order in the last window compares with the first window's, on the real
    calendar and on shuffled ones. means holds the alphas' real mean ICs, sorted."""
    shuffled = shuffled_calendars(ic, block=block, **SHUFFLES)
    first, last = list(WINDOWS)[0], list(WINDOWS)[-1]
    band = shuffled_band(shuffled.loc[last], share=SHARE)
    real = order_stats(means[[first]].to_numpy().T, means[[last]].to_numpy().T, band).iloc[0]
    luck = order_stats(shuffled.loc[first].to_numpy(), shuffled.loc[last].to_numpy(), band)
    # How many shuffles go as far as the real calendar, in the direction of the title.
    share = (luck <= real).mean()
    more = ["outside", "bottom"]
    share[more] = (luck[more] >= real[more]).mean()
    tail = (1 - SHARE) / 2
    return {"band": band, "real": real, "share": share, "typical": luck.median(),
            "low": luck.quantile(tail), "high": luck.quantile(1 - tail)}


def order_stats(first: np.ndarray, last: np.ndarray, band: pd.DataFrame) -> pd.DataFrame:
    """What a sorted chart shows, a row per calendar. first and last hold the mean ICs in the
    first window and in the last, with a row per calendar and a column per sorted place."""
    a = first - first.mean(axis=1, keepdims=True)
    b = last - last.mean(axis=1, keepdims=True)
    outside = (last < band["low"].to_numpy()) | (last > band["high"].to_numpy())
    best = np.argsort(np.argsort(-last, axis=1), axis=1) < TOP
    return pd.DataFrame({
        "outside": outside.sum(axis=1),
        "correlation": (a * b).sum(axis=1) / np.sqrt((a * a).sum(axis=1) * (b * b).sum(axis=1)),
        "bottom": (last - first)[:, -TOP:].mean(axis=1),
        "top": (last - first)[:, :TOP].mean(axis=1),
        "kept": best[:, :TOP].sum(axis=1),
    }).astype(float)


def title_fails(figures: dict) -> list[str]:
    """Why the numbers do not support the chart's title: nothing if they do. The average
    alpha held up if its IC did not fall by more than noise and is still above zero by more
    than noise. The best ones are no longer the same if the order changed by more than luck
    and fewer of the top rows stayed at the top than on a typical shuffled calendar. Both
    must hold in both universes, as survivorship alone could make either."""
    first, last = list(WINDOWS)[0], list(WINDOWS)[-1]
    failures = []
    for universe in TABLES:
        found = figures[universe]
        level, change, compared = found["average"], found["pooled"], found["order"]
        share, bar = compared["share"]["correlation"], (1 - SHARE) / 2
        kept, typical = compared["real"]["kept"], compared["typical"]["kept"]
        checks = [
            (level.loc[last, "t"] > MOVED, f"the average alpha's IC in {last} has a t of"
             f" {level.loc[last, 't']:+.2f}, not above {MOVED:g}"),
            (change.loc["c", "t"] > -MOVED, f"its change from {first} has a t of"
             f" {change.loc['c', 't']:+.2f}, not above -{MOVED:g}"),
            (share < bar, f"the ICs of {first} and {last} correlate"
             f" {compared['real']['correlation']:+.2f}, and {share:.1%} of the shuffles go as"
             f" low, not under {bar:.1%}"),
            (kept < typical, f"{kept:.0f} of the top {TOP} alphas stayed there, not fewer than on"
             f" a typical shuffled calendar, {typical:.0f}"),
        ]
        failures += [f"{universe} universe: {text}" for holds, text in checks if not holds]
    return failures


def draw(figures: dict, path: Path) -> None:
    """The headline chart: the title, the table, whose windows are the key to the colours,
    a row of dots for each alpha, and the notes. The dots show the full universe."""
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Rectangle

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Segoe UI", "Helvetica Neue", "Arial", "DejaVu Sans"],
        }
    )
    names = list(WINDOWS)
    first, last = names[0], names[-1]
    full, count = figures["full"], figures["alphas"]
    height = ABOVE + count * ROW + BELOW
    fig = plt.figure(figsize=(WIDTH, height), facecolor=SURFACE)

    def say(left: float, down: float, text: str, size: float, color: str = SECONDARY, **more):
        """Text at a distance from the figure's left and top edges."""
        fig.text(left / WIDTH, 1 - down / height, text, fontsize=size, color=color, **more)

    def rule(down: float) -> None:
        """A hairline from margin to margin."""
        fig.add_artist(Line2D([MARGIN / WIDTH, 1 - MARGIN / WIDTH], [1 - down / height] * 2,
                              color=AXIS, linewidth=0.75))

    def dot(left: float, down: float, color: str, filled: bool = True) -> None:
        """A dot of the key, level with the text at down."""
        fig.add_artist(Line2D([left / WIDTH], [1 - (down - 0.045) / height], linewidth=0,
                              **dots(color, filled, size=6)))

    say(MARGIN, 0.42, TITLE, 13, INK, fontweight="semibold")
    say(MARGIN, 0.70, f"Average daily IC of {count} of the 101 Formulaic Alphas: how well an"
        " alpha's ranking of the S&P 500's stocks matched their next returns.", 9.5)

    # The table: for each measure, the full universe and the constant one.
    edges = [(5.10 + 2.10 * k - 0.90, 5.10 + 2.10 * k) for k in range(len(SUMMARY))]
    for (title, _), (left, right) in zip(SUMMARY.values(), edges):
        say(right, 1.10, title, 9, INK, fontweight="semibold", ha="right")
        say(left, 1.28, "All members", 8, ha="right")
        say(right, 1.28, f"Same {figures['companies']}", 8, ha="right")
    rule(1.35)
    for k, name in enumerate(names):
        down = 1.57 + 0.23 * k
        dot(MARGIN + 0.06, down, COLORS[name])
        say(MARGIN + 0.20, down, dash(name), 9.5, INK, fontweight="semibold")
        say(MARGIN + 0.87, down, MEANING[name], 9.5)
        for (key, (_, digits)), (left, right) in zip(SUMMARY.items(), edges):
            say(left, down, show(full["table"].at[name, key], digits), 9.5, INK, ha="right")
            say(right, down, show(figures["constant"]["table"].at[name, key], digits), 9.5,
                ha="right")
    rule(2.13)

    # The key to the filled and the hollow dots, and to the band.
    dot(MARGIN + 0.06, 2.38, SECONDARY)
    say(MARGIN + 0.20, 2.38, f"t > {HURDLE:g}", 9)
    dot(MARGIN + 0.72, 2.38, SECONDARY, filled=False)
    say(MARGIN + 0.86, 2.38, f"t of {HURDLE:g} or less", 9)
    fig.add_artist(Rectangle(((MARGIN + 1.95) / WIDTH, 1 - 2.39 / height), 0.26 / WIDTH,
                             0.13 / height, **BAND))
    say(MARGIN + 2.28, 2.38, f"where {100 * SHARE:.0f} of 100 dots for {dash(last)} would fall if"
        f" no alpha had changed; {full['outside']['all']} fall outside it,"
        f" {full['outside']['left']} of them to the left", 9)

    # The rows, from the best alpha of the first window to the worst.
    box_left, box_width = MARGIN + 0.52, WIDTH - 2 * MARGIN - 0.62
    ax = fig.add_axes([box_left / WIDTH, BELOW / height, box_width / WIDTH, count * ROW / height])
    at = np.arange(count)
    band = full["order"]["band"]
    low = min(full["means"].min(axis=None), band["low"].min())
    high = max(full["means"].max(axis=None), band["high"].max())
    low, high = low - 0.05 * (high - low), high + 0.05 * (high - low)
    ax.set_xlim(low, high)
    ax.set_ylim(count - 0.5, -0.5)
    ax.set_axisbelow(True)
    step = 0.005
    ticks = np.arange(np.ceil(low / step), np.floor(high / step) + 1)
    ax.set_xticks(ticks * step, labels=[signed(k * step, 3) if k else "0" for k in ticks])
    ax.tick_params(axis="x", length=0, colors=SECONDARY, labelsize=8.5, pad=4, labeltop=True)
    ax.set_yticks([])
    ax.grid(axis="x", color=GRID, linewidth=0.75)
    ax.axvline(0, color=AXIS, linewidth=0.9, zorder=1)
    for side in ax.spines.values():
        side.set_visible(False)
    reach = np.concatenate([[-0.5], at, [count - 0.5]])  # to the edges of the end rows
    ax.fill_betweenx(reach, *(np.pad(band[end], 1, mode="edge") for end in band), zorder=0.8,
                     **BAND)
    for name, layer in zip(names, (4, 3, 5)):
        x, over = full["means"][name].to_numpy(), full["t"][name].to_numpy() > HURDLE
        ax.plot(x[~over], at[~over], linewidth=0, zorder=layer,
                **dots(COLORS[name], filled=False, size=5.4))
        ax.plot(x[over], at[over], linewidth=0, zorder=layer + 3,
                **dots(COLORS[name], filled=True, size=5.4))
    for place, alpha in enumerate(full["means"].index):
        # Every second number stands further left, so that the rows can be close together.
        ax.annotate(str(alpha), xy=(0, place), xycoords=("axes fraction", "data"),
                    xytext=(-6 - 17.3 * (place % 2), 0), textcoords="offset points", ha="right",
                    va="center", fontsize=7.5, color=SECONDARY, annotation_clip=False)
    say(MARGIN, ABOVE - 0.33, "Alpha", 8.5)
    say(box_left - box_width * low / (high - low), ABOVE - 0.33, "Average daily IC", 8.5,
        ha="center")

    notes = (
        f"Each row is one alpha, sorted by its IC in {dash(first)}. Part of what ranks an alpha"
        " first is luck, which does not last, so the top rows' later dots fall back and the"
        " bottom rows' rise even if nothing changes. The band allows for that: it comes from"
        f" {SHUFFLES['shuffles']:,} shuffled calendars. {dash(last)} ends on"
        f" {long_date(STUDY_END)} and is {figures['longer']:.1f} times as long as {dash(first)},"
        f" so the same IC gives a t {figures['longer'] ** 0.5:.1f} times as large. Same"
        f" {figures['companies']}: the companies in the index throughout. Prices: Tiingo."
    )
    for k, line in enumerate(wrapped(fig, notes, 8, WIDTH - 2 * MARGIN)):
        say(MARGIN, height - 0.50 + 0.155 * k, line, 8)
    fig.savefig(path, dpi=200, facecolor=SURFACE)
    plt.close(fig)


def dots(color: str, filled: bool, size: float) -> dict:
    """The look of a dot: a filled one has a thin edge of the surface's colour, so that two
    that touch stay apart, and a hollow one is drawn smaller, as its outline adds to it."""
    if filled:
        return {"marker": "o", "markersize": size, "color": color, "markeredgecolor": SURFACE,
                "markeredgewidth": 0.5}
    return {"marker": "o", "markersize": size - 0.8, "markerfacecolor": SURFACE,
            "markeredgecolor": color, "markeredgewidth": 1.1}


def wrapped(fig, text: str, size: float, width: float) -> list[str]:
    """text cut into lines of at most width inches, as the figure's own font measures them."""
    from matplotlib.font_manager import FontProperties

    renderer, font = fig.canvas.get_renderer(), FontProperties(size=size)
    lines = [""]
    for word in text.split():
        longer = f"{lines[-1]} {word}".strip()
        wide, _, _ = renderer.get_text_width_height_descent(longer, font, ismath=False)
        if wide <= width * fig.dpi:
            lines[-1] = longer
        else:
            lines.append(word)
    return lines


def dash(window: str) -> str:
    return window.replace("-", "\N{EN DASH}")


def long_date(day) -> str:
    day = pd.Timestamp(day)
    return f"{day.day} {day:%B %Y}"


def signed(value: float, digits: int = 4) -> str:
    """A number with its sign and a true minus sign."""
    return f"{value:+.{digits}f}".replace("-", "\N{MINUS SIGN}")


def show(value: float, digits: int) -> str:
    """A count as it is, and any other number with its sign."""
    return signed(value, digits) if digits else f"{value:.0f}"


def share_text(share: float) -> str:
    """How often the shuffles go as far: a percentage, to two decimals below 1%, or 0 of
    them."""
    if share == 0:
        return f"0 of {SHUFFLES['shuffles']:,}"
    return f"{share:.2%}" if share < 0.01 else f"{share:.1%}"


def of_shuffles(share: float) -> str:
    """The same in a sentence, with "only" for a share that luck rarely gives."""
    if share == 0:
        return "none of the shuffles"
    rare = "only " if share < (1 - SHARE) / 2 else ""
    return f"{rare}{share_text(share)} of the shuffles"


def write_report(figures: dict) -> str:
    """reports/headline.md."""
    names = list(WINDOWS)
    first, last = names[0], names[-1]
    full, constant = figures["full"], figures["constant"]
    count, shuffles = figures["alphas"], f"{SHUFFLES['shuffles']:,}"
    kinds = {"Full": full, "Constant": constant}
    lines = [
        f"# Headline chart, drawn on {long_date(date.today())}",
        "",
        "Phase 3, task 3.8: the study's results in one picture. `scripts/build_chart.py` draws"
        " it in a few seconds, from the tables that `scripts/build_ic.py`,"
        " `scripts/build_portfolios.py` and `scripts/check_survivorship.py` save.",
        "",
        f"![The average daily IC of {count} alphas in three windows, a row per alpha, with the"
        f" study's table above]({PICTURE.name})",
        "",
        "## How to read it",
        "",
        "Each row is one alpha, and each dot its average daily IC in one window, over the"
        " index's members with prices. The table on top gives the windows' colours, and a filled"
        f" dot has a t above {HURDLE:g}. The rows are sorted by the IC in {first}, so the black"
        " dots run from the best alpha there to the worst. The last table of"
        " `reports/significance.md` has the numbers behind the dots.",
        "",
        f"The sorting sets a trap. An alpha ranks first in {first} partly on merit and partly on"
        " luck, and luck does not last. So the top rows' later dots fall back, and the bottom"
        " rows' rise, even if no alpha changes. The grey band allows for that. It comes from"
        f" {shuffles} shuffled calendars (`evaluate.shuffled_calendars`). Each cuts the"
        f" {figures['days']:,} days that have ICs into blocks of {BLOCK}, puts the blocks in a"
        " random order, deals the days out into three windows of the real lengths, and sorts the"
        " alphas again. Every alpha keeps all its daily ICs, so nothing about it has changed. In"
        f" each row, the band holds about {SHARE:.0%} of the dots that the shuffles give for"
        f" {last} (`evaluate.shuffled_band`). Luck alone puts about {100 * (1 - SHARE):.0f} dots"
        " in 100 outside it, so one dot out there says little about its alpha.",
        "",
        "## The three windows",
        "",
        "| Window | Universe | " + " | ".join(title for title, _ in SUMMARY.values()) + " |",
        "|---|---|" + "---:|" * len(SUMMARY),
    ]
    for name in names:
        for title, found in kinds.items():
            cells = [show(found["table"].at[name, key], digits)
                     for key, (_, digits) in SUMMARY.items()]
            lines.append(f"| {name} | {title} | " + " | ".join(cells) + " |")
    over = {name: set(full["t"].index[full["t"][name] > HURDLE]) for name in names}
    still = int((full["t"].loc[list(over[last]), last] / figures["longer"] ** 0.5 > HURDLE).sum())
    lines += [
        "",
        "The full universe is each day's members with prices. The constant one, \"Same"
        f" {figures['companies']}\" in the chart, is the {figures['companies']} companies in the"
        " index throughout (`reports/survivorship.md`). The counts cannot be compared across the"
        f" windows as they stand: {last} has {figures['longer']:.1f} times as many days as"
        f" {first}, so the same IC gives a t {figures['longer'] ** 0.5:.1f} times as large. With"
        f" as few days as {first} has, the same ICs would put {still or 'none'} of {last}'s"
        f" {len(over[last])} alphas above {HURDLE:g}.",
        "",
        "## Did the order change, or is it luck?",
        "",
        "| What the chart shows | Universe | Real | Typical shuffle |"
        f" {SHARE:.0%} of the shuffles | Shuffles that go as far |",
        "|---|---|---:|---:|---:|---:|",
    ]
    shown = {
        "outside": (f"Dots for {last} outside the band", 0),
        "correlation": (f"Correlation of the ICs in {first} and {last}, across the alphas", 2),
        "bottom": (f"The bottom {TOP} rows' average change in IC", 4),
        "top": (f"The top {TOP} rows' average change in IC", 4),
        "kept": (f"How many of the top {TOP} are in {last}'s top {TOP}", 0),
    }
    for key, (what, digits) in shown.items():
        for title, found in kinds.items():
            real, typical, low, high = (show(found["order"][column][key], digits)
                                        for column in ("real", "typical", "low", "high"))
            lines.append(f"| {what} | {title} | {real} | {typical} | {low} to {high} |"
                         f" {share_text(found['order']['share'][key])} |")
    real, typical, share = (full["order"][k] for k in ("real", "typical", "share"))
    level, change = full["average"], full["pooled"].loc["c"]
    other, also = constant["pooled"].loc["c"], constant["order"]["share"]
    kept, both = int(real["kept"]), len(over[first] & over[last])
    outside = full["outside"]
    lines += [
        "",
        "The typical shuffle is the median one. The last column counts the shuffles with as many"
        " dots outside or more, a correlation as low or lower, a rise of the bottom rows or a"
        f" fall of the top ones as large or larger, and as few of the top {TOP} or fewer.",
        "",
        f"**The average alpha held up.** Its IC was {signed(level.loc[first, 'mean'])}"
        f" (t {signed(level.loc[first, 't'], 2)}) in {first} and"
        f" {signed(level.loc[last, 'mean'])} (t {signed(level.loc[last, 't'], 2)}) in {last}, a"
        f" change of {signed(change['estimate'])} (t {signed(change['t'], 2)}), as in"
        f" `reports/decay.md`. On the constant universe it changed by {signed(other['estimate'])}"
        f" (t {signed(other['t'], 2)}), as in `reports/survivorship.md`.",
        "",
        "**The best alphas are no longer the same.** Had no alpha changed, the ICs of"
        f" {first} and {last} would correlate about {signed(typical['correlation'], 2)} across"
        f" the alphas. They correlate {signed(real['correlation'], 2)}, and"
        f" {of_shuffles(share['correlation'])} go as low ({share_text(also['correlation'])} on"
        " the constant universe). `reports/decay.md` left this correlation as a pattern, not"
        " proof, because the alphas move together. The shuffles allow for that, since each day"
        f" keeps all the alphas' ICs. Of the {TOP} best alphas of {first}, {kept or 'none'}"
        f" {'is' if kept < 2 else 'are'} among the {TOP} best of {last}, and of the"
        f" {len(over[first])} with t > {HURDLE:g} in {first}, {both or 'none'}"
        f" {'is' if both < 2 else 'are'} among the {len(over[last])} in {last}.",
        "",
        f"Of the {outside['all']} dots outside the band, {outside['left']} lie to its left and"
        f" {outside['all'] - outside['left']} to its right, and {outside['filled']} are filled. A"
        " rise that all the alphas shared would push dots out on the right too, but it would"
        " leave the correlation alone.",
        "",
        "The two claims in bold are the chart's title. `scripts/build_chart.py` checks them in"
        " both universes each time it draws the chart, and writes nothing if one fails.",
        "",
        top_text(real["top"], share["top"], first) + bottom_text(real["bottom"], share["bottom"]),
        "",
        f"The blocks of {BLOCK} days keep how a day's IC follows the days before it. Other"
        " lengths give much the same shares of shuffles that go as far:",
        "",
        "| Days in a block | Dots outside, full | Dots outside, constant | Correlation, full |"
        " Correlation, constant |",
        "|---|---:|---:|---:|---:|",
    ]
    for block, title in BLOCKS.items():
        cells = [share_text(found["blocks"][block]["share"][key])
                 for key in ("outside", "correlation") for found in kinds.values()]
        lines.append(f"| {title} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "## Limits",
        "",
        "1. **The pattern came before the test.** `reports/decay.md` had shown the correlation"
        " before the shuffles were made to test it, so a small share of the shuffles means less"
        " than it would for a guess fixed in advance.",
        "2. **The shuffles show that the order changed, not why.** They cannot tell publication"
        " from anything else that changed between the windows. And the alphas move together"
        f" (`reports/decay.md`), so the {outside['all']} dots outside the band are far from"
        f" {outside['all']} separate findings: one bet that many alphas share can move them all"
        " at once. Whether one does needs a test of its own.",
        "3. **Members without prices are left out**, in both universes (`reports/coverage.md`,"
        " `reports/survivorship.md`).",
    ]
    return "\n".join(lines) + "\n"


def top_text(change: float, share: float, first: str) -> str:
    """What the top rows' change shows, set against the shuffles."""
    if change >= 0:
        return (f"**The best alphas did not fall.** The top {TOP} of {first} gain {change:.4f} of"
                " IC on average.")
    rare = share < (1 - SHARE) / 2
    return (("**The best alphas fell by more than luck.**" if rare else
             "**The best alphas' fall is no evidence of decay by itself.**")
            + f" The top {TOP} of {first} lose {-change:.4f} of IC on average,"
            f" {'and' if rare else 'but'} {of_shuffles(share)} show as large a fall.")


def bottom_text(change: float, share: float) -> str:
    """What the bottom rows' change shows, set against the shuffles."""
    if change <= 0:
        return f" The bottom {TOP} lose {-change:.4f}."
    if share < (1 - SHARE) / 2:
        return (f" What stands out is the bottom {TOP}'s rise, by {change:.4f}:"
                f" {of_shuffles(share)} show as large a one.")
    return f" The bottom {TOP} gain {change:.4f}, and {of_shuffles(share)} show as large a rise."


if __name__ == "__main__":
    sys.exit(main())
