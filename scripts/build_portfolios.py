r"""Phase 3, task 3.6: a portfolio for each alpha, its trading costs, and the report.

Run from the project root, once scripts/build_ic.py has saved the daily ICs:
    Windows:  .venv\Scripts\python scripts\build_portfolios.py
    macOS:    .venv/bin/python scripts/build_portfolios.py

Turns each alpha in data/processed/alphas/ into a daily portfolio (evaluate.rank_weights),
bought at the next day's open and held to the open after (evaluate.portfolio_returns). Saves
each day's return before costs to data/processed/portfolio_gross.parquet and the fraction of
the book traded to data/processed/portfolio_traded.parquet, with the study days as rows and
the alphas as columns, for tasks 3.7 and 3.8. Writes reports/portfolios.md: what each window
leaves after trading costs and the cost at which each alpha breaks even
(evaluate.window_costs), how sure those are, why the portfolios' t-statistics are smaller
than the ICs', the checks behind the portfolio's rules, and the limits. Takes about a
minute. Sends no requests.
"""

from __future__ import annotations

import argparse
import sys
import time
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

from alpha101.clean import MEMBER, table_path
from alpha101.config import (
    ALPHAS_DIR,
    PROCESSED_DIR,
    REPORTS_DIR,
    STUDY_END,
    STUDY_START,
    WINDOWS,
)
from alpha101.evaluate import (
    BASIS_POINTS,
    COSTS_BPS,
    MIN_STOCKS,
    forward_returns,
    portfolio_returns,
    rank_weights,
    window_costs,
    window_tests,
)

REPORT = REPORTS_DIR / "portfolios.md"
HURDLE = 3.0  # the t-statistic reports/significance.md counts the alphas above
INTERVAL = 0.95  # of the break-even costs' intervals
YEAR = 252  # trading days, to give a daily return as a year's
LISTED = 10  # the most alphas that a sentence names one by one


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--processed", type=Path, default=PROCESSED_DIR,
                        help="the folder of the price tables, the alphas and the ICs; the"
                        " portfolios go there")
    parser.add_argument("--report", type=Path, default=REPORT, help="where to write the report")
    args = parser.parse_args(argv)

    started = time.perf_counter()
    folder = args.processed / ALPHAS_DIR.name
    paths = sorted(folder.glob("alpha_*.parquet"))
    if not paths:
        print(f"no alphas in {folder}: run scripts/build_alphas.py first", file=sys.stderr)
        return 1
    if not table_path("ic", args.processed).exists():
        print(f"no daily ICs in {args.processed}: run scripts/build_ic.py first",
              file=sys.stderr)
        return 1
    tables = {name: pd.read_parquet(table_path(name, args.processed))
              for name in ("open", MEMBER, "ic")}
    figures = compute(tables, paths)
    for name in ("gross", "traded"):
        figures[name].to_parquet(table_path(f"portfolio_{name}", args.processed))
    seconds = time.perf_counter() - started
    print(f"{len(paths)} alphas on {len(figures['gross']):,} days in {seconds:.0f} s; saved"
          f" {table_path('portfolio_gross', args.processed)} and"
          f" {table_path('portfolio_traded', args.processed)}")
    for name, row in figures["summary"].items():
        earning = ", ".join(f"{row['earning'][c]} at {c:g}" for c in COSTS_BPS)
        print(f"  {name}: median gross {row['gross'] * BASIS_POINTS:+.2f} bps a day, traded"
              f" {row['traded']:.2f}, break-even {row['breakeven']:+.2f} bps; of {len(paths)}"
              f" alphas, earning after costs of (bps): {earning}")
    args.report.write_bytes(write_report(figures, seconds).encode("utf-8"))
    print(f"wrote {args.report}")
    return 0


def compute(tables: dict[str, pd.DataFrame], paths: list[Path]) -> dict:
    """The portfolios and the report's figures, from the open, member and IC tables and the
    alphas' files."""
    open_, member, ic = tables["open"], tables[MEMBER], tables["ic"]
    index = member.index
    days = index[(index >= pd.Timestamp(STUDY_START)) & (index <= pd.Timestamp(STUDY_END))]
    universe = member.loc[days]
    fwd = forward_returns(open_, member).loc[days]
    known = fwd.notna()
    has_returns = known.any(axis=1).to_numpy()  # every day but the last two
    earned = fwd.fillna(0.0).to_numpy()

    gross, traded, peeking, drifted = {}, {}, {}, {}
    held = unearned = 0
    empty, bare, thin, floored = {}, {}, {}, {}
    for path in paths:
        alpha = int(path.stem.split("_")[1])
        values = pd.read_parquet(path)
        if not (values.index.equals(days) and values.columns.equals(member.columns)):
            raise ValueError(f"{path.name} does not have the study days and the price files")
        weights = rank_weights(values, universe)
        found = portfolio_returns(weights, fwd)
        gross[alpha], traded[alpha] = found["gross"], found["traded"]
        w = weights.to_numpy()

        # Each rule's check. Weights only for stocks with a forward return, as the IC has:
        peeking[alpha] = portfolio_returns(rank_weights(values.where(known), universe),
                                           fwd)["gross"]
        book = (w != 0) & has_returns[:, None]
        held += int(book.sum())
        unearned += int((book & ~known.to_numpy()).sum())
        # yesterday's positions moved by their returns before today's trade:
        drifted[alpha] = drift(w, earned, found["gross"].to_numpy())
        # and, on days with fewer than the IC's floor of stocks, an empty book.
        stocks = (universe.to_numpy() & np.isfinite(values.to_numpy())).sum(axis=1)
        no_book = has_returns & ~(w != 0).any(axis=1)
        if (no_book & (stocks >= 2)).any():
            empty[alpha] = int((no_book & (stocks >= 2)).sum())
        if (no_book & (stocks < 2)).any():
            bare[alpha] = int((no_book & (stocks < 2)).sum())
        few = has_returns & (stocks > 0) & (stocks < MIN_STOCKS)
        if few.any():
            thin[alpha] = stocks[few]
            kept = values.where(np.broadcast_to((stocks >= MIN_STOCKS)[:, None], values.shape))
            floored[alpha] = portfolio_returns(rank_weights(kept, universe), fwd)

    gross, traded, peeking, drifted = (
        pd.DataFrame(d, index=days).rename_axis(columns="alpha")
        for d in (gross, traded, peeking, drifted)
    )
    if not ic.columns.equals(gross.columns):
        raise ValueError("the daily ICs are not the alphas': run scripts/build_ic.py again")
    costs = window_costs(gross, traded)
    both = gross.notna() & traded.notna()
    tests = window_tests(gross.where(both))
    # The break-even cost's interval: the mean gross return's, over the mean traded fraction.
    z = norm.isf((1 - INTERVAL) / 2)
    half = BASIS_POINTS * z * tests["se"] / costs["traded"]
    wobble = (window_tests(traded.where(both))["se"] / costs["traded"]).unstack("window")

    summary = {}
    for name in WINDOWS:
        part, width = costs.xs(name, level="window"), half.xs(name, level="window")
        upper = part["breakeven"] + width
        summary[name] = {
            "days": int(part["days"].max()),
            "gross": part["gross"].median(),
            "traded": part["traded"].median(),
            "breakeven": part["breakeven"].median(),
            "quartiles": tuple(part["breakeven"].quantile([0.25, 0.75])),
            "best": (part["breakeven"].idxmax(), part["breakeven"].max()),
            "earning": {c: int((part[f"net {c:g}"] > 0).sum()) for c in COSTS_BPS},
            "earners": {c: list(part.index[part[f"net {c:g}"] > 0]) for c in COSTS_BPS},
            "net": {c: YEAR * part[f"net {c:g}"].median() for c in COSTS_BPS},
            "half": width.median(),
            "top": (upper.idxmax(), upper.max()),
            "reaching": {c: int((upper >= c).sum()) for c in COSTS_BPS if c > 0},
        }

    # The portfolios against the ICs.
    spread = fwd.std(axis=1)
    fits = pd.Series({a: gross[a].corr(ic[a] * spread) for a in gross.columns})
    ic_tests = window_tests(ic)
    counts = {
        kind: {n: int((found["t"].xs(n, level="window") > HURDLE).sum()) for n in WINDOWS}
        for kind, found in {"portfolio": tests, "ic": ic_tests}.items()
    }

    moved = (window_costs(peeking, traded)["gross"] - costs["gross"]).abs() * BASIS_POINTS
    drift_change = window_costs(gross, drifted)["traded"] / costs["traded"] - 1
    floor_moves = {
        alpha: float((window_costs(again[["gross"]].set_axis([alpha], axis=1),
                                   again[["traded"]].set_axis([alpha], axis=1))["breakeven"]
                      - costs.loc[[alpha], "breakeven"]).abs().max())
        for alpha, again in floored.items()
    }
    return {
        "gross": gross,
        "traded": traded,
        "costs": costs,
        "half": half,
        "summary": summary,
        "wobble": float(wobble.median().max()),
        "fits": (float(fits.median()), float(fits.min()), int(fits.idxmin())),
        "counts": counts,
        "holding": (1 / costs["traded"].max(), 1 / costs["traded"].min()),
        "peeking": (moved.idxmax(), float(moved.max())),
        "held": (held, unearned),
        "drift": (float(drift_change.median()), float(drift_change.abs().max())),
        "thin": thin,
        "floor moves": floor_moves,
        "empty": empty,
        "bare": bare,
    }


def drift(weights: np.ndarray, earned: np.ndarray, gross: np.ndarray) -> np.ndarray:
    """The traded fraction if yesterday's book first moves with its stocks' returns: each
    position grows by its return and is divided by the book's growth, then traded into
    today's weight. The first day has none."""
    grown = weights[:-1] * (1 + earned[:-1]) / (1 + np.nan_to_num(gross[:-1]))[:, None]
    traded = np.full(len(weights), np.nan)
    traded[1:] = np.abs(weights[1:] - grown).sum(axis=1)
    return traded


def long_date(day) -> str:
    day = pd.Timestamp(day)
    return f"{day.day} {day:%B %Y}"


def minus(text: str) -> str:
    """text with a true minus sign."""
    return text.replace("-", "−")


def bps(cost: float) -> str:
    """A cost or return in basis points, signed, with two decimals."""
    return minus(f"{cost:+.2f}")


def percent(value: float, digits: int = 1) -> str:
    return minus(f"{value:+.{digits}%}")


def minutes(seconds: float) -> str:
    return "a minute" if seconds < 90 else f"{round(seconds / 60)} minutes"


def in_words(items: list[str], joiner: str = "and") -> str:
    return items[0] if len(items) == 1 else f"{', '.join(items[:-1])} {joiner} {items[-1]}"


def in_each(items: list[str]) -> str:
    """The items, one per window, or the one they share."""
    if len(set(items)) == 1:
        return items[0]
    return f"{in_words(items)} in the three windows"


def trades(summary: dict) -> list[float]:
    """The median alpha's traded fraction in each window."""
    return [summary[name]["traded"] for name in WINDOWS]


def write_report(figures: dict, seconds: float) -> str:
    """reports/portfolios.md."""
    names = list(WINDOWS)
    summary, costs = figures["summary"], figures["costs"]
    gross, traded = figures["gross"], figures["traded"]
    count = gross.shape[1]
    days = gross.index
    shortest, longest = figures["holding"]
    lines = [
        f"# Portfolios and trading costs, built on {long_date(date.today())}",
        "",
        "Phase 3, task 3.6. An alpha's IC (`reports/ic.md`) says how well it orders the next"
        " day's returns; this report asks what a portfolio that follows it keeps once its"
        " trades are paid for. Each study day, `evaluate.rank_weights` ranks the day's members"
        " that have an alpha value, tied values sharing their average rank, and weights each"
        " stock by how far its rank is from the middle one, long above it and short below it."
        " The absolute weights add up to 1, half of them long and half short; in the paper's"
        " operators, the weights are scale(rank(alpha) − ½). `evaluate.portfolio_returns` buys"
        " day t's book at day t+1's open and holds it to day t+2's, so the book's gross return"
        " is the sum of its weights times the forward returns (`reports/forward_returns.md`)."
        " The fraction it trades, Σ|w(t) − w(t−1)|, is everything it buys and sells to turn"
        " yesterday's book into today's: 0 if nothing changes, 2 if every position flips. The"
        " paper measures turnover the same way, dollars bought and sold over dollars held,"
        " long plus short.",
        "",
        "Trading has a cost of c for each dollar bought or sold, so each day costs c times the"
        " traded fraction, and a window's mean net return is its mean gross return less c"
        " times its mean traded fraction (`evaluate.window_costs`). The break-even cost is the"
        " c that leaves nothing, the mean gross return over the mean traded fraction. It does"
        " not depend on the size of the book, since a book twice as large earns and trades"
        " twice as much. Costs are one-way, paid on each purchase and each sale, in basis"
        " points (bps), hundredths of a percent. Each alpha keeps the sign the paper gives it,"
        " as its IC does, so a negative break-even cost means that the book loses money before"
        " any cost.",
        "",
        f"`scripts/build_portfolios.py` builds the portfolios of the {count} alphas in about"
        f" {minutes(seconds)} and saves each day's gross return to"
        " `data/processed/portfolio_gross.parquet` and the fraction it trades to"
        " `data/processed/portfolio_traded.parquet`, the study days as rows and the alphas as"
        " columns. The means leave out the first study day, which has no book before it to"
        f" trade from, and the last two, {days[-2].day} and {long_date(days[-1])}, which have"
        " no forward return.",
        "",
        "## What is left after costs",
        "",
        "| Window | Days | Gross return a day | Traded a day | Break-even cost |"
        " Middle half of the break-even costs | Highest break-even cost |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name in names:
        row = summary[name]
        low, high = row["quartiles"]
        alpha, best = row["best"]
        lines.append(f"| {name} | {row['days']:,} | {bps(row['gross'] * BASIS_POINTS)} bps |"
                     f" {row['traded']:.2f} | {bps(row['breakeven'])} bps |"
                     f" {bps(low)} to {bps(high)} bps | {bps(best)} bps, Alpha {alpha} |")
    lines += [
        "",
        "The gross return, the fraction traded and the break-even cost are medians across the"
        " alphas, each taken on its own. Below, each cell gives how many of the"
        f" {count} alphas earn anything after that cost, and the median alpha's net return a"
        f" year, its mean daily net return times {YEAR}:",
        "",
        "| Window | " + " | ".join(f"At {c:g} bps" for c in COSTS_BPS) + " |",
        "|---|" + "---:|" * len(COSTS_BPS),
    ]
    for name in names:
        row = summary[name]
        lines.append(f"| {name} | "
                     + " | ".join(f"{row['earning'][c]}, {percent(row['net'][c])}"
                                  for c in COSTS_BPS) + " |")
    cheapest = min(c for c in COSTS_BPS if c > 0)
    pays = [cheapest * summary[n]["traded"] for n in names]
    earns = [summary[n]["gross"] * BASIS_POINTS for n in names]
    if all(pay > max(earn, 0) for pay, earn in zip(pays, earns)):
        lines += [
            "",
            f"The median alpha trades {in_each([f'{t:.2f}' for t in trades(summary)])} of its"
            f" book a day, so even at {cheapest:g} bps its trades cost"
            f" {in_each([f'{pay:.1f}' for pay in pays])} bps a day, more than it earns in any"
            " window.",
        ]
    for cost in COSTS_BPS:
        earners = [(a, n) for n in names for a in summary[n]["earners"][cost]]
        if cost > 0 and 0 < len(earners) <= LISTED:
            one = len(earners) == 1
            text = (f"At {cost:g} bps, only {in_words([f'Alpha {a} in {n}' for a, n in earners])}"
                    f" {'earns' if one else 'earn'} anything.")
            ends = [(costs.loc[e, "breakeven"] - figures["half"].loc[e],
                     costs.loc[e, "breakeven"] + figures["half"].loc[e]) for e in earners]
            if all(low < cost for low, _ in ends):
                sure = (f"its {INTERVAL:.0%} interval runs from {bps(ends[0][0])} to"
                        f" {bps(ends[0][1])} bps" if one else
                        f"each one's {INTERVAL:.0%} interval reaches below {cost:g} bps")
                text += (f" Even {'that is' if one else 'those are'} not certain: {sure}, and the"
                         f" highest of {count} break-even costs is partly luck.")
            lines += ["", text]
            break
    lines += [
        "",
        "The books trade about as fast as the paper's. One over the fraction traded, which the"
        " paper calls the average holding period, runs from"
        f" {shortest:.2f} to {longest:.2f} days, against the paper's 0.6 to 6.4 days.",
        "",
        "## How sure the break-even costs are",
        "",
        "A mean gross return is uncertain, as a mean IC is, and its Newey-West standard error"
        f" (`evaluate.window_tests`) gives it a {INTERVAL:.0%} interval. The mean traded"
        " fraction is far steadier: for the median alpha its own standard error is at most"
        f" {figures['wobble']:.1%} of it. So the interval over the mean traded fraction is the"
        " break-even cost's.",
        "",
        "| Window | Half-width, median alpha | Highest upper end |"
        + "".join(f" Intervals that reach {c:g} bps |" for c in COSTS_BPS if c > 0),
        "|---|---:|---:|" + "---:|" * (len(COSTS_BPS) - 1),
    ]
    for name in names:
        row = summary[name]
        alpha, top = row["top"]
        lines.append(f"| {name} | ±{row['half']:.2f} bps | {bps(top)} bps, Alpha {alpha} |"
                     + "".join(f" {row['reaching'][c]} |" for c in COSTS_BPS if c > 0))
    dearest = max(COSTS_BPS)
    lines += [
        "",
        "An interval that reaches a cost does not mean that the alpha earns that much, only"
        " that the data cannot rule it out."
        + (f" None reaches {dearest:g} bps: at that cost, even the top of every alpha's"
           " interval loses money."
           if all(summary[n]["reaching"][dearest] == 0 for n in names) else ""),
        "",
        "## Smaller t-statistics than the ICs'",
        "",
    ]
    median_fit, worst_fit, worst_alpha = figures["fits"]
    counts = figures["counts"]
    lines += [
        "A book's gross return is close to the day's IC times how widely the day's returns"
        " spread across stocks, their standard deviation: across the days, the correlation of"
        f" the two is {median_fit:.2f} for the median alpha and at least {worst_fit:.2f} (Alpha"
        f" {worst_alpha}). The IC counts every day alike, but the book gains or loses more on"
        " the days when returns spread widely, as they do in volatile markets, so those days"
        " weigh most in its mean and make it less certain. With the books' gross returns,"
        f" {in_words([str(counts['portfolio'][n]) for n in names])} alphas clear t > {HURDLE:g}"
        " in the three windows, against"
        f" {in_words([str(counts['ic'][n]) for n in names])} with their ICs"
        " (`reports/significance.md`).",
        "",
        "## Each alpha",
        "",
        "Break-even costs in bps, and the fraction of its book each alpha trades a day. An"
        " alpha's gross return a day, in bps, is its break-even cost times the fraction it"
        " trades.",
        "",
        "| Alpha | " + " | ".join(f"Break-even, {n}" for n in names) + " | "
        + " | ".join(f"Traded a day, {n}" for n in names) + " |",
        "|---|" + "---:|" * (2 * len(names)),
    ]
    for alpha in gross.columns:
        row = costs.loc[alpha]
        lines.append(f"| {alpha} | "
                     + " | ".join(bps(row.loc[n, "breakeven"]) for n in names) + " | "
                     + " | ".join(f"{row.loc[n, 'traded']:.2f}" for n in names) + " |")
    (alpha, name), gap = figures["peeking"]
    held, unearned = figures["held"]
    typical, most = figures["drift"]
    lines += [
        "",
        "## Checks of the rules",
        "",
        f"1. **Weights from day t's close alone.** Across the {count} alphas, {unearned:,} of the"
        f" {held:,} stock-days held ({unearned / held:.2%}) have no forward return: the stock"
        " stopped trading, or an open is missing. Day t's close cannot know that, so the stock"
        " keeps its weight and earns 0. Giving weights only to stocks with a forward return, as"
        f" the IC does, would move no window's mean gross return by more than {gap:.3f} bps a"
        f" day (Alpha {alpha} in {name}).",
        "2. **No drift.** Before today's trade, yesterday's positions have moved with their"
        " stocks' returns, which the traded fraction leaves out. Counting that moves a"
        f" window's mean traded fraction by {percent(typical, 2)} for the median alpha and by at"
        f" most {most:.1%} for any.",
    ]
    thin, moves = figures["thin"], figures["floor moves"]
    if thin:
        few = in_words([f"{len(n)} of Alpha {a}'s days ({min(n)} to {max(n)} stocks)"
                        for a, n in thin.items()])
        lines.append(
            f"3. **No floor of {MIN_STOCKS} stocks.** The IC leaves out days with fewer than"
            f" {MIN_STOCKS} stocks, for its precision; the book trades whatever stocks have a"
            f" value. {few[0].upper() + few[1:]} have fewer. An empty book on those days"
            " instead would move"
            f" {'its' if len(moves) == 1 else 'their'} break-even costs by at most"
            f" {max(moves.values()):.2f} bps.")
    else:
        lines.append(f"3. **No floor of {MIN_STOCKS} stocks.** The IC leaves out days with fewer"
                     f" than {MIN_STOCKS} stocks; no alpha has such a day.")
    empty = figures["empty"]
    if empty:
        lines.append(
            f"4. **Empty books.** On {sum(empty.values())} alpha-days every value ties, and the"
            f" book is empty: {in_words([f'Alpha {a} on {n} days' for a, n in empty.items()])}."
            " It earns 0, and the trades out of the book and back into it count.")
    else:
        lines.append("4. **Empty books.** No alpha has a day on which every value ties.")
    if figures["bare"]:
        lines.append("5. **Days without values.** "
                     + in_words([f"Alpha {a} on {n}" for a, n in figures["bare"].items()])
                     + " days have fewer than two values, and an empty book too.")
    lines += [
        "",
        "## Limits",
        "",
        "1. **One cost for every trade.** The cost is the same for every stock on every day."
        " Real costs rise with the size of the trade and in volatile markets, and short"
        " positions pay a fee to borrow their shares, so a large fund would keep less.",
        "2. **One rule for the weights.** Every small move in the ranking is traded. A rule that"
        " waited for larger moves would trade less, and could break even at a higher cost if it"
        " kept most of the return.",
        "3. **The paper's signs.** An alpha that loses money before costs would gain if it were"
        " traded the other way round, but only a sign chosen from earlier data could be used,"
        " not one chosen from the window itself.",
        "4. **Every order fills at the opening price**, and none of them moves it.",
        f"5. **{names[-1]} rests on fewer stocks** until January's download"
        " (`reports/ic.md`).",
    ]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    sys.exit(main())
