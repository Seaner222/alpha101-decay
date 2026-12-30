r"""Phase 3, task 3.7: measure the alphas again on the companies that were in the index
throughout, and write the report.

Run from the project root, once scripts/build_ic.py and scripts/build_portfolios.py have
saved their tables:
    Windows:  .venv\Scripts\python scripts\check_survivorship.py
    macOS:    .venv/bin/python scripts/check_survivorship.py

Measures each alpha in data/processed/alphas/, its values as built, on the constant universe
alone (data/processed/constant_universe.csv), with the daily IC of task 3.2 and the portfolio
of task 3.6. Saves the daily ICs, gross returns and traded fractions to ic_constant.parquet,
portfolio_gross_constant.parquet and portfolio_traded_constant.parquet in data/processed/,
with the study days as rows and the alphas as columns, for task 3.8. Writes
reports/survivorship.md: both universes side by side, whether the ICs changed by the same in
both, which alphas fell in both, what random picks of as few stocks give
(universe.random_picks, evaluate.picks_ic), every alpha on the constant universe, and the
limits. Takes about a minute. Sends no requests.
"""

from __future__ import annotations

import argparse
import sys
import time
from concurrent.futures import ThreadPoolExecutor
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
from alpha101.data import TICKER_MASTER_CSV, read_ticker_master
from alpha101.evaluate import (
    COSTS_BPS,
    POOLED_TERMS,
    daily_ic,
    decay_regression,
    forward_returns,
    luck_t,
    multiple_testing,
    newey_west_lags,
    newey_west_t,
    picks_ic,
    pooled_decay,
    portfolio_returns,
    rank_weights,
    window_costs,
    window_means,
    window_tests,
)
from alpha101.universe import (
    CONSTANT_UNIVERSE_CSV,
    constant_files,
    members_a_day,
    random_picks,
    window_of,
)

REPORT = REPORTS_DIR / "survivorship.md"
# The tables behind each universe's results: the full universe's, from tasks 3.2 and 3.6,
# and the constant universe's, which this script saves.
FULL = {"ic": "ic", "gross": "portfolio_gross", "traded": "portfolio_traded"}
CONSTANT = {kind: f"{name}_constant" for kind, name in FULL.items()}
HURDLE = 3.0  # the t an alpha must clear: Harvey, Liu and Zhu's hurdle
MOVED = 2.0  # an alpha's IC rose or fell if the t of its change is beyond this
RATE = 0.05  # the expected share of false finds that Benjamini and Hochberg's method keeps
INTERVAL = 0.95  # of the gap's interval, and of the picks' ranges
LUCK = {"resamples": 2000, "block": 20, "seed": 35}  # as in scripts/check_significance.py
PICKS = {"picks": 400, "seed": 37}  # universe.random_picks'
THREADS = 4  # the alphas measured at the same time; it changes no number
YEAR = 252  # trading days, to give a daily return as a year's


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--processed", type=Path, default=PROCESSED_DIR,
                        help="the folder of the price tables, the alphas, the ICs and the"
                        " portfolios; the constant universe's go there")
    parser.add_argument("--report", type=Path, default=REPORT, help="where to write the report")
    args = parser.parse_args(argv)

    started = time.perf_counter()
    folder = args.processed / ALPHAS_DIR.name
    paths = sorted(folder.glob("alpha_*.parquet"))
    if not paths:
        print(f"no alphas in {folder}: run scripts/build_alphas.py first", file=sys.stderr)
        return 1
    survivors = args.processed / CONSTANT_UNIVERSE_CSV.name
    needed = {survivors: "build_universe.py", table_path(FULL["ic"], args.processed): "build_ic.py"}
    needed |= {table_path(FULL[kind], args.processed): "build_portfolios.py"
               for kind in ("gross", "traded")}
    for path, script in needed.items():
        if not path.exists():
            print(f"no {path.name} in {args.processed}: run scripts/{script} first",
                  file=sys.stderr)
            return 1
    tables = {name: pd.read_parquet(table_path(name, args.processed))
              for name in ("open", MEMBER)}
    full = {kind: pd.read_parquet(table_path(name, args.processed))
            for kind, name in FULL.items()}
    files = pd.read_csv(survivors, dtype=str, keep_default_na=False)["file"].tolist()
    master = read_ticker_master(args.processed / TICKER_MASTER_CSV.name)
    figures = compute(tables, full, paths, files, master)
    for kind, name in CONSTANT.items():
        figures["constant"][kind].to_parquet(table_path(name, args.processed))
    seconds = time.perf_counter() - started
    print(f"{len(paths)} alphas on the {len(files)} companies of the constant universe in"
          f" {seconds:.0f} s; saved"
          f" {in_words([table_path(name, args.processed).name for name in CONSTANT.values()])}"
          f" in {args.processed}")
    for name in WINDOWS:
        rows = {kind: figures[kind]["windows"][name] for kind in ("full", "constant")}
        cells = [f"{kind} {row['over']} with t > {HURDLE:g}, median IC {row['ic']:+.4f},"
                 f" break-even {row['breakeven']:+.2f} bps" for kind, row in rows.items()]
        print(f"  {name}: {'; '.join(cells)}")
    change = figures["gap"]["pooled"].loc["c"]
    print(f"  the gap's change c {change['estimate']:+.5f}, t {change['t']:+.2f}")
    args.report.write_bytes(write_report(figures, seconds).encode("utf-8"))
    print(f"wrote {args.report}")
    return 0


def compute(tables: dict[str, pd.DataFrame], full: dict[str, pd.DataFrame], paths: list[Path],
            files: list[str], master: pd.DataFrame) -> dict:
    """The report's figures, from the open and member tables, the full universe's daily ICs
    and portfolios, the alphas' files, the constant universe's files and the master list."""
    open_, member = tables["open"], tables[MEMBER]
    index = member.index
    days = index[(index >= pd.Timestamp(STUDY_START)) & (index <= pd.Timestamp(STUDY_END))]
    if files != constant_files(member, days[0], days[-1]):
        raise ValueError(f"{CONSTANT_UNIVERSE_CSV.name} does not fit the member table: run"
                         " scripts/build_universe.py again")
    alphas = [int(path.stem.split("_")[1]) for path in paths]
    for kind, name in FULL.items():
        if not (full[kind].index.equals(days) and list(full[kind].columns) == alphas):
            raise ValueError(f"{name}.parquet does not hold the alphas on the study days: run"
                             " scripts/build_ic.py and scripts/build_portfolios.py again")
    universe = member.loc[days]
    fwd = forward_returns(open_, member).loc[days]
    own_universe, own_fwd = universe[files], fwd[files]
    label = window_of(days, WINDOWS).reindex(days)
    spans = {name: (label == name).to_numpy() for name in WINDOWS}
    # The constant universe comes first among the picks, so that it is measured as they are,
    # and all the files second, whose ICs must be the saved ones.
    known = np.column_stack([member.columns.isin(files), np.ones(member.shape[1], dtype=bool)])
    picks = [(rows, np.hstack([known, held]))
             for rows, held in random_picks(universe, len(files), **PICKS)]

    def measure(alpha: int, path: Path) -> tuple:
        """One alpha on the constant universe, and its window means and t's on each pick."""
        values = pd.read_parquet(path)
        if not (values.index.equals(days) and values.columns.equals(member.columns)):
            raise ValueError(f"{path.name} does not have the study days and the price files")
        own = values[files]
        book = portfolio_returns(rank_weights(own, own_universe), own_fwd)
        on_picks = picks_ic(values, fwd, universe, picks)
        if not np.allclose(on_picks.pop(1), full["ic"][alpha], rtol=0, atol=1e-9, equal_nan=True):
            raise ValueError(f"{FULL['ic']}.parquet does not fit {path.name}: run"
                             " scripts/build_ic.py and scripts/build_portfolios.py again")
        means = window_means(on_picks)["mean"].unstack("window")[list(WINDOWS)].to_numpy()
        ts = np.column_stack([t_statistics(on_picks.to_numpy()[span]) for span in spans.values()])
        return daily_ic(own, own_fwd, own_universe)["ic"], book["gross"], book["traded"], means, ts

    with ThreadPoolExecutor(THREADS) as pool:
        measured = list(pool.map(measure, alphas, paths))
    constant = {kind: pd.DataFrame({alpha: found[k] for alpha, found in zip(alphas, measured)})
                .rename_axis(columns="alpha") for k, kind in enumerate(CONSTANT)}

    figures = {"files": len(files), "days": len(days), "alphas": alphas}
    for name, held in (("full", full), ("constant", constant)):
        figures[name] = held | results(held)
    figures["stocks"] = stocks_a_day(universe, fwd, files, members_a_day(master, days), spans)

    # The gap: the constant universe's IC less the full universe's, the same alpha and day.
    gap = constant["ic"] - full["ic"]
    figures["gap"] = {
        "decay": decay_regression(gap),
        "pooled": pooled_decay(gap),
        "level": window_tests(gap.mean(axis=1).to_frame("average")).loc["average"],
        "correlation": float(constant["ic"].corrwith(full["ic"]).median()),
    }
    # The alphas that did best in the first window, by the full universe's own t.
    t = figures["full"]["tests"].xs(list(WINDOWS)[0], level="window")["t"]
    best = list(t.index[t > MOVED])
    figures["best"] = (best, {
        name: (window_means(held[best])["mean"].unstack("window")[list(WINDOWS)].mean(),
               pooled_decay(held[best]).loc["c"])
        for name, held in (("full", full["ic"]), ("constant", constant["ic"]), ("gap", gap))
    })
    means, ts = (np.stack([found[k] for found in measured]) for k in (3, 4))
    figures["picks"] = against_picks(means, ts, figures["constant"]["tests"])
    return figures


def t_statistics(values: np.ndarray) -> np.ndarray:
    """window_tests' t for each column, with the rule of thumb's lags for its days."""
    return newey_west_t(values, [newey_west_lags(n) for n in np.isfinite(values).sum(axis=0)])


def results(held: dict[str, pd.DataFrame]) -> dict:
    """What tasks 3.3 to 3.6 find in one universe's daily ICs and portfolios."""
    tests = window_tests(held["ic"])
    costs = window_costs(held["gross"], held["traded"])
    luck = luck_t(held["ic"], **LUCK)
    windows = {}
    for name in WINDOWS:
        found, cost = tests.xs(name, level="window"), costs.xs(name, level="window")
        over = int((found["t"] > HURDLE).sum())
        windows[name] = {
            "over": over,
            "luck": float(((luck.loc[name] > HURDLE).sum(axis=1) >= over).mean()),
            "ic": float(found["mean"].median()),
            "breakeven": float(cost["breakeven"].median()),
        }
    decay = decay_regression(held["ic"])
    return {"tests": tests, "costs": costs, "windows": windows, "decay": decay,
            "pooled": pooled_decay(held["ic"])}


def stocks_a_day(universe: pd.DataFrame, fwd: pd.DataFrame, files: list[str],
                 in_index: pd.Series, spans: dict[str, np.ndarray]) -> pd.DataFrame:
    """Each window's average number of members in the index and with a forward return, in
    both universes, and the average stock's return a year, in the constant universe and
    among the other members, over the days with forward returns."""
    has = fwd.notna()
    traded = has.any(axis=1).to_numpy()
    rows = {}
    for name, span in spans.items():
        inside = span & traded
        own, others = fwd.loc[inside, files], fwd.loc[inside].drop(columns=files)
        rows[name] = {
            "index": in_index[inside].mean(),
            "full": has.loc[inside].sum(axis=1).mean(),
            "constant": has.loc[inside, files].sum(axis=1).mean(),
            "own return": YEAR * np.nanmean(own.to_numpy()),
            "other return": YEAR * np.nanmean(others.to_numpy()),
        }
    return pd.DataFrame(rows).T


def against_picks(means: np.ndarray, ts: np.ndarray, exact: pd.DataFrame) -> dict:
    """The constant universe among the random picks. means and ts hold each alpha's mean IC
    and t by window and pick, the constant universe as the first pick; exact holds its own
    tests, from ICs that rank its stocks alone."""
    names = list(WINDOWS)
    rows = []

    def add(window: str, what: str, values: np.ndarray, digits: int) -> None:
        own, others = values[0], values[1:]
        low, middle, high = np.quantile(
            others, [(1 - INTERVAL) / 2, 0.5, (1 + INTERVAL) / 2], method="inverted_cdf")
        rows.append({"window": window, "what": what, "own": own, "typical": middle, "low": low,
                     "high": high, "share": float((others >= own).mean()), "digits": digits})

    for w, name in enumerate(names):
        add(name, "over", (ts[:, :, w] > HURDLE).sum(axis=0), 0)
        add(name, "ic", np.nanmedian(means[:, :, w], axis=0), 4)
    add(names[-1], "change", np.nanmean(means[:, :, -1] - means[:, :, 0], axis=0), 4)
    own = exact["mean"].unstack("window")[names]
    apart = (pd.DataFrame(means[:, 0], index=own.index, columns=names) - own).abs()
    medians = np.abs(np.nanmedian(means[:, 0], axis=0) - own.median().to_numpy())
    return {"rows": rows, "median moves": float(medians.max()),
            "most": (int(apart.max(axis=1).idxmax()), float(apart.max(axis=None)))}


def long_date(day) -> str:
    day = pd.Timestamp(day)
    return f"{day.day} {day:%B %Y}"


def signed(value: float, digits: int = 4) -> str:
    """A number with its sign and a true minus sign."""
    return f"{value:+.{digits}f}".replace("-", "−")


def with_t(row: pd.Series) -> str:
    """An estimate and, in brackets, its t."""
    return f"{signed(row['estimate'])} ({signed(row['t'], 2)})"


def with_level(row: pd.Series) -> str:
    """A mean and, in brackets, its t."""
    return f"{signed(row['mean'])} (t {signed(row['t'], 2)})"


def finds(count: int, rising: int) -> str:
    """How many alphas a correction accepts, and how many of them rose."""
    if count == 0:
        return "none"
    return f"{count} alpha{'' if count == 1 else 's'}, {rising} of which rose,"


def minutes(seconds: float) -> str:
    return "a minute" if seconds < 90 else f"{round(seconds / 60)} minutes"


def in_words(items: list[str], joiner: str = "and") -> str:
    return items[0] if len(items) == 1 else f"{', '.join(items[:-1])} {joiner} {items[-1]}"


def alphas_text(alphas: list) -> str:
    return ("Alpha " if len(alphas) == 1 else "Alphas ") + in_words([str(a) for a in alphas])


def share_text(share: float, histories: int) -> str:
    """How often luck gives a count: a percentage, to two decimals below 1%, or 0 of the
    histories."""
    if share == 0:
        return f"0 of {histories:,}"
    return f"{share:.2%}" if share < 0.01 else f"{share:.1%}"


def write_report(figures: dict, seconds: float) -> str:
    """reports/survivorship.md."""
    names = list(WINDOWS)
    start, middle, end = names
    kinds = {"full": "Full", "constant": "Constant"}
    windows = {kind: figures[kind]["windows"] for kind in kinds}
    stocks, files, count = figures["stocks"], figures["files"], len(figures["alphas"])
    missing = 1 - stocks["full"] / stocks["index"]
    lines = [
        f"# Survivorship check, run on {long_date(date.today())}",
        "",
        "Phase 3, task 3.7: do the results of tasks 3.2 to 3.6 depend on which companies are"
        " measured? They rest on the full universe, each day's members of the index that have"
        " prices, and that changes: companies join and leave, and"
        f" {in_words([f'{missing[n]:.0%}' for n in names])} of the members have no prices in the"
        " three windows. If an alpha works better on some companies than on others, such a"
        " change can look like decay, or hide it.",
        "",
        f"The constant universe is the same {files} companies on all {figures['days']:,} study"
        " days, the ones in the index"
        " throughout (`data/processed/constant_universe.csv`, `reports/coverage.md`). This"
        f" report measures the {count} alphas on those companies alone and sets the results"
        " beside the full universe's. The alphas keep the values they were built with, and"
        " every rule of `reports/ic.md`, `reports/significance.md`, `reports/decay.md` and"
        " `reports/portfolios.md` stays the same: only the stocks that are measured change.",
        "",
        f"`scripts/check_survivorship.py` takes about {minutes(seconds)}. It saves the constant"
        " universe's daily ICs to `data/processed/ic_constant.parquet`, and its portfolios'"
        " daily gross returns and traded fractions to `portfolio_gross_constant.parquet` and"
        " `portfolio_traded_constant.parquet` in the same folder, with the study days as rows"
        " and the alphas as columns, for task 3.8.",
        "",
        "## Both universes",
        "",
        f"| Window | Universe | Stocks a day | Alphas with t > {HURDLE:g} |"
        " Luck gives as many in | Median IC | Median break-even cost |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for name in names:
        for kind, title in kinds.items():
            row = windows[kind][name]
            lines.append(f"| {name} | {title} | {stocks.loc[name, kind]:.0f} | {row['over']} |"
                         f" {share_text(row['luck'], LUCK['resamples'])} | {signed(row['ic'])} |"
                         f" {signed(row['breakeven'], 2)} bps |")
    apart = max(abs(windows["constant"][n]["ic"] - windows["full"][n]["ic"]) for n in names)
    counts_apart = max(abs(windows["constant"][n]["over"] - windows["full"][n]["over"])
                       for n in names)
    order = {kind: sorted(names, key=lambda n: windows[kind][n]["ic"]) for kind in kinds}
    cheapest = min(c for c in COSTS_BPS if c > 0)
    lines += [
        "",
        "Stocks a day is the average number of members with a forward return. Luck's column is"
        " how often a history without any true IC gives at least as many alphas above"
        f" {HURDLE:g} (`evaluate.luck_t`, `reports/significance.md`). Between the universes, the"
        f" median ICs differ by at most {apart:.4f} and the counts by at most {counts_apart}."
        + (f" Both put the windows in the same order, with the lowest median IC in"
           f" {order['full'][0]} and the highest in {order['full'][-1]}."
           if order["full"] == order["constant"] else
           " They put the windows in different orders by median IC.")
        + (f" In neither would the median alpha cover trading costs of {cheapest:g} bps in any"
           " window."
           if all(windows[k][n]["breakeven"] < cheapest for k in kinds for n in names) else ""),
        "",
        "## The change across the windows",
        "",
    ]
    gap, pooled = figures["gap"], {k: figures[k]["pooled"] for k in (*kinds, "gap")}
    changes = {"b": f"b, {middle} against {start}", "c": f"c, {end} against {start}",
               "c - b": f"c − b, {end} against {middle}"}
    lines += [
        "Decay is a change across the windows, so the question is whether the ICs changed by"
        " the same in both universes. Two separate t-statistics cannot answer it: a change"
        " with a t of −2.1 in one universe and −1.9 in the other falls on either side of a"
        " bar, and yet is much the same in both. But the two universes have the same days, and"
        " the constant one's companies are in both, so the median alpha's daily ICs in the two"
        f" correlate {gap['correlation']:.2f}. The gap, each day's IC on the constant universe"
        " less the same alpha's on the full one, leaves out most of what they share, and how"
        " the gap changes is how the two changes differ. The table gives the average alpha's"
        " changes (`evaluate.pooled_decay`), with t in brackets:",
        "",
        "| Change | Full universe | Constant universe | The gap |",
        "|---|---:|---:|---:|",
    ]
    for term in POOLED_TERMS:
        lines.append(f"| {changes[term]} | "
                     + " | ".join(with_t(pooled[k].loc[term]) for k in (*kinds, "gap")) + " |")
    c = pooled["gap"].loc["c"]
    reach = norm.isf((1 - INTERVAL) / 2) * c["se"]
    sharper = pooled["full"].loc["c", "se"] / c["se"]
    same = (pooled["gap"]["t"].abs() < MOVED).all()
    held = all(pooled[k].loc[t, "t"] > -MOVED for k in kinds for t in POOLED_TERMS)
    level = gap["level"]
    lines += [
        "",
        f"The gap's c has a standard error of {c['se']:.4f}, against"
        f" {pooled['full'].loc['c', 'se']:.4f} for the full universe's own c, so a difference"
        f" shows up {sharper:.1f} times as sharply. The change from {start} to {end} differs"
        f" between the universes by {signed(c['estimate'] - reach)} to"
        f" {signed(c['estimate'] + reach)}, a {INTERVAL:.0%} interval. "
        + ("None of the changes differs between them by more than noise, so nothing suggests"
           " that the average alpha's IC moved because of which companies are measured."
           if same else
           "Some of the changes differ between them by more than noise, so the average alpha's"
           " IC may have moved partly because of which companies are measured.")
        + (" In neither universe did it fall by more than noise." if held else "")
        + f" The gap itself averages {in_words([with_level(level.loc[n]) for n in names])} in"
        " the three windows.",
        "",
        "## The alphas that fell",
        "",
    ]
    terms = {k: figures[k]["decay"].xs("c", level="term") for k in (*kinds, "gap")}
    fell = {k: set(terms[k].index[terms[k]["t"] < -MOVED]) for k in kinds}
    rose = {k: int((terms[k]["t"] > MOVED).sum()) for k in kinds}
    accepted = {}
    for kind in kinds:
        passes = multiple_testing(terms[kind]["p"], RATE)
        accepted[kind] = finds(int(passes.sum()),
                               int((passes & (terms[kind]["estimate"] > 0)).sum()))
    both = sorted(fell["full"] & fell["constant"])
    lines += [
        "The constant universe's companies are the same in every window, so a fall that shows"
        " there too does not come from a change of companies, and one that shows in the full"
        " universe alone is suspect. Here an alpha fell if its c, the change in its IC from"
        f" {start} to {end}, has a t below −{MOVED:g}. These alphas fell in at least one"
        " universe, with t in brackets:",
        "",
        "| Alpha | c, full universe | c, constant universe | c, the gap | Fell in |",
        "|---|---:|---:|---:|---|",
    ]
    for alpha in sorted(fell["full"] | fell["constant"]):
        where = ("Both" if alpha in both else
                 "Full only" if alpha in fell["full"] else "Constant only")
        lines.append(f"| {alpha} | "
                     + " | ".join(with_t(terms[k].loc[alpha]) for k in (*kinds, "gap"))
                     + f" | {where} |")
    text = (f"Of the {len(fell['full'])} alphas that fell in the full universe, {len(both)} fell"
            " in the constant one too.")
    for kind, other in (("full", "constant"), ("constant", "full")):
        alone = sorted(fell[kind] - fell[other])
        if alone:
            differ = [a for a in alone if abs(terms["gap"].loc[a, "t"]) >= MOVED]
            text += f" {alphas_text(alone)} fell in the {kind} universe alone, "
            text += (f"but the gap's t is within ±{MOVED:g}, so the universes do not measurably"
                     f" differ on {'it' if len(alone) == 1 else 'them'}." if not differ else
                     f"and the gap's t is beyond ±{MOVED:g} for {alphas_text(differ)}, so there"
                     " the companies may be behind it.")
    chance = count * norm.sf(MOVED)
    best, by_universe = figures["best"]
    lines += [
        "",
        text + f" The other way, {rose['full']} alphas rose with a t above {MOVED:g} in the full"
        f" universe and {rose['constant']} in the constant one.",
        "",
        "**A fall in both universes is still no proof of decay.** The universes have the same"
        f" days, and so the same luck. Of {count} alphas whose ICs never changed, about"
        f" {chance:.0f} would have a t below −{MOVED:g} all the same, and often in both. Benjamini"
        f" and Hochberg's method, which keeps the expected share of false finds at {RATE:.0%},"
        f" accepts c for {accepted['full']} in the full universe and for"
        f" {accepted['constant']} in the constant one.",
        "",
        f"The same goes for the {len(best)} alphas with t > {MOVED:g} in {start} on the full"
        " universe. Their average IC in each window, and its change c:",
        "",
        f"| Universe | {start} | {middle} | {end} | c |",
        "|---|---:|---:|---:|---:|",
    ]
    for kind, title in kinds.items():
        average, change = by_universe[kind]
        lines.append(f"| {title} | " + " | ".join(signed(average[n]) for n in names)
                     + f" | {with_t(change)} |")
    lines += [
        "",
        ("Their change is about the same in both universes, so it does not come from a change"
         " of companies." if abs(by_universe["gap"][1]["t"]) < MOVED else
         "Their change differs between the universes, so part of it may come from a change of"
         " companies.")
        + f" But picking alphas for their {start} results also picks their luck there"
        " (`reports/decay.md`), and both universes share that luck.",
        "",
        "## Fewer stocks, or other companies?",
        "",
    ]
    picked = figures["picks"]
    alpha, most = picked["most"]
    low, high = min(stocks["full"]), max(stocks["full"])
    lines += [
        f"With {files} stocks a day's IC is noisier than with {low:.0f} to {high:.0f}, so fewer"
        f" alphas clear t > {HURDLE:g}, whichever companies are measured. To separate what the"
        " constant universe's companies do from what its size does, `universe.random_picks`"
        f" draws {PICKS['picks']} random picks of {files} members: each puts all the companies"
        f" in a random order, and holds the first {files} of each day's members in it."
        " `evaluate.picks_ic` measures the alphas on all the picks at once, ranking each day's"
        " stocks a single time, over all the members, rather than again in each pick. The"
        " constant universe is measured in that way here too, which moves its median ICs by at"
        f" most {picked['median moves']:.4f} from the first table's, and no alpha's mean IC by"
        f" more than {most:.4f} (Alpha {alpha}).",
        "",
        "| Window | Measure | Constant universe | Typical pick |"
        f" {INTERVAL:.0%} of the picks | Picks at or above the constant universe |",
        "|---|---|---:|---:|---:|---:|",
    ]
    titles = {"over": f"Alphas with t > {HURDLE:g}", "ic": "Median IC",
              "change": f"Average IC, change from {start}"}

    def show(value: float, digits: int) -> str:
        return signed(value, digits) if digits else f"{value:.0f}"

    for row in picked["rows"]:
        own, typical, bottom, top = (show(row[k], row["digits"])
                                     for k in ("own", "typical", "low", "high"))
        lines.append(f"| {row['window']} | {titles[row['what']]} | {own} | {typical} |"
                     f" {bottom} to {top} | {row['share']:.1%} |")
    by_measure = {k: [r for r in picked["rows"] if r["what"] == k] for k in titles}
    outside = [r for r in picked["rows"] if not r["low"] <= r["own"] <= r["high"]]
    typical = in_words([f"{r['typical']:.0f}" for r in by_measure["over"]])
    text = ("The typical pick's numbers are medians across the picks, each taken on its own. It"
            f" has {typical} alphas with t > {HURDLE:g} in the three windows, against"
            f" {in_words([str(windows['full'][n]['over']) for n in names])} on the full universe.")
    if not any(r in outside for r in by_measure["over"]):
        text += (" The constant universe's counts all lie within the picks' ranges, so its size"
                 " is enough to explain where they differ from the full universe's.")
    if by_measure["change"][0] not in outside:
        text += (f" Its change in the average IC from {start} to {end} is ordinary among the"
                 " picks too.")
    for row in outside:
        what = {"over": f"count of alphas with t > {HURDLE:g} in {row['window']}",
                "ic": f"median IC in {row['window']}",
                "change": f"change in the average IC from {start} to {end}"}[row["what"]]
        text += f" Its {what} is {'above' if row['own'] > row['high'] else 'below'} their range."
    if any(r["what"] == "ic" and r["own"] > r["high"] for r in outside):
        text += (" Hindsight can do that (see Limits), or the alphas may work better on the kind"
                 " of company that lasts.")
    lines += [
        "",
        text,
        "",
        "## Each alpha on the constant universe",
        "",
        "Mean ICs, in bold where t is beyond"
        f" ±{HURDLE:g}; break-even costs in bps; and c, with its t in brackets. The full"
        " universe's are in `reports/ic.md`, `reports/portfolios.md` and `reports/decay.md`.",
        "",
        "| Alpha | " + " | ".join(f"IC, {n}" for n in names) + " | "
        + " | ".join(f"Break-even, {n}" for n in names) + " | c |",
        "|---|" + "---:|" * (2 * len(names) + 1),
    ]
    tests, costs = figures["constant"]["tests"], figures["constant"]["costs"]
    for alpha in figures["alphas"]:
        cells = []
        for name in names:
            shown = signed(tests.loc[(alpha, name), "mean"])
            cells.append(f"**{shown}**" if abs(tests.loc[(alpha, name), "t"]) > HURDLE else shown)
        cells += [signed(costs.loc[(alpha, name), "breakeven"], 2) for name in names]
        lines.append(f"| {alpha} | " + " | ".join(cells)
                     + f" | {with_t(terms['constant'].loc[alpha])} |")
    own, others = stocks["own return"], stocks["other return"]
    lines += [
        "",
        "## Limits",
        "",
        "1. **Hindsight.** Nobody could have picked these companies in 2010: only now is it"
        " known which ones stayed in the index. Companies that last have mostly done well:"
        f" their forward returns average {in_words([f'{own[n]:.1%}' for n in names])} a year in"
        f" the three windows (a day's average times {YEAR}), against"
        f" {in_words([f'{others[n]:.1%}' for n in names])} for the other members with prices. An"
        " alpha that buys stocks after a fall can look better on them, since the falls that"
        " ended in removal from the index are left out. So the constant universe is a second"
        " opinion, not a better measure, and nobody could have earned what its portfolios show.",
        "2. **Companies without prices are in neither universe.** They are"
        f" {in_words([f'{missing[n]:.0%}' for n in names])} of the index's members in the three"
        " windows. January's download will bring most of the last window's, but most of the"
        " first's are companies that were bought, merged or taken private, for which Tiingo has"
        " no prices (`reports/coverage.md`).",
        "3. **The same alphas.** An alpha's value was computed with all of its day's members, so"
        " a rank inside its formula is a rank among them, not among the constant universe's"
        " companies. That keeps the signal the same in both universes, and only the stocks it"
        " is measured on differ.",
    ]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    sys.exit(main())
