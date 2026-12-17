r"""Phase 1, task 1.6: the coverage chart, the missing names and the constant universe.

Run from the project root, once scripts/build_prices.py has saved the tables:
    Windows:  .venv\Scripts\python scripts\build_universe.py
    macOS:    .venv/bin/python scripts/build_universe.py

Sends no requests. It decides each master row's source as build_prices.py does and checks
that the saved member table was built from the same sources. Then it counts each row's
member-days, one company's trading days in the index, by year and by test window, and
saves:
    reports/coverage.png                   each year's share of member-days with prices
    reports/missing_names.csv              the rows without prices: why, and their days
    data/processed/constant_universe.csv   the files in the index on every trading day
It prints the figures that reports/coverage.md quotes.
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from alpha101.clean import MEMBER, PRICED_KINDS, member_table, table_path
from alpha101.config import PROJECT_ROOT, STUDY_END, STUDY_START, WINDOWS, ensure_data_dirs
from alpha101.data import (
    MEMBERSHIP_PARQUET,
    price_sources,
    read_ticker_master,
    read_tiingo_prices,
    read_tiingo_tickers,
    read_vendor_labels,
)
from alpha101.download import read_ledger, to_ask
from alpha101.universe import (
    CONSTANT_UNIVERSE_CSV,
    COVERAGE_PARTS,
    COVERAGE_PNG,
    MISSING_NAMES_CSV,
    constant_files,
    constant_holders,
    constant_universe,
    coverage,
    member_days,
    members_a_day,
    missing_names,
    names_with_prices,
    row_status,
    window_of,
)

# The chart's colours are the first three slots of a categorical palette checked for
# colour blindness, in its fixed order; text takes the inks, never a series colour.
COLORS = {"prices": "#257de0", "waiting": "#f47230", "none": "#00b894"}
INK, SECONDARY, GRID, AXIS, SURFACE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#ffffff"
PX = 1 / 96  # one screen pixel, in inches
NEAR = 60  # a near miss is out of the index on at most this many trading days


def relative(path) -> str:
    return path.relative_to(PROJECT_ROOT).as_posix()


def dash(window: str) -> str:
    return window.replace("-", "\N{EN DASH}")


def plot_coverage(
    yearly: pd.DataFrame,
    windowed: pd.DataFrame,
    window_years: dict[str, list[int]],
    saved_by: pd.Timestamp | None,
    path,
) -> None:
    """Stacked columns, one per year: the shares of its member-days in each part, prices
    at the base; under the years, each test window's share with prices. window_years
    gives the years of each window, and saved_by the day the last price file was saved."""
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.patches import FancyBboxPatch, Patch, Rectangle
    from matplotlib.transforms import blended_transform_factory

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Segoe UI", "Helvetica Neue", "Arial", "DejaVu Sans"],
        }
    )
    width, height = 9.6, 5.75  # inches
    margin, axis_left, right, top, plot_height = 0.25, 0.75, 0.30, 1.30, 3.2
    fig = plt.figure(figsize=(width, height), facecolor=SURFACE)
    plot_width = width - axis_left - right
    ax = fig.add_axes(
        [axis_left / width, (height - top - plot_height) / height, plot_width / width,
         plot_height / height]
    )
    years = list(yearly.index)
    x = np.arange(len(years))
    ax.set_xlim(-0.5, len(years) - 0.5)
    ax.set_ylim(0, 100)

    # Bars 24 px wide, a 2 px gap of the surface between segments, and a top rounded to
    # 4 px and square at the base.
    slot = plot_width / len(years)  # inches per year
    bar = 24 * PX / slot
    per_px = 100 / (plot_height / PX)  # percentage points per pixel
    radius = 4 * PX / slot
    for xi, year in zip(x, years):
        shape = FancyBboxPatch(
            (xi - bar / 2, -10), bar, 110, boxstyle=f"round,pad=0,rounding_size={radius}",
            mutation_aspect=4 * per_px / radius, transform=ax.transData,
        )
        heights = [100 * yearly.at[year, f"share_{part}"] for part in COVERAGE_PARTS]
        bottom = 0.0
        for part, h in zip(COVERAGE_PARTS, heights):
            segment = Rectangle((xi - bar / 2, bottom), bar, h, facecolor=COLORS[part], linewidth=0)
            ax.add_patch(segment)
            segment.set_clip_path(shape)
            bottom += h
        edges = np.cumsum([h for h in heights if h > 0])[:-1]
        for edge in edges:
            ax.plot([xi - bar / 2, xi + bar / 2], [edge, edge], color=SURFACE,
                    linewidth=2 * PX * 72, solid_capstyle="butt")

    ax.set_yticks([0, 25, 50, 75, 100], labels=["0%", "25%", "50%", "75%", "100%"])
    ax.set_xticks(x, labels=[str(year) for year in years])
    ax.grid(axis="y", color=GRID, linewidth=0.75)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.spines["bottom"].set_linewidth(0.75)
    ax.tick_params(length=0, colors=SECONDARY, labelsize=9, pad=6)

    # Under the years, each window: a hairline across its bars and its share with prices.
    under = blended_transform_factory(ax.transData, ax.transAxes)
    points = plot_height * 72
    for window in windowed.index:
        inside = [years.index(year) for year in window_years[window]]
        start, end = inside[0] - bar / 2, inside[-1] + bar / 2
        ax.plot([start, end], [-26 / points] * 2, color=AXIS, linewidth=0.75,
                transform=under, clip_on=False)
        middle = (inside[0] + inside[-1]) / 2
        ax.annotate(dash(window), xy=(middle, 0), xycoords=under, xytext=(0, -32),
                    textcoords="offset points", ha="center", va="top", fontsize=9,
                    fontweight="semibold", color=INK, annotation_clip=False)
        share = windowed.at[window, "share_prices"]
        ax.annotate(f"{share:.1%} with prices", xy=(middle, 0), xycoords=under,
                    xytext=(0, -45), textcoords="offset points", ha="center", va="top",
                    fontsize=9, color=SECONDARY, annotation_clip=False)

    left = margin / width
    end = pd.Timestamp(STUDY_END)
    fig.text(left, 1 - 0.42 / height,
             f"Share of S&P 500 member-days with prices, {years[0]} to {years[-1]}",
             fontsize=13, fontweight="semibold", color=INK)
    fig.text(left, 1 - 0.70 / height,
             "A member-day is one company on one trading day in the index. Each bar splits"
             f" one year's member-days three ways; {end.year} runs to {end.day} {end:%B}.",
             fontsize=9.5, color=SECONDARY)
    handles = [Patch(facecolor=COLORS[part], label=label) for part, label in COVERAGE_PARTS.items()]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(left, 1 - 0.88 / height),
               ncol=3, frameon=False, fontsize=9.5, labelcolor=SECONDARY, handlelength=1.0,
               handleheight=1.0, handletextpad=0.5, columnspacing=1.8, borderpad=0,
               borderaxespad=0)
    when = f" saved by {saved_by.day} {saved_by:%B %Y}" if saved_by is not None else ""
    fig.text(left, 0.16 / height,
             "Members: fja05680's S&P 500 file, as corrected by the master list."
             f" Prices: Tiingo's files{when}.",
             fontsize=8, color=SECONDARY)
    fig.savefig(path, dpi=200, facecolor=SURFACE)
    plt.close(fig)


def main() -> int:
    master = read_ticker_master()
    try:
        listed = read_tiingo_tickers()
    except FileNotFoundError:
        print("Tiingo's list is not saved yet: run scripts/check_coverage.py first.")
        return 1
    sources = price_sources(master, listed, read_vendor_labels())
    try:
        close = pd.read_parquet(table_path("close"))
        member = pd.read_parquet(table_path(MEMBER))
    except FileNotFoundError:
        print("The price tables are not saved yet: run scripts/build_prices.py first.")
        return 1
    files = list(close.columns)
    if not member.equals(member_table(sources, close.index, files)):
        print("The saved tables were built from other sources: run scripts/build_prices.py again.")
        return 1

    # Which labels' prices may still come: those still to ask for, and the saved files of
    # check rows, which wait for their check.
    asks = sources[sources["kind"].isin((*PRICED_KINDS, "check")) & (sources["vendor"] != "")]
    saved, unsaved, empty = set(files), [], []
    for label in sorted(set(asks["vendor"]) - set(files)):
        frame = read_tiingo_prices(label)
        if frame is None:
            unsaved.append(label)
        elif frame.empty:
            empty.append(label)
        else:
            saved.add(label)
    stale = sorted((saved - set(files)) & set(asks.loc[asks["kind"].isin(PRICED_KINDS), "vendor"]))
    if stale:
        print(f"Saved files the tables lack: {', '.join(stale)}. Run scripts/build_prices.py again.")
        return 1
    ledger = read_ledger()
    to_come = to_ask(unsaved, ledger)
    fetched = ledger.loc[(ledger["request"] == "prices") & (ledger["status"] == 200), "time"]
    saved_by = fetched.max() if len(fetched) else None
    checking = set(asks.loc[asks["kind"] == "check", "vendor"]) & saved
    status = row_status(sources, files, set(to_come) | checking)
    answered = sorted(set(unsaved) - set(to_come))

    print(f"The master list's {len(sources)} rows that need prices:")
    for part, label in COVERAGE_PARTS.items():
        rows = sources[status == part]
        print(f"  {len(rows):4d}  {label}: {rows['vendor'].replace('', np.nan).nunique()} labels")
    print(f"        labels to download: {len(to_come)}; Tiingo answered with no prices: "
          f"{', '.join(answered) or 'none'}; saved with no rows: {', '.join(empty) or 'none'}")

    first, last = pd.Timestamp(STUDY_START), pd.Timestamp(STUDY_END)
    days = close.index[(close.index >= first) & (close.index <= last)]
    in_window = window_of(days, WINDOWS)
    by_year = member_days(sources, status, close, pd.Series(days.year, index=days))
    by_window = member_days(sources, status, close, in_window)
    window_years = {w: sorted(set(in_window.index[in_window == w].year)) for w in WINDOWS}
    daily = members_a_day(sources, days)
    raw = pd.read_parquet(MEMBERSHIP_PARQUET).reindex(days).sum(axis=1)
    print("\nMembers a day, as the master list corrects them, and in the source file alone:")
    for window in WINDOWS:
        inside = in_window.index[in_window == window]
        print(f"  {window}: {daily[inside].min()} to {daily[inside].max()};"
              f" the source file {int(raw[inside].min())} to {int(raw[inside].max())}")
    yearly, windowed = coverage(by_year), coverage(by_window)
    names = names_with_prices(by_year, sources)
    window_names = names_with_prices(by_window, sources)

    print(f"\nMember-days from {days[0]:%d %b %Y} to {days[-1]:%d %b %Y}, by part (%),"
          " and the companies with prices on at least one of their days:")
    head = f"  {'':8s} {'days':>9s} {'prices':>7s} {'waiting':>8s} {'none':>6s}   {'companies':>13s}"
    print(head)

    def line(name, row, counted):
        print(f"  {name:8s} {int(row['member_days']):9,d} {100 * row['share_prices']:7.1f}"
              f" {100 * row['share_waiting']:8.1f} {100 * row['share_none']:6.1f}"
              f"   {counted['with_prices']:5d} of {counted['names']:5d}"
              f" {100 * counted['with_prices'] / counted['names']:5.1f}")

    for year in yearly.index:
        line(str(year), yearly.loc[year], names.loc[year])
    for window in windowed.index:
        line(window, windowed.loc[window], window_names.loc[window])
    empty_days = by_year[(by_year["part"] == "none")
                         & by_year["row"].map(status).eq("prices")]["days"].sum()
    print(f"  member-days of files in the tables with no close that day: {int(empty_days)}")

    ensure_data_dirs()
    COVERAGE_PNG.parent.mkdir(parents=True, exist_ok=True)
    missing = missing_names(sources, status, by_window, saved)
    missing.to_csv(MISSING_NAMES_CSV, index=False, date_format="%Y-%m-%d", lineterminator="\n")
    columns = [f"days_{window}" for window in windowed.index]
    print(f"\nRows without prices, saved to {relative(MISSING_NAMES_CSV)}: rows, member-days by window")
    summary = missing.groupby(["status", "reason"], sort=False)[columns].agg(["size", "sum"])
    for (part, reason), row in summary.iterrows():
        days_by_window = "  ".join(f"{int(row[(c, 'sum')]):7,d}" for c in columns)
        print(f"  {int(row[(columns[0], 'size')]):4d}  {days_by_window}  {part}: {reason}")
    gone = missing[missing["status"] == "none"]
    early = gone[gone[columns[0]] > 0]
    whole = early[early[columns[0]] == len(in_window.index[in_window == windowed.index[0]])]
    print(f"  Of the {len(gone)} rows with no prices from Tiingo, {len(early)} have member-days in"
          f" {windowed.index[0]}, and {len(whole)} were in the index on all of its days:"
          f" {' '.join(whole['ticker'])}")
    print(f"  The others: {' '.join(gone.loc[gone[columns[0]] == 0, 'ticker']) or 'none'}")

    constant = constant_files(member, days[0], days[-1])
    table = constant_universe(constant, sources, close, days[0], days[-1])
    table.to_csv(CONSTANT_UNIVERSE_CSV, index=False, lineterminator="\n")
    changed = table[table["tickers"].str.contains(" ")]
    print(f"\nThe constant universe, saved to {relative(CONSTANT_UNIVERSE_CSV)}:"
          f" {len(constant)} files in the index on all {len(days):,} trading days")
    print(f"  {len(changed)} changed ticker: "
          + "; ".join(f"{r.file} ({r.tickers})" for r in changed.itertuples()))
    gaps = table[table["empty_days"] > 0]
    print(f"  {int(table['empty_days'].sum())} days without a close in {len(gaps)} files;"
          f" most: {', '.join(f'{r.file} {r.empty_days}' for r in gaps.nlargest(5, 'empty_days').itertuples())}")
    out = (~member.loc[days[0]:days[-1]]).sum()
    near = out[(out > 0) & (out <= NEAR)].sort_values()
    print(f"  Near misses, out of the index on {NEAR} trading days or fewer:")
    for file, count in near.items():
        absent = member.loc[days[0]:days[-1], file]
        absent = absent[~absent].index
        print(f"    {file:6s} {count:3d} days out, {absent[0]:%d %b %Y} to {absent[-1]:%d %b %Y}")

    holders = constant_holders(sources, status, days)
    one_file = holders["files"].isin(constant) & (holders["unpriced_days"] == 0)
    print(f"  Check by the master list's company names: {len(holders)} companies in the index on"
          f" every day, {int(one_file.sum())} of them one constant file with prices throughout")
    for row in holders[~one_file].itertuples():
        print(f"    {row.company}: tickers {row.tickers}; files {row.files or 'none'};"
              f" {row.unpriced_days:,d} member-days without prices")
    unclaimed = sorted(set(constant) - set(holders.loc[one_file, "files"]))
    print(f"    constant files no such company matches: {', '.join(unclaimed) or 'none'}")

    plot_coverage(yearly, windowed, window_years, saved_by, COVERAGE_PNG)
    print(f"\nSaved the chart to {relative(COVERAGE_PNG)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
