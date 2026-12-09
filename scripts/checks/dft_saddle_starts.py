"""
Stage call totals and paired saddle comparisons (review, 2026-12).

Reads ``data/benchmark/dft_saddle_seeds.csv`` (one row per engine-seeded DFT
saddle search) and tabulates:

1. Per-engine and overall stage call sums, saddle share, and median seed force
   and RMSD (``data/benchmark/dft_saddle_stages.csv``).
2. Paired saddle-call counts against xTB on shared ``(system, reaction_id)``
   starts (``data/benchmark/dft_saddle_paired.csv``).
3. The cost of a whole DFT refinement from one start, UMA's against
   xTB's, on the reactions both started
   (``data/benchmark/dft_saddle_single_start.csv``). UMA's start ran first
   on each of them and paid the endpoint relaxations, frequencies and end
   check; xTB's start reached the same saddle, so its whole cost is UMA's
   with xTB's Sella calls in place of UMA's.

Also prints the median and range of ``calls_total`` summed per reaction.

    .venv/bin/python scripts/checks/dft_saddle_starts.py
"""

import csv
import statistics
import sys
from pathlib import Path
from typing import Any

DATA = Path("data")
SEEDS_PATH = DATA / "benchmark" / "dft_saddle_seeds.csv"
STAGES_OUT = DATA / "benchmark" / "dft_saddle_stages.csv"
PAIRED_OUT = DATA / "benchmark" / "dft_saddle_paired.csv"
SINGLE_OUT = DATA / "benchmark" / "dft_saddle_single_start.csv"
ENGINES = ("xtb", "uma", "mace", "aimnet", "ani1xnr")
XTB_ENGINE = "xtb"
ALL_ENGINES_LABEL = "all"
CALL_COLUMNS = (
    "calls_endpoints",
    "calls_saddle",
    "calls_frequency",
    "calls_confirm",
    "calls_total",
)
SHARE_DECIMALS = 3
FMAX_DECIMALS = 2
RMSD_DECIMALS = 3
PAIRED_MEDIAN_DECIMALS = 1


def load_seed_rows(path: Path) -> list[dict[str, str]]:
    """
    Load seed rows from ``dft_saddle_seeds.csv``.

    :param path: Input CSV path.
    :type path: Path
    :return: List of CSV row dicts.
    :rtype: list[dict[str, str]]
    """
    with path.open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def int_cell(row: dict[str, str], column: str) -> int:
    """
    Parse an integer call-count cell, treating empty cells as zero.

    :param row: CSV row dict.
    :type row: dict[str, str]
    :param column: Column name.
    :type column: str
    :return: Parsed integer or ``0`` when empty.
    :rtype: int
    """
    text = row.get(column, "").strip()
    return int(text) if text else 0


def median_cell(
    rows: list[dict[str, str]], column: str, decimals: int
) -> float | None:
    """
    Rounded median of non-empty float cells in ``column``.

    :param rows: Seed rows to aggregate.
    :type rows: list[dict[str, str]]
    :param column: Numeric column name.
    :type column: str
    :param decimals: Decimal places for rounding.
    :type decimals: int
    :return: Rounded median or ``None`` when no cells are present.
    :rtype: float | None
    """
    values = [
        float(text)
        for row in rows
        if (text := row.get(column, "").strip()) != ""
    ]
    if not values:
        return None
    return round(statistics.median(values), decimals) + 0.0


def median_calls(values: list[int]) -> float | int | None:
    """
    Rounded median of integer call counts, or ``None`` when empty.

    :param values: Integer call counts.
    :type values: list[int]
    :return: Median rounded to ``PAIRED_MEDIAN_DECIMALS``, or ``None``.
    :rtype: float | int | None
    """
    if not values:
        return None
    return round(statistics.median(values), PAIRED_MEDIAN_DECIMALS)


def stage_summary_row(label: str, rows: list[dict[str, str]]) -> dict[str, Any]:
    """
    Summarize stage calls and seed medians for one engine or all engines.

    :param label: Engine name or ``"all"``.
    :type label: str
    :param rows: Matching seed rows.
    :type rows: list[dict[str, str]]
    :return: Stage summary row dict.
    :rtype: dict[str, Any]
    """
    totals = {
        column: sum(int_cell(row, column) for row in rows)
        for column in CALL_COLUMNS
    }
    total_calls = totals["calls_total"]
    share = (
        round(totals["calls_saddle"] / total_calls, SHARE_DECIMALS) + 0.0
        if total_calls
        else None
    )
    fmax_med = median_cell(rows, "seed_dft_fmax_ev_a", FMAX_DECIMALS)
    rmsd_med = median_cell(rows, "rmsd_from_seed_ang", RMSD_DECIMALS)
    return {
        "seed_engine": label,
        "starts": len(rows),
        **totals,
        "saddle_share": share,
        "median_seed_dft_fmax_ev_a": fmax_med,
        "median_rmsd_from_seed_ang": rmsd_med,
    }


def build_stage_rows(seeds: list[dict[str, str]]) -> list[dict[str, Any]]:
    """
    Build stage summary rows for each engine in order plus ``"all"``.

    :param seeds: All seed rows.
    :type seeds: list[dict[str, str]]
    :return: List of stage summary row dicts.
    :rtype: list[dict[str, Any]]
    """
    rows = [
        stage_summary_row(
            engine, [row for row in seeds if row["seed_engine"] == engine]
        )
        for engine in ENGINES
    ]
    rows.append(stage_summary_row(ALL_ENGINES_LABEL, seeds))
    return rows


def group_by_reaction(
    seeds: list[dict[str, str]],
) -> dict[tuple[str, str], dict[str, dict[str, str]]]:
    """
    Group seed rows by ``(system, reaction_id)`` and ``seed_engine``.

    :param seeds: All seed rows.
    :type seeds: list[dict[str, str]]
    :return: Nested mapping ``{(system, reaction_id): {engine: row}}``.
    :rtype: dict[tuple[str, str], dict[str, dict[str, str]]]
    """
    grouped: dict[tuple[str, str], dict[str, dict[str, str]]] = {}
    for row in seeds:
        key = (row["system"], row["reaction_id"])
        grouped.setdefault(key, {})[row["seed_engine"]] = row
    return grouped


def paired_engine_row(
    engine: str,
    by_reaction: dict[tuple[str, str], dict[str, dict[str, str]]],
) -> dict[str, Any]:
    """
    Compare saddle calls against xTB on shared ``(system, reaction_id)`` pairs.

    :param engine: Non-xTB engine name.
    :type engine: str
    :param by_reaction: Rows grouped by reaction and engine.
    :type by_reaction: dict[tuple[str, str], dict[str, dict[str, str]]]
    :return: Paired comparison row dict.
    :rtype: dict[str, Any]
    """
    pairs = [
        (
            int_cell(engines[engine], "calls_saddle"),
            int_cell(engines[XTB_ENGINE], "calls_saddle"),
        )
        for engines in by_reaction.values()
        if engine in engines and XTB_ENGINE in engines
    ]
    engine_calls = [eng_val for eng_val, _ in pairs]
    xtb_calls = [xtb_val for _, xtb_val in pairs]
    return {
        "engine": engine,
        "n_reactions": len(pairs),
        "calls_saddle_engine": sum(engine_calls),
        "median_calls_saddle_engine": median_calls(engine_calls),
        "calls_saddle_xtb": sum(xtb_calls),
        "median_calls_saddle_xtb": median_calls(xtb_calls),
        "fewer": sum(eng_val < xtb_val for eng_val, xtb_val in pairs),
        "same": sum(eng_val == xtb_val for eng_val, xtb_val in pairs),
        "more": sum(eng_val > xtb_val for eng_val, xtb_val in pairs),
    }


def build_paired_rows(
    by_reaction: dict[tuple[str, str], dict[str, dict[str, str]]],
) -> list[dict[str, Any]]:
    """
    Build paired comparison rows for every engine except xTB.

    :param by_reaction: Rows grouped by reaction and engine.
    :type by_reaction: dict[tuple[str, str], dict[str, dict[str, str]]]
    :return: List of paired comparison row dicts.
    :rtype: list[dict[str, Any]]
    """
    return [
        paired_engine_row(engine, by_reaction)
        for engine in ENGINES
        if engine != XTB_ENGINE
    ]


def reaction_total_stats(
    by_reaction: dict[tuple[str, str], dict[str, dict[str, str]]],
) -> tuple[int, float, int, int]:
    """
    Count, median, minimum, and maximum of ``calls_total`` summed per reaction.

    :param by_reaction: Rows grouped by reaction and engine.
    :type by_reaction: dict[tuple[str, str], dict[str, dict[str, str]]]
    :return: ``(n_reactions, median_total, min_total, max_total)``.
    :rtype: tuple[int, float, int, int]
    """
    totals = [
        sum(int_cell(row, "calls_total") for row in engines.values())
        for engines in by_reaction.values()
    ]
    return (
        len(totals),
        statistics.median(totals),
        min(totals),
        max(totals),
    )


def single_start_row(
    by_reaction: dict[tuple[str, str], dict[str, dict[str, str]]],
) -> dict[str, Any]:
    """
    Whole DFT refinement cost from a UMA start and from an xTB start.

    :param by_reaction: Mapping ``{(system, reaction_id): {engine: row}}``.
    :type by_reaction: dict[tuple[str, str], dict[str, dict[str, str]]]
    :return: Reactions, calls from each start and the share saved by UMA.
    :rtype: dict[str, Any]
    """
    shared = [
        starts
        for starts in by_reaction.values()
        if "uma" in starts and XTB_ENGINE in starts
    ]
    assert all(s["uma"]["status"] == "confirmed" for s in shared)
    uma = sum(int_cell(s["uma"], "calls_total") for s in shared)
    swap = sum(
        int_cell(s[XTB_ENGINE], "calls_saddle")
        - int_cell(s["uma"], "calls_saddle")
        for s in shared
    )
    return {
        "n_reactions": len(shared),
        "calls_from_uma": uma,
        "calls_from_xtb": uma + swap,
        "saved_share": round(swap / (uma + swap), SHARE_DECIMALS),
    }


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    """
    Write rows to a CSV file, creating parent directories if needed.

    :param path: Output CSV path.
    :type path: Path
    :param rows: Non-empty list of row dicts with shared keys.
    :type rows: list[dict[str, Any]]
    :return: ``None``.
    :rtype: None
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def format_optional(value: float | None, decimals: int) -> str:
    """
    Format an optional float to fixed decimals, or ``"-"`` when ``None``.

    :param value: Optional float value.
    :type value: float | None
    :param decimals: Number of decimal places.
    :type decimals: int
    :return: Formatted string.
    :rtype: str
    """
    return f"{value:.{decimals}f}" if value is not None else "-"


def print_stage_row(row: dict[str, Any]) -> None:
    """
    Print one stage summary row tab-separated.

    :param row: Stage summary row dict.
    :type row: dict[str, Any]
    :return: ``None``.
    :rtype: None
    """
    print(
        row["seed_engine"],
        row["starts"],
        *(row[column] for column in CALL_COLUMNS),
        format_optional(row["saddle_share"], SHARE_DECIMALS),
        format_optional(row["median_seed_dft_fmax_ev_a"], FMAX_DECIMALS),
        format_optional(row["median_rmsd_from_seed_ang"], RMSD_DECIMALS),
        sep="\t",
    )


def print_paired_row(row: dict[str, Any]) -> None:
    """
    Print one paired xTB comparison row tab-separated.

    :param row: Paired comparison row dict.
    :type row: dict[str, Any]
    :return: ``None``.
    :rtype: None
    """
    eng_summary = (
        f"{row['calls_saddle_engine']} ({row['median_calls_saddle_engine']})"
    )
    xtb_summary = (
        f"{row['calls_saddle_xtb']} ({row['median_calls_saddle_xtb']})"
    )
    counts = f"{row['fewer']}/{row['same']}/{row['more']}"
    print(
        f"paired {row['engine']}",
        row["n_reactions"],
        eng_summary,
        xtb_summary,
        counts,
        sep="\t",
    )


def print_summary(
    stages: list[dict[str, Any]],
    paired: list[dict[str, Any]],
    reaction_stats: tuple[int, float, int, int],
) -> None:
    """
    Print stage rows, paired rows, and per-reaction total call statistics.

    :param stages: Stage summary rows.
    :type stages: list[dict[str, Any]]
    :param paired: Paired comparison rows.
    :type paired: list[dict[str, Any]]
    :param reaction_stats: Per-reaction ``(count, median, min, max)``.
    :type reaction_stats: tuple[int, float, int, int]
    :return: ``None``.
    :rtype: None
    """
    for row in stages:
        print_stage_row(row)
    for row in paired:
        print_paired_row(row)
    count, median_total, min_total, max_total = reaction_stats
    print(
        f"per_reaction ({count}): median {median_total:g}, "
        f"range {min_total} to {max_total}"
    )


def main() -> int:
    """
    Aggregate DFT saddle starts, write CSV tables, and print summary stats.

    :return: Exit status code.
    :rtype: int
    """
    seeds = load_seed_rows(SEEDS_PATH)
    stages = build_stage_rows(seeds)
    by_reaction = group_by_reaction(seeds)
    paired = build_paired_rows(by_reaction)
    write_csv(STAGES_OUT, stages)
    write_csv(PAIRED_OUT, paired)
    single = single_start_row(by_reaction)
    write_csv(SINGLE_OUT, [single])
    print_summary(stages, paired, reaction_total_stats(by_reaction))
    print(*(f"{key} {value}" for key, value in single.items()), sep=", ")
    return 0


if __name__ == "__main__":
    sys.exit(main())
