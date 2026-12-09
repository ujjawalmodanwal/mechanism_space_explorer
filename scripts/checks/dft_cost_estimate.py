"""
Estimated DFT wall time for the study's full refinement (review, 2026-12).

Sums ``force_calls`` over the latest row per ``reaction_id`` in
``results/refine/<system>/<engine>/reactions.jsonl`` and multiplies by the
4-process ORCA ``EnGrad`` wall time from ``data/benchmarks/orca_benchmark.csv``
to estimate how many days DFT refinement would take. Writes
``data/benchmark/dft_cost_estimate.csv`` and prints per-engine day totals for
the three small systems and for ``cpd_ma``.

    .venv/bin/python scripts/checks/dft_cost_estimate.py
"""

import csv
import json
import sys
from pathlib import Path
from typing import Any

DATA = Path("data")
RESULTS = Path("results")
ORCA_BENCHMARK = DATA / "benchmarks" / "orca_benchmark.csv"
OUT = DATA / "benchmark" / "dft_cost_estimate.csv"
SMALL_SYSTEMS = ("hcooh", "hcooh_h2o", "hcho_nh3")
LARGE_SYSTEM = "cpd_ma"
SYSTEMS = (*SMALL_SYSTEMS, LARGE_SYSTEM)
ENGINES = ("xtb", "uma", "mace", "aimnet", "ani1xnr")
ORCA_TASK = "EnGrad"
ORCA_NPROCS = "4"
ORCA_STATUS_OK = "ok"
SECONDS_PER_DAY = 86_400
DAYS_DECIMALS = 1


def gradient_seconds(path: Path) -> dict[str, float]:
    """
    ORCA ``EnGrad`` wall time in seconds per system on four processes.

    :param path: Path to ``orca_benchmark.csv``.
    :type path: Path
    :return: Seconds per DFT gradient keyed by system name.
    :rtype: dict[str, float]
    """
    with path.open(encoding="utf-8") as handle:
        return {
            row["system"]: float(row["wall_s"])
            for row in csv.DictReader(handle)
            if row["task"] == ORCA_TASK
            and row["nprocs"] == ORCA_NPROCS
            and row["status"] == ORCA_STATUS_OK
        }


def latest_force_calls(path: Path) -> int:
    """
    Sum ``force_calls`` over the latest JSONL record per ``reaction_id``.

    :param path: Path to ``reactions.jsonl``.
    :type path: Path
    :return: Total force calls across unique reactions.
    :rtype: int
    """
    latest: dict[str, int] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        latest[record["reaction_id"]] = int(record.get("force_calls") or 0)
    return sum(latest.values())


def exact_days(force_calls: int, seconds_per_gradient: float) -> float:
    """
    Convert force calls and per-gradient seconds into wall days.

    :param force_calls: Number of gradient evaluations.
    :type force_calls: int
    :param seconds_per_gradient: ORCA ``EnGrad`` wall time in seconds.
    :type seconds_per_gradient: float
    :return: Estimated wall time in days.
    :rtype: float
    """
    return force_calls * seconds_per_gradient / SECONDS_PER_DAY


def cost_row(system: str, engine: str, seconds: float) -> dict[str, Any]:
    """
    Compute one DFT cost estimate row for a system and engine.

    :param system: System name.
    :type system: str
    :param engine: Engine name.
    :type engine: str
    :param seconds: ORCA ``EnGrad`` seconds per gradient for ``system``.
    :type seconds: float
    :return: Cost estimate CSV row dict.
    :rtype: dict[str, Any]
    """
    path = RESULTS / "refine" / system / engine / "reactions.jsonl"
    force_calls = latest_force_calls(path)
    days = exact_days(force_calls, seconds)
    return {
        "system": system,
        "engine": engine,
        "force_calls": force_calls,
        "dft_s_per_gradient": seconds,
        "days": round(days, DAYS_DECIMALS) + 0.0,
    }


def build_cost_rows(
    seconds_by_system: dict[str, float],
) -> list[dict[str, Any]]:
    """
    Compute DFT cost estimate rows across all systems and engines.

    :param seconds_by_system: Seconds per DFT gradient keyed by system.
    :type seconds_by_system: dict[str, float]
    :return: List of output CSV row dicts.
    :rtype: list[dict[str, Any]]
    """
    return [
        cost_row(system, engine, seconds_by_system[system])
        for system in SYSTEMS
        for engine in ENGINES
    ]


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


def print_engine_summary(engine: str, rows: list[dict[str, Any]]) -> None:
    """
    Print small-system total days, ``cpd_ma`` days, and force calls for engine.

    :param engine: Engine name.
    :type engine: str
    :param rows: Cost estimate rows across systems and engines.
    :type rows: list[dict[str, Any]]
    :return: ``None``.
    :rtype: None
    """
    by_system = {row["system"]: row for row in rows if row["engine"] == engine}
    small_days = sum(
        exact_days(
            by_system[sys_name]["force_calls"],
            by_system[sys_name]["dft_s_per_gradient"],
        )
        for sys_name in SMALL_SYSTEMS
    )
    large_row = by_system[LARGE_SYSTEM]
    large_days = exact_days(
        large_row["force_calls"], large_row["dft_s_per_gradient"]
    )
    calls = ", ".join(
        str(by_system[sys_name]["force_calls"]) for sys_name in SYSTEMS
    )
    print(
        f"{engine}\tsmall {small_days:.1f} d\t"
        f"{LARGE_SYSTEM} {large_days:.1f} d\tcalls [{calls}]"
    )


def print_summary(
    seconds_by_system: dict[str, float], rows: list[dict[str, Any]]
) -> None:
    """
    Print DFT gradient seconds per system and estimated days per engine.

    :param seconds_by_system: Seconds per DFT gradient keyed by system.
    :type seconds_by_system: dict[str, float]
    :param rows: Cost estimate rows across systems and engines.
    :type rows: list[dict[str, Any]]
    :return: ``None``.
    :rtype: None
    """
    for system in SYSTEMS:
        print(f"{system}\t{seconds_by_system[system]:.3f} s/grad")
    for engine in ENGINES:
        print_engine_summary(engine, rows)


def main() -> int:
    """
    Compute refinement DFT cost estimates, write CSV, and print summary.

    :return: Exit status code.
    :rtype: int
    """
    seconds_by_system = gradient_seconds(ORCA_BENCHMARK)
    rows = build_cost_rows(seconds_by_system)
    write_csv(OUT, rows)
    print_summary(seconds_by_system, rows)
    return 0


if __name__ == "__main__":
    sys.exit(main())
