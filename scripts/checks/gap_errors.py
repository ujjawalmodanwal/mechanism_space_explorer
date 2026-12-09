"""
Model and DFT free-energy barrier gaps for competing steps (review, 2026-12).

For each two-step contest in ``noise_formula.CONTESTS`` and each engine, this
script reads the faster and slower reactions from
``data/<system>/checks/dft_compare.csv`` and computes the engine gap, the
DFT-rescored gap, the gap error (engine minus DFT), and each step's barrier
error. Engines missing either reaction row or any required barrier cell are
skipped. Writes ``data/benchmark/gap_errors.csv``.

    .venv/bin/python scripts/checks/gap_errors.py
"""

import csv
import sys
from pathlib import Path
from typing import Any

DATA = Path("data")
OUT = DATA / "benchmark" / "gap_errors.csv"
ENGINES = ("xtb", "uma", "mace", "aimnet", "ani1xnr")
# (system, temperature, faster step, slower step)
CONTESTS: tuple[tuple[str, str, str, str], ...] = (
    ("hcooh", "1000.0", "R002", "R001"),
    ("hcooh_h2o", "1000.0", "R003", "R001"),
    ("cpd_ma", "298.15", "R038", "R008"),
    ("cpd_ma", "493.15", "R038", "R008"),
)
ENGINE_BARRIER_PREFIX = "dg_barrier_engine_"
DFT_BARRIER_PREFIX = "dg_barrier_dft_"
BARRIER_ERROR_COLUMN = "barrier_error"
DECIMALS = 2


def round_kcal(value: float) -> float:
    """
    Round a kcal/mol value and normalize negative zero.

    :param value: Energy or difference in kcal/mol.
    :type value: float
    :return: Rounded value in kcal/mol.
    :rtype: float
    """
    return round(value, DECIMALS) + 0.0


def compare_rows(system: str) -> dict[tuple[str, str], dict[str, str]]:
    """
    Rows of ``dft_compare.csv`` keyed by ``(engine, reaction_id)``.

    :param system: System name.
    :type system: str
    :return: Mapping of ``(engine, reaction_id)`` to CSV row dict.
    :rtype: dict[tuple[str, str], dict[str, str]]
    """
    path = DATA / system / "checks" / "dft_compare.csv"
    with path.open(encoding="utf-8") as handle:
        return {
            (row["engine"], row["reaction_id"]): row
            for row in csv.DictReader(handle)
        }


def required_floats(
    row: dict[str, str] | None, columns: tuple[str, ...]
) -> tuple[float, ...] | None:
    """
    Parse required numeric cells from a row, returning ``None`` if missing.

    :param row: CSV row dict or ``None`` when absent.
    :type row: dict[str, str] | None
    :param columns: Column names required to be non-empty.
    :type columns: tuple[str, ...]
    :return: Parsed floats matching ``columns``, or ``None``.
    :rtype: tuple[float, ...] | None
    """
    if row is None:
        return None
    cells = [row.get(column, "").strip() for column in columns]
    if not all(cells):
        return None
    return tuple(float(cell) for cell in cells)


def build_gap_row(
    system: str,
    temperature: str,
    engine: str,
    fast_values: tuple[float, ...],
    slow_values: tuple[float, ...],
) -> dict[str, Any]:
    """
    Compute gap metrics from parsed faster and slower step values.

    :param system: System name.
    :type system: str
    :param temperature: Temperature string matching the CSV column suffix.
    :type temperature: str
    :param engine: Engine name.
    :type engine: str
    :param fast_values: ``(dg_engine, dg_dft, barrier_error)`` of faster step.
    :type fast_values: tuple[float, ...]
    :param slow_values: ``(dg_engine, dg_dft, barrier_error)`` of slower step.
    :type slow_values: tuple[float, ...]
    :return: Output CSV row dict.
    :rtype: dict[str, Any]
    """
    gap_engine = slow_values[0] - fast_values[0]
    gap_dft = slow_values[1] - fast_values[1]
    return {
        "system": system,
        "temperature_k": temperature,
        "engine": engine,
        "gap_engine_kcal": round_kcal(gap_engine),
        "gap_dft_kcal": round_kcal(gap_dft),
        "gap_error_kcal": round_kcal(gap_engine - gap_dft),
        "error_faster_kcal": round_kcal(fast_values[2]),
        "error_slower_kcal": round_kcal(slow_values[2]),
    }


def contest_gap_rows(
    contest: tuple[str, str, str, str],
    table: dict[tuple[str, str], dict[str, str]],
) -> list[dict[str, Any]]:
    """
    Build output rows for all available engines in one contest.

    :param contest: ``(system, temperature, fast_id, slow_id)`` tuple.
    :type contest: tuple[str, str, str, str]
    :param table: Rows of ``dft_compare.csv`` keyed by ``(engine, rid)``.
    :type table: dict[tuple[str, str], dict[str, str]]
    :return: Computed gap rows for this contest.
    :rtype: list[dict[str, Any]]
    """
    system, temperature, fast_id, slow_id = contest
    columns = (
        f"{ENGINE_BARRIER_PREFIX}{temperature}",
        f"{DFT_BARRIER_PREFIX}{temperature}",
        BARRIER_ERROR_COLUMN,
    )
    rows: list[dict[str, Any]] = []
    for engine in ENGINES:
        fast_vals = required_floats(table.get((engine, fast_id)), columns)
        slow_vals = required_floats(table.get((engine, slow_id)), columns)
        if fast_vals is not None and slow_vals is not None:
            rows.append(
                build_gap_row(system, temperature, engine, fast_vals, slow_vals)
            )
    return rows


def collect_gap_rows() -> list[dict[str, Any]]:
    """
    Collect gap error rows across all contests and engines.

    :return: Output rows ready to write to CSV.
    :rtype: list[dict[str, Any]]
    """
    rows: list[dict[str, Any]] = []
    cache: dict[str, dict[tuple[str, str], dict[str, str]]] = {}
    for contest in CONTESTS:
        system = contest[0]
        if system not in cache:
            cache[system] = compare_rows(system)
        rows.extend(contest_gap_rows(contest, cache[system]))
    return rows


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


def print_row(row: dict[str, Any]) -> None:
    """
    Print one gap-error row tab-separated.

    :param row: Computed gap-error row dict.
    :type row: dict[str, Any]
    :return: ``None``.
    :rtype: None
    """
    print(
        row["system"],
        row["temperature_k"],
        row["engine"],
        f"{row['gap_engine_kcal']:.2f}",
        f"{row['gap_dft_kcal']:.2f}",
        f"{row['gap_error_kcal']:.2f}",
        f"{row['error_faster_kcal']:.2f}",
        f"{row['error_slower_kcal']:.2f}",
        sep="\t",
    )


def print_summary(rows: list[dict[str, Any]]) -> None:
    """
    Print each row followed by one compact gap-error line per contest.

    :param rows: Computed gap error rows.
    :type rows: list[dict[str, Any]]
    :return: ``None``.
    :rtype: None
    """
    for row in rows:
        print_row(row)
    for system, temperature, _, _ in CONTESTS:
        parts = [
            f"{row['engine']} {row['gap_error_kcal']:.2f}"
            for row in rows
            if row["system"] == system and row["temperature_k"] == temperature
        ]
        print(f"{system} {temperature}: {', '.join(parts)}")


def main() -> int:
    """
    Compute contest gap errors, write the CSV, and print the summary.

    :return: Exit status code.
    :rtype: int
    """
    rows = collect_gap_rows()
    write_csv(OUT, rows)
    print_summary(rows)
    return 0


if __name__ == "__main__":
    sys.exit(main())
