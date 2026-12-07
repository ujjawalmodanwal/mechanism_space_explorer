"""
Barrier errors on the reactions the models share (review, 2026-12-07).

Each engine's mean absolute barrier error against DFT covers a different
set of reactions (13 to 29 saddles), so the means in the report are not
on one footing. This script keeps only the reactions where every engine of
a set has a barrier error in data/<system>/checks/dft_compare.csv, computes
each engine's mean absolute error on them, and a 95 % interval from 10,000
bootstrap resamples of those reactions (seed 0). Two sets: all five
engines, and the four that treat open shells (all but ANI-1xnr). Writes
data/benchmark/common_subset_mae.csv.

    .venv/bin/python scripts/checks/common_subset.py
"""

import csv
import sys
from pathlib import Path

import numpy as np

DATA = Path("data")
OUT = DATA / "benchmark" / "common_subset_mae.csv"
SYSTEMS = ("hcooh", "hcooh_h2o", "hcho_nh3", "cpd_ma")
ENGINES = ("xtb", "uma", "mace", "aimnet", "ani1xnr")
SETS = {"all five": ENGINES, "open-shell four": ENGINES[:4]}
DRAWS = 10_000


def barrier_errors() -> dict[tuple[str, str], dict[str, float]]:
    """
    Engine minus DFT barrier error per (system, reaction) and engine.

    :return: Errors in kcal/mol.
    :rtype: dict[tuple[str, str], dict[str, float]]
    """
    errors: dict[tuple[str, str], dict[str, float]] = {}
    for system in SYSTEMS:
        path = DATA / system / "checks" / "dft_compare.csv"
        with path.open(encoding="utf-8") as file:
            for row in csv.DictReader(file):
                if row["barrier_error"]:
                    key = (system, row["reaction_id"])
                    errors.setdefault(key, {})[row["engine"]] = float(
                        row["barrier_error"]
                    )
    return errors


def bootstrap_interval(values: np.ndarray) -> tuple[float, float]:
    """
    95 % percentile interval of the mean absolute value.

    :param values: Errors, one per reaction.
    :type values: np.ndarray
    :return: Lower and upper bound in kcal/mol.
    :rtype: tuple[float, float]
    """
    rng = np.random.default_rng(0)
    picks = rng.integers(0, len(values), size=(DRAWS, len(values)))
    means = np.abs(values[picks]).mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return float(low), float(high)


def main() -> int:
    """
    Write the shared-reaction errors with their intervals.

    :return: 0.
    :rtype: int
    """
    errors = barrier_errors()
    rows = []
    for name, engines in SETS.items():
        shared = sorted(k for k, v in errors.items() if set(engines) <= set(v))
        for engine in engines:
            values = np.array([errors[key][engine] for key in shared])
            low, high = bootstrap_interval(values)
            rows.append(
                {
                    "set": name,
                    "engine": engine,
                    "n_reactions": len(shared),
                    "mae_kcal": round(float(np.abs(values).mean()), 2),
                    "ci_low_kcal": round(low, 2),
                    "ci_high_kcal": round(high, 2),
                    "reactions": " ".join(f"{s}:{r}" for s, r in shared),
                }
            )
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(*list(row.values())[:6], sep="\t")
    print(rows[0]["reactions"])
    print(rows[-1]["reactions"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
