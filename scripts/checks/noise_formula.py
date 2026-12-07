"""
Closed-form check of the barrier-noise results (review, 2026-12-07).

If the two competing steps that decide the main product carry independent
errors of size sigma, the faster one changes with probability
Phi(-gap / (sqrt(2) sigma)), where gap is their barrier difference and Phi
the standard normal cumulative distribution. This script takes each gap
from the UMA DFT-rescored network (DFT free-energy barriers on UMA's
geometries, data/<system>/checks/dft_compare.csv), evaluates the formula at
the noise levels of data/<system>/checks/network_noise.csv, and writes both
side by side, with the largest sigma that keeps the chance below 5 %,
gap / (sqrt(2) * 1.645), to data/benchmark/noise_formula.csv.

HCHO + NH3 is left out: its main product there is no reaction, which no
two-step competition decides.

    .venv/bin/python scripts/checks/noise_formula.py
"""

import csv
import math
import sys
from pathlib import Path

DATA = Path("data")
OUT = DATA / "benchmark" / "noise_formula.csv"
ENGINE = "uma"
Z_95 = 1.6448536269514722
# (system, temperature, faster step, slower step)
CONTESTS: tuple[tuple[str, str, str, str], ...] = (
    ("hcooh", "1000.0", "R002", "R001"),
    ("hcooh_h2o", "1000.0", "R003", "R001"),
    ("cpd_ma", "298.15", "R038", "R008"),
    ("cpd_ma", "493.15", "R038", "R008"),
)


def flip_probability(gap: float, sigma: float) -> float:
    """
    Chance that independent noise reverses two barriers gap apart.

    :param gap: Barrier difference in kcal/mol.
    :type gap: float
    :param sigma: Standard deviation of each barrier's noise in kcal/mol.
    :type sigma: float
    :return: Probability between 0 and 1.
    :rtype: float
    """
    if sigma <= 0:
        return 0.0
    return 0.5 * math.erfc(gap / (math.sqrt(2) * sigma) / math.sqrt(2))


def rescored_barriers(system: str, temperature: str) -> dict[str, float]:
    """
    DFT free-energy barriers on UMA's geometries, per reaction id.

    :param system: System name.
    :type system: str
    :param temperature: Temperature as written in the CSV header.
    :type temperature: str
    :return: Barrier in kcal/mol per reaction id.
    :rtype: dict[str, float]
    """
    column = f"dg_barrier_dft_{temperature}"
    path = DATA / system / "checks" / "dft_compare.csv"
    with path.open(encoding="utf-8") as file:
        return {
            row["reaction_id"]: float(row[column])
            for row in csv.DictReader(file)
            if row["engine"] == ENGINE and row.get(column)
        }


def simulated_shares(system: str, temperature: str) -> dict[float, float]:
    """
    Share of noise draws that changed the main product, per sigma.

    :param system: System name.
    :type system: str
    :param temperature: Temperature as written in the CSV.
    :type temperature: str
    :return: Share between 0 and 1 per sigma in kcal/mol.
    :rtype: dict[float, float]
    """
    path = DATA / system / "checks" / "network_noise.csv"
    with path.open(encoding="utf-8") as file:
        return {
            float(row["sigma_kcal"]): float(row["major_changed"])
            for row in csv.DictReader(file)
            if row["engine"] == ENGINE
            and float(row["temperature_k"]) == float(temperature)
        }


def main() -> int:
    """
    Write the formula and the simulation side by side.

    :return: 0.
    :rtype: int
    """
    rows = []
    for system, temperature, fast, slow in CONTESTS:
        barriers = rescored_barriers(system, temperature)
        gap = barriers[slow] - barriers[fast]
        for sigma, share in sorted(
            simulated_shares(system, temperature).items()
        ):
            if sigma == 0:
                continue
            rows.append(
                {
                    "system": system,
                    "temperature_k": temperature,
                    "gap_kcal": round(gap, 2),
                    "sigma_kcal": sigma,
                    "formula_pct": round(100 * flip_probability(gap, sigma), 1),
                    "simulated_pct": round(100 * share, 1),
                    "sigma_max_5pct_kcal": round(
                        gap / (math.sqrt(2) * Z_95), 2
                    ),
                }
            )
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(*row.values(), sep="\t")
    return 0


if __name__ == "__main__":
    sys.exit(main())
