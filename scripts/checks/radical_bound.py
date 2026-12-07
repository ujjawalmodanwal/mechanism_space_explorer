"""
Upper bound on the radical-forming steps freeze has left out (review,
2026-12-07).

Freeze rejects events with two radicals on one side, so the homolysis of a
starting molecule (for example HCOOH -> HOCO + H) never enters a network.
This script bounds how fast such a step could be. By detailed balance,
k_hom = k_rec * c0 * exp(-dG0 / kT), with c0 the standard concentration at
1 atm, and radical recombination cannot beat the gas-kinetic collision
rate, k_coll = pi d^2 sqrt(8 kT / (pi mu)), here with a generous hard-sphere
diameter d = 4 A. Hence k_hom <= k_coll c0 exp(-dG0 / kT). dG0 comes from
the UMA DFT-rescored species free energies
(results/refine/<system>/dft_uma/species.jsonl, 1 atm), for every pair of
doublet species whose formulas add up to one starting molecule. The bound
is set against the fastest molecular step from the start in the same
network (DFT free-energy barriers on UMA's geometries). Writes
data/benchmark/radical_bound.csv.

    .venv/bin/python scripts/checks/radical_bound.py
"""

import csv
import json
import math
import sys
from collections import Counter
from itertools import combinations_with_replacement
from pathlib import Path

from ase.data import atomic_masses, atomic_numbers
from ase.formula import Formula
from ase.units import _amu, _hplanck, _k, kB

RESULTS = Path("results")
DATA = Path("data")
OUT = DATA / "benchmark" / "radical_bound.csv"
SYSTEMS = ("hcooh", "hcooh_h2o", "hcho_nh3")
ENGINE = "uma"
DIAMETER_M = 4.0e-10
P_STANDARD_PA = 101325.0
HOUR_S = 3600.0
EV_PER_KCAL = 0.0433641


def formula_counts(key: str) -> Counter[str]:
    """
    Element counts of a species key such as ``CHO2-063d45b9``.

    :param key: Species key.
    :type key: str
    :return: Atoms per element.
    :rtype: Counter[str]
    """
    return Counter(Formula(key.split("-")[0]).count())


def mass_kg(key: str) -> float:
    """
    Molecular mass of a species in kilograms.

    :param key: Species key.
    :type key: str
    :return: Mass in kg.
    :rtype: float
    """
    counts = formula_counts(key)
    amu = sum(atomic_masses[atomic_numbers[el]] * n for el, n in counts.items())
    return float(amu) * _amu


def collision_rate(key_b: str, key_c: str, temperature: float) -> float:
    """
    Hard-sphere collision rate constant of two radicals.

    :param key_b: First radical.
    :type key_b: str
    :param key_c: Second radical.
    :type key_c: str
    :param temperature: Temperature in K.
    :type temperature: float
    :return: Rate constant in m^3/s.
    :rtype: float
    """
    m_b, m_c = mass_kg(key_b), mass_kg(key_c)
    mu = m_b * m_c / (m_b + m_c)
    speed = math.sqrt(8 * _k * temperature / (math.pi * mu))
    return math.pi * DIAMETER_M**2 * speed


def species_rows(system: str) -> dict[str, dict]:
    """
    Latest ok row per species of the UMA DFT-rescored network.

    :param system: System name.
    :type system: str
    :return: Rows keyed by species key.
    :rtype: dict[str, dict]
    """
    path = RESULTS / "refine" / system / f"dft_{ENGINE}" / "species.jsonl"
    rows: dict[str, dict] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row["status"] == "ok":
            rows[row["key"]] = row
    return rows


def fastest_molecular_barrier(
    system: str, start: list[str], temperature: str
) -> tuple[str, float]:
    """
    Lowest DFT free-energy barrier among steps that start from the start.

    :param system: System name.
    :type system: str
    :param start: Species keys of the starting state.
    :type start: list[str]
    :param temperature: Temperature as written in the CSV header.
    :type temperature: str
    :return: Reaction id and barrier in kcal/mol.
    :rtype: tuple[str, float]
    """
    column = f"dg_barrier_dft_{temperature}"
    path = DATA / system / "checks" / "dft_compare.csv"
    with path.open(encoding="utf-8") as file:
        steps = [
            (row["reaction_id"], float(row[column]))
            for row in csv.DictReader(file)
            if row["engine"] == ENGINE
            and row.get(column)
            and set(row["reactants"].split("+")) <= set(start)
        ]
    return min(steps, key=lambda step: step[1])


def main() -> int:
    """
    Write the bound for every homolysis of every starting molecule.

    :return: 0.
    :rtype: int
    """
    rows = []
    for system in SYSTEMS:
        cands = json.loads(
            (Path("candidates") / system / "candidates.json").read_text()
        )
        start = cands["reactant_state"]
        species = species_rows(system)
        radicals = sorted(
            k for k, r in species.items() if r["multiplicity"] == 2
        )
        for parent in start:
            for key_b, key_c in combinations_with_replacement(radicals, 2):
                if formula_counts(key_b) + formula_counts(key_c) != (
                    formula_counts(parent)
                ):
                    continue
                for temperature in species[parent]["g_ev"]:
                    t = float(temperature)
                    g = {
                        k: species[k]["g_ev"][temperature]
                        for k in (parent, key_b, key_c)
                    }
                    dg0 = g[key_b] + g[key_c] - g[parent]
                    c0 = P_STANDARD_PA / (_k * t)
                    k_max = (
                        collision_rate(key_b, key_c, t)
                        * c0
                        * math.exp(-dg0 / (kB * t))
                    )
                    rid, barrier = fastest_molecular_barrier(
                        system, start, temperature
                    )
                    k_mol = (_k * t / _hplanck) * math.exp(
                        -barrier * EV_PER_KCAL / (kB * t)
                    )
                    rows.append(
                        {
                            "system": system,
                            "temperature_k": temperature,
                            "parent": parent,
                            "radicals": f"{key_b} + {key_c}",
                            "dg0_kcal": round(dg0 / EV_PER_KCAL, 1),
                            "k_hom_max_per_s": f"{k_max:.2e}",
                            "events_per_hour_max": f"{k_max * HOUR_S:.2e}",
                            "fastest_step": rid,
                            "fastest_barrier_kcal": round(barrier, 2),
                            "k_mol_per_s": f"{k_mol:.2e}",
                            "ratio_max": f"{k_max / k_mol:.1e}",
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
