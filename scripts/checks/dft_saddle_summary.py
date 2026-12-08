"""
Summary of the DFT saddle searches (dft_saddles.py; review, 2026-12-07).

For every reaction the DFT run confirmed, the DFT barrier on the DFT saddle
point (electronic energy from the separated reacting molecules, each
relaxed with DFT) is set against the DFT barrier on each engine's own
geometries (barrier_dft in data/<system>/checks/dft_compare.csv) and the
engine's own barrier. For every seed, the ORCA calls per stage are listed
with the DFT force on the seed and the energy of the saddle it reached
above the saddle the reaction kept. Writes
data/benchmark/dft_saddle_barriers.csv and dft_saddle_seeds.csv, and prints
the means per engine and the calls per reaction.

    PYTHONPATH=src .venv/bin/python scripts/checks/dft_saddle_summary.py
"""

import csv
import json
import statistics
import sys
from pathlib import Path
from typing import Any

from nrnet.network import KCAL_MOL_EV

RESULTS = Path("results")
DATA = Path("data")
OUT = DATA / "benchmark"
SYSTEMS = ("hcooh", "hcooh_h2o", "hcho_nh3")
ENGINES = ("xtb", "uma", "mace", "aimnet", "ani1xnr")
REACHED = ("confirmed", "same_saddle")
HIGHER_KCAL = 1.0


def latest(path: Path, *keys: str) -> dict[tuple, dict[str, Any]]:
    """
    Latest JSONL row per key tuple.

    :param path: JSONL file.
    :type path: Path
    :param keys: Fields that form the key.
    :type keys: str
    :return: Rows by key; empty when the file is missing.
    :rtype: dict[tuple, dict[str, Any]]
    """
    rows: dict[tuple, dict[str, Any]] = {}
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            rows[tuple(row[key] for key in keys)] = row
    return rows


def compare_rows(system: str) -> dict[tuple[str, str], dict[str, str]]:
    """
    Rows of dft_compare.csv per (engine, reaction id).

    :param system: System name.
    :type system: str
    :return: Rows by (engine, reaction id).
    :rtype: dict[tuple[str, str], dict[str, str]]
    """
    path = DATA / system / "checks" / "dft_compare.csv"
    with path.open(encoding="utf-8") as file:
        return {
            (row["engine"], row["reaction_id"]): row
            for row in csv.DictReader(file)
        }


def number(text: str | None) -> float | None:
    """
    Float of a CSV cell, None when empty.

    :param text: Cell text.
    :type text: str or None
    :return: Value or None.
    :rtype: float or None
    """
    return float(text) if text not in (None, "") else None


def write(path: Path, rows: list[dict[str, Any]]) -> None:
    """
    Write rows to a CSV file.

    :param path: Output path.
    :type path: Path
    :param rows: Rows with the same keys.
    :type rows: list[dict[str, Any]]
    :return: None.
    :rtype: None
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    """
    Write the barrier and seed tables and print the means per engine.

    :return: 0.
    :rtype: int
    """
    barriers, seeds = [], []
    for system in SYSTEMS:
        refine = RESULTS / "refine" / system / "dft"
        reactions = latest(refine / "reactions.jsonl", "reaction_id")
        species = {
            key[0]: row
            for key, row in latest(refine / "species.jsonl", "key").items()
            if row["status"] == "ok"
        }
        compare = compare_rows(system)
        for (rid,), row in sorted(reactions.items()):
            reactants = row["signature"][0]
            if row["status"] != "confirmed" or not all(
                key in species for key in reactants
            ):
                continue
            start = sum(species[key]["energy_ev"] for key in reactants)
            true = (row["ts_energy_ev"] - start) / KCAL_MOL_EV
            for engine in ENGINES:
                cmp = compare.get((engine, rid))
                on_model = number(cmp["barrier_dft"]) if cmp else None
                own = number(cmp["barrier_engine"]) if cmp else None
                if on_model is None:
                    continue
                barriers.append(
                    {
                        "system": system,
                        "reaction_id": rid,
                        "engine": engine,
                        "dft_saddle_barrier": round(true, 2),
                        "dft_on_model_barrier": round(on_model, 2),
                        "engine_barrier": round(own, 2),
                        "dft_on_model_minus_dft": round(on_model - true, 2),
                        "engine_minus_dft": round(own - true, 2),
                    }
                )
        log = RESULTS / "dft_saddles" / system / "seeds.jsonl"
        for (rid, engine), row in sorted(
            latest(log, "reaction_id", "seed_engine").items()
        ):
            cmp = compare.get((engine, rid))
            kept = reactions.get((rid,), {}).get("ts_energy_ev")
            above = (
                round((row["ts_energy_ev"] - kept) / KCAL_MOL_EV, 2)
                if row["status"] in REACHED and kept is not None
                else None
            )
            seeds.append(
                {
                    "system": system,
                    "reaction_id": rid,
                    "seed_engine": engine,
                    "status": row["status"],
                    "seed_dft_fmax_ev_a": number(cmp["dft_fmax_ev_a"])
                    if cmp
                    else None,
                    "rmsd_from_seed_ang": row["rmsd_from_seed_ang"],
                    "above_kept_kcal_mol": above,
                    "calls_endpoints": row.get("calls_endpoints", 0),
                    "calls_saddle": row.get("calls_saddle", 0),
                    "calls_frequency": row.get("calls_frequency", 0),
                    "calls_confirm": row.get("calls_confirm", 0),
                    "calls_total": row["calls_total"],
                    "wall_s": row["wall_s"],
                }
            )
    write(OUT / "dft_saddle_barriers.csv", barriers)
    write(OUT / "dft_saddle_seeds.csv", seeds)
    for engine in ENGINES:
        mine = [r for r in seeds if r["seed_engine"] == engine]
        found = [r for r in mine if r["status"] in REACHED]
        calls = [r["calls_saddle"] for r in found]
        higher = [
            f"{r['system']} {r['reaction_id']} +{r['above_kept_kcal_mol']}"
            for r in found
            if (r["above_kept_kcal_mol"] or 0.0) > HIGHER_KCAL
        ]
        diffs = [r for r in barriers if r["engine"] == engine]
        rescored = [abs(r["dft_on_model_minus_dft"]) for r in diffs]
        own = [abs(r["engine_minus_dft"]) for r in diffs]
        print(
            f"{engine}: seeds {len(mine)}, reached a DFT saddle {len(found)}",
            f"Sella calls median {statistics.median(calls) if calls else '-'}"
            f" ({min(calls, default='-')}-{max(calls, default='-')})",
            f"higher saddle {higher or 'none'}",
            f"|DFT on model - DFT saddle| "
            f"{statistics.fmean(rescored) if rescored else float('nan'):.2f}"
            f" (max {max(rescored, default=float('nan')):.2f})",
            f"|model - DFT saddle| "
            f"{statistics.fmean(own) if own else float('nan'):.2f}",
            f"n={len(diffs)}",
            sep="; ",
        )
    per_reaction: dict[tuple[str, str], int] = {}
    for row in seeds:
        key = (row["system"], row["reaction_id"])
        per_reaction[key] = per_reaction.get(key, 0) + row["calls_total"]
    total = sum(per_reaction.values())
    saddle = sum(row["calls_saddle"] for row in seeds)
    print(
        f"ORCA calls: {total} for {len(per_reaction)} reactions",
        f"per reaction median {statistics.median(per_reaction.values())}"
        f" ({min(per_reaction.values())}-{max(per_reaction.values())})",
        f"Sella share {saddle / total:.0%}",
        f"wall {sum(row['wall_s'] for row in seeds) / 3600:.1f} h",
        sep="; ",
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
