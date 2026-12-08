"""
Pairs of states joined by more than one reaction (review, 2026-12-08).

A network is a networkx DiGraph, one edge per ordered pair of states. Up to
2026-12-08, build_network added the edges of every reaction in turn, so
when two reactions joined the same two states (a bare step with a spectator
molecule and its water-assisted variant, for example), the reaction listed
later replaced the earlier one, whatever their barriers. Since then, such
steps share one edge whose rate constant is the sum of theirs. This script
lists every such pair in every network at every ranking temperature, with
the free-energy barrier of each reaction, the one the old code kept and
the lowest. Writes data/benchmark/parallel_steps.csv.

    PYTHONPATH=src .venv/bin/python scripts/checks/parallel_steps.py
"""

import csv
import sys
from collections import defaultdict
from pathlib import Path

from nrnet.assemble import (
    assemble_inputs,
    evaluate_candidates,
    species_free_energies,
    with_stereo_states,
)
from nrnet.nanoreactor.candidate_store import load_candidates
from nrnet.network import KCAL_MOL_EV
from nrnet.refine import load_thermo_temperatures
from nrnet.store import latest_rows, make_refine_paths

SYSTEMS = ("hcooh", "hcooh_h2o", "hcho_nh3", "cpd_ma")
ENGINES = ("xtb", "uma", "mace", "aimnet", "ani1xnr")
OUT = Path("data/benchmark/parallel_steps.csv")


def networks(system: str) -> list[str]:
    """
    Networks of a system that have refine records.

    :param system: System name.
    :type system: str
    :return: Engine names, their DFT-rescored copies and ``dft``.
    :rtype: list[str]
    """
    names = [*ENGINES, *(f"dft_{engine}" for engine in ENGINES), "dft"]
    return [
        name
        for name in names
        if make_refine_paths("results", system, name).reactions_jsonl.is_file()
    ]


def main() -> int:
    """
    Write one row per reaction on a pair of states joined more than once.

    :return: 0.
    :rtype: int
    """
    rows = []
    for system in SYSTEMS:
        candidate_set = load_candidates(Path("candidates") / system)
        candidates = [with_stereo_states(c) for c in candidate_set.candidates]
        temps = load_thermo_temperatures(
            Path("systems") / system / "system.yaml"
        )
        for name in networks(system):
            paths = make_refine_paths("results", system, name)
            reactions = latest_rows(paths.reactions_jsonl, "reaction_id")
            species = latest_rows(paths.species_jsonl, "key")
            for temp in temps:
                state_g = assemble_inputs(candidate_set, paths, temp).state_g_ev
                barriers, kept, _ = evaluate_candidates(
                    candidates,
                    reactions,
                    species_free_energies(species, temp),
                    temp,
                )
                pairs = defaultdict(list)
                for barrier, cand in zip(barriers, kept, strict=True):
                    key = frozenset((barrier.state_a, barrier.state_b))
                    ts_ev = state_g[barrier.state_a] + barrier.dg_act_ev
                    pairs[key].append((cand.reaction_id, barrier, ts_ev))
                for key, steps in pairs.items():
                    if len(steps) < 2:
                        continue
                    low = min(steps, key=lambda step: step[2])
                    ref = state_g[min(key)]
                    for rid, barrier, ts_ev in steps:
                        rows.append(
                            {
                                "system": system,
                                "network": name,
                                "temperature_k": temp,
                                "reaction_id": rid,
                                "state_a": barrier.state_a,
                                "state_b": barrier.state_b,
                                "dg_act_kcal_mol": round(
                                    barrier.dg_act_ev / KCAL_MOL_EV, 2
                                ),
                                "ts_above_first_state_kcal_mol": round(
                                    (ts_ev - ref) / KCAL_MOL_EV, 2
                                ),
                                "kept_by_old_code": rid == steps[-1][0],
                                "lowest": rid == low[0],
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
