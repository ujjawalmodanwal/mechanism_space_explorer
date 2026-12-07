"""
Compare each engine's network with its DFT twin (study A, PLAN D24).

Reads the ranks written by `nrnet rank` for every engine and its twin
dft_<engine> (scripts/checks/dft_networks.py) and writes, per system,
into data/<system>/checks/:

- network_yields.csv: R4 yields after t_obs of every product above the
  yield cutoff, and the share left unreacted, per network.
- network_agreement.csv: E2 metrics for two pairs. ``energy``: engine
  against its twin (same arrows, so only the energies differ).
  ``arrows``: twin against the UMA twin (same DFT level, so only the
  set of confirmed reactions and their shapes differ).
- network_rankers.csv: E3, rankers R0 to R3 against R4 on each twin.
- network_swap.csv: E5 part 1. The twin is given the engine's barriers
  only, or its state free energies only, and ranked again with R4.
- network_noise.csv: E5 part 2. Gaussian noise on every twin barrier,
  seeded draws, and how often the major product and the top-3 set
  change, out of the draws the solver finished. Each row also carries
  the engine's mean absolute barrier error against DFT, so the engine
  can be placed on its own curve.
"""

import argparse
import csv
import sys
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from statistics import fmean
from typing import Any

import numpy as np
from dft_single_points import DEFAULT_ENGINES, DEFAULT_SYSTEMS

from nrnet.assemble import NetworkInputs, build_engine_network
from nrnet.evaluate import (
    agreement_tuple,
    load_engine_ranks,
    load_yield_cutoff,
    major_product,
    network_agreement,
    r4_yields,
    ranker_agreement,
)
from nrnet.nanoreactor.candidate_store import load_candidates
from nrnet.network import KCAL_MOL_EV, build_network
from nrnet.rankers import rank_by_kinetics
from nrnet.ranking import load_rank_settings
from nrnet.refine import load_thermo_temperatures
from nrnet.store import make_refine_paths

__all__ = [
    "NOISE_KCAL",
    "agreement_rows",
    "build_parser",
    "kinetic_yields",
    "main",
    "noise_rows",
    "swap_rows",
    "top_set",
    "yield_rows",
]

NOISE_KCAL: tuple[float, ...] = (0.0, 0.5, 1.0, 2.0, 3.0)
REFERENCE_TWIN: str = "dft_uma"


def kinetic_yields(
    inputs: NetworkInputs,
    state_g_ev: Mapping[str, float],
    barriers: Sequence[Any],
    temperature_k: float,
    search_path: Path,
) -> dict[str, float]:
    """
    R4 yields of a network built from given states and barriers.

    :param inputs: Network whose source state is used.
    :type inputs: NetworkInputs
    :param state_g_ev: Free energy per state in eV.
    :type state_g_ev: Mapping[str, float]
    :param barriers: ReactionBarrier per arrow.
    :type barriers: Sequence[Any]
    :param temperature_k: Ranking temperature in K.
    :type temperature_k: float
    :param search_path: search.yaml holding t_obs.
    :type search_path: Path
    :return: Yield per product state.
    :rtype: dict[str, float]
    """
    graph = build_network(dict(state_g_ev), tuple(barriers), temperature_k)
    settings = load_rank_settings(search_path, temperature_k)
    return {
        item.state: item.score
        for item in rank_by_kinetics(graph, inputs.source, settings)
    }


def top_set(yields: Mapping[str, float], cutoff: float, size: int = 3) -> set:
    """
    The highest-yield products above the cutoff.

    :param yields: Yield per product state.
    :type yields: Mapping[str, float]
    :param cutoff: Smallest yield that counts as a product.
    :type cutoff: float
    :param size: How many products to keep.
    :type size: int
    :return: Up to ``size`` product states.
    :rtype: set
    """
    formed = sorted(
        (state for state, val in yields.items() if val >= cutoff),
        key=lambda state: -yields[state],
    )
    return set(formed[:size])


def yield_rows(
    ranks: Sequence[Mapping[str, Any]],
    network: str,
    temperature_k: float,
    cutoff: float,
) -> list[dict[str, Any]]:
    """
    Products above the cutoff and the unreacted share of one network.

    :param ranks: Rank rows of the network.
    :type ranks: Sequence[Mapping[str, Any]]
    :param network: Engine or twin name.
    :type network: str
    :param temperature_k: Ranking temperature in K.
    :type temperature_k: float
    :param cutoff: Smallest yield that counts as a product.
    :type cutoff: float
    :return: One row per product, then one ``unreacted`` row.
    :rtype: list[dict[str, Any]]
    """
    yields = r4_yields(ranks, temperature_k)
    rows = [
        {
            "network": network,
            "temperature_k": temperature_k,
            "state": state,
            "yield": round(val, 4),
        }
        for state, val in sorted(yields.items(), key=lambda kv: -kv[1])
        if val >= cutoff
    ]
    rows.append(
        {
            "network": network,
            "temperature_k": temperature_k,
            "state": "unreacted",
            "yield": round(max(0.0, 1.0 - sum(yields.values())), 4),
        }
    )
    return rows


def agreement_rows(
    ranks: Mapping[str, Sequence[Mapping[str, Any]]],
    engines: Sequence[str],
    temperature_k: float,
    cutoff: float,
) -> list[dict[str, Any]]:
    """
    E2 for engine against twin, and twin against the UMA twin.

    :param ranks: Rank rows per network name.
    :type ranks: Mapping[str, Sequence[Mapping[str, Any]]]
    :param engines: Engines to compare.
    :type engines: Sequence[str]
    :param temperature_k: Ranking temperature in K.
    :type temperature_k: float
    :param cutoff: Smallest yield that counts as a product.
    :type cutoff: float
    :return: One row per engine and comparison.
    :rtype: list[dict[str, Any]]
    """
    pairs = [("energy", engine, f"dft_{engine}") for engine in engines]
    pairs += [
        ("arrows", f"dft_{engine}", REFERENCE_TWIN)
        for engine in engines
        if f"dft_{engine}" != REFERENCE_TWIN
    ]
    return [
        {
            "comparison": kind,
            "network": network,
            "reference": reference,
            "temperature_k": temperature_k,
            **network_agreement(
                ranks[network], ranks[reference], temperature_k, cutoff
            ),
        }
        for kind, network, reference in pairs
    ]


def swap_rows(
    engine_inputs: NetworkInputs,
    twin_inputs: NetworkInputs,
    engine: str,
    temperature_k: float,
    cutoff: float,
    search_path: Path,
) -> list[dict[str, Any]]:
    """
    E5 swap: the twin's arrows with some of the engine's numbers.

    :param engine_inputs: The engine's network inputs.
    :type engine_inputs: NetworkInputs
    :param twin_inputs: The DFT twin's network inputs.
    :type twin_inputs: NetworkInputs
    :param engine: Engine name.
    :type engine: str
    :param temperature_k: Ranking temperature in K.
    :type temperature_k: float
    :param cutoff: Smallest yield that counts as a product.
    :type cutoff: float
    :param search_path: search.yaml holding t_obs.
    :type search_path: Path
    :return: One row per swap case.
    :rtype: list[dict[str, Any]]
    """
    own = {(b.state_a, b.state_b): b for b in engine_inputs.barriers}
    swapped = [
        replace(b, dg_act_ev=own[(b.state_a, b.state_b)].dg_act_ev)
        if (b.state_a, b.state_b) in own
        else b
        for b in twin_inputs.barriers
    ]
    states = {
        state: engine_inputs.state_g_ev.get(state, g)
        for state, g in twin_inputs.state_g_ev.items()
    }
    cases = {
        "none": (twin_inputs.state_g_ev, twin_inputs.barriers),
        "barriers": (twin_inputs.state_g_ev, swapped),
        "reaction_energies": (states, twin_inputs.barriers),
        "both": (states, swapped),
    }
    reference = kinetic_yields(
        twin_inputs, *cases["none"], temperature_k, search_path
    )
    rows = []
    for case, (state_g, barriers) in cases.items():
        yields = kinetic_yields(
            twin_inputs, state_g, barriers, temperature_k, search_path
        )
        jac, tau, major, ref_major, same = agreement_tuple(
            yields, reference, cutoff
        )
        rows.append(
            {
                "engine": engine,
                "temperature_k": temperature_k,
                "swapped": case,
                "jaccard": jac,
                "kendall_tau": tau,
                "major_product": major,
                "twin_major_product": ref_major,
                "same_major_product": same,
            }
        )
    return rows


def noise_rows(
    twin_inputs: NetworkInputs,
    engine: str,
    engine_mae_kcal: float | None,
    temperature_k: float,
    cutoff: float,
    search_path: Path,
    draws: int,
) -> list[dict[str, Any]]:
    """
    E5 noise budget on one twin.

    Barrierless arrows keep their zero barrier. Each noise level has its
    own seed, so a row can be recomputed alone. A draw that neither LSODA
    nor Radau can solve is counted as unsolved and left out of the
    fractions (4 of 5,000 draws at 600 K on hcho_nh3).

    :param twin_inputs: The DFT twin's network inputs.
    :type twin_inputs: NetworkInputs
    :param engine: Engine whose twin this is.
    :type engine: str
    :param engine_mae_kcal: The engine's mean absolute barrier error.
    :type engine_mae_kcal: float | None
    :param temperature_k: Ranking temperature in K.
    :type temperature_k: float
    :param cutoff: Smallest yield that counts as a product.
    :type cutoff: float
    :param search_path: search.yaml holding t_obs.
    :type search_path: Path
    :param draws: Draws per noise level.
    :type draws: int
    :return: One row per noise level.
    :rtype: list[dict[str, Any]]
    """
    states, barriers = twin_inputs.state_g_ev, twin_inputs.barriers
    reference = kinetic_yields(
        twin_inputs, states, barriers, temperature_k, search_path
    )
    ref_major = major_product(reference, cutoff)
    ref_top = top_set(reference, cutoff)
    rows = []
    for level, sigma in enumerate(NOISE_KCAL):
        rng = np.random.default_rng(level)
        major_changed = top_changed = unsolved = 0
        for _ in range(draws):
            noise = rng.normal(0.0, sigma, len(barriers)) * KCAL_MOL_EV
            noisy = [
                b if b.barrierless else replace(b, dg_act_ev=b.dg_act_ev + d)
                for b, d in zip(barriers, noise, strict=True)
            ]
            try:
                yields = kinetic_yields(
                    twin_inputs, states, noisy, temperature_k, search_path
                )
            except RuntimeError:
                unsolved += 1
                continue
            major_changed += major_product(yields, cutoff) != ref_major
            top_changed += top_set(yields, cutoff) != ref_top
        solved = max(draws - unsolved, 1)
        rows.append(
            {
                "engine": engine,
                "temperature_k": temperature_k,
                "sigma_kcal": sigma,
                "draws": draws,
                "unsolved": unsolved,
                "major_changed": round(major_changed / solved, 3),
                "top3_changed": round(top_changed / solved, 3),
                "engine_barrier_mae_kcal": engine_mae_kcal,
            }
        )
    return rows


def barrier_mae(compare_csv: Path) -> dict[str, float]:
    """
    Mean absolute barrier error against DFT per engine.

    :param compare_csv: The system's dft_compare.csv.
    :type compare_csv: Path
    :return: MAE in kcal/mol per engine.
    :rtype: dict[str, float]
    """
    errors: dict[str, list[float]] = {}
    with compare_csv.open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["barrier_error"]:
                errors.setdefault(row["engine"], []).append(
                    abs(float(row["barrier_error"]))
                )
    return {engine: round(fmean(vals), 2) for engine, vals in errors.items()}


def write_rows(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    """
    Write rows as CSV with the union of their keys as header.

    :param path: Output path.
    :type path: Path
    :param rows: Rows to write.
    :type rows: Sequence[Mapping[str, Any]]
    """
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def build_parser() -> argparse.ArgumentParser:
    """
    Build the command line parser.

    :return: Configured argument parser.
    :rtype: argparse.ArgumentParser
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--system", action="append", dest="systems")
    parser.add_argument("--draws", type=int, default=200)
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument(
        "--candidates-dir", type=Path, default=Path("candidates")
    )
    parser.add_argument("--systems-dir", type=Path, default=Path("systems"))
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument(
        "--search", type=Path, default=Path("configs/search.yaml")
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """
    Write the five comparison tables for every system.

    :param argv: Command line arguments, or None for sys.argv.
    :type argv: Sequence[str] | None
    :return: Exit code.
    :rtype: int
    """
    args = build_parser().parse_args(argv)
    cutoff = load_yield_cutoff(args.search)
    engines = list(DEFAULT_ENGINES)
    for system in args.systems or DEFAULT_SYSTEMS:
        candidate_set = load_candidates(args.candidates_dir / system)
        temps = load_thermo_temperatures(
            args.systems_dir / system / "system.yaml"
        )
        networks = engines + [f"dft_{engine}" for engine in engines]
        ranks = {
            name: load_engine_ranks(args.results_dir, system, name)
            for name in networks
        }
        checks = args.data_dir / system / "checks"
        mae = barrier_mae(checks / "dft_compare.csv")
        tables: dict[str, list[dict[str, Any]]] = {
            "network_yields.csv": [],
            "network_agreement.csv": [],
            "network_rankers.csv": [],
            "network_swap.csv": [],
            "network_noise.csv": [],
        }
        for temp in temps:
            for name in networks:
                tables["network_yields.csv"] += yield_rows(
                    ranks[name], name, temp, cutoff
                )
            tables["network_agreement.csv"] += agreement_rows(
                ranks, engines, temp, cutoff
            )
            for engine in engines:
                twin = f"dft_{engine}"
                tables["network_rankers.csv"] += [
                    {"twin": twin, "temperature_k": temp, **row}
                    for row in ranker_agreement(ranks[twin], temp)
                ]
                _, own = build_engine_network(
                    candidate_set,
                    make_refine_paths(args.results_dir, system, engine),
                    temp,
                )
                _, ref = build_engine_network(
                    candidate_set,
                    make_refine_paths(args.results_dir, system, twin),
                    temp,
                )
                tables["network_swap.csv"] += swap_rows(
                    own, ref, engine, temp, cutoff, args.search
                )
                tables["network_noise.csv"] += noise_rows(
                    ref,
                    engine,
                    mae.get(engine),
                    temp,
                    cutoff,
                    args.search,
                    args.draws,
                )
            print(system, temp, "done", flush=True)
        for name, rows in tables.items():
            write_rows(checks / name, rows)
    return 0


if __name__ == "__main__":
    sys.exit(main())
