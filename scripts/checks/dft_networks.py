"""
One DFT reference network per engine, built from single points (D24).

For each system and engine, copies the engine's refine records into
results/refine/<system>/dft_<engine>/ and swaps every electronic energy
for the DFT single point on the same stored geometry
(results/dft_sp). The engine's own thermal correction, G - E at each
ranking temperature, is kept, as PLAN D23 has set. Where the open-shell
check (dft_open_shell.py) has an ok row, the lower of the closed- and
open-shell energies is used.

The twin has the engine's arrows and shapes, so `nrnet rank --engine
dft_<engine>` ranks a network that differs from the engine's only in
its energies. A molecule without a DFT energy is marked ``no_dft`` and
its reactions drop out as ``species_not_ok``; a confirmed saddle without
one is marked ``no_dft`` and drops out as ``no_ts``.
"""

import argparse
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from dft_open_shell import lowest_dft_rows
from dft_single_points import DEFAULT_ENGINES, DEFAULT_SYSTEMS

from nrnet.store import latest_rows, make_refine_paths, write_jsonl
from nrnet.ts_search import TSStatus

__all__ = [
    "NO_DFT",
    "build_parser",
    "dft_energies_ev",
    "main",
    "twin_reaction",
    "twin_species",
    "write_twin",
]

NO_DFT: str = "no_dft"


def dft_energies_ev(
    results_dir: Path, system: str, engine: str
) -> dict[str, float]:
    """
    Map each structure uid to its lowest ok DFT energy in eV.

    :param results_dir: Root results directory.
    :type results_dir: Path
    :param system: System name.
    :type system: str
    :param engine: Engine whose structures were computed.
    :type engine: str
    :return: Energy per uid (``ts:<id>`` or ``species:<key>``).
    :rtype: dict[str, float]
    """
    return {
        uid: row["energy_ev"]
        for uid, row in lowest_dft_rows(results_dir, system, engine).items()
        if row["ok"]
    }


def shifted(
    g_ev: Mapping[str, float], old_ev: float, new_ev: float
) -> dict[str, float]:
    """
    Move every free energy by the change in electronic energy.

    :param g_ev: Free energy per temperature label, engine values.
    :type g_ev: Mapping[str, float]
    :param old_ev: Engine electronic energy.
    :type old_ev: float
    :param new_ev: DFT electronic energy.
    :type new_ev: float
    :return: Free energy per temperature label on the DFT energy.
    :rtype: dict[str, float]
    """
    return {label: g + new_ev - old_ev for label, g in g_ev.items()}


def twin_species(
    row: Mapping[str, Any], energies: Mapping[str, float]
) -> dict[str, Any]:
    """
    DFT version of one species record.

    :param row: Engine species record.
    :type row: Mapping[str, Any]
    :param energies: DFT energy per uid in eV.
    :type energies: Mapping[str, float]
    :return: Record with DFT energies, or marked ``no_dft``.
    :rtype: dict[str, Any]
    """
    twin = dict(row)
    if row["status"] != "ok":
        return twin
    dft = energies.get(f"species:{row['key']}")
    if dft is None:
        twin["status"] = NO_DFT
        return twin
    twin["g_ev"] = shifted(row["g_ev"], row["energy_ev"], dft)
    twin["energy_ev"] = dft
    return twin


def twin_reaction(
    row: Mapping[str, Any], energies: Mapping[str, float]
) -> dict[str, Any]:
    """
    DFT version of one reaction record.

    Only a confirmed saddle carries an energy; other records are copied.

    :param row: Engine reaction record.
    :type row: Mapping[str, Any]
    :param energies: DFT energy per uid in eV.
    :type energies: Mapping[str, float]
    :return: Record with the DFT saddle energy, or marked ``no_dft``.
    :rtype: dict[str, Any]
    """
    twin = dict(row)
    if row["status"] != TSStatus.confirmed:
        return twin
    dft = energies.get(f"ts:{row['reaction_id']}")
    if dft is None:
        twin["status"] = NO_DFT
        return twin
    twin["g_ts_ev"] = shifted(row["g_ts_ev"], row["ts_energy_ev"], dft)
    twin["ts_energy_ev"] = dft
    return twin


def write_twin(results_dir: Path, system: str, engine: str) -> dict[str, int]:
    """
    Write the DFT twin of one engine's refine records.

    :param results_dir: Root results directory.
    :type results_dir: Path
    :param system: System name.
    :type system: str
    :param engine: Engine to copy.
    :type engine: str
    :return: Counts of DFT-ready and ``no_dft`` records.
    :rtype: dict[str, int]
    """
    source = make_refine_paths(results_dir, system, engine)
    target = make_refine_paths(results_dir, system, f"dft_{engine}")
    energies = dft_energies_ev(results_dir, system, engine)
    species = [
        twin_species(row, energies)
        for row in latest_rows(source.species_jsonl, "key").values()
    ]
    reactions = [
        twin_reaction(row, energies)
        for row in latest_rows(source.reactions_jsonl, "reaction_id").values()
    ]
    write_jsonl(target.species_jsonl, species)
    write_jsonl(target.reactions_jsonl, reactions)
    return {
        "species_ok": sum(row["status"] == "ok" for row in species),
        "species_no_dft": sum(row["status"] == NO_DFT for row in species),
        "saddles_ok": sum(
            row["status"] == TSStatus.confirmed for row in reactions
        ),
        "saddles_no_dft": sum(row["status"] == NO_DFT for row in reactions),
    }


def build_parser() -> argparse.ArgumentParser:
    """
    Build the command line parser.

    :return: Configured argument parser.
    :rtype: argparse.ArgumentParser
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--system", action="append", dest="systems")
    parser.add_argument("--engine", action="append", dest="engines")
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """
    Write every requested twin and print its counts.

    :param argv: Command line arguments, or None for sys.argv.
    :type argv: Sequence[str] | None
    :return: Exit code.
    :rtype: int
    """
    args = build_parser().parse_args(argv)
    for system in args.systems or DEFAULT_SYSTEMS:
        for engine in args.engines or DEFAULT_ENGINES:
            counts = write_twin(args.results_dir, system, engine)
            print(system, f"dft_{engine}", counts, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
