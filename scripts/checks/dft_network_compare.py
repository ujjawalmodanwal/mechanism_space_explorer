"""
Every network against the DFT network of the small systems (review,
2026-12-07).

dft_saddles.py refines the three small systems with DFT, starting from the
engines' saddle points, so results/refine/<system>/dft/ holds a network
with DFT geometries, energies and frequencies throughout; ``nrnet rank
--engine dft`` writes its ranks to results/rank/<system>/dft/. This script
compares each engine's own network and its DFT-rescored copy with that DFT
network (same main product or not) and lists the DFT network's yields.
Writes data/<system>/checks/dft_network_agreement.csv and
dft_network_yields.csv.

    PYTHONPATH=src:scripts/checks .venv/bin/python \\
        scripts/checks/dft_network_compare.py
"""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from network_compare import write_rows, yield_rows

from nrnet.evaluate import (
    load_engine_ranks,
    load_yield_cutoff,
    network_agreement,
)
from nrnet.refine import load_thermo_temperatures

SYSTEMS: tuple[str, ...] = ("hcooh", "hcooh_h2o", "hcho_nh3")
ENGINES: tuple[str, ...] = ("xtb", "uma", "mace", "aimnet", "ani1xnr")
REFERENCE = "dft"


def build_parser() -> argparse.ArgumentParser:
    """
    Build the command line parser.

    :return: Configured parser.
    :rtype: argparse.ArgumentParser
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--system", action="append", dest="systems")
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--systems-dir", type=Path, default=Path("systems"))
    parser.add_argument(
        "--search", type=Path, default=Path("configs/search.yaml")
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """
    Write the agreement and yield tables of every small system.

    :param argv: Optional argument list.
    :type argv: Sequence[str] or None
    :return: 0.
    :rtype: int
    """
    args = build_parser().parse_args(argv)
    cutoff = load_yield_cutoff(args.search)
    networks = [*ENGINES, *(f"dft_{engine}" for engine in ENGINES)]
    for system in args.systems or SYSTEMS:
        temps = load_thermo_temperatures(
            args.systems_dir / system / "system.yaml"
        )
        ranks = {
            name: load_engine_ranks(args.results_dir, system, name)
            for name in [*networks, REFERENCE]
        }
        agreement, yields = [], []
        for temp in temps:
            yields += yield_rows(ranks[REFERENCE], REFERENCE, temp, cutoff)
            for name in networks:
                row = network_agreement(
                    ranks[name], ranks[REFERENCE], temp, cutoff
                )
                agreement.append(
                    {
                        "network": name,
                        "reference": REFERENCE,
                        "temperature_k": temp,
                        **row,
                    }
                )
        checks = args.data_dir / system / "checks"
        write_rows(checks / "dft_network_agreement.csv", agreement)
        write_rows(checks / "dft_network_yields.csv", yields)
        for row in agreement:
            print(
                system,
                row["temperature_k"],
                row["network"],
                row.get("same_major_product"),
                row.get("major_product"),
                row.get("reference_major_product"),
                sep="\t",
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
