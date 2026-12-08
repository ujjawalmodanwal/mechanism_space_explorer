"""
DFT saddle points started from the engines' saddles (review, 2026-12-07).

The DFT-rescored networks keep each engine's geometries, and on the
GFN2-xTB, AIMNet2-NSE and ANI-1xnr saddles the DFT force is 1-3 eV/A. This
script finds saddle points on the DFT surface itself for the small systems,
starting from every engine's confirmed saddle, and counts the ORCA runs
each start costs.

It runs the normal refine stages with the ``dft`` engine, so the species
are relaxed and vibrated with DFT and the results land in
results/refine/<system>/dft/ like any engine's. Only the reaction search
is replaced: no band, one search per seed (endpoints, Sella, frequencies,
end check), in the order UMA, MACE-OMol25, AIMNet2-NSE, GFN2-xTB, ANI-1xnr.
Relaxed endpoints are reused by later seeds of the same pair. A later seed
whose saddle lands within 0.02 kcal/mol of an earlier confirmed saddle
stops after the Sella step, since its frequencies and end check would
repeat. Every seed appends one row, with its ORCA runs per stage, to
results/dft_saddles/<system>/seeds.jsonl. Refine skips finished reactions
and species, so a stopped run can be restarted, and --reaction splits a
system's reactions over several processes. An ORCA run that fails (an SCF
not converged, or a crash) is repeated once from a fresh guess with up to
500 cycles; a seed whose runs still fail is logged as engine_error, and the
run goes on with the next seed.

Run from the repository root, with ORCA and OpenMPI set up as in README:

    PYTHONPATH=src .venv/bin/python scripts/checks/dft_saddles.py \\
        --system hcooh --system hcooh_h2o
"""

import argparse
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from subprocess import CalledProcessError
from typing import Any

import numpy as np
from ase import Atoms
from ase.build import minimize_rotation_and_translation
from ase.calculators.calculator import CalculationFailed
from ase.calculators.orca import ORCA, OrcaProfile
from ase.io import ParseError
from ase.units import kcal, mol

import nrnet.refine as refine_module
from nrnet.engines import (
    ENGINE_LOADERS,
    EngineSettings,
    UnsupportedSpecies,
    orca_blocks,
    orca_command,
    orca_directory,
    orca_simple_input,
)
from nrnet.nanoreactor.candidates import Candidate
from nrnet.refine import build_refine_job, load_seeds, run_refine_stages
from nrnet.store import append_jsonl
from nrnet.ts_search import (
    SearchSettings,
    SearchState,
    TSResult,
    TSSeed,
    TSStatus,
    confirm_step,
    frequency_step,
    relax_endpoints_step,
    result_from_state,
    saddle_step,
    seed_step,
)

SYSTEMS: tuple[str, ...] = ("hcooh", "hcooh_h2o", "hcho_nh3")
SEED_ORDER: tuple[str, ...] = ("uma", "mace", "aimnet", "xtb", "ani1xnr")
SAME_SADDLE_EV: float = 0.02 * kcal / mol
ORCA_FAILURES = (CalculationFailed, CalledProcessError, ParseError)
Step = Callable[[SearchState], TSStatus | None]


@dataclass(slots=True)
class CallCounter:
    """
    Number of ORCA runs the DFT engine has made in this process, and how
    many of them were retries after a failed run.
    """

    calls: int = 0
    retries: int = 0


COUNTER = CallCounter()


class CountedORCA(ORCA):
    """
    ORCA calculator that adds one to COUNTER per run.

    Each run starts its SCF from the previous run's orbitals (orca.gbw,
    ORCA's AutoStart). After a large geometry step this guess can keep the
    SCF from converging in ORCA's 125 cycles; ORCA then stops without an
    error code and ASE raises ParseError on reading. AutoTRAH is off with
    the VV10 term of wB97M-V. Rarely, mpirun itself crashes and ORCA exits
    with an error code (CalledProcessError). Either way the run is repeated
    once from a fresh guess with up to 500 cycles before the error is
    passed on.
    """

    def calculate(self, *args: Any, **kwargs: Any) -> None:
        """
        Run ORCA once and count the run; repeat it once after a failure.

        :param args: Positional arguments of ORCA.calculate.
        :type args: Any
        :param kwargs: Keyword arguments of ORCA.calculate.
        :type kwargs: Any
        :return: None.
        :rtype: None
        """
        COUNTER.calls += 1
        try:
            super().calculate(*args, **kwargs)
        except (CalledProcessError, ParseError) as err:
            COUNTER.calls += 1
            COUNTER.retries += 1
            print(f"Retry in {self.directory} after {err!r}", flush=True)
            (self.directory / "orca.gbw").unlink(missing_ok=True)
            blocks = self.parameters["orcablocks"]
            self.parameters["orcablocks"] = f"{blocks}\n%scf MaxIter 500 end"
            try:
                super().calculate(*args, **kwargs)
            finally:
                self.parameters["orcablocks"] = blocks


def load_counted_dft(settings: EngineSettings, multiplicity: int) -> ORCA:
    """
    Build the study's ORCA calculator with run counting.

    :param settings: DFT engine settings.
    :type settings: EngineSettings
    :param multiplicity: Spin multiplicity of the structure.
    :type multiplicity: int
    :return: Counting ORCA calculator.
    :rtype: ORCA
    """
    return CountedORCA(
        profile=OrcaProfile(command=orca_command()),
        directory=orca_directory(settings),
        charge=0,
        mult=multiplicity,
        orcasimpleinput=orca_simple_input(settings),
        orcablocks=orca_blocks(settings),
    )


def counted(
    step: Step, state: SearchState, calls: dict[str, int], name: str
) -> TSStatus | None:
    """
    Run one search step and store its ORCA runs under a stage name.

    :param step: Search step from nrnet.ts_search.
    :type step: Step
    :param state: Search state.
    :type state: SearchState
    :param calls: ORCA runs per stage, updated in place.
    :type calls: dict[str, int]
    :param name: Stage name.
    :type name: str
    :return: The step's status, None to continue.
    :rtype: TSStatus or None
    """
    before = COUNTER.calls
    try:
        return step(state)
    finally:
        calls[name] = COUNTER.calls - before


def rmsd_after_fit(reference: Atoms, moved: Atoms) -> float:
    """
    RMSD of two geometries of the same atoms after the best rigid fit.

    :param reference: Geometry to fit onto.
    :type reference: Atoms
    :param moved: Geometry with the same atom order.
    :type moved: Atoms
    :return: RMSD in Angstrom.
    :rtype: float
    """
    fitted = moved.copy()
    minimize_rotation_and_translation(reference, fitted)
    diff = fitted.positions - reference.positions
    return float(np.sqrt((diff**2).sum(axis=1).mean()))


def system_seeds(results_dir: Path, system: str) -> dict[str, list[TSSeed]]:
    """
    Confirmed saddles of every engine per reaction, in SEED_ORDER.

    :param results_dir: Root results directory.
    :type results_dir: Path
    :param system: System name.
    :type system: str
    :return: Seeds per reaction id.
    :rtype: dict[str, list[TSSeed]]
    """
    per_engine = {e: load_seeds(results_dir, system, e) for e in SEED_ORDER}
    ids = sorted({rid for seeds in per_engine.values() for rid in seeds})
    return {
        rid: [per_engine[e][rid] for e in SEED_ORDER if rid in per_engine[e]]
        for rid in ids
    }


@dataclass(slots=True)
class SeededSearch:
    """
    Stand-in for ts_search.search_candidate: seeds only, no band.

    :param system: System name, written into each log row.
    :param seeds: Seeds per reaction id, in SEED_ORDER.
    :param log_path: JSONL file that receives one row per seed.
    :param max_seeds: Seeds tried per reaction.
    :param endpoints: Relaxed endpoints per (reaction id, pair index).
    """

    system: str
    seeds: dict[str, list[TSSeed]]
    log_path: Path
    max_seeds: int = len(SEED_ORDER)
    endpoints: dict[tuple[str, int], tuple] = field(default_factory=dict)

    def __call__(
        self,
        candidate: Candidate,
        engine_settings: EngineSettings,
        search_settings: SearchSettings,
        seed: TSSeed | None,
    ) -> list[TSResult]:
        """
        Search one reaction from each of its seeds.

        :param candidate: Frozen reaction.
        :type candidate: Candidate
        :param engine_settings: DFT engine settings.
        :type engine_settings: EngineSettings
        :param search_settings: Search settings.
        :type search_settings: SearchSettings
        :param seed: Ignored; the seeds come from every engine.
        :type seed: TSSeed or None
        :return: Results of every seed searched in full.
        :rtype: list[TSResult]
        """
        results: list[TSResult] = []
        reference: float | None = None
        for item in self.seeds.get(candidate.reaction_id, [])[: self.max_seeds]:
            res, row = self.attempt(
                candidate, item, engine_settings, search_settings, reference
            )
            append_jsonl(self.log_path, row)
            if res is None:
                continue
            results.append(res)
            if reference is None and res.status == TSStatus.confirmed:
                reference = res.ts_energy_ev
        return results

    def endpoints_stage(
        self, reaction_id: str, state: SearchState, calls: dict[str, int]
    ) -> TSStatus | None:
        """
        Relax the pair's endpoints once and reuse them for later seeds.

        :param reaction_id: Reaction id.
        :type reaction_id: str
        :param state: Search state of this seed.
        :type state: SearchState
        :param calls: ORCA runs per stage, updated in place.
        :type calls: dict[str, int]
        :return: Failure status, or None to continue.
        :rtype: TSStatus or None
        """
        key = (reaction_id, state.pair_index)
        if key not in self.endpoints:
            try:
                status = counted(
                    relax_endpoints_step, state, calls, "endpoints"
                )
            except ORCA_FAILURES as err:
                status, state.note = TSStatus.engine_error, str(err)
            self.endpoints[key] = (
                status,
                state.relaxed_reactant,
                state.relaxed_product,
                state.reactant_energy_ev,
                state.product_energy_ev,
                state.note,
            )
            return status
        status, reactant, product, e_reactant, e_product, note = self.endpoints[
            key
        ]
        state.relaxed_reactant = None if reactant is None else reactant.copy()
        state.relaxed_product = None if product is None else product.copy()
        state.reactant_energy_ev = e_reactant
        state.product_energy_ev = e_product
        state.note = note
        calls["endpoints"] = 0
        return status

    def attempt(
        self,
        candidate: Candidate,
        seed: TSSeed,
        engine_settings: EngineSettings,
        search_settings: SearchSettings,
        reference_ev: float | None,
    ) -> tuple[TSResult | None, dict[str, Any]]:
        """
        Search one reaction from one seed and describe the attempt.

        :param candidate: Frozen reaction.
        :type candidate: Candidate
        :param seed: Saddle of one engine.
        :type seed: TSSeed
        :param engine_settings: DFT engine settings.
        :type engine_settings: EngineSettings
        :param search_settings: Search settings.
        :type search_settings: SearchSettings
        :param reference_ev: Energy of the first confirmed DFT saddle of
            this reaction, or None.
        :type reference_ev: float or None
        :return: The result (None when it repeats the reference saddle)
            and its log row.
        :rtype: tuple[TSResult or None, dict[str, Any]]
        """
        pair = candidate.pairs[seed.pair_index]
        state = SearchState(
            pair, seed.pair_index, engine_settings, search_settings
        )
        state.seed = seed.atoms
        calls: dict[str, int] = {}
        started, same, status = time.monotonic(), False, None
        retries = COUNTER.retries
        try:
            status = self.endpoints_stage(candidate.reaction_id, state, calls)
            if status is None:
                seed_step(state)
                status = counted(saddle_step, state, calls, "saddle")
            if status is None and reference_ev is not None:
                same = abs(state.ts_energy_ev - reference_ev) < SAME_SADDLE_EV
            if status is None and not same:
                status = counted(frequency_step, state, calls, "frequency")
            if status is None and not same:
                status = counted(confirm_step, state, calls, "confirm")
        except UnsupportedSpecies:
            status = TSStatus.unsupported
        except ORCA_FAILURES as err:
            status, state.note = TSStatus.engine_error, str(err)
        row = {
            "system": self.system,
            "reaction_id": candidate.reaction_id,
            "seed_engine": seed.engine,
            "pair_index": seed.pair_index,
            "status": "same_saddle" if same else str(status),
            "ts_energy_ev": state.ts_energy_ev,
            "reactant_energy_ev": state.reactant_energy_ev,
            "product_energy_ev": state.product_energy_ev,
            "imaginary_cm": state.imaginary_cm,
            "rmsd_from_seed_ang": (
                None
                if state.ts_atoms is None
                else rmsd_after_fit(seed.atoms, state.ts_atoms)
            ),
            **{f"calls_{name}": count for name, count in calls.items()},
            "calls_total": sum(calls.values()),
            "scf_retries": COUNTER.retries - retries,
            "wall_s": round(time.monotonic() - started, 1),
            "note": state.note,
        }
        if same:
            return None, row
        return result_from_state(state, status), row


def build_parser() -> argparse.ArgumentParser:
    """
    Build the command line parser.

    :return: Configured parser.
    :rtype: argparse.ArgumentParser
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--system", action="append", dest="systems")
    parser.add_argument(
        "--reaction",
        action="append",
        dest="reactions",
        help="search only these reaction ids (repeatable)",
    )
    parser.add_argument("--max-seeds", type=int, default=len(SEED_ORDER))
    parser.add_argument("--nprocs", type=int, default=4)
    parser.add_argument("--maxcore-mb", type=int, default=1500)
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """
    Refine the chosen systems with DFT, starting from the engines' saddles.

    :param argv: Optional argument list.
    :type argv: Sequence[str] or None
    :return: 0.
    :rtype: int
    """
    args = build_parser().parse_args(argv)
    ENGINE_LOADERS["dft"] = load_counted_dft
    for system in args.systems or SYSTEMS:
        seeds = {
            rid: items
            for rid, items in system_seeds(args.results_dir, system).items()
            if items and (not args.reactions or rid in args.reactions)
        }
        if not seeds:
            continue
        job = build_refine_job(
            system,
            "dft",
            refine_module.DEFAULT_SYSTEMS_DIR,
            refine_module.DEFAULT_CANDIDATES_DIR,
            args.results_dir,
            refine_module.DEFAULT_ENGINES_CONFIG,
            refine_module.DEFAULT_SEARCH_CONFIG,
            reactions=list(seeds),
        )
        job.engine_settings.extra.update(
            nprocs=args.nprocs, maxcore_mb=args.maxcore_mb
        )
        log_path = args.results_dir / "dft_saddles" / system / "seeds.jsonl"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        refine_module.search_candidate = SeededSearch(
            system, seeds, log_path, args.max_seeds
        )
        print(f"{system}: {len(seeds)} reactions with seeds", flush=True)
        run_refine_stages(job)
    return 0


if __name__ == "__main__":
    sys.exit(main())
