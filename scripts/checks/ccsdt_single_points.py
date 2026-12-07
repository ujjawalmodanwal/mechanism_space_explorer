"""
DLPNO-CCSD(T) single points for the known reactions (study B, D25).

For each benchmark reaction, takes one engine's stored saddle and the
stored reacting molecules (UMA by default; the next engine in the list
when UMA has no confirmed saddle) and runs ORCA at a coupled-cluster
level on each geometry as stored. The reference does not come from the
OMol25 functional, so it also tests UMA and MACE, whose training data
share the DFT level of PLAN D23.

Rows go to results/ccsdt_sp/<system>/<engine>/points.jsonl (an ok row
is skipped on the next run); ORCA files stay in runs/ccsdt_sp/. The
summary, data/benchmark/ccsdt_compare.csv, gives the coupled-cluster
barrier and reaction energy, the DFT ones on the same structures, and
every engine's own values from dft_compare.csv.
"""

import argparse
import csv
import re
import shutil
import sys
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from ase.units import Hartree, kcal, mol
from dft_single_points import (
    DEFAULT_ENGINES,
    PointJob,
    keep_outputs,
    last_frames,
    points_path,
)
from orca_benchmark import (
    execute_orca_run,
    extract_last_error,
    format_atom_lines,
    parse_final_energy,
    parse_orca_run_seconds,
)

from nrnet.chem import multiplicity
from nrnet.engines import orca_command
from nrnet.nanoreactor.candidate_store import load_candidates
from nrnet.nanoreactor.candidates import Candidate
from nrnet.store import append_jsonl, latest_rows, make_refine_paths
from nrnet.ts_search import TSStatus

__all__ = [
    "BENCHMARK",
    "DEFAULT_METHOD",
    "benchmark_jobs",
    "build_parser",
    "ccsdt_input",
    "ccsdt_path",
    "compare_rows",
    "correlated_pairs",
    "find_candidate",
    "main",
    "parse_t1_diagnostic",
    "run_ccsdt",
]

# (system, reaction id, name). Names follow the literature where one
# exists; the rest name the step.
BENCHMARK: tuple[tuple[str, str, str], ...] = (
    ("hcooh", "R001", "HCOOH decarboxylation"),
    ("hcooh", "R002", "HCOOH dehydration"),
    ("hcooh_h2o", "R002", "HCOOH decarboxylation, water-assisted"),
    ("hcho_nh3", "R004", "HCHO + NH3 to aminomethanol"),
    ("hcho_nh3", "R013", "aminomethanol dehydration"),
    ("hcho_nh3", "R006", "HCHO to CO + H2"),
    ("cpd_ma", "R038", "Diels-Alder endo"),
    ("cpd_ma", "R008", "Diels-Alder exo"),
)
DEFAULT_METHOD: str = (
    "DLPNO-CCSD(T) def2-TZVPP def2-TZVPP/C def2/JK RIJK TightPNO TightSCF"
)
STRUCTURE_ENGINES: tuple[str, ...] = ("uma", "mace")
KCAL_PER_EH: float = Hartree / (kcal / mol)


def ccsdt_path(results_dir: Path, system: str, engine: str) -> Path:
    """
    Path of the coupled-cluster points file for one system and engine.

    :param results_dir: Root results directory.
    :type results_dir: Path
    :param system: System name.
    :type system: str
    :param engine: Engine whose structures were computed.
    :type engine: str
    :return: Path to points.jsonl.
    :rtype: Path
    """
    return results_dir / "ccsdt_sp" / system / engine / "points.jsonl"


def structure_engine(
    results_dir: Path, system: str, reaction_id: str
) -> str | None:
    """
    First engine in STRUCTURE_ENGINES with a confirmed saddle.

    :param results_dir: Root results directory.
    :type results_dir: Path
    :param system: System name.
    :type system: str
    :param reaction_id: Reaction id.
    :type reaction_id: str
    :return: Engine name, or None when no listed engine has the saddle.
    :rtype: str | None
    """
    for engine in STRUCTURE_ENGINES:
        paths = make_refine_paths(results_dir, system, engine)
        row = latest_rows(paths.reactions_jsonl, "reaction_id").get(
            reaction_id, {}
        )
        if row.get("status") == TSStatus.confirmed:
            return engine
    return None


def find_candidate(
    candidates_dir: Path, system: str, reaction_id: str
) -> Candidate:
    """
    Load one frozen reaction.

    :param candidates_dir: Root folder of the frozen candidate sets.
    :type candidates_dir: Path
    :param system: System name.
    :type system: str
    :param reaction_id: Reaction id.
    :type reaction_id: str
    :return: The frozen candidate.
    :rtype: Candidate
    """
    return next(
        cand
        for cand in load_candidates(candidates_dir / system).candidates
        if cand.reaction_id == reaction_id
    )


def benchmark_jobs(results_dir: Path, candidates_dir: Path) -> list[PointJob]:
    """
    The saddle and reacting molecules of every benchmark reaction.

    A molecule shared by two reactions of one system is listed once.

    :param results_dir: Root results directory.
    :type results_dir: Path
    :param candidates_dir: Root folder of the frozen candidate sets.
    :type candidates_dir: Path
    :return: Jobs in benchmark order, saddle first per reaction.
    :rtype: list[PointJob]
    """
    jobs: dict[tuple[str, str, str], PointJob] = {}
    for system, rid, _ in BENCHMARK:
        engine = structure_engine(results_dir, system, rid)
        if engine is None:
            continue
        paths = make_refine_paths(results_dir, system, engine)
        saddles = last_frames(paths.ts_extxyz, "reaction_id")
        molecules = last_frames(paths.species_extxyz, "key")
        jobs[(system, engine, f"ts:{rid}")] = PointJob(
            system, engine, "ts", rid, "SP", saddles[rid]
        )
        candidate = find_candidate(candidates_dir, system, rid)
        for key in (*candidate.reactant_keys, *candidate.product_keys):
            jobs[(system, engine, f"species:{key}")] = PointJob(
                system, engine, "species", key, "SP", molecules[key]
            )
    return list(jobs.values())


def correlated_pairs(job: PointJob) -> int:
    """
    Number of valence orbital pairs a frozen-core calculation correlates.

    ORCA's coupled-cluster module needs at least one pair per process;
    H2 has only one.

    :param job: Structure to compute; closed-shell.
    :type job: PointJob
    :return: n(n + 1) / 2 for n valence occupied orbitals.
    :rtype: int
    """
    numbers = job.atoms.get_atomic_numbers()
    valence = (int(numbers.sum()) - 2 * int((numbers > 2).sum())) // 2
    return valence * (valence + 1) // 2


def ccsdt_input(
    method: str, nprocs: int, maxcore_mb: int, job: PointJob
) -> str:
    """
    Format a coupled-cluster single point.

    :param method: ORCA simple-input keywords.
    :type method: str
    :param nprocs: Most MPI processes; fewer when the molecule has fewer
        correlated pairs.
    :type nprocs: int
    :param maxcore_mb: Memory per process in megabytes.
    :type maxcore_mb: int
    :param job: Structure to compute.
    :type job: PointJob
    :return: ORCA input text.
    :rtype: str
    """
    header = [
        f"! {method}",
        f"%pal nprocs {min(nprocs, correlated_pairs(job))} end",
        f"%maxcore {maxcore_mb}",
        f"* xyz 0 {multiplicity(job.atoms)}",
    ]
    return "\n".join(header + format_atom_lines(job.atoms) + ["*\n"])


def parse_t1_diagnostic(output: str) -> float | None:
    """
    Read the T1 diagnostic, a flag for multireference character.

    :param output: ORCA standard output.
    :type output: str
    :return: Last T1 diagnostic printed, or None.
    :rtype: float | None
    """
    found = re.findall(r"T1 diagnostic\s*\.*\s*(\d+\.\d+)", output)
    return float(found[-1]) if found else None


def run_ccsdt(
    job: PointJob,
    method: str,
    nprocs: int,
    maxcore_mb: int,
    orca_bin: str,
    scratch_dir: Path,
) -> dict[str, Any]:
    """
    Run one coupled-cluster single point and build its result row.

    :param job: Structure to compute.
    :type job: PointJob
    :param method: ORCA simple-input keywords.
    :type method: str
    :param nprocs: Number of MPI processes.
    :type nprocs: int
    :param maxcore_mb: Memory per process in megabytes.
    :type maxcore_mb: int
    :param orca_bin: Absolute path to ORCA.
    :type orca_bin: str
    :param scratch_dir: Root folder for ORCA runs.
    :type scratch_dir: Path
    :return: Result row for points.jsonl.
    :rtype: dict[str, Any]
    """
    workdir = scratch_dir / job.system / job.engine / f"{job.kind}_{job.ident}"
    if workdir.exists():
        shutil.rmtree(workdir)
    workdir.mkdir(parents=True)
    inp = ccsdt_input(method, nprocs, maxcore_mb, job)
    (workdir / "orca.inp").write_text(inp, encoding="utf-8")
    code, stdout, stderr, wall_s = execute_orca_run(orca_bin, workdir)
    (workdir / "orca.out").write_text(stdout, encoding="utf-8")
    energy_eh = parse_final_energy(stdout)
    ok = (
        code == 0
        and "****ORCA TERMINATED NORMALLY****" in stdout
        and energy_eh is not None
    )
    keep_outputs(workdir, keep_wavefunction=False)
    return {
        "uid": f"{job.kind}:{job.ident}",
        "kind": job.kind,
        "id": job.ident,
        "atoms": len(job.atoms),
        "ok": ok,
        "method": method,
        "energy_eh": energy_eh,
        "t1_diagnostic": parse_t1_diagnostic(stdout),
        "nprocs": nprocs,
        "wall_s": wall_s,
        "orca_run_s": parse_orca_run_seconds(stdout),
        "note": "" if ok else extract_last_error(stdout, stderr),
    }


def side_energy(
    rows: dict[str, dict[str, Any]], uids: Sequence[str], field: str
) -> float | None:
    """
    Sum one energy field over structures, None if any is missing.

    :param rows: Latest row per uid.
    :type rows: dict[str, dict[str, Any]]
    :param uids: Structures to add.
    :type uids: Sequence[str]
    :param field: Energy field in Hartree.
    :type field: str
    :return: Summed energy in Hartree.
    :rtype: float | None
    """
    values = [rows.get(uid, {}).get(field) for uid in uids]
    return None if None in values else sum(values)


def compare_rows(
    results_dir: Path, candidates_dir: Path, data_dir: Path
) -> list[dict[str, Any]]:
    """
    Coupled-cluster, DFT and engine values for every benchmark reaction.

    Barrier is E(saddle) minus E(reacting molecules); reaction energy is
    E(products) minus E(reactants); electronic energies, kcal/mol. Engine
    values are each engine's own, on its own structures.

    :param results_dir: Root results directory.
    :type results_dir: Path
    :param candidates_dir: Root folder of the frozen candidate sets.
    :type candidates_dir: Path
    :param data_dir: Root data folder holding dft_compare.csv per system.
    :type data_dir: Path
    :return: One row per reaction and engine.
    :rtype: list[dict[str, Any]]
    """
    rows: list[dict[str, Any]] = []
    for system, rid, name in BENCHMARK:
        engine = structure_engine(results_dir, system, rid)
        if engine is None:
            continue
        cc = latest_rows(ccsdt_path(results_dir, system, engine), "uid")
        dft = latest_rows(points_path(results_dir, system, engine), "uid")
        candidate = find_candidate(candidates_dir, system, rid)
        left = [f"species:{key}" for key in candidate.reactant_keys]
        right = [f"species:{key}" for key in candidate.product_keys]
        values: dict[str, float | None] = {}
        for label, table in (("ccsdt", cc), ("dft", dft)):
            ts = side_energy(table, [f"ts:{rid}"], "energy_eh")
            react = side_energy(table, left, "energy_eh")
            prod = side_energy(table, right, "energy_eh")
            ready = None not in (ts, react, prod)
            values[f"barrier_{label}"] = (
                round((ts - react) * KCAL_PER_EH, 2) if ready else None
            )
            values[f"reaction_{label}"] = (
                round((prod - react) * KCAL_PER_EH, 2) if ready else None
            )
        t1 = [
            cc.get(uid, {}).get("t1_diagnostic")
            for uid in (f"ts:{rid}", *left, *right)
        ]
        with (data_dir / system / "checks" / "dft_compare.csv").open(
            encoding="utf-8"
        ) as handle:
            own = {
                row["engine"]: row
                for row in csv.DictReader(handle)
                if row["reaction_id"] == rid
            }
        for eng in DEFAULT_ENGINES:
            base = own.get(eng)
            rows.append(
                {
                    "system": system,
                    "reaction_id": rid,
                    "name": name,
                    "structures": engine,
                    **values,
                    "t1_max": max(
                        (v for v in t1 if v is not None), default=None
                    ),
                    "engine": eng,
                    "barrier_engine": base["barrier_engine"] if base else None,
                    "reaction_engine": base["reaction_engine"]
                    if base
                    else None,
                    "barrier_dft_own": base["barrier_dft"] if base else None,
                }
            )
    return rows


def build_parser() -> argparse.ArgumentParser:
    """
    Build the command line parser.

    :return: Configured argument parser.
    :rtype: argparse.ArgumentParser
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", default=DEFAULT_METHOD)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--nprocs", type=int, default=4)
    parser.add_argument("--maxcore-mb", type=int, default=3000)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument(
        "--candidates-dir", type=Path, default=Path("candidates")
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--scratch", type=Path, default=Path("runs/ccsdt_sp"))
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="List the jobs still to run and stop.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """
    Run every pending coupled-cluster point, then write the comparison.

    :param argv: Command line arguments, or None for sys.argv.
    :type argv: Sequence[str] | None
    :return: Exit code, 1 if any ORCA run failed.
    :rtype: int
    """
    args = build_parser().parse_args(argv)
    jobs = [
        job
        for job in benchmark_jobs(args.results_dir, args.candidates_dir)
        if not latest_rows(
            ccsdt_path(args.results_dir, job.system, job.engine), "uid"
        )
        .get(f"{job.kind}:{job.ident}", {})
        .get("ok")
    ][: args.limit]
    print(f"{len(jobs)} jobs pending", flush=True)
    if args.dry_run:
        for job in jobs:
            print(job.system, job.engine, job.kind, job.ident, len(job.atoms))
        return 0
    failed = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(
                run_ccsdt,
                job,
                args.method,
                args.nprocs,
                args.maxcore_mb,
                orca_command(),
                args.scratch,
            ): job
            for job in jobs
        }
        for count, future in enumerate(as_completed(futures), start=1):
            job = futures[future]
            row = future.result()
            append_jsonl(
                ccsdt_path(args.results_dir, job.system, job.engine), row
            )
            failed += not row["ok"]
            print(
                f"[{count}/{len(jobs)}] {job.system} {job.engine} "
                f"{row['uid']} ok={row['ok']} t1={row['t1_diagnostic']} "
                f"wall={row['wall_s']}s {row['note']}",
                flush=True,
            )
    out = args.data_dir / "benchmark" / "ccsdt_compare.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = compare_rows(args.results_dir, args.candidates_dir, args.data_dir)
    with out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(out, flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
