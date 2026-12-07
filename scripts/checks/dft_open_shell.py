"""
Open-shell DFT check on chosen reactions (broken-symmetry singlets).

The closed-shell single points of PLAN D23 can overrate a molecule with
two unpaired electrons (a singlet biradical). For each chosen reaction
and engine, this runs ORCA at the study's DFT level, unrestricted, with
BrokenSym 1,1 on the stored saddle and on each product molecule: ORCA
converges the triplet first, then flips one spin and converges the
broken-symmetry singlet. Both energies and both <S**2> values are kept.

Rows go to results/dft_open_shell/<system>/<engine>/points.jsonl (an ok
row is skipped on the next run). The summary,
data/<system>/checks/dft_open_shell.csv, shifts the closed-shell DFT
barrier and reaction energy of dft_compare.csv by the energy each
structure gains when it may open its shell. The reactants are left
closed-shell.
"""

import argparse
import csv
import re
import shutil
import sys
from collections.abc import Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from ase import Atoms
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
    parse_scf_cycles,
)

from nrnet.chem import multiplicity
from nrnet.engines import load_engine_settings, orca_command
from nrnet.store import append_jsonl, latest_rows, make_refine_paths
from nrnet.ts_search import TSStatus

__all__ = [
    "KCAL_PER_EH",
    "broken_symmetry_input",
    "build_parser",
    "lowest_dft_rows",
    "main",
    "open_shell_jobs",
    "open_shell_path",
    "parse_broken_symmetry",
    "pending_jobs",
    "run_open_shell",
    "summary_rows",
]

KCAL_PER_EH: float = Hartree / (kcal / mol)
BS_LABELS: dict[str, str] = {
    "s2_hs": r"<S\*\*2>\(High-Spin\)\s*=\s*(-?\d+\.\d+)",
    "s2_bs": r"<S\*\*2>\(BrokenSym\)\s*=\s*(-?\d+\.\d+)",
    "e_hs_eh": r"E\(High-Spin\)\s*=\s*(-?\d+\.\d+)\s*Eh",
    "e_bs_eh": r"E\(BrokenSym\)\s*=\s*(-?\d+\.\d+)\s*Eh",
}


def open_shell_path(results_dir: Path, system: str, engine: str) -> Path:
    """
    Path of the open-shell points file for one system and engine.

    :param results_dir: Root results directory.
    :type results_dir: Path
    :param system: System name.
    :type system: str
    :param engine: Engine name.
    :type engine: str
    :return: Path to points.jsonl.
    :rtype: Path
    """
    return results_dir / "dft_open_shell" / system / engine / "points.jsonl"


def lowest_dft_rows(
    results_dir: Path, system: str, engine: str, label: str = "dft_sp"
) -> dict[str, dict[str, Any]]:
    """
    Closed-shell DFT rows, with the broken-symmetry energy where lower.

    A replaced row keeps its closed-shell forces and gains
    ``open_shell: True``. Every DFT energy used downstream (comparison
    tables, twin networks) is read through this one rule.

    :param results_dir: Root results directory.
    :type results_dir: Path
    :param system: System name.
    :type system: str
    :param engine: Engine whose structures were computed.
    :type engine: str
    :param label: Points folder; open-shell rows apply only to dft_sp.
    :type label: str
    :return: Latest row per uid (``ts:<id>`` or ``species:<key>``).
    :rtype: dict[str, dict[str, Any]]
    """
    closed = latest_rows(points_path(results_dir, system, engine, label), "uid")
    opened = (
        latest_rows(open_shell_path(results_dir, system, engine), "uid")
        if label == "dft_sp"
        else {}
    )
    rows: dict[str, dict[str, Any]] = {}
    for uid, row in closed.items():
        bs = opened.get(uid, {})
        lower = row["ok"] and bs.get("ok") and bs["e_bs_eh"] < row["energy_eh"]
        rows[uid] = (
            {
                **row,
                "energy_eh": bs["e_bs_eh"],
                "energy_ev": bs["e_bs_eh"] * Hartree,
                "open_shell": True,
            }
            if lower
            else row
        )
    return rows


def open_shell_jobs(
    results_dir: Path,
    system: str,
    engine: str,
    reaction_ids: Sequence[str],
) -> Iterator[PointJob]:
    """
    Yield the saddle and the product molecules of each chosen reaction.

    A reaction is skipped when the engine has no confirmed saddle for it;
    a product is skipped when the engine has no ok geometry for it.

    :param results_dir: Root results directory.
    :type results_dir: Path
    :param system: System name.
    :type system: str
    :param engine: Engine name.
    :type engine: str
    :param reaction_ids: Reactions to check.
    :type reaction_ids: Sequence[str]
    :return: Iterator of jobs, saddle first.
    :rtype: Iterator[PointJob]
    """
    paths = make_refine_paths(results_dir, system, engine)
    if not paths.reactions_jsonl.is_file():
        return
    reactions = latest_rows(paths.reactions_jsonl, "reaction_id")
    saddles = last_frames(paths.ts_extxyz, "reaction_id")
    species = latest_rows(paths.species_jsonl, "key")
    molecules = last_frames(paths.species_extxyz, "key")
    for rid in reaction_ids:
        row = reactions.get(rid)
        if row is None or row["status"] != TSStatus.confirmed:
            continue
        yield PointJob(system, engine, "ts", rid, "SP", saddles[rid])
        for key in row["signature"][1]:
            if species.get(key, {}).get("status") == "ok":
                yield PointJob(
                    system, engine, "species", key, "SP", molecules[key]
                )


def pending_jobs(
    results_dir: Path,
    system: str,
    engines: Sequence[str],
    reaction_ids: Sequence[str],
) -> list[PointJob]:
    """
    List the open-shell jobs without an ok row yet.

    :param results_dir: Root results directory.
    :type results_dir: Path
    :param system: System name.
    :type system: str
    :param engines: Engines in run order.
    :type engines: Sequence[str]
    :param reaction_ids: Reactions to check.
    :type reaction_ids: Sequence[str]
    :return: Jobs still to run.
    :rtype: list[PointJob]
    """
    jobs: list[PointJob] = []
    for engine in engines:
        done = latest_rows(open_shell_path(results_dir, system, engine), "uid")
        jobs.extend(
            job
            for job in open_shell_jobs(
                results_dir, system, engine, reaction_ids
            )
            if not done.get(f"{job.kind}:{job.ident}", {}).get("ok")
        )
    return jobs


def broken_symmetry_input(
    model: str, scf: str, nprocs: int, maxcore_mb: int, atoms: Atoms
) -> str:
    """
    Format an unrestricted BrokenSym 1,1 single point for a singlet.

    ORCA reads the high-spin multiplicity from the coordinate line, so a
    closed-shell singlet is written as a triplet.

    :param model: Density functional and basis set.
    :type model: str
    :param scf: SCF convergence keyword.
    :type scf: str
    :param nprocs: Number of MPI processes.
    :type nprocs: int
    :param maxcore_mb: Memory per process in megabytes.
    :type maxcore_mb: int
    :param atoms: Geometry; must be a closed-shell singlet.
    :type atoms: Atoms
    :return: ORCA input text.
    :rtype: str
    :raises ValueError: If the structure is not a singlet.
    """
    if multiplicity(atoms) != 1:
        raise ValueError("BrokenSym 1,1 needs a closed-shell singlet")
    header = [
        f"! UKS {model} SP {scf}",
        "%scf BrokenSym 1,1 end",
        f"%pal nprocs {nprocs} end",
        f"%maxcore {maxcore_mb}",
        "* xyz 0 3",
    ]
    return "\n".join(header + format_atom_lines(atoms) + ["*\n"])


def parse_broken_symmetry(output: str) -> dict[str, float | None]:
    """
    Read the triplet and broken-symmetry energies and <S**2> values.

    Also returns Yamaguchi's spin-projected singlet energy,
    (S2_HS E_BS - S2_BS E_HS) / (S2_HS - S2_BS).

    :param output: ORCA standard output.
    :type output: str
    :return: Values keyed as in BS_LABELS, plus ``e_projected_eh``.
    :rtype: dict[str, float | None]
    """
    values: dict[str, float | None] = {}
    for name, pattern in BS_LABELS.items():
        found = re.findall(pattern, output)
        values[name] = float(found[-1]) if found else None
    s2_hs, s2_bs = values["s2_hs"], values["s2_bs"]
    e_hs, e_bs = values["e_hs_eh"], values["e_bs_eh"]
    complete = None not in (s2_hs, s2_bs, e_hs, e_bs)
    values["e_projected_eh"] = (
        (s2_hs * e_bs - s2_bs * e_hs) / (s2_hs - s2_bs) if complete else None
    )
    return values


def run_open_shell(
    job: PointJob,
    model: str,
    scf: str,
    nprocs: int,
    maxcore_mb: int,
    orca_bin: str,
    scratch_dir: Path,
) -> dict[str, Any]:
    """
    Run one broken-symmetry single point and build its result row.

    :param job: Structure to compute.
    :type job: PointJob
    :param model: Density functional and basis set.
    :type model: str
    :param scf: SCF convergence keyword.
    :type scf: str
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
    inp = broken_symmetry_input(model, scf, nprocs, maxcore_mb, job.atoms)
    (workdir / "orca.inp").write_text(inp, encoding="utf-8")
    code, stdout, stderr, wall_s = execute_orca_run(orca_bin, workdir)
    (workdir / "orca.out").write_text(stdout, encoding="utf-8")
    values = parse_broken_symmetry(stdout)
    ok = (
        code == 0
        and "****ORCA TERMINATED NORMALLY****" in stdout
        and values["e_bs_eh"] is not None
    )
    keep_outputs(workdir, keep_wavefunction=False)
    return {
        "uid": f"{job.kind}:{job.ident}",
        "kind": job.kind,
        "id": job.ident,
        "atoms": len(job.atoms),
        "ok": ok,
        **values,
        "final_energy_eh": parse_final_energy(stdout),
        "scf_cycles": parse_scf_cycles(stdout),
        "nprocs": nprocs,
        "wall_s": wall_s,
        "orca_run_s": parse_orca_run_seconds(stdout),
        "note": "" if ok else extract_last_error(stdout, stderr),
    }


def summary_rows(
    results_dir: Path,
    compare_csv: Path,
    system: str,
    engines: Sequence[str],
    reaction_ids: Sequence[str],
) -> list[dict[str, Any]]:
    """
    Closed-shell DFT barrier and reaction energy, and both with the gain.

    The gain of a structure is min(0, E_BS - E_RKS) in kcal/mol, so a
    broken-symmetry run that falls back to the closed shell changes
    nothing. The saddle's gain shifts the barrier; the summed gain of the
    products shifts the reaction energy.

    :param results_dir: Root results directory.
    :type results_dir: Path
    :param compare_csv: The system's dft_compare.csv, read for the
        reacting molecules and the engine's own values only.
    :type compare_csv: Path
    :param system: System name.
    :type system: str
    :param engines: Engines to report.
    :type engines: Sequence[str]
    :param reaction_ids: Reactions to report.
    :type reaction_ids: Sequence[str]
    :return: One row per engine and reaction with every structure done.
    :rtype: list[dict[str, Any]]
    """
    with compare_csv.open(encoding="utf-8") as handle:
        compare = {
            (row["engine"], row["reaction_id"]): row
            for row in csv.DictReader(handle)
        }
    rows: list[dict[str, Any]] = []
    for engine in engines:
        closed = latest_rows(points_path(results_dir, system, engine), "uid")
        opened = latest_rows(
            open_shell_path(results_dir, system, engine), "uid"
        )
        for rid in reaction_ids:
            base = compare.get((engine, rid))
            if base is None or not base["barrier_dft"]:
                continue
            uids = [f"ts:{rid}"] + [
                f"species:{key}" for key in base["products"].split("+")
            ]
            if not all(opened.get(uid, {}).get("ok") for uid in uids):
                continue
            gain = {
                uid: KCAL_PER_EH
                * min(
                    0.0,
                    opened[uid]["e_bs_eh"] - closed[uid]["energy_eh"],
                )
                for uid in uids
            }
            product_gain = sum(gain[uid] for uid in uids[1:])
            reactants = sum(
                closed[f"species:{key}"]["energy_eh"]
                for key in base["reactants"].split("+")
            )
            products = sum(closed[uid]["energy_eh"] for uid in uids[1:])
            barrier = KCAL_PER_EH * (closed[uids[0]]["energy_eh"] - reactants)
            reaction = KCAL_PER_EH * (products - reactants)
            rows.append(
                {
                    "system": system,
                    "reaction_id": rid,
                    "engine": engine,
                    "s2_bs_ts": opened[uids[0]]["s2_bs"],
                    "s2_bs_products": max(
                        opened[uid]["s2_bs"] for uid in uids[1:]
                    ),
                    "gain_ts": round(gain[uids[0]], 2),
                    "gain_products": round(product_gain, 2),
                    "barrier_engine": float(base["barrier_engine"]),
                    "barrier_dft": round(barrier, 2),
                    "barrier_dft_open": round(barrier + gain[uids[0]], 2),
                    "reaction_engine": float(base["reaction_engine"]),
                    "reaction_dft": round(reaction, 2),
                    "reaction_dft_open": round(reaction + product_gain, 2),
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
    parser.add_argument("--system", required=True)
    parser.add_argument(
        "--reaction", action="append", dest="reactions", required=True
    )
    parser.add_argument("--engine", action="append", dest="engines")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--nprocs", type=int, default=4)
    parser.add_argument("--maxcore-mb", type=int, default=1500)
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument(
        "--scratch", type=Path, default=Path("runs/dft_open_shell")
    )
    parser.add_argument(
        "--engines-path", type=Path, default=Path("configs/engines.yaml")
    )
    parser.add_argument(
        "--summary-only",
        action="store_true",
        help="Skip ORCA and rewrite the summary CSV.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """
    Run every pending open-shell point, then write the summary CSV.

    :param argv: Command line arguments, or None for sys.argv.
    :type argv: Sequence[str] | None
    :return: Exit code, 1 if any ORCA run failed.
    :rtype: int
    """
    args = build_parser().parse_args(argv)
    engines = args.engines or list(DEFAULT_ENGINES)
    jobs = (
        []
        if args.summary_only
        else pending_jobs(
            args.results_dir, args.system, engines, args.reactions
        )
    )
    print(f"{len(jobs)} jobs pending", flush=True)
    failed = 0
    if jobs:
        settings = load_engine_settings(args.engines_path, "dft")
        orca_bin = orca_command()
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {
                pool.submit(
                    run_open_shell,
                    job,
                    settings.model,
                    str(settings.extra["scf"]),
                    args.nprocs,
                    args.maxcore_mb,
                    orca_bin,
                    args.scratch,
                ): job
                for job in jobs
            }
            for count, future in enumerate(as_completed(futures), start=1):
                job = futures[future]
                row = future.result()
                append_jsonl(
                    open_shell_path(args.results_dir, job.system, job.engine),
                    row,
                )
                failed += not row["ok"]
                print(
                    f"[{count}/{len(jobs)}] {job.engine} {row['uid']} "
                    f"ok={row['ok']} s2_bs={row['s2_bs']} "
                    f"wall={row['wall_s']}s {row['note']}",
                    flush=True,
                )
    checks = args.data_dir / args.system / "checks"
    rows = summary_rows(
        args.results_dir,
        checks / "dft_compare.csv",
        args.system,
        engines,
        args.reactions,
    )
    if rows:
        with (checks / "dft_open_shell.csv").open(
            "w", newline="", encoding="utf-8"
        ) as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    for row in rows:
        print(row, flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
