"""
Split ANI-1xnr's error into fit and level of theory (review, 2026-12-07).

ANI-1xnr is trained on BLYP data but is judged against wB97M-V, so part of
its error is the gap between the two functionals. BLYP/def2-TZVPP single
points on ANI-1xnr's own structures (results/blyp_sp, from
dft_single_points.py --label blyp_sp) give, on the same geometries:
ANI-1xnr minus BLYP (the fit), BLYP minus wB97M-V (the level), and their
sum, ANI-1xnr minus wB97M-V. The training level used basis TZV2P with
pseudopotentials in CP2K, so the BLYP numbers here are close to, not equal
to, that level. Reads data/<system>/checks/dft_compare.csv and
blyp_compare.csv (dft_compare.py --label blyp_sp --out-name
blyp_compare.csv) and writes data/benchmark/ani_blyp_split.csv.

    .venv/bin/python scripts/checks/ani_blyp_split.py
"""

import csv
import sys
from pathlib import Path

DATA = Path("data")
OUT = DATA / "benchmark" / "ani_blyp_split.csv"
SYSTEMS = ("hcooh", "hcooh_h2o", "hcho_nh3", "cpd_ma")
ENGINE = "ani1xnr"
QUANTITIES = (
    ("barrier", "barrier_engine", "barrier_dft"),
    ("reaction", "reaction_engine", "reaction_dft"),
)


def engine_rows(system: str, name: str) -> dict[str, dict[str, str]]:
    """
    ANI-1xnr rows of one comparison CSV, per reaction id.

    :param system: System name.
    :type system: str
    :param name: CSV file name in data/<system>/checks/.
    :type name: str
    :return: Rows keyed by reaction id.
    :rtype: dict[str, dict[str, str]]
    """
    path = DATA / system / "checks" / name
    with path.open(encoding="utf-8") as file:
        return {
            row["reaction_id"]: row
            for row in csv.DictReader(file)
            if row["engine"] == ENGINE
        }


def mean_abs(values: list[float]) -> float | None:
    """
    Mean absolute value, or None for an empty list.

    :param values: Numbers.
    :type values: list[float]
    :return: Mean absolute value.
    :rtype: float or None
    """
    return sum(abs(v) for v in values) / len(values) if values else None


def main() -> int:
    """
    Write the three mean absolute differences per system and quantity.

    :return: 0.
    :rtype: int
    """
    rows = []
    for system in SYSTEMS:
        wb97 = engine_rows(system, "dft_compare.csv")
        blyp = engine_rows(system, "blyp_compare.csv")
        for quantity, model_col, ref_col in QUANTITIES:
            fit, level, total = [], [], []
            for rid in sorted(set(wb97) & set(blyp)):
                cells = (
                    blyp[rid][model_col],
                    blyp[rid][ref_col],
                    wb97[rid][ref_col],
                )
                if not all(cells):
                    continue
                model, ref_blyp, ref_wb97 = map(float, cells)
                fit.append(model - ref_blyp)
                level.append(ref_blyp - ref_wb97)
                total.append(model - ref_wb97)
            rows.append(
                {
                    "system": system,
                    "quantity": quantity,
                    "n": len(total),
                    "ani_minus_blyp_mae": mean_abs(fit),
                    "blyp_minus_wb97mv_mae": mean_abs(level),
                    "ani_minus_wb97mv_mae": mean_abs(total),
                }
            )
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(
            *(f"{v:.2f}" if isinstance(v, float) else v for v in row.values()),
            sep="\t",
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
