"""
Draw the figures and the number table for the present-study report.

Reads the frozen candidate sets, the refinement records and the
per-reaction summaries, then writes vector PDFs and one LaTeX table to
reports/present_study/. Run from the repository root:

    .venv/bin/python scripts/report/report_figures.py

Colour follows the model family (blue: semi-empirical, orange: OMol25,
aqua: other ML) and marker shape follows the model, because more than
three hues cannot be told apart when markers share a row.
"""

import csv
import json
import math
import re
from collections import Counter
from collections.abc import Callable, Sequence
from pathlib import Path

import matplotlib

matplotlib.use("pdf")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator, ScalarFormatter

OUT = Path("reports/present_study")
FIGURES = OUT / "figures"
GENERATED = OUT / "generated"
WIDTH_IN = 6.5

INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, AXIS, WASH = "#e1e0d9", "#c3c2b7", "#f0efec"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"

SYSTEMS = (
    ("hcooh", "HCOOH"),
    ("hcooh_h2o", "HCOOH + H$_2$O"),
    ("hcho_nh3", "HCHO + NH$_3$"),
    ("cpd_ma", "CPD + MA"),
)
ENGINES = (
    ("xtb", "GFN2-xTB", BLUE, "o"),
    ("uma", "UMA", ORANGE, "s"),
    ("mace", "MACE-OMol25", ORANGE, "^"),
    ("aimnet", "AIMNet2-NSE", AQUA, "D"),
    ("ani1xnr", "ANI-1xnr", AQUA, "v"),
)
LINES = {"color": WASH, "hatch": "//////"}
DOTS = {"color": WASH, "hatch": "...."}
OUTCOMES = (
    ("confirmed", "confirmed saddle point", {"color": "#3a3a37"}),
    ("barrierless", "barrierless", {"color": "#9a9893"}),
    ("elsewhere", "saddle connects other minima", LINES),
    ("failed", "search failed", DOTS),
    ("radical", "open-shell step: out of scope", {"color": "#ffffff"}),
)
FAMILY_COLOURS = (BLUE, ORANGE, AQUA)
TUPLE_HANDLER = {tuple: HandlerTuple(ndivide=None, pad=0.35)}
STATUS_OUTCOME = {
    "confirmed": "confirmed",
    "barrierless": "barrierless",
    "endpoint_mismatch": "elsewhere",
    "unsupported": "radical",
}
REACTION_ERRORS = (
    ("hcooh", "R001", r"HCOOH $\to$ CO$_2$ + H$_2$"),
    ("hcooh", "R002", r"HCOOH $\to$ CO + H$_2$O"),
    ("hcho_nh3", "R006", r"HCHO $\to$ CO + H$_2$"),
    ("cpd_ma", "R001", r"CPD + MA $\to$ one-bond adduct"),
)
BARRIERS = (
    (
        "hcooh",
        "R001",
        "1000.0",
        "HCOOH → CO$_2$ + H$_2$",
        r"HCOOH $\to$ CO$_2$ + H$_2$",
        "1000",
        "dehydration faster",
    ),
    (
        "hcooh",
        "R002",
        "1000.0",
        "HCOOH → CO + H$_2$O",
        r"HCOOH $\to$ CO + H$_2$O",
        "1000",
        "dehydration faster",
    ),
    (
        "hcho_nh3",
        "R004",
        "298.15",
        "HCHO + NH$_3$ → NH$_2$CH$_2$OH",
        r"HCHO + NH$_3$ $\to$ NH$_2$CH$_2$OH",
        "298",
        "31.4; about 34",
    ),
    (
        "hcho_nh3",
        "R013",
        "298.15",
        "NH$_2$CH$_2$OH → CH$_2$NH + H$_2$O",
        r"NH$_2$CH$_2$OH $\to$ CH$_2$NH + H$_2$O",
        "298",
        "55.0--55.9",
    ),
    (
        "hcho_nh3",
        "R006",
        "298.15",
        "HCHO → CO + H$_2$",
        r"HCHO $\to$ CO + H$_2$",
        "298",
        "--",
    ),
    (
        "cpd_ma",
        "R038",
        "298.15",
        "Diels\u2013Alder, endo",
        r"Diels--Alder, endo",
        "298",
        "endo faster",
    ),
    (
        "cpd_ma",
        "R008",
        "298.15",
        "Diels\u2013Alder, exo",
        r"Diels--Alder, exo",
        "298",
        "endo faster",
    ),
)
LITERATURE_RANGES = {
    ("hcho_nh3", "R004"): (31.4, 34.0),
    ("hcho_nh3", "R013"): (55.0, 55.9),
}
LITERATURE_WIDTH = 4.5
NETWORK_SYSTEMS = (
    ("hcooh_h2o", "(a) HCOOH + H$_2$O"),
    ("hcho_nh3", "(b) HCHO + NH$_3$"),
)
SPECIES_LABELS = {
    "CH2O2-2a71d22e": "HCOOH",
    "H2O-2ebfe80f": "H$_2$O",
    "CO2-9d2ea55c": "CO$_2$",
    "H2-212475fb": "H$_2$",
    "CO-72c368ed": "CO",
    "CH2O3-e08c66ff": "H$_2$CO$_3$",
    "CH4O3-1b786c83": "HC(OH)$_3$",
    "CHO2-f92468da": "HOCO\u2022",
    "CHO2-063d45b9": "HCOO\u2022",
    "H-34ba85c0": "H\u2022",
    "CH3O3-f0971681": "C(OH)$_3$\u2022",
    "CH2O-021b6208": "HCHO",
    "H3N-1414a4ee": "NH$_3$",
    "CH2O-63452dc2": "HCOH",
    "CH3N-109a8232": "CH$_2$NH",
    "CH3NO-3bd83c2e": "HCONH$_2$",
    "CH3NO-e12e7f58": "HN=CHOH",
    "CH4NO-e9e98c33": "HOCH$_2$NH\u2022",
    "CH5NO-cfd9fd04": "NH$_2$CH$_2$OH",
    "CHNO-2ebc5e12": "HOCN",
    "CHO-5e7af12d": "HCO\u2022",
    "H2N-7076b15f": "NH$_2$\u2022",
}
GRID_LABEL_X = -4.8
SWARM_LANES = (0, 1, -1, 2, -2, 3, -3, 4, -4)
SWARM_GAP, SWARM_PITCH, STRIP_GAP = 0.1, 0.1, 2.0
CONTESTS = (
    ("hcooh", "1000.0", "HCOOH, 1000 K", "o", INK),
    ("hcooh_h2o", "1000.0", "HCOOH + H$_2$O, 1000 K", "s", INK),
    ("cpd_ma", "298.15", "CPD + MA, 298 K", "D", INK2),
    ("cpd_ma", "493.15", "CPD + MA, 493 K", "D", INK2),
)
STAGES = (
    ("calls_endpoints", "endpoint relaxations", {"color": "#9a9893"}),
    ("calls_saddle", "search", {"color": "#3a3a37"}),
    ("calls_frequency", "frequencies", {"color": "#c9c7c0"}),
    ("calls_confirm", "end checks", {"color": WASH}),
)


def apply_style() -> None:
    """
    Set one quiet, print-ready style for every figure.

    :return: None.
    :rtype: None
    """
    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 9.5,
            "mathtext.fontset": "custom",
            "mathtext.rm": "Arial",
            "mathtext.it": "Arial:italic",
            "mathtext.bf": "Arial:bold",
            "mathtext.cal": "Arial",
            "mathtext.sf": "Arial",
            "axes.edgecolor": AXIS,
            "axes.linewidth": 0.6,
            "axes.labelcolor": INK,
            "axes.labelsize": 9.5,
            "text.color": INK,
            "xtick.color": INK2,
            "ytick.color": INK2,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "xtick.major.size": 2.5,
            "ytick.major.size": 0,
            "xtick.major.width": 0.6,
            "legend.frameon": False,
            "legend.fontsize": 9,
            "pdf.fonttype": 42,
        }
    )


def tidy_axes(ax: plt.Axes) -> None:
    """
    Keep only the bottom axis line and a hairline vertical grid.

    :param ax: Axes to tidy.
    :type ax: plt.Axes
    :return: None.
    :rtype: None
    """
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.grid(axis="x", color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)


def latest_rows(path: Path) -> dict[str, dict]:
    """
    Read a JSON-lines record file, keeping the last row per reaction.

    :param path: reactions.jsonl of one engine and system.
    :type path: Path
    :return: Rows keyed by reaction id.
    :rtype: dict[str, dict]
    """
    rows: dict[str, dict] = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            rows[row["reaction_id"]] = row
    return rows


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    """
    Read all rows from a CSV file, or nothing when the file is missing.

    :param path: CSV file path.
    :type path: Path
    :return: List of row dictionaries.
    :rtype: list[dict[str, str]]
    """
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def optional_float(row: dict[str, str] | None, column: str) -> float | None:
    """
    Return one numeric cell from a CSV row, or None when missing or empty.

    :param row: Row dictionary, or None.
    :type row: dict[str, str] or None
    :param column: Column name.
    :type column: str
    :return: Parsed float value, or None.
    :rtype: float or None
    """
    if row is None:
        return None
    cell = row.get(column)
    if cell is None or not cell.strip():
        return None
    return float(cell)


def summary_rows(system: str, engine: str) -> dict[tuple[str, str], dict]:
    """
    Read one engine's per-reaction summary, keyed by reaction and T.

    :param system: System name.
    :type system: str
    :param engine: Engine name.
    :type engine: str
    :return: Rows keyed by (reaction id, temperature label).
    :rtype: dict[tuple[str, str], dict]
    """
    path = Path("data") / system / "checks" / f"refine_{engine}.csv"
    return {
        (row["reaction_id"], row["temperature_k"]): row
        for row in read_csv_rows(path)
    }


def dft_rows(system: str) -> dict[tuple[str, str], dict]:
    """
    Read one system's DFT comparison table, keyed by engine and reaction.

    :param system: System name.
    :type system: str
    :return: Rows keyed by (engine, reaction id).
    :rtype: dict[tuple[str, str], dict]
    """
    path = Path("data") / system / "checks" / "dft_compare.csv"
    return {
        (row["engine"], row["reaction_id"]): row for row in read_csv_rows(path)
    }


def dft_value(
    system: str, engine: str, reaction_id: str, column: str
) -> float | None:
    """
    Return one DFT-comparison number, or None when missing or empty.

    :param system: System name.
    :type system: str
    :param engine: Engine name.
    :type engine: str
    :param reaction_id: Reaction id.
    :type reaction_id: str
    :param column: CSV column name.
    :type column: str
    :return: The value, or None.
    :rtype: float or None
    """
    row = dft_rows(system).get((engine, reaction_id))
    return optional_float(row, column)


def dft_summary_rows(system: str) -> dict[str, dict]:
    """
    Read one system's per-engine DFT summary, keyed by engine.

    :param system: System name.
    :type system: str
    :return: Summary rows keyed by engine name.
    :rtype: dict[str, dict]
    """
    path = Path("data") / system / "checks" / "dft_summary.csv"
    return {row["engine"]: row for row in read_csv_rows(path)}


def summary_value(
    system: str, engine: str, reaction: str, temperature: str, field: str
) -> float | None:
    """
    Return one summary number, or None when the step has no saddle.

    :param system: System name.
    :type system: str
    :param engine: Engine name.
    :type engine: str
    :param reaction: Reaction id.
    :type reaction: str
    :param temperature: Temperature label as written in the CSV.
    :type temperature: str
    :param field: CSV column.
    :type field: str
    :return: The value, or None.
    :rtype: float or None
    """
    row = summary_rows(system, engine).get((reaction, temperature))
    if row is None or not row[field]:
        return None
    if field.startswith("dg_act") and row["status"] != "confirmed":
        return None
    return float(row[field])


def outcome_counts(system: str, engine: str) -> Counter[str] | None:
    """
    Count refinement outcomes for one engine on one system.

    :param system: System name.
    :type system: str
    :param engine: Engine name.
    :type engine: str
    :return: Outcome counts, or None when the engine has no results.
    :rtype: Counter[str] or None
    """
    path = Path("results/refine") / system / engine / "reactions.jsonl"
    if not path.exists():
        return None
    statuses = (row["status"] for row in latest_rows(path).values())
    return Counter(STATUS_OUTCOME.get(status, "failed") for status in statuses)


def freeze_stats(system: str) -> dict[str, int]:
    """
    Read the freeze statistics and the number of frozen reactions.

    :param system: System name.
    :type system: str
    :return: Events, rejections, kept events and reactions.
    :rtype: dict[str, int]
    """
    path = Path("candidates") / system / "candidates.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    stats = data["stats"]
    radicals = stats.get("rejected_multiple_radicals", 0)
    changed = stats.get("rejected_state_mismatch", 0)
    by_hand = sum(1 for c in data["candidates"] if c["source"] != "md")
    return {
        "events": stats["events"],
        "radicals": radicals,
        "changed": changed,
        "kept": stats["events"] - radicals - changed,
        "reactions": len(data["candidates"]),
        "by_hand": by_hand,
    }


def save(fig: plt.Figure, name: str) -> None:
    """
    Write one figure as a vector PDF.

    :param fig: Figure to write.
    :type fig: plt.Figure
    :param name: File stem.
    :type name: str
    :return: None.
    :rtype: None
    """
    fig.savefig(FIGURES / f"{name}.pdf")
    plt.close(fig)


def draw_segment(
    ax: plt.Axes,
    row: float,
    left: float,
    width: float,
    style: dict,
    height: float = 0.64,
) -> None:
    """
    Draw one stacked-bar segment with a surface gap around it.

    :param ax: Target axes.
    :type ax: plt.Axes
    :param row: Bar position.
    :type row: float
    :param left: Segment start.
    :type left: float
    :param width: Segment length.
    :type width: float
    :param style: Face colour and optional hatch.
    :type style: dict
    :param height: Bar thickness in row units.
    :type height: float
    :return: None.
    :rtype: None
    """
    edge = AXIS if style["color"] == "#ffffff" else "white"
    ax.barh(
        row,
        width,
        left=left,
        height=height,
        color=style["color"],
        edgecolor=edge,
        linewidth=0.8,
        hatch=style.get("hatch"),
        hatchcolor=INK2,
    )


def legend_patch(style: dict) -> Patch:
    """
    Build a legend swatch that keeps its outline and hatch.

    :param style: Face colour and optional hatch.
    :type style: dict
    :return: Legend patch.
    :rtype: Patch
    """
    return Patch(
        facecolor=style["color"],
        edgecolor=AXIS,
        linewidth=0.5,
        hatch=style.get("hatch"),
        hatchcolor=INK2,
    )


def figure_discovery() -> None:
    """
    Figure 2: MD events kept and rejected by freeze, per system.

    :return: None.
    :rtype: None
    """
    fig, ax = plt.subplots(figsize=(WIDTH_IN, 2.9), layout="constrained")
    parts = (
        ("kept", "retained as a reaction", {"color": "#3a3a37"}),
        ("radicals", "rejected: two or more radicals", LINES),
        ("changed", "rejected: altered on relaxation", DOTS),
    )
    for row, (system, _) in enumerate(SYSTEMS):
        stats, left = freeze_stats(system), 0
        for key, _, style in parts:
            draw_segment(ax, row, left, stats[key], style)
            left += stats[key]
        hand = f", {stats['by_hand']} added by hand" if stats["by_hand"] else ""
        note = f"{stats['events']} events → {stats['reactions']} reactions"
        ax.text(left + 8, row, note + hand, va="center", color=INK2, fontsize=9)
    ax.set_yticks(range(len(SYSTEMS)), [label for _, label in SYSTEMS])
    ax.invert_yaxis()
    ax.set_xlim(0, 1000)
    ax.set_xticks(range(0, 701, 100))
    ax.set_xlabel(
        "Reactive events (changes in bonding that have persisted for at "
        "least 50 fs)"
    )
    tidy_axes(ax)
    handles = [legend_patch(style) for _, _, style in parts]
    fig.legend(
        handles,
        [name for _, name, _ in parts],
        ncol=3,
        loc="outside upper left",
        handlelength=1.6,
    )
    save(fig, "fig2_discovery")


def figure_outcomes() -> None:
    """
    Figure 3: how each engine's transition-state searches ended.

    :return: None.
    :rtype: None
    """
    fig, axes = plt.subplots(
        2, 2, figsize=(WIDTH_IN, 4.4), layout="constrained", sharey=True
    )
    for ax, (system, label) in zip(axes.flat, SYSTEMS, strict=True):
        total = freeze_stats(system)["reactions"]
        for row, (engine, _, _, _) in enumerate(ENGINES):
            counts, left = outcome_counts(system, engine), 0
            if counts is None:
                ax.text(
                    0.2,
                    row,
                    "running",
                    va="center",
                    color=MUTED,
                    style="italic",
                )
                continue
            for key, _, style in OUTCOMES:
                if counts[key]:
                    draw_segment(ax, row, left, counts[key], style)
                    left += counts[key]
            ax.text(
                total * 1.02,
                row,
                f"{counts['confirmed']}/{total}",
                va="center",
                color=INK2,
                fontsize=9,
            )
        ax.set_title(
            f"{label} ({total} reactions)", fontsize=10, loc="left", color=INK
        )
        ax.set_xlim(0, total * 1.13)
        ax.xaxis.set_major_locator(MaxNLocator(6, steps=[1, 2, 5, 10]))
        tidy_axes(ax)
    for ax in axes[1]:
        ax.set_xlabel("Frozen reactions")
    axes[0, 0].set_yticks(range(len(ENGINES)), [n for _, n, _, _ in ENGINES])
    axes[0, 0].invert_yaxis()
    handles = [legend_patch(style) for _, _, style in OUTCOMES]
    fig.legend(
        handles,
        [name for _, name, _ in OUTCOMES],
        ncol=3,
        loc="outside upper left",
        handlelength=1.6,
    )
    save(fig, "fig3_outcomes")


def engine_handles() -> list[Line2D]:
    """
    Build legend markers for the five engines.

    :return: One marker handle per engine.
    :rtype: list[Line2D]
    """
    return [
        Line2D(
            [],
            [],
            linestyle="none",
            marker=marker,
            color=color,
            markeredgecolor="white",
            markeredgewidth=0.6,
            markersize=7.5,
            label=name,
        )
        for _, name, color, marker in ENGINES
    ]


def dodge(index: int) -> float:
    """
    Vertical offset that gives each engine its own lane in a row.

    :param index: Engine position.
    :type index: int
    :return: Offset in row units.
    :rtype: float
    """
    return (index - (len(ENGINES) - 1) / 2) * 0.16


def plot_engine_points(
    ax: plt.Axes,
    row: int,
    values: Sequence[float | None],
    dft: Sequence[float | None] | None = None,
) -> None:
    """
    Plot one row of engine markers, one lane per engine.

    When both a model value and a DFT value are given for an engine, draw a
    connecting line and a hollow DFT marker on the same lane.

    :param ax: Target axes.
    :type ax: plt.Axes
    :param row: Row index.
    :type row: int
    :param values: One value per engine, None when missing.
    :type values: Sequence[float or None]
    :param dft: Optional DFT values per engine, None when omitted.
    :type dft: Sequence[float or None] or None
    :return: None.
    :rtype: None
    """
    dft_values = [None] * len(ENGINES) if dft is None else dft
    for index, ((_, _, color, marker), value, dft_val) in enumerate(
        zip(ENGINES, values, dft_values, strict=True)
    ):
        lane = row + dodge(index)
        if value is not None:
            ax.plot(
                value,
                lane,
                linestyle="none",
                marker=marker,
                color=color,
                markersize=7.5,
                markeredgecolor="white",
                markeredgewidth=0.6,
                zorder=4,
            )
        if value is not None and dft_val is not None:
            ax.plot(
                [value, dft_val],
                [lane, lane],
                color=color,
                linewidth=0.8,
                alpha=0.6,
                zorder=2,
            )
            ax.plot(
                dft_val,
                lane,
                linestyle="none",
                marker=marker,
                markerfacecolor="white",
                markeredgecolor=color,
                markeredgewidth=1.0,
                markersize=10,
                zorder=3,
            )


def row_labels(ax: plt.Axes, labels: Sequence[str]) -> None:
    """
    Label rows top to bottom and draw a hairline between them.

    :param ax: Target axes.
    :type ax: plt.Axes
    :param labels: Row labels.
    :type labels: Sequence[str]
    :return: None.
    :rtype: None
    """
    ax.set_yticks(range(len(labels)), labels)
    for edge in range(1, len(labels)):
        ax.axhline(edge - 0.5, color=GRID, linewidth=0.5)
    ax.set_ylim(len(labels) - 0.5, -0.5)


def hollow_marker(color: str, marker: str, size: float = 7) -> Line2D:
    """
    Build an open legend marker, as drawn for a DFT single point.

    :param color: Edge colour.
    :type color: str
    :param marker: Marker shape.
    :type marker: str
    :param size: Marker size in points.
    :type size: float
    :return: Hollow marker legend handle.
    :rtype: Line2D
    """
    return Line2D(
        [],
        [],
        marker=marker,
        markerfacecolor="white",
        markeredgecolor=color,
        markeredgewidth=1.0,
        markersize=size,
        linestyle="none",
    )


def paired_handles() -> list[tuple[Line2D, Line2D]]:
    """
    Build one legend key per engine: its filled and its open marker.

    The filled marker stands for the model's own value and the open marker
    of the same shape for DFT on that model's geometry, as in the plot.

    :return: One (filled, open) marker pair per engine.
    :rtype: list[tuple[Line2D, Line2D]]
    """
    return [
        (filled, hollow_marker(color, marker, size=10))
        for filled, (_, _, color, marker) in zip(
            engine_handles(), ENGINES, strict=True
        )
    ]


def engine_errors(
    tables: dict[str, dict[tuple[str, str], dict]], engine: str, column: str
) -> list[float]:
    """
    Every model-minus-DFT value of one engine, over all four systems.

    :param tables: Preloaded DFT comparison tables keyed by system name.
    :type tables: dict[str, dict[tuple[str, str], dict]]
    :param engine: Engine name.
    :type engine: str
    :param column: Error column of dft_compare.csv.
    :type column: str
    :return: The values, unsorted.
    :rtype: list[float]
    """
    return [
        val
        for system, _ in SYSTEMS
        for (row_engine, _), record in tables[system].items()
        if row_engine == engine
        and (val := optional_float(record, column)) is not None
    ]


def symlog_position(value: float) -> float:
    """
    Position of a value on the symmetric-log axis of the error figure.

    Matches matplotlib's symlog scale with a linear range of +-1: linear
    inside it, one unit per decade beyond.

    :param value: Value in kcal/mol.
    :type value: float
    :return: Position in axis units.
    :rtype: float
    """
    if abs(value) <= 1:
        return value / 0.9
    return math.copysign(1 / 0.9 + math.log10(abs(value)), value)


def swarm_lanes(
    positions: Sequence[float], gap: float = SWARM_GAP
) -> list[int]:
    """
    Give each point a lane so that points closer than gap never share one.

    Lanes are tried in the order of SWARM_LANES; a point that finds none
    free takes the lane with the fewest close neighbours.

    :param positions: Positions in axis units, in ascending order.
    :type positions: Sequence[float]
    :param gap: Smallest distance between two points of one lane.
    :type gap: float
    :return: One lane per point.
    :rtype: list[int]
    """
    lanes: list[int] = []
    for index, pos in enumerate(positions):
        near = Counter(
            lane
            for lane, other in zip(lanes, positions[:index], strict=True)
            if pos - other < gap
        )
        free = [lane for lane in SWARM_LANES if not near[lane]]
        lanes.append(free[0] if free else min(SWARM_LANES, key=near.get))
    return lanes


def draw_error_panel(
    ax: plt.Axes,
    tables: dict[str, dict[tuple[str, str], dict]],
    column: str,
    title: str,
) -> None:
    """
    Draw one panel of sorted, jittered model-minus-DFT errors per engine.

    :param ax: Target axes.
    :type ax: plt.Axes
    :param tables: Preloaded DFT comparison tables keyed by system name.
    :type tables: dict[str, dict[tuple[str, str], dict]]
    :param column: Error column to plot.
    :type column: str
    :param title: Panel title.
    :type title: str
    :return: None.
    :rtype: None
    """
    ax.axvspan(-1, 1, color=WASH, zorder=0)
    ax.axvline(0, color=INK2, linewidth=0.8, zorder=1)
    for row, (engine, _, color, marker) in enumerate(ENGINES):
        values = sorted(engine_errors(tables, engine, column))
        lanes = swarm_lanes([symlog_position(v) for v in values])
        ax.plot(
            values,
            [row + SWARM_PITCH * lane for lane in lanes],
            linestyle="none",
            marker=marker,
            color=color,
            markersize=4.6,
            markeredgecolor="white",
            markeredgewidth=0.4,
            zorder=3,
        )
        ax.text(
            1.01,
            row,
            f"n = {len(values)}\nMAE {np.mean(np.abs(values)):.1f}",
            transform=ax.get_yaxis_transform(),
            ha="left",
            va="center",
            color=MUTED,
            fontsize=7.5,
            linespacing=1.3,
        )
    row_labels(ax, [name for _, name, _, _ in ENGINES])
    ticks = [-30, -3, -1, 0, 1, 3, 30]
    ax.set_xscale("symlog", linthresh=1)
    ax.set_xlim(-80, 80)
    ax.set_xticks(ticks)
    ax.xaxis.set_major_formatter(ScalarFormatter())
    ax.set_xlabel("Model minus DFT (kcal/mol)")
    ax.set_title(title, loc="left", fontsize=10)
    tidy_axes(ax)


def figure_dft_errors() -> None:
    """
    Figure 4: model minus DFT errors on barriers and reaction energies.

    :return: None.
    :rtype: None
    """
    tables = {system: dft_rows(system) for system, _ in SYSTEMS}
    fig, (top, bottom) = plt.subplots(
        2,
        1,
        figsize=(WIDTH_IN, 4.9),
        layout="constrained",
    )
    draw_error_panel(top, tables, "barrier_error", "(a) Barriers")
    draw_error_panel(bottom, tables, "reaction_error", "(b) Reaction energies")
    fig.legend(handles=engine_handles(), ncol=5, loc="outside upper left")
    save(fig, "fig4_dft")


def draw_literature(ax: plt.Axes, key: tuple[str, str], row: int) -> None:
    """
    Draw literature guide values for one barrier row.

    :param ax: Target axes.
    :type ax: plt.Axes
    :param key: (system, reaction id).
    :type key: tuple[str, str]
    :param row: Row index.
    :type row: int
    :return: None.
    :rtype: None
    """
    if key in LITERATURE_RANGES:
        low, high = LITERATURE_RANGES[key]
        ax.plot(
            [low, high],
            [row + 0.455, row + 0.455],
            color=INK,
            linewidth=LITERATURE_WIDTH,
            zorder=4,
            solid_capstyle="butt",
        )


def figure_barriers() -> None:
    """
    Figure 5: forward free-energy barriers per engine.

    :return: None.
    :rtype: None
    """
    fig, ax = plt.subplots(figsize=(WIDTH_IN, 4.9), layout="constrained")
    labels = []
    for row, (system, rid, temp, label, _, t_label, _) in enumerate(BARRIERS):
        values = [
            summary_value(system, engine, rid, temp, "dg_act_fwd_kcal")
            for engine, _, _, _ in ENGINES
        ]
        dft_values = [
            dft_value(system, engine, rid, f"dg_barrier_dft_{temp}")
            for engine, _, _, _ in ENGINES
        ]
        plot_engine_points(ax, row, values, dft=dft_values)
        draw_literature(ax, (system, rid), row)
        labels.append(f"{label}, {t_label} K")
        if values[-1] is None:
            ax.text(
                123,
                row + dodge(len(ENGINES) - 1),
                "ANI-1xnr: no saddle point",
                ha="right",
                va="center",
                color=MUTED,
                fontsize=8,
                style="italic",
            )
    row_labels(ax, labels)
    ax.set_xlim(0, 125)
    ax.set_xlabel("Forward free-energy barrier (kcal/mol)")
    tidy_axes(ax)
    literature = Line2D(
        [], [], color=INK, linewidth=LITERATURE_WIDTH, solid_capstyle="butt"
    )
    fig.legend(
        handles=[*paired_handles(), literature],
        labels=[
            *(name for _, name, _, _ in ENGINES),
            "literature value (guide)",
        ],
        handler_map=TUPLE_HANDLER,
        ncol=3,
        loc="outside upper left",
        columnspacing=1.6,
        handlelength=2.6,
        title=(
            "Filled marker: the model's own barrier.   Open marker of the "
            "same shape: DFT on the model's geometry."
        ),
        title_fontsize=9,
        alignment="left",
    )
    save(fig, "fig5_barriers")


def channel_differences(
    pairs: tuple[tuple[str, str, str], tuple[str, str, str]],
    lookup: Callable[[str, str, str, str], float | None],
) -> list[float | None]:
    """
    Compute first-minus-second barrier differences per engine.

    :param pairs: Two (system, reaction id, temperature) keys.
    :type pairs: tuple[tuple[str, str, str], tuple[str, str, str]]
    :param lookup: Function returning a barrier for (system, engine, id, T).
    :type lookup: Callable[[str, str, str, str], float or None]
    :return: One difference per engine, None when either step is missing.
    :rtype: list[float or None]
    """
    differences: list[float | None] = []
    for engine, _, _, _ in ENGINES:
        first, second = (
            lookup(system, engine, rid, temp) for system, rid, temp in pairs
        )
        differences.append(
            None if first is None or second is None else first - second
        )
    return differences


def selectivity(
    pairs: tuple[tuple[str, str, str], tuple[str, str, str]],
) -> list[float | None]:
    """
    Barrier of the first step minus the second, per engine.

    :param pairs: Two (system, reaction id, temperature) keys.
    :type pairs: tuple
    :return: One difference per engine, None when a saddle is missing.
    :rtype: list[float or None]
    """
    return channel_differences(
        pairs,
        lambda system, engine, rid, temp: summary_value(
            system, engine, rid, temp, "dg_act_fwd_kcal"
        ),
    )


def dft_selectivity(
    pairs: tuple[tuple[str, str, str], tuple[str, str, str]],
) -> list[float | None]:
    """
    DFT barrier of the first step minus the second, per engine.

    :param pairs: Two (system, reaction id, temperature) keys.
    :type pairs: tuple[tuple[str, str, str], tuple[str, str, str]]
    :return: One DFT difference per engine, None when missing.
    :rtype: list[float or None]
    """
    return channel_differences(
        pairs,
        lambda system, engine, rid, temp: dft_value(
            system, engine, rid, f"dg_barrier_dft_{temp}"
        ),
    )


def draw_selectivity(
    ax: plt.Axes,
    values: Sequence[float | None],
    missing: Sequence[str],
    dft: Sequence[float | None] | None = None,
) -> list[plt.Text]:
    """
    Draw one horizontal bar per engine with its value and optional DFT point.

    :param ax: Target axes.
    :type ax: plt.Axes
    :param values: One difference per engine.
    :type values: Sequence[float or None]
    :param missing: Text shown when an engine has no value.
    :type missing: Sequence[str]
    :param dft: Optional DFT difference per engine.
    :type dft: Sequence[float or None] or None
    :return: Value annotations for checking whether limits need widening.
    :rtype: list[plt.Text]
    """
    dft_values = [None] * len(ENGINES) if dft is None else dft
    placed: list[plt.Text] = []
    for row, ((_, _, color, _), value, note, dft_val) in enumerate(
        zip(ENGINES, values, missing, dft_values, strict=True)
    ):
        if dft_val is not None:
            ax.plot(
                dft_val,
                row,
                linestyle="none",
                marker="o",
                markerfacecolor="white",
                markeredgecolor=color,
                markeredgewidth=1.0,
                markersize=7,
                zorder=4,
            )
        if value is None:
            ax.text(
                0.3,
                row,
                note,
                va="center",
                color=MUTED,
                fontsize=8.5,
                style="italic",
            )
            continue
        ax.barh(
            row,
            value,
            height=0.6,
            color=color,
            edgecolor="white",
            linewidth=0.8,
        )
        if dft_val is None:
            anchor = value
        elif value >= 0:
            anchor = max(value, dft_val)
        else:
            anchor = min(value, dft_val)
        pad = 0.4 if value >= 0 else -0.4
        near_marker = dft_val is not None and abs(anchor - dft_val) < 0.7
        shift = (4 if value >= 0 else -4) if near_marker else 0
        text_artist = ax.annotate(
            f"{value:+.1f}",
            xy=(anchor + pad, row),
            xytext=(shift, 0),
            textcoords="offset points",
            va="center",
            ha="left" if value >= 0 else "right",
            color=INK2,
            fontsize=9,
        )
        placed.append(text_artist)
    ax.axvline(0, color=INK2, linewidth=0.8)
    ax.set_yticks(range(len(ENGINES)), [name for _, name, _, _ in ENGINES])
    ax.set_ylim(len(ENGINES) - 0.5, -0.5)
    tidy_axes(ax)
    return placed


def widen_selectivity_xlim(
    fig: plt.Figure,
    ax: plt.Axes,
    placed: Sequence[plt.Text],
    dft_values: Sequence[float | None],
) -> tuple[float, float]:
    """
    Widen x-limits just enough when any DFT marker or bar label overflows.

    :param fig: Parent figure.
    :type fig: plt.Figure
    :param ax: Panel axes with initial limits set.
    :type ax: plt.Axes
    :param placed: Value annotations for each drawn bar.
    :type placed: Sequence[plt.Text]
    :param dft_values: Plotted DFT values for the panel.
    :type dft_values: Sequence[float or None]
    :return: Final (xmin, xmax) limits applied to the axes.
    :rtype: tuple[float, float]
    """
    fig.canvas.draw()
    xmin, xmax = ax.get_xlim()
    inv = ax.transData.inverted()
    margin = (xmax - xmin) * 0.02
    for text_artist in placed:
        bbox = text_artist.get_window_extent()
        x0, _ = inv.transform((bbox.x0, bbox.y0))
        x1, _ = inv.transform((bbox.x1, bbox.y1))
        if x0 < xmin:
            xmin = min(xmin, x0 - margin)
        if x1 > xmax:
            xmax = max(xmax, x1 + margin)
    for dft_val in dft_values:
        if dft_val is not None:
            if dft_val < xmin + margin:
                xmin = dft_val - margin
            if dft_val > xmax - margin:
                xmax = dft_val + margin
    ax.set_xlim(xmin, xmax)
    return xmin, xmax


def figure_selectivity() -> None:
    """
    Figure 6: which channel each engine makes faster.

    :return: None.
    :rtype: None
    """
    fig, (top, bottom) = plt.subplots(
        2, 1, figsize=(WIDTH_IN, 4.8), layout="constrained"
    )
    hcooh_pairs = (
        ("hcooh", "R002", "1000.0"),
        ("hcooh", "R001", "1000.0"),
    )
    hcooh = selectivity(hcooh_pairs)
    hcooh_dft = dft_selectivity(hcooh_pairs)
    top_texts = draw_selectivity(top, hcooh, [""] * len(ENGINES), dft=hcooh_dft)
    top.set_xlim(-19, 14)
    top.set_xlabel(
        "Dehydration barrier minus decarboxylation barrier (kcal/mol)"
    )
    top.set_title("(a) HCOOH at 1000 K", loc="left", fontsize=10)
    diels_pairs = (
        ("cpd_ma", "R008", "298.15"),
        ("cpd_ma", "R038", "298.15"),
    )
    diels = selectivity(diels_pairs)
    diels_dft = dft_selectivity(diels_pairs)
    bottom_texts = draw_selectivity(
        bottom, diels, ["", "", "", "", "no saddle found"], dft=diels_dft
    )
    bottom.set_xlim(-0.5, 3.4)
    bottom.set_xlabel("Exo barrier minus endo barrier (kcal/mol)")
    bottom.set_title("(b) Diels\u2013Alder at 298 K", loc="left", fontsize=10)
    for ax in (top, bottom):
        ax.set_ylim(len(ENGINES) - 0.2, -0.6)
    bars = tuple(
        Patch(facecolor=color, edgecolor="white") for color in FAMILY_COLOURS
    )
    rings = tuple(hollow_marker(color, "o") for color in FAMILY_COLOURS)
    fig.legend(
        handles=[bars, rings],
        labels=[
            "bar: the model's own difference",
            "open circle: DFT on the model's geometry",
        ],
        handler_map=TUPLE_HANDLER,
        ncol=2,
        loc="outside upper left",
        handlelength=3.2,
        columnspacing=2.0,
    )
    top_min, top_max = widen_selectivity_xlim(fig, top, top_texts, hcooh_dft)
    _, bottom_max = widen_selectivity_xlim(fig, bottom, bottom_texts, diels_dft)
    top.text(
        top_min + 0.5,
        4.62,
        "← dehydration faster (literature)",
        fontsize=8.5,
        color=INK2,
        va="center",
    )
    top.text(
        top_max - 0.5,
        4.62,
        "decarboxylation faster →",
        fontsize=8.5,
        color=INK2,
        va="center",
        ha="right",
    )
    bottom.text(
        bottom_max - 0.05,
        4.62,
        "endo faster →",
        fontsize=8.5,
        color=INK2,
        va="center",
        ha="right",
    )
    save(fig, "fig6_selectivity")


def candidate_list(system: str) -> tuple[tuple[str, ...], list[dict]]:
    """
    Read the start state and the frozen reactions of one system.

    :param system: System name.
    :type system: str
    :return: Start state and candidate records.
    :rtype: tuple[tuple[str, ...], list[dict]]
    """
    path = Path("candidates") / system / "candidates.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    return tuple(data["reactant_state"]), data["candidates"]


def species_ok(system: str, engine: str) -> set[str]:
    """
    Return the species keys that are true minima for one engine.

    :param system: System name.
    :type system: str
    :param engine: Engine name.
    :type engine: str
    :return: Keys whose latest status is ok.
    :rtype: set[str]
    """
    path = Path("results/refine") / system / engine / "species.jsonl"
    rows: dict[str, str] = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            rows[row["key"]] = row["status"]
    return {key for key, status in rows.items() if status == "ok"}


def kept_reactions(system: str, engine: str) -> set[str]:
    """
    Reaction ids that survive into one engine's network.

    A step survives when its saddle is confirmed or it has no barrier, and
    every molecule it touches is a true minimum for that engine.

    :param system: System name.
    :type system: str
    :param engine: Engine name.
    :type engine: str
    :return: Surviving reaction ids.
    :rtype: set[str]
    """
    path = Path("results/refine") / system / engine / "reactions.jsonl"
    rows, ok = latest_rows(path), species_ok(system, engine)
    _, candidates = candidate_list(system)
    return {
        c["reaction_id"]
        for c in candidates
        if rows[c["reaction_id"]]["status"] in ("confirmed", "barrierless")
        and set(c["reactant_keys"]) | set(c["product_keys"]) <= ok
    }


def state_label(state: Sequence[str]) -> str:
    """
    Plain label for a whole-box state, e.g. "CO + 2H$_2$O".

    :param state: Species keys of the state.
    :type state: Sequence[str]
    :return: Label.
    :rtype: str
    """
    counts = Counter(state)
    parts = [
        (f"{n}" if n > 1 else "") + SPECIES_LABELS.get(key, key.split("-")[0])
        for key, n in counts.items()
    ]
    return " + ".join(parts)


def step_states(candidate: dict) -> tuple[tuple, tuple]:
    """
    The two whole-box states that one frozen step joins.

    :param candidate: Frozen reaction.
    :type candidate: dict
    :return: State before and state after the step.
    :rtype: tuple[tuple, tuple]
    """
    return tuple(candidate["state_a"]), tuple(candidate["state_b"])


def network_steps(system: str) -> tuple[list[dict], list[dict], list[dict]]:
    """
    Sort one system's frozen steps by where they sit in its network.

    :param system: System name.
    :type system: str
    :return: Steps from the reactant state, later steps between states the
        reactant state can reach, and detached steps, each in frozen order.
    :rtype: tuple[list[dict], list[dict], list[dict]]
    """
    start, candidates = candidate_list(system)
    graph = nx.Graph([step_states(c) for c in candidates])
    main = nx.node_connected_component(graph, start)
    first = [c for c in candidates if start in step_states(c)]
    later = [
        c
        for c in candidates
        if start not in step_states(c) and step_states(c)[0] in main
    ]
    detached = [c for c in candidates if step_states(c)[0] not in main]
    return first, later, detached


def step_label(candidate: dict) -> str:
    """
    Equation of one step's reacting molecules, e.g. "HCOOH → CO + H$_2$O".

    :param candidate: Frozen reaction.
    :type candidate: dict
    :return: Label, with "(assisted)" when a molecule is regenerated.
    :rtype: str
    """
    label = (
        f"{state_label(candidate['reactant_keys'])} → "
        f"{state_label(candidate['product_keys'])}"
    )
    if set(candidate["reactant_keys"]) & set(candidate["product_keys"]):
        label += " (assisted)"
    return label


def kept_flags(system: str, candidate: dict) -> list[bool]:
    """
    Whether each engine kept one step, in ENGINES order.

    :param system: System name.
    :type system: str
    :param candidate: Frozen reaction.
    :type candidate: dict
    :return: One flag per engine.
    :rtype: list[bool]
    """
    return [
        candidate["reaction_id"] in kept_reactions(system, engine)
        for engine, *_ in ENGINES
    ]


def draw_kept_row(ax: plt.Axes, y: float, flags: Sequence[bool]) -> None:
    """
    Draw one square per engine on a grid row, filled when it kept the step.

    :param ax: Target axes.
    :type ax: plt.Axes
    :param y: Row position.
    :type y: float
    :param flags: One flag per engine.
    :type flags: Sequence[bool]
    :return: None.
    :rtype: None
    """
    for col, ((_, _, color, _), flag) in enumerate(
        zip(ENGINES, flags, strict=True)
    ):
        ax.plot(
            col,
            y,
            linestyle="none",
            marker="s",
            markersize=8.5,
            markerfacecolor=color if flag else "white",
            markeredgecolor=color if flag else AXIS,
            markeredgewidth=0.7,
        )


def draw_system_grid(
    ax: plt.Axes, system: str, title: str, top: float
) -> float:
    """
    Draw one system's heading and one grid row per network step.

    :param ax: Target axes.
    :type ax: plt.Axes
    :param system: System name.
    :type system: str
    :param title: Panel heading.
    :type title: str
    :param top: Row of the heading.
    :type top: float
    :return: Row of the next heading.
    :rtype: float
    """
    first, later, _ = network_steps(system)
    ax.text(GRID_LABEL_X, top, title, va="center", fontsize=10)
    for index, step in enumerate(first + later):
        y = top + 1 + index
        ax.text(GRID_LABEL_X, y, step_label(step), va="center", fontsize=8.5)
        draw_kept_row(ax, y, kept_flags(system, step))
    if later:
        edge = top + len(first) + 0.5
        ax.plot(
            [GRID_LABEL_X, len(ENGINES) - 0.5],
            [edge, edge],
            color=AXIS,
            linewidth=0.6,
        )
    return top + len(first) + len(later) + 2


def figure_networks() -> None:
    """
    Figure: every step of two frozen networks with each engine's verdict.

    :return: None.
    :rtype: None
    """
    rows = sum(
        len(first) + len(later) + 2
        for first, later, _ in (network_steps(s) for s, _ in NETWORK_SYSTEMS)
    )
    fig, ax = plt.subplots(figsize=(WIDTH_IN, 0.42 + 0.158 * rows))
    top = 0.0
    for system, title in NETWORK_SYSTEMS:
        top = draw_system_grid(ax, system, title, top)
    for col, (_, name, _, _) in enumerate(ENGINES):
        header = name.replace("-", "-\n", 1)
        ax.text(col, -0.7, header, ha="center", fontsize=8.5)
    ax.set_xlim(GRID_LABEL_X - 0.05, len(ENGINES) - 0.45)
    ax.set_ylim(top - 1.45, -2.1)
    ax.axis("off")
    fig.subplots_adjust(left=0.005, right=0.995, top=0.995, bottom=0.005)
    save(fig, "fig_networks")


def tex_label(text: str) -> str:
    """
    Turn a figure label into LaTeX: arrows and radical dots as math.

    :param text: Label with "→" and "•".
    :type text: str
    :return: LaTeX text.
    :rtype: str
    """
    text = text.replace("→", r"$\to$").replace("•", r"$^{\bullet}$")
    return text.replace("$$", "")


def write_radical_table() -> None:
    """
    Write the detached radical steps of the two network systems with each
    engine's verdict, for the Supporting Information.

    :return: None.
    :rtype: None
    """
    lines = [
        r"\begin{tabular}{@{}l*{5}{c}@{}}",
        r"\toprule",
        " & ".join(["Step", *(name for _, name, _, _ in ENGINES)]) + r" \\",
    ]
    for system, title in NETWORK_SYSTEMS:
        heading = title.split(") ", 1)[1]
        lines += [r"\midrule", rf"\multicolumn{{6}}{{@{{}}l}}{{{heading}}} \\"]
        for step in network_steps(system)[2]:
            marks = ["kept" if f else "--" for f in kept_flags(system, step)]
            lines.append(
                " & ".join([tex_label(step_label(step)), *marks]) + r" \\"
            )
    lines += [r"\bottomrule", r"\end{tabular}"]
    (GENERATED / "radical_table.tex").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def tex_value(value: float | None) -> str:
    """
    Format a number for the LaTeX table.

    :param value: Number or None.
    :type value: float or None
    :return: One decimal, a minus sign in math mode, or a dash.
    :rtype: str
    """
    if value is None:
        return "--"
    return f"${round(value, 1) + 0.0:.1f}$"


def format_table_row(
    label: str,
    temp_label: str,
    values: Sequence[float | None],
    ref_label: str,
) -> str:
    """
    Format one LaTeX table row for the numbers appendix table.

    :param label: Reaction description in LaTeX.
    :type label: str
    :param temp_label: Temperature cell string.
    :type temp_label: str
    :param values: One value per engine, or None when missing.
    :type values: Sequence[float or None]
    :param ref_label: Reference cell string.
    :type ref_label: str
    :return: Formatted LaTeX table row ending with ``\\\\``.
    :rtype: str
    """
    cells = [tex_value(val) for val in values]
    return " & ".join([label, temp_label, *cells, ref_label]) + r" \\"


def write_number_table() -> None:
    """
    Write the appendix table behind Figures 4 to 6.

    :return: None.
    :rtype: None
    """
    lines = [
        r"\begin{tabular}{@{}lrrrrrrl@{}}",
        r"\toprule",
        (
            r"Reaction & $T$ (K) & xTB & UMA & MACE & "
            r"AIMNet2 & ANI-1xnr & Ref. \\"
        ),
        r"\midrule",
        (
            r"\multicolumn{8}{l}"
            r"{\emph{Reaction energy, model minus DFT on the model's "
            r"geometry}}\\"
        ),
    ]
    for system, rid, tex in REACTION_ERRORS:
        values = [
            dft_value(system, engine, rid, "reaction_error")
            for engine, _, _, _ in ENGINES
        ]
        lines.append(format_table_row(tex, "--", values, "--"))
    lines.append(r"\addlinespace")
    lines.append(r"\multicolumn{8}{l}{\emph{Forward barrier}}\\")
    for system, rid, temp, _, tex, t_label, literature in BARRIERS:
        values = [
            summary_value(system, engine, rid, temp, "dg_act_fwd_kcal")
            for engine, _, _, _ in ENGINES
        ]
        lines.append(format_table_row(tex, t_label, values, literature))
    lines.append(r"\addlinespace")
    lines.append(
        r"\multicolumn{8}{l}"
        r"{\emph{Forward barrier, DFT on each model's geometry}}\\"
    )
    for system, rid, temp, _, tex, t_label, literature in BARRIERS:
        values = [
            dft_value(system, engine, rid, f"dg_barrier_dft_{temp}")
            for engine, _, _, _ in ENGINES
        ]
        lines.append(format_table_row(tex, t_label, values, literature))
    lines += [
        r"\addlinespace",
        r"\multicolumn{8}{l}{\emph{Highest DFT point on the model's IRC "
        r"paths above its saddle point}}\\",
        " & ".join(
            ["Largest, all systems", "--", *map(irc_cell, ENGINES), "--"]
        )
        + r" \\",
        r"\bottomrule",
        r"\end{tabular}",
    ]
    (GENERATED / "numbers_table.tex").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def irc_cell(engine: tuple) -> str:
    """
    Largest DFT peak above the saddle point on one engine's IRC paths.

    :param engine: Entry of ENGINES.
    :type engine: tuple
    :return: The peak in kcal/mol, two decimals, or ``--``.
    :rtype: str
    """
    peaks = [
        value
        for system, _ in SYSTEMS
        for (name, _), row in dft_rows(system).items()
        if name == engine[0]
        and (value := optional_float(row, "peak_above_saddle")) is not None
    ]
    return f"${max(peaks):.2f}$" if peaks else "--"


def format_dft_cell(row: dict[str, str] | None) -> str:
    """
    Format one system cell of the DFT summary table as ``MAE (n)``.

    :param row: One engine's row from dft_summary.csv, or None.
    :type row: dict[str, str] or None
    :return: Formatted ``0.35 (4)`` cell, or ``--`` when missing.
    :rtype: str
    """
    mae = optional_float(row, "barrier_error_mae")
    count = optional_float(row, "barrier_error_n")
    if mae is None or count is None:
        return "--"
    return f"{mae:.2f} ({int(count)})"


def write_dft_table() -> None:
    """
    Write the per-system DFT error and force summary LaTeX table.

    :return: None.
    :rtype: None
    """
    summaries = {system: dft_summary_rows(system) for system, _ in SYSTEMS}
    header = " & ".join(
        ["Model", *(label for _, label in SYSTEMS), r"DFT force (eV/\AA)"]
    )
    lines = [
        r"\begin{tabular}{@{}lrrrrr@{}}",
        r"\toprule",
        header + r" \\",
        r"\midrule",
    ]
    for engine, display_name, _, _ in ENGINES:
        cells = [
            format_dft_cell(summaries[system].get(engine))
            for system, _ in SYSTEMS
        ]
        fmaxs = [
            val
            for system, _ in SYSTEMS
            if (
                val := optional_float(
                    summaries[system].get(engine), "dft_fmax_median"
                )
            )
            is not None
        ]
        fmax_cell = f"{min(fmaxs):.2f}--{max(fmaxs):.2f}" if fmaxs else "--"
        lines.append(" & ".join([display_name, *cells, fmax_cell]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (GENERATED / "dft_table.tex").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


CASES = (
    ("hcooh", "1000.0", "HCOOH, 1000 K"),
    ("hcooh_h2o", "1000.0", "HCOOH + H$_2$O, 1000 K"),
    ("hcho_nh3", "298.15", "HCHO + NH$_3$, 298 K"),
    ("hcho_nh3", "600.0", "HCHO + NH$_3$, 600 K"),
    ("cpd_ma", "298.15", "CPD + MA, 298 K"),
    ("cpd_ma", "493.15", "CPD + MA, 493 K"),
)
YIELD_FIGURE = tuple(case for case in CASES if case[0] != "hcho_nh3")
PRODUCT_STYLES = (
    {"color": "#3a3a37"},
    {"color": "#9a9893"},
    {"color": WASH, "hatch": "//////"},
)
UNREACTED = "unreacted"
UNREACTED_STYLE = {"color": "#ffffff"}
STEREO_LABELS = {
    "C9H8O3-a4746096-se8f7eaae": "endo adduct",
    "C9H8O3-a4746096-sa526c411": "exo adduct",
}
NOISE_LEVELS = ("0.5", "1.0", "2.0", "3.0")
NOISE_TWIN = "uma"


def product_label(state: str) -> str:
    """
    Readable name of a whole-box state, for legends and tables.

    :param state: State id, species keys joined by `` + ``.
    :type state: str
    :return: Names joined by `` + ``, repeats counted (``2 H$_2$O``).
    :rtype: str
    """
    if state == "no_reaction":
        return "none"
    parts = []
    for key, count in Counter(state.split(" + ")).items():
        name = STEREO_LABELS.get(key) or SPECIES_LABELS.get(key, key)
        parts.append(f"{count} {name}" if count > 1 else name)
    return " + ".join(parts)


def network_yields(system: str, temperature: str) -> dict[str, dict]:
    """
    Yields after one hour per network, from network_yields.csv.

    :param system: System name.
    :type system: str
    :param temperature: Temperature as written in the CSV (``298.15``).
    :type temperature: str
    :return: Yield per state, per network name.
    :rtype: dict[str, dict]
    """
    path = Path("data") / system / "checks" / "network_yields.csv"
    out: dict[str, dict] = {}
    for row in read_csv_rows(path):
        if row["temperature_k"] == temperature:
            out.setdefault(row["network"], {})[row["state"]] = float(
                row["yield"]
            )
    return out


def draw_yield_panel(
    ax: plt.Axes, system: str, temperature: str, title: str
) -> None:
    """
    One panel of stacked yields: each model above its rescored copy.

    :param ax: Target axes.
    :type ax: plt.Axes
    :param system: System name.
    :type system: str
    :param temperature: Temperature as written in the CSV.
    :type temperature: str
    :param title: Panel title.
    :type title: str
    :return: None.
    :rtype: None
    """
    yields = network_yields(system, temperature)
    totals: Counter = Counter()
    for shares in yields.values():
        totals.update({s: v for s, v in shares.items() if s != UNREACTED})
    order = [state for state, _ in totals.most_common()] + [UNREACTED]
    styles = {
        state: PRODUCT_STYLES[min(rank, len(PRODUCT_STYLES) - 1)]
        for rank, state in enumerate(order[:-1])
    }
    styles[UNREACTED] = UNREACTED_STYLE
    ticks, labels = [], []
    for row, (engine, name, _, _) in enumerate(ENGINES):
        for offset, network, label in (
            (-0.2, engine, name),
            (0.2, f"dft_{engine}", "rescored copy"),
        ):
            left = 0.0
            for state in order:
                share = yields.get(network, {}).get(state, 0.0)
                if share > 0:
                    draw_segment(
                        ax, row + offset, left, share, styles[state], 0.32
                    )
                    left += share
            ticks.append(row + offset)
            labels.append(label)
    ax.set_yticks(ticks, labels)
    for tick in ax.get_yticklabels()[1::2]:
        tick.set_color(MUTED)
    ax.set_xlim(0, 1)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0", "", "50%", "", "100%"])
    ax.invert_yaxis()
    tidy_axes(ax)
    ax.legend(
        [legend_patch(styles[state]) for state in order],
        [product_label(s) if s != UNREACTED else "unreacted" for s in order],
        ncol=2,
        loc="lower left",
        bbox_to_anchor=(0, 1.0),
        handlelength=1.2,
        columnspacing=0.9,
        borderaxespad=0.2,
        fontsize=8.5,
        title=title,
        title_fontsize=10,
        alignment="left",
    )


def figure_yields() -> None:
    """
    Figure: yields after one hour, each model and its rescored copy.

    :return: None.
    :rtype: None
    """
    fig, axes = plt.subplots(
        2, 2, figsize=(WIDTH_IN, 4.4), layout="constrained"
    )
    for ax, letter, (system, temp, label) in zip(
        axes.flat, "abcd", YIELD_FIGURE, strict=True
    ):
        draw_yield_panel(ax, system, temp, f"({letter}) {label}")
    for ax in axes[:, 1]:
        ax.tick_params(labelleft=False)
    for ax in axes[1]:
        ax.set_xlabel("Population after 1 h")
    save(fig, "fig_yields")


def checks_rows(system: str, name: str) -> list[dict[str, str]]:
    """
    Rows of one network comparison table of a system.

    :param system: System name.
    :type system: str
    :param name: CSV file name in data/<system>/checks/.
    :type name: str
    :return: CSV rows.
    :rtype: list[dict[str, str]]
    """
    return read_csv_rows(Path("data") / system / "checks" / name)


def agreement_cell(row: dict[str, str] | None) -> str:
    """
    Table cell for one E2 comparison: does the main product match?

    :param row: One network_agreement.csv row, or None.
    :type row: dict[str, str] or None
    :return: ``same``, a bold ``differs``, or ``--``.
    :rtype: str
    """
    if row is None:
        return "--"
    return (
        "same" if row["same_major_product"] == "True" else (r"\textbf{differs}")
    )


def write_network_table() -> None:
    """
    Write the main-product agreement table for every panel of Fig. 7.

    :return: None.
    :rtype: None
    """
    header = " & ".join(
        [
            "System, $T$",
            *(name for _, name, _, _ in ENGINES),
            "Main product, UMA's rescored copy",
        ]
    )
    lines = [
        r"\begin{tabular}{@{}l*{5}{c}l@{}}",
        r"\toprule",
        header + r" \\",
    ]
    blocks = (
        ("energy", "Each model against its rescored copy"),
        ("arrows", "Each rescored copy against UMA's"),
    )
    for kind, heading in blocks:
        lines += [
            r"\midrule",
            rf"\multicolumn{{7}}{{@{{}}l}}{{\emph{{{heading}}}}} \\",
        ]
        for system, temp, label in CASES:
            rows = {
                (r["comparison"], r["network"].removeprefix("dft_")): r
                for r in checks_rows(system, "network_agreement.csv")
                if r["temperature_k"] == temp
            }
            cells = [
                agreement_cell(rows.get((kind, engine)))
                if not (kind == "arrows" and engine == NOISE_TWIN)
                else "--"
                for engine, _, _, _ in ENGINES
            ]
            uma = rows[("energy", NOISE_TWIN)]["reference_major_product"]
            lines.append(
                " & ".join([label, *cells, product_label(uma)]) + r" \\"
            )
    lines += [r"\bottomrule", r"\end{tabular}"]
    (GENERATED / "network_table.tex").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def formula_rows() -> dict[tuple[str, str], dict[str, dict[str, str]]]:
    """
    Closed-form flip chances per panel and sigma (noise_formula.py).

    :return: Rows keyed by (system, temperature), then by sigma.
    :rtype: dict[tuple[str, str], dict[str, dict[str, str]]]
    """
    rows: dict[tuple[str, str], dict[str, dict[str, str]]] = {}
    for row in read_csv_rows(Path("data/benchmark/noise_formula.csv")):
        key = (row["system"], row["temperature_k"])
        rows.setdefault(key, {})[row["sigma_kcal"]] = row
    return rows


def write_noise_table() -> None:
    """
    Write how often noise on the barriers of UMA's rescored copy changes
    the product, with the closed-form chance in brackets and UMA's own
    gap error (scripts/checks/gap_errors.py).

    :return: None.
    :rtype: None
    """
    header = " & ".join(
        [
            "System, $T$",
            r"$\Delta$",
            "Gap error",
            *(
                rf"$\sigma={lvl.rstrip('0').rstrip('.')}$"
                for lvl in NOISE_LEVELS
            ),
            r"$\sigma_{5\%}$",
            "Unsolved",
        ]
    )
    closed = formula_rows()
    gap_error = {
        (row["system"], row["temperature_k"]): float(row["gap_error_kcal"])
        for row in read_csv_rows(Path("data/benchmark/gap_errors.csv"))
        if row["engine"] == NOISE_TWIN
    }
    lines = [
        r"\begin{tabular}{@{}lrrrrrrrr@{}}",
        r"\toprule",
        header + r" \\",
        r"\midrule",
    ]
    for system, temp, label in CASES:
        rows = {
            r["sigma_kcal"]: r
            for r in checks_rows(system, "network_noise.csv")
            if r["temperature_k"] == temp and r["engine"] == NOISE_TWIN
        }
        formula = closed.get((system, temp), {})
        cells = [
            f"{100 * float(rows[lvl]['major_changed']):.1f}"
            + (
                f" ({float(formula[lvl]['formula_pct']):.1f})"
                if lvl in formula
                else ""
            )
            for lvl in NOISE_LEVELS
        ]
        first = next(iter(formula.values()), None)
        gap = f"{float(first['gap_kcal']):.2f}" if first else "--"
        limit = f"{float(first['sigma_max_5pct_kcal']):.2f}" if first else "--"
        unsolved = sum(int(r["unsolved"]) for r in rows.values())
        error = gap_error.get((system, temp))
        error_cell = "--" if error is None else f"${error:+.2f}$"
        lines.append(
            " & ".join([label, gap, error_cell, *cells, limit, str(unsolved)])
            + r" \\"
        )
    lines += [r"\bottomrule", r"\end{tabular}"]
    (GENERATED / "noise_table.tex").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def write_ccsdt_table() -> None:
    """
    Write the coupled-cluster benchmark table, one row per known step.

    :return: None.
    :rtype: None
    """
    rows = read_csv_rows(Path("data/benchmark/ccsdt_compare.csv"))
    steps = list(dict.fromkeys((r["system"], r["reaction_id"]) for r in rows))
    by_key = {(r["system"], r["reaction_id"], r["engine"]): r for r in rows}
    header = " & ".join(
        [
            "Step",
            "CCSD(T)",
            r"$\omega$B97M-V",
            *(name for _, name, _, _ in ENGINES),
        ]
    )
    lines = [
        r"\begin{tabular}{@{}l*{7}{r}@{}}",
        r"\toprule",
        header + r" \\",
        r"\midrule",
    ]
    errors: dict[str, list[float]] = {}
    for system, rid in steps:
        first = by_key[(system, rid, ENGINES[0][0])]
        ref = optional_float(first, "barrier_ccsdt")
        dft = optional_float(first, "barrier_dft")
        cells = [tex_value(ref), tex_value(dft)]
        if ref is not None and dft is not None:
            errors.setdefault("dft", []).append(abs(dft - ref))
        for engine, _, _, _ in ENGINES:
            val = optional_float(
                by_key[(system, rid, engine)], "barrier_engine"
            )
            cells.append(tex_value(val))
            if ref is not None and val is not None:
                errors.setdefault(engine, []).append(abs(val - ref))
        name = re.sub(r"([A-Z][a-z]?)(\d+)", r"\1$_\2$", first["name"])
        name = name[0].upper() + name[1:]
        name = name.replace("Diels-Alder", "Diels--Alder")
        if first["structures"] != "uma":
            name += r"$^{a}$"
        lines.append(" & ".join([name, *cells]) + r" \\")
    mean = [
        tex_value(float(np.mean(errors[key])) if key in errors else None)
        for key in ("dft", *(engine for engine, _, _, _ in ENGINES))
    ]
    lines += [
        r"\midrule",
        " & ".join(["Mean absolute deviation", "--", *mean]) + r" \\",
        r"\bottomrule",
        r"\end{tabular}",
    ]
    (GENERATED / "ccsdt_table.tex").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def write_common_table() -> None:
    """
    Write the barrier errors on the reactions every model of a set shares,
    with bootstrap intervals (scripts/checks/common_subset.py).

    :return: None.
    :rtype: None
    """
    rows = read_csv_rows(Path("data/benchmark/common_subset_mae.csv"))
    sets = list(dict.fromkeys(row["set"] for row in rows))
    counts = {row["set"]: row["n_reactions"] for row in rows}
    header = " & ".join(
        [
            "Model",
            *(
                f"{name.capitalize()} ({counts[name]} reactions)"
                for name in sets
            ),
        ]
    )
    lines = [
        r"\begin{tabular}{@{}l" + "r" * len(sets) + "@{}}",
        r"\toprule",
        header + r" \\",
        r"\midrule",
    ]
    for engine, name, _, _ in ENGINES:
        cells = []
        for set_name in sets:
            match = [
                r
                for r in rows
                if r["set"] == set_name and r["engine"] == engine
            ]
            cells.append(
                f"{float(match[0]['mae_kcal']):.2f} "
                f"[{float(match[0]['ci_low_kcal']):.2f}, "
                f"{float(match[0]['ci_high_kcal']):.2f}]"
                if match
                else "--"
            )
        lines.append(" & ".join([name, *cells]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (GENERATED / "common_table.tex").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def saddle_search_cells(seeds: list[dict[str, str]], engine: str) -> list[str]:
    """
    Table cells for the DFT saddle searches started from one model.

    :param seeds: Rows of dft_saddle_seeds.csv.
    :type seeds: list[dict[str, str]]
    :param engine: Engine key of the starting model.
    :type engine: str
    :return: Starts that reached a saddle point, median (range) of the
        Sella gradients, and starts that ended more than 1 kcal/mol above
        the saddle point the reaction kept.
    :rtype: list[str]
    """
    mine = [row for row in seeds if row["seed_engine"] == engine]
    found = [row for row in mine if row["above_kept_kcal_mol"]]
    calls = [int(row["calls_saddle"]) for row in found]
    higher = sum(float(row["above_kept_kcal_mol"]) > 1.0 for row in found)
    return [
        f"{len(found)}/{len(mine)}",
        f"{np.median(calls):g} ({min(calls)}--{max(calls)})",
        str(higher),
    ]


def start_cells(
    stage: dict[str, str], pair: dict[str, str] | None
) -> list[str]:
    """
    Table cells on how close one model's starts were to the DFT saddle
    points (scripts/checks/dft_saddle_starts.py).

    :param stage: Row of dft_saddle_stages.csv for the model.
    :type stage: dict[str, str]
    :param pair: Row of dft_saddle_paired.csv, None for GFN2-xTB itself.
    :type pair: dict[str, str] or None
    :return: Median DFT force on the start, median RMSD to the DFT saddle
        point, and the Sella gradients on the reactions also started from
        GFN2-xTB, with GFN2-xTB's in brackets.
    :rtype: list[str]
    """
    shared = (
        "--"
        if pair is None
        else f"{pair['calls_saddle_engine']} ({pair['calls_saddle_xtb']})"
    )
    return [
        f"{float(stage['median_seed_dft_fmax_ev_a']):.2f}",
        f"{float(stage['median_rmsd_from_seed_ang']):.3f}",
        shared,
    ]


def write_dft_saddle_table() -> None:
    """
    Write the summary of the DFT saddle searches per starting model
    (scripts/checks/dft_saddle_summary.py and dft_network_compare.py).

    :return: None.
    :rtype: None
    """
    seeds = read_csv_rows(Path("data/benchmark/dft_saddle_seeds.csv"))
    barriers = read_csv_rows(Path("data/benchmark/dft_saddle_barriers.csv"))
    systems = {row["system"] for row in seeds}
    panels = [case for case in CASES if case[0] in systems]
    agreement = {
        (system, row["temperature_k"], row["network"]): row
        for system in systems
        for row in checks_rows(system, "dft_network_agreement.csv")
    }
    columns = {
        engine: saddle_search_cells(seeds, engine) for engine, *_ in ENGINES
    }
    benchmark = Path("data/benchmark")
    stages = {
        row["seed_engine"]: row
        for row in read_csv_rows(benchmark / "dft_saddle_stages.csv")
    }
    paired = {
        row["engine"]: row
        for row in read_csv_rows(benchmark / "dft_saddle_paired.csv")
    }
    for engine, *_ in ENGINES:
        diffs = [row for row in barriers if row["engine"] == engine]
        on_model = [abs(float(row["dft_on_model_minus_dft"])) for row in diffs]
        own = [abs(float(row["engine_minus_dft"])) for row in diffs]
        columns[engine] += [
            f"{np.mean(on_model):.2f} ({max(on_model):.2f})",
            f"{np.mean(own):.2f}",
        ]
        for network in (engine, f"dft_{engine}"):
            same = sum(
                agreement[(system, temp, network)]["same_major_product"]
                == "True"
                for system, temp, _ in panels
            )
            columns[engine].append(f"{same}/{len(panels)}")
        columns[engine] += start_cells(stages[engine], paired.get(engine))
    labels = (
        (r"\emph{Saddle search from the model's saddle points}", None),
        ("Starts that reached a DFT saddle point", 0),
        (r"DFT force on the start, median (eV/\AA{})", 7),
        (r"RMSD from the start to the DFT saddle point, median (\AA{})", 8),
        ("Sella gradients, median (range)", 1),
        (r"Sella gradients on the reactions shared with GFN2-xTB$^b$", 9),
        (r"Starts that ended on a higher saddle point$^a$", 2),
        (r"\emph{Barriers against the DFT saddle points, \kcal{}}", None),
        (r"DFT on the model's saddle points, mean $|\Delta|$ (max)", 3),
        (r"The model itself, mean $|\Delta|$", 4),
        (r"\emph{Main product as in the DFT network}", None),
        ("The model's own network", 5),
        ("Its rescored copy", 6),
    )
    lines = [
        r"\begin{tabular}{@{}l*{5}{c}@{}}",
        r"\toprule",
        " & ".join(["", *(name for _, name, _, _ in ENGINES)]) + r" \\",
    ]
    for label, index in labels:
        if index is None:
            lines += [
                r"\midrule",
                rf"\multicolumn{{6}}{{@{{}}l}}{{{label}}} \\",
            ]
            continue
        cells = [columns[engine][index] for engine, *_ in ENGINES]
        lines.append(" & ".join([label, *cells]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (GENERATED / "dft_saddle_table.tex").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def draw_stage_bar(ax: plt.Axes) -> None:
    """
    One stacked bar of every DFT gradient of the saddle searches, split by
    stage (scripts/checks/dft_saddle_starts.py).

    :param ax: Target axes.
    :type ax: plt.Axes
    :return: None.
    :rtype: None
    """
    rows = read_csv_rows(Path("data/benchmark/dft_saddle_stages.csv"))
    every = next(row for row in rows if row["seed_engine"] == "all")
    total, left = int(every["calls_total"]), 0
    for column, _, style in STAGES:
        calls = int(every[column])
        draw_segment(ax, 0, left, calls, style, height=0.7)
        ax.text(
            left + calls / 2,
            0,
            f"{100 * calls / total:.0f}%",
            ha="center",
            va="center",
            fontsize=8.5,
            color="white" if style["color"] == "#3a3a37" else INK,
        )
        left += calls
    ax.set_xlim(0, total)
    ax.set_ylim(-0.5, 0.5)
    ax.axis("off")
    ax.legend(
        [legend_patch(style) for *_, style in STAGES],
        [name for _, name, _ in STAGES],
        ncol=2,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.0),
        handlelength=1.2,
        columnspacing=1.0,
        fontsize=8,
    )


def draw_search_strip(ax: plt.Axes) -> None:
    """
    Sella gradients of every DFT search, one row per starting model, with
    each model's median and GFN2-xTB's median as a dashed guide.

    :param ax: Target axes.
    :type ax: plt.Axes
    :return: None.
    :rtype: None
    """
    seeds = read_csv_rows(Path("data/benchmark/dft_saddle_seeds.csv"))
    for row, (engine, _, color, marker) in enumerate(ENGINES):
        calls = sorted(
            int(r["calls_saddle"]) for r in seeds if r["seed_engine"] == engine
        )
        lanes = swarm_lanes(calls, gap=STRIP_GAP)
        ax.plot(
            calls,
            [row + SWARM_PITCH * lane for lane in lanes],
            linestyle="none",
            marker=marker,
            color=color,
            markersize=4.2,
            markeredgecolor="white",
            markeredgewidth=0.3,
            zorder=3,
        )
        middle = float(np.median(calls))
        ax.plot([middle] * 2, [row - 0.45, row + 0.45], color=INK, zorder=4)
        if engine == "xtb":
            ax.axvline(middle, color=INK2, lw=0.6, ls=(0, (3, 2)), zorder=1)
    row_labels(ax, [name for _, name, _, _ in ENGINES])
    ax.set_xlim(0, 66)
    ax.set_xlabel("Search gradients per start")
    tidy_axes(ax)


def flip_shares(system: str, temperature: str) -> list[tuple[float, ...]]:
    """
    Simulated flip shares of UMA's rescored copy with 95% Wilson
    intervals, one row per noise level.

    :param system: System name.
    :type system: str
    :param temperature: Temperature as written in the CSV.
    :type temperature: str
    :return: (sigma, share, low, high) per level, shares in percent.
    :rtype: list[tuple[float, ...]]
    """
    out = []
    for row in checks_rows(system, "network_noise.csv"):
        if row["engine"] != NOISE_TWIN or row["temperature_k"] != temperature:
            continue
        sigma = float(row["sigma_kcal"])
        draws = int(row["draws"]) - int(row["unsolved"])
        hits = round(float(row["major_changed"]) * draws)
        z2 = 1.96**2
        centre = (hits + z2 / 2) / (draws + z2)
        half = math.sqrt(hits * (draws - hits) / draws + z2 / 4) * 1.96
        half /= draws + z2
        share = 100 * hits / draws
        if sigma > 0:
            low, high = 100 * (centre - half), 100 * (centre + half)
            out.append((sigma, share, low, high))
    return out


def draw_flip_panel(ax: plt.Axes) -> None:
    """
    Chance that barrier noise changes the main product: Equation 10 as
    curves, the noise simulation as points with 95% intervals.

    :param ax: Target axes.
    :type ax: plt.Axes
    :return: None.
    :rtype: None
    """
    sigma = np.linspace(0.05, 3.2, 160)
    for gap, color in ((4.4, INK), (2.0, MUTED)):
        chance = [50 * math.erfc(gap / (2 * s)) for s in sigma]
        label = rf"Eq. 10, $\Delta$ = {gap}"
        ax.plot(sigma, chance, color=color, lw=1.1, label=label)
    ax.axhline(5, color=MUTED, lw=0.6, ls=":")
    ax.text(3.18, 6.2, "5%", ha="right", fontsize=7.5, color=MUTED)
    for index, (system, temp, label, marker, color) in enumerate(CONTESTS):
        points = flip_shares(system, temp)
        shift = 0.05 if index % 2 else -0.05
        ax.errorbar(
            [p[0] + shift for p in points],
            [p[1] for p in points],
            yerr=[[p[1] - p[2] for p in points], [p[3] - p[1] for p in points]],
            linestyle="none",
            marker=marker,
            markersize=4.5,
            color=color,
            markerfacecolor="white" if index % 2 else color,
            elinewidth=0.7,
            capsize=1.5,
            label=label,
        )
    ax.set_xlim(0, 3.25)
    ax.set_ylim(0, 56)
    ax.set_xlabel(r"Barrier noise $\sigma$ (kcal/mol)")
    ax.set_ylabel("Main product changed (%)")
    flip_legend(ax)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    title = r"(b) Flip probability against $\sigma$"
    ax.set_title(title, loc="left", fontsize=10)


def flip_legend(ax: plt.Axes) -> None:
    """
    Legend below the flip panel, in two columns: each Equation 10 curve
    heads the column of the systems whose gap it uses.

    :param ax: Target axes, with the two curves drawn before the CONTESTS.
    :type ax: plt.Axes
    :return: None.
    :rtype: None
    """
    handles, labels = ax.get_legend_handles_labels()
    order = (0, 2, 3, 1, 4, 5)
    ax.legend(
        [handles[i] for i in order],
        [labels[i] for i in order],
        loc="upper center",
        bbox_to_anchor=(0.5, -0.24),
        ncol=2,
        fontsize=7,
        handlelength=1.6,
        columnspacing=1.2,
        frameon=False,
    )


def figure_search_noise() -> None:
    """
    Figure: where the DFT gradients of the saddle searches went, and how
    often barrier noise changes the main product.

    :return: None.
    :rtype: None
    """
    fig = plt.figure(figsize=(WIDTH_IN, 2.85), layout="constrained")
    left, right = fig.subfigures(1, 2, width_ratios=[1.05, 1], wspace=0.04)
    bar, strip = left.subplots(2, 1, height_ratios=[1, 2.7])
    draw_stage_bar(bar)
    bar.set_title(
        "(a) Where the 6,817 DFT gradients went", loc="left", fontsize=10
    )
    draw_search_strip(strip)
    draw_flip_panel(right.subplots())
    save(fig, "fig_search_noise")


def main() -> None:
    """
    Draw every figure and write the number tables.

    :return: None.
    :rtype: None
    """
    FIGURES.mkdir(parents=True, exist_ok=True)
    GENERATED.mkdir(parents=True, exist_ok=True)
    apply_style()
    figure_discovery()
    figure_outcomes()
    figure_dft_errors()
    figure_barriers()
    figure_selectivity()
    figure_networks()
    figure_yields()
    figure_search_noise()
    write_number_table()
    write_dft_table()
    write_network_table()
    write_noise_table()
    write_ccsdt_table()
    write_common_table()
    write_dft_saddle_table()
    write_radical_table()


if __name__ == "__main__":
    main()
