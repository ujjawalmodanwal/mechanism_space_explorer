"""
Reaction network construction and Eyring transition state theory rates.

Builds directed graphs where nodes represent reaction states with Gibbs free
energies and edges represent elementary steps with forward activation barriers
and Eyring rate constants. Steps that join the same two states share one edge
whose rate constant is the sum of theirs.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import ase.units as units
import networkx as nx
import numpy as np

__all__ = [
    "KCAL_MOL_EV",
    "ReactionBarrier",
    "add_bidirectional_barrier_edges",
    "add_reaction_edge",
    "apply_barrier",
    "build_network",
    "eyring_rate",
    "parallel_ts_ev",
    "populate_nodes",
]

KCAL_MOL_EV: float = units.kcal / units.mol


@dataclass(frozen=True, slots=True)
class ReactionBarrier:
    """
    Activation barrier specification for reaction between two states.

    :param state_a: Reactant state identifier.
    :type state_a: str
    :param state_b: Product state identifier.
    :type state_b: str
    :param dg_act_ev: Forward activation barrier from state_a in eV.
    :type dg_act_ev: float
    :param barrierless: Whether the reaction is barrierless.
    :type barrierless: bool
    :param source: Origin of candidate reaction ('md' or 'literature').
    :type source: str
    :param literature_name: Literature reaction identifier name if applicable.
    :type literature_name: str or None
    :param reaction_id: Frozen reaction the barrier belongs to, if known.
    :type reaction_id: str or None
    """

    state_a: str
    state_b: str
    dg_act_ev: float
    barrierless: bool = False
    source: str = "md"
    literature_name: str | None = None
    reaction_id: str | None = None


def eyring_rate(dg_act_ev: float, temperature_k: float) -> float:
    """
    Calculate Eyring transition state theory rate constant.

    :param dg_act_ev: Forward activation barrier in eV.
    :type dg_act_ev: float
    :param temperature_k: Reaction temperature in Kelvin.
    :type temperature_k: float
    :return: First-order rate constant in s^-1.
    :rtype: float
    """
    prefactor = (units._k * temperature_k) / units._hplanck
    thermal_energy = units.kB * temperature_k
    return float(prefactor * np.exp(-dg_act_ev / thermal_energy))


def add_reaction_edge(
    graph: nx.DiGraph,
    source: str,
    target: str,
    ts_ev: float,
    temperature_k: float,
    barrierless: bool = False,
    edge_source: str = "md",
    literature_name: str | None = None,
) -> None:
    """
    Add single directed reaction edge with kinetic rate attributes.

    :param graph: Reaction network graph.
    :type graph: nx.DiGraph
    :param source: Reactant node key.
    :type source: str
    :param target: Product node key.
    :type target: str
    :param ts_ev: Transition state energy in eV.
    :type ts_ev: float
    :param temperature_k: Reaction temperature in Kelvin.
    :type temperature_k: float
    :param barrierless: Whether the edge represents a barrierless step.
    :type barrierless: bool
    :param edge_source: Provenance of the reaction edge.
    :type edge_source: str
    :param literature_name: Literature name if matched.
    :type literature_name: str or None
    :return: None.
    :rtype: None
    """
    dg_act_ev = ts_ev - graph.nodes[source]["g_ev"]
    dg_rxn_ev = graph.nodes[target]["g_ev"] - graph.nodes[source]["g_ev"]
    rate_constant = eyring_rate(dg_act_ev, temperature_k)
    graph.add_edge(
        source,
        target,
        ts_ev=ts_ev,
        dg_act_ev=dg_act_ev,
        dg_rxn_ev=dg_rxn_ev,
        rate_s=rate_constant,
        barrierless=barrierless,
        source=edge_source,
        literature_name=literature_name,
    )


def add_bidirectional_barrier_edges(
    graph: nx.DiGraph,
    state_a: str,
    state_b: str,
    ts_ev: float,
    temperature_k: float,
    barrierless: bool = False,
    edge_source: str = "md",
    literature_name: str | None = None,
) -> None:
    """
    Add forward and reverse reaction edges between two states.

    :param graph: Reaction network graph.
    :type graph: nx.DiGraph
    :param state_a: Reactant state identifier.
    :type state_a: str
    :param state_b: Product state identifier.
    :type state_b: str
    :param ts_ev: Transition state energy in eV.
    :type ts_ev: float
    :param temperature_k: Reaction temperature in Kelvin.
    :type temperature_k: float
    :param barrierless: Whether the edge represents a barrierless step.
    :type barrierless: bool
    :param edge_source: Provenance of the reaction edge.
    :type edge_source: str
    :param literature_name: Literature name if matched.
    :type literature_name: str or None
    :return: None.
    :rtype: None
    """
    for src, dst in ((state_a, state_b), (state_b, state_a)):
        add_reaction_edge(
            graph,
            src,
            dst,
            ts_ev,
            temperature_k,
            barrierless=barrierless,
            edge_source=edge_source,
            literature_name=literature_name,
        )


def parallel_ts_ev(
    ts_a_ev: float, ts_b_ev: float, temperature_k: float
) -> float:
    """
    Effective transition state free energy of two parallel steps.

    Two steps that join the same pair of states act as one edge whose rate
    constant is the sum of theirs, so the effective transition state lies at
    -kT ln(exp(-G_a/kT) + exp(-G_b/kT)), at most kT ln 2 below the lower one.

    :param ts_a_ev: Transition state free energy of one step in eV.
    :type ts_a_ev: float
    :param ts_b_ev: Transition state free energy of the other step in eV.
    :type ts_b_ev: float
    :param temperature_k: Reaction temperature in Kelvin.
    :type temperature_k: float
    :return: Effective transition state free energy in eV.
    :rtype: float
    """
    thermal_energy = units.kB * temperature_k
    return float(
        -thermal_energy
        * np.logaddexp(-ts_a_ev / thermal_energy, -ts_b_ev / thermal_energy)
    )


def apply_barrier(
    graph: nx.DiGraph, barrier: ReactionBarrier, temperature_k: float
) -> int:
    """
    Add bidirectional edges for barrier and return 1 if clamped else 0.

    When an earlier step already joins the same two states, both steps
    share the edge with the sum of their rate constants, and the edge keeps
    the labels of the step with the lower transition state.

    :param graph: Reaction network graph.
    :type graph: nx.DiGraph
    :param barrier: Reaction barrier specification.
    :type barrier: ReactionBarrier
    :param temperature_k: Reaction temperature in Kelvin.
    :type temperature_k: float
    :return: 1 if clamped else 0.
    :rtype: int
    """
    g_a_ev = graph.nodes[barrier.state_a]["g_ev"]
    g_b_ev = graph.nodes[barrier.state_b]["g_ev"]
    ts_raw_ev = g_a_ev + float(barrier.dg_act_ev)
    ts_ev = max(ts_raw_ev, g_a_ev, g_b_ev)
    clamped = 0 if barrier.barrierless else int(ts_ev > ts_raw_ev)
    barrierless = barrier.barrierless
    source, name = barrier.source, barrier.literature_name
    earlier = graph.get_edge_data(barrier.state_a, barrier.state_b)
    if earlier is not None:
        if earlier["ts_ev"] <= ts_ev:
            barrierless = earlier["barrierless"]
            source, name = earlier["source"], earlier["literature_name"]
        ts_ev = max(
            parallel_ts_ev(earlier["ts_ev"], ts_ev, temperature_k),
            g_a_ev,
            g_b_ev,
        )
    add_bidirectional_barrier_edges(
        graph,
        barrier.state_a,
        barrier.state_b,
        ts_ev,
        temperature_k,
        barrierless=barrierless,
        edge_source=source,
        literature_name=name,
    )
    return clamped


def populate_nodes(graph: nx.DiGraph, state_g_ev: Mapping[str, float]) -> None:
    """
    Populate graph nodes with Gibbs free energies.

    :param graph: Reaction network graph to populate.
    :type graph: nx.DiGraph
    :param state_g_ev: Mapping of state identifiers to free energies in eV.
    :type state_g_ev: Mapping[str, float]
    :return: None.
    :rtype: None
    """
    for state, g_ev in state_g_ev.items():
        graph.add_node(state, g_ev=float(g_ev))


def build_network(
    state_g_ev: Mapping[str, float],
    barriers: Sequence[ReactionBarrier],
    temperature_k: float,
) -> nx.DiGraph:
    """
    Construct reaction network with node free energies and kinetic rates.

    :param state_g_ev: Mapping of state identifiers to free energies in eV.
    :type state_g_ev: Mapping[str, float]
    :param barriers: Sequence of reaction barrier specifications.
    :type barriers: Sequence[ReactionBarrier]
    :param temperature_k: Reaction temperature in Kelvin.
    :type temperature_k: float
    :return: Directed reaction network.
    :rtype: nx.DiGraph
    """
    graph = nx.DiGraph(temperature_k=float(temperature_k), clamped=0)
    populate_nodes(graph, state_g_ev)
    graph.graph["clamped"] = sum(
        apply_barrier(graph, barrier, temperature_k) for barrier in barriers
    )
    return graph
