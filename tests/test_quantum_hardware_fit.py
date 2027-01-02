"""Tests for the quantum hardware fit checks of the hard QKP instances."""

from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from qkp.qkp_generation import qkp_objective
from qkp.quantum_hardware_fit import (
    coefficient_spread,
    is_clique_embedding,
    ising,
    qubo,
    qubo_energy,
    slack_bits,
)

RESULTS = REPO_ROOT / "qkp" / "results" / "quantum_hardware_fit.json"

# Five items, two pair bonuses and a capacity that rules out the best unconstrained choice.
SMALL: dict[str, Any] = {
    "values": [6, 5, 4, 3, 1],
    "weights": [4, 3, 3, 2, 1],
    "capacity": 7,
    "constant": 0,
    "quadratic_values": [{"items": [1, 2], "value": 4}, {"items": [0, 3], "value": 2}],
}

# Taking both items breaks the capacity by one unit and gains 100, so a weak penalty fails.
TIGHT: dict[str, Any] = {
    "values": [100, 100],
    "weights": [2, 2],
    "capacity": 3,
    "constant": 0,
    "quadratic_values": [],
}


def _constrained_optimum(instance: dict[str, Any]) -> float:
    """Return the best objective over feasible item sets by enumeration."""
    n = len(instance["values"])
    return max(
        qkp_objective(instance, [i for i in range(n) if x[i]])
        for x in itertools.product((0, 1), repeat=n)
        if sum(w for w, b in zip(instance["weights"], x) if b) <= instance["capacity"]
    )


@pytest.mark.parametrize("capacity", [0, 1, 2, 7, 10, 1_000_000])
def test_slack_bits_cover_every_slack_from_zero_to_capacity(capacity: int) -> None:
    bits = slack_bits(capacity)
    assert sum(bits) == capacity
    if capacity <= 10:
        sums = {sum(c) for r in range(len(bits) + 1) for c in itertools.combinations(bits, r)}
        assert sums == set(range(capacity + 1))


def test_slack_bits_need_twenty_bits_for_a_capacity_of_one_million() -> None:
    assert len(slack_bits(1_000_000)) == 20


@pytest.mark.parametrize("instance", [SMALL, TIGHT], ids=["small", "tight"])
def test_slack_qubo_minimum_is_the_constrained_optimum(instance: dict[str, Any]) -> None:
    n = len(instance["values"])
    linear, quadratic, constant, num_vars = qubo(instance, "slack")
    best = min(
        itertools.product((0, 1), repeat=num_vars),
        key=lambda x: qubo_energy(linear, quadratic, constant, list(x)),
    )
    energy = qubo_energy(linear, quadratic, constant, list(best))
    chosen = [i for i in range(n) if best[i]]
    assert sum(instance["weights"][i] for i in chosen) <= instance["capacity"]
    assert -energy == pytest.approx(_constrained_optimum(instance))
    assert qkp_objective(instance, chosen) == pytest.approx(_constrained_optimum(instance))


def test_unbalanced_qubo_uses_one_variable_per_item_and_couples_every_pair() -> None:
    _, quadratic, _, num_vars = qubo(SMALL, "unbalanced")
    assert num_vars == 5
    assert set(quadratic) == set(itertools.combinations(range(5), 2))


def test_unbalanced_qubo_energy_matches_its_formula() -> None:
    l1, l2 = 0.7, 0.3
    linear, quadratic, constant, _ = qubo(SMALL, "unbalanced", strengths=(l1, l2))
    for x in itertools.product((0, 1), repeat=5):
        chosen = [i for i in range(5) if x[i]]
        slack = SMALL["capacity"] - sum(SMALL["weights"][i] for i in chosen)
        expected = -qkp_objective(SMALL, chosen) - l1 * slack + l2 * slack**2
        assert qubo_energy(linear, quadratic, constant, list(x)) == pytest.approx(expected)


def test_qubo_rejects_an_unknown_method() -> None:
    with pytest.raises(ValueError, match="Unknown method"):
        qubo(SMALL, "indicator")


def test_ising_energy_equals_qubo_energy_on_every_assignment() -> None:
    linear, quadratic, constant, num_vars = qubo(SMALL, "slack")
    fields, couplings, offset = ising(linear, quadratic, constant)
    for x in itertools.product((0, 1), repeat=num_vars):
        z = [1 - 2 * b for b in x]
        spin = offset + sum(c * z[i] for i, c in fields.items())
        spin += sum(c * z[i] * z[j] for (i, j), c in couplings.items())
        assert spin == pytest.approx(qubo_energy(linear, quadratic, constant, list(x)))


def test_coefficient_spread_counts_small_values_and_bonuses() -> None:
    # 50 and 10 sit between one and ten percent of the largest, so only 9, 5 and 1 count.
    instance = {
        "values": [1000, 500, 50, 9, 5],
        "weights": [1000, 500, 50, 9, 5],
        "capacity": 1200,
        "quadratic_values": [
            {"items": [0, 1], "value": 200},
            {"items": [2, 3], "value": 10},
            {"items": [3, 4], "value": 1},
        ],
        "best_known_solution": [1, 2, 3, 4],
    }
    spread = coefficient_spread(instance)
    assert spread["items_under_1pct_of_largest_value"] == 2
    assert spread["chosen_items_under_1pct"] == 2
    assert spread["bonuses_under_1pct_of_largest_bonus"] == 1
    assert 0 < spread["slack_largest_bonus_over_largest_coupling"] < 1


def test_qaoa_circuit_has_one_zz_term_per_coupled_pair() -> None:
    pytest.importorskip("qiskit")
    from qkp.quantum_hardware_fit import qaoa_circuit

    linear, quadratic, _, num_vars = qubo(SMALL, "unbalanced")
    circuit = qaoa_circuit(linear, quadratic, num_vars)
    operator = circuit.cost_operator
    zz = [p for p in operator.paulis.to_labels() if len(p) - p.count("I") == 2]
    assert circuit.num_qubits == 5
    assert len(zz) == 10


@pytest.mark.parametrize(
    ("layout", "size", "expected"),
    [("pegasus", 3, 24), ("pegasus", 4, 36), ("zephyr", 2, 24), ("zephyr", 3, 40)],
)
def test_largest_clique_matches_the_known_size_on_small_layouts(
    layout: str, size: int, expected: int
) -> None:
    dnx = pytest.importorskip("dwave_networkx")
    pytest.importorskip("minorminer")
    from qkp.quantum_hardware_fit import largest_clique

    # Pegasus P(m) holds a clique of 12(m - 1) and Zephyr Z(m, 4) one of 16m - 8.
    graph = dnx.pegasus_graph(size) if layout == "pegasus" else dnx.zephyr_graph(size, 4)
    assert largest_clique(graph)[0] == expected


def test_committed_results_are_consistent() -> None:
    results = json.loads(RESULTS.read_text())
    for row in results["gate_model"]:
        if "two_qubit_gates" in row:
            # Every mapped CZ has an error of at least the smallest one, so the product is at most this.
            assert 0 < row["chance_no_cz_error"] <= (1 - 1e-4) ** row["two_qubit_gates"]
            assert row["dead_couplers_left_out"] == 13
            assert row["parity_network_cnots"] >= row["coupled_pairs"]
        else:
            assert row["qubits"] > 156
    full = [r for r in results["annealer_layouts"] if r["share_missing"] == 0]
    assert {r["busclique_full_problem"] for r in full} == {180, 184}


def test_is_clique_embedding_accepts_a_hand_built_embedding_and_rejects_each_defect() -> None:
    nx = pytest.importorskip("networkx")

    # Three chains of two qubits around a six-cycle; each pair meets on one coupler.
    graph = nx.cycle_graph(6)
    good = {0: [0, 1], 1: [2, 3], 2: [4, 5]}
    assert is_clique_embedding(graph, good)
    assert not is_clique_embedding(graph, {0: [0, 1], 1: [1, 2], 2: [4, 5]})  # shared qubit
    assert not is_clique_embedding(graph, {0: [0, 2], 1: [3], 2: [4, 5]})  # broken chain
    assert not is_clique_embedding(graph, {0: [0, 1], 1: [2, 3], 2: [4, 6]})  # missing qubit
    assert not is_clique_embedding(graph, {0: [0, 1], 1: [2, 3], 2: []})  # empty chain
    assert not is_clique_embedding(graph, {0: [0, 0, 1], 1: [2, 3], 2: [4, 5]})  # qubit twice in one chain
    cut = graph.copy()
    cut.remove_edge(5, 0)  # chains 0 and 2 no longer share a coupler
    assert not is_clique_embedding(cut, good)


def test_extend_clique_embedding_keeps_the_start_and_stays_valid_on_a_damaged_layout() -> None:
    dnx = pytest.importorskip("dwave_networkx")
    pytest.importorskip("minorminer")
    import random

    from qkp.quantum_hardware_fit import busclique_embedding, extend_clique_embedding

    graph = dnx.pegasus_graph(4)
    rng = random.Random(0)
    graph.remove_nodes_from([q for q in list(graph.nodes) if rng.random() < 0.05])
    start = busclique_embedding(graph)
    extended = extend_clique_embedding(graph, start)
    assert len(extended) >= len(start)
    assert all(extended[k] == sorted(start[k]) for k in start)
    for size in range(len(start), len(extended) + 1):
        assert is_clique_embedding(graph, {k: extended[k] for k in range(size)})


def test_extend_clique_embedding_adds_the_chain_that_fits_on_a_six_cycle() -> None:
    nx = pytest.importorskip("networkx")
    from qkp.quantum_hardware_fit import extend_clique_embedding

    # Known oracle: qubits 4 and 5 are free and touch both chains, so one more variable fits.
    extended = extend_clique_embedding(nx.cycle_graph(6), {0: [0, 1], 1: [2, 3]})
    assert extended == {0: [0, 1], 1: [2, 3], 2: [4, 5]}


def test_committed_clique_embeddings_are_valid_and_match_the_results() -> None:
    pytest.importorskip("dwave_networkx")
    from qkp.quantum_hardware_fit import LAYOUTS, MISSING_SHARES, damaged_layout

    rows = json.loads(RESULTS.read_text())["annealer_layouts"]
    assert len(rows) == len(LAYOUTS) * len(MISSING_SHARES)
    for row in rows:
        cert = json.loads((REPO_ROOT / row["certificate"]).read_text())
        layout, graph_call = LAYOUTS[row["layout"]]
        assert cert["graph"] == graph_call
        assert cert["layout"] == row["layout"] and cert["share_missing"] == row["share_missing"]
        graph, removed = damaged_layout(layout, cert["share_missing"], cert["removal_seed"])
        assert removed == cert["removed_qubits"]
        assert row["share_removed"] == len(removed) / (graph.number_of_nodes() + len(removed))
        assert graph.number_of_nodes() == row["working_qubits"]
        chains = [cert["embedding"][str(k)] for k in range(len(cert["embedding"]))]
        assert is_clique_embedding(graph, dict(enumerate(chains)))
        assert len(chains) == row["full_problem_extended"]
        assert max(map(len, chains)) == row["extended_longest_chain"]
        assert cert["busclique_full_problem"] == row["busclique_full_problem"]
        bound = max(map(len, chains[: row["busclique_full_problem"]]))
        assert bound == row["busclique_longest_chain"]
        same = row["full_problem_same_chain"]
        assert max(map(len, chains[:same])) <= bound
        assert same == len(chains) or len(chains[same]) > bound
        for size, chain in row["longest_chain_for"].items():
            expected = max(map(len, chains[: int(size)])) if int(size) <= len(chains) else None
            assert chain == expected


def test_gurobi_time_proves_a_small_instance_of_the_hard_recipe() -> None:
    pytest.importorskip("gurobipy")
    from qkp.multigroup_qkp_generation import multigroup_qkp_instance
    from qkp.quantum_hardware_fit import gurobi_time

    timed = gurobi_time(multigroup_qkp_instance(12, 1000, 3, 0.01, 100, 0), time_limit=30)
    assert timed["gurobi_proven"] is True
    assert timed["gurobi_seconds"] > 0


def test_working_target_leaves_out_the_thirteen_dead_couplers_of_the_snapshot() -> None:
    pytest.importorskip("qiskit_ibm_runtime")
    from qiskit_ibm_runtime.fake_provider import FakeMarrakesh

    from qkp.quantum_hardware_fit import working_target

    backend = FakeMarrakesh()
    target, dead = working_target(backend)
    assert len({tuple(sorted(q)) for q in dead}) == 13
    assert len(target["cz"]) == len(backend.target["cz"]) - len(dead)
    assert not dead & set(target["cz"])
    assert all(target["cz"][q].error < 1 for q in target["cz"])


def test_ibm_fit_maps_only_onto_working_couplers_and_multiplies_their_errors() -> None:
    pytest.importorskip("qiskit_ibm_runtime")
    from qkp.quantum_hardware_fit import ibm_fit, qaoa_circuit

    linear, quadratic, _, num_vars = qubo(SMALL, "unbalanced")
    fit = ibm_fit(qaoa_circuit(linear, quadratic, num_vars))
    assert fit["dead_couplers_left_out"] == 13
    assert fit["two_qubit_gates"] >= 10
    assert (1 - 0.05) ** fit["two_qubit_gates"] < fit["chance_no_cz_error"] < 1


def test_ibm_fit_hands_the_transpiler_a_target_without_dead_couplers(monkeypatch) -> None:
    pytest.importorskip("qiskit_ibm_runtime")
    import qiskit.transpiler as transpiler
    from qiskit_ibm_runtime.fake_provider import FakeMarrakesh

    from qkp.quantum_hardware_fit import ibm_fit, qaoa_circuit, working_target

    # The small circuit lands on good couplers anyway, so check the target the mapping sees.
    seen = {}
    real = transpiler.generate_preset_pass_manager

    def spy(*args, **kwargs):
        seen["target"] = kwargs["target"]
        return real(*args, **kwargs)

    monkeypatch.setattr(transpiler, "generate_preset_pass_manager", spy)
    linear, quadratic, _, num_vars = qubo(SMALL, "unbalanced")
    ibm_fit(qaoa_circuit(linear, quadratic, num_vars))
    _, dead = working_target(FakeMarrakesh())
    assert dead and not dead & set(seen["target"]["cz"])


def test_parity_network_cnots_needs_at_least_one_cnot_per_coupled_pair() -> None:
    pytest.importorskip("qiskit")
    from qkp.quantum_hardware_fit import parity_network_cnots

    # Known oracle: five variables couple in all 10 pairs, and each CNOT adds at most one pair parity.
    linear, quadratic, _, num_vars = qubo(SMALL, "unbalanced")
    assert parity_network_cnots(linear, quadratic, num_vars) >= 10


def test_parity_network_cnots_given_one_coupled_pair_returns_two() -> None:
    pytest.importorskip("qiskit")
    from qkp.quantum_hardware_fit import parity_network_cnots

    # Hand oracle: one CNOT makes the pair parity, and one more must undo it, since one CNOT is not the identity.
    assert parity_network_cnots({0: 1.0, 1: 1.0}, {(0, 1): 1.0}, 2) == 2
    assert parity_network_cnots({0: 1.0, 1: 1.0}, {}, 2) == 0
