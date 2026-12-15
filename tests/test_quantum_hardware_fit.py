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
            chance = (1 - row["median_cz_error"]) ** row["two_qubit_gates"]
            assert row["chance_no_cz_error"] == pytest.approx(chance)
        else:
            assert row["qubits"] > 156
    full = [r for r in results["annealer_layouts"] if r["share_missing"] == 0]
    assert {r["largest_full_problem"] for r in full} == {180, 184}


def test_gurobi_time_proves_a_small_instance_of_the_hard_recipe() -> None:
    pytest.importorskip("gurobipy")
    from qkp.multigroup_qkp_generation import multigroup_qkp_instance
    from qkp.quantum_hardware_fit import gurobi_time

    timed = gurobi_time(multigroup_qkp_instance(12, 1000, 3, 0.01, 100, 0), time_limit=30)
    assert timed["gurobi_proven"] is True
    assert timed["gurobi_seconds"] > 0
