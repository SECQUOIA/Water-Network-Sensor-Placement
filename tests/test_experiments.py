"""Unit tests for src/experiments.py: sweeps that run the solvers.

coverage is tested with EnumeratingSolver, a stand-in for Gurobi that solves the small Pyomo models by
enumeration. sensor_placement_results is covered indirectly by the Pyomo model tests in tests/oracles.

Test names follow test__function__given_condition__expected_outcome. Tests marked xfail document a
confirmed bug listed in docs/code_review.md; delete the marker when the bug is fixed.
"""

from __future__ import annotations

import networkx as nx
import pytest
from enumeration_solver import enumerate_binary_pyomo_model

from src import experiments, formulations


class EnumeratingSolver:
    """Stands in for the Pyomo Gurobi solver: solve() leaves the model's variables at an optimum, found by enumeration."""

    def solve(self, model, tee=False):
        best = enumerate_binary_pyomo_model(model)
        for node, bit in best.sensors.items():
            model.x[node].value = bit
        return best


@pytest.fixture
def costly_sensor_pipe():
    """The pipe a - b - c with costly sensors (5.0) and light pipes (0.1).

    With 'at most s' sensors the optimum places none; with 'exactly s' it pays 5 s.
    """
    graph = nx.Graph([("a", "b"), ("b", "c")])
    vertex_cost = {"a": 5.0, "b": 5.0, "c": 5.0}
    edge_weight = {("a", "b"): 0.1, ("b", "c"): 0.1}
    base = formulations.create_pyomo_model(graph, {n: 1.0 for n in "abc"}, vertex_cost, edge_weight, "pipe")
    return graph, base


@pytest.fixture
def costly_sensor_vertex_costs():
    """The same pipe as (graph, vertex costs, edge weights), the inputs of build_Q_matrix."""
    graph = nx.Graph([("a", "b"), ("b", "c")])
    return graph, {"a": 5.0, "b": 5.0, "c": 5.0}, {("a", "b"): 0.1, ("b", "c"): 0.1}


# =============================================================================
# coverage
# =============================================================================


def test__coverage__given_the_default_budget__returns_the_inequality_curve_it_always_computed(costly_sensor_pipe) -> None:
    """Known oracle: with sum x <= s the best is always no sensor, both pipes unmonitored: 0.1 + 0.1."""
    # Arrange
    graph, base = costly_sensor_pipe

    # Act
    curve = experiments.coverage(graph, [0, 1, 2, 3], base, formulations.MIQP, EnumeratingSolver())

    # Assert
    assert curve == pytest.approx([0.2, 0.2, 0.2, 0.2])


def test__coverage__given_an_equality_budget__returns_the_cost_of_exactly_s_sensors(costly_sensor_pipe) -> None:
    """Known oracle: one sensor in the middle monitors both pipes, so exactly s sensors cost 5 s for s >= 1."""
    # Arrange
    graph, base = costly_sensor_pipe

    # Act
    curve = experiments.coverage(graph, [0, 1, 2, 3], base, formulations.MIQP, EnumeratingSolver(), budget="equality")

    # Assert
    assert curve == pytest.approx([0.2, 5.0, 10.0, 15.0])


# =============================================================================
# iterate_over_rho
# =============================================================================


@pytest.fixture
def unit_cost_pipe():
    """The pipe a - b - c with unit costs and weights: one sensor in the middle is optimal, at cost 1."""
    graph = nx.Graph([("a", "b"), ("b", "c")])
    return graph, {"a": 1.0, "b": 1.0, "c": 1.0}, {("a", "b"): 1.0, ("b", "c"): 1.0}


def test__iterate_over_rho__given_rho_values__returns_one_gap_per_rho_for_each_sampler(unit_cost_pipe) -> None:
    """Regression test for BUG-01 (#10): the network and the reference optimum used to be notebook globals.

    Both rho values exceed the equality threshold max_i max(c_i, W_i - c_i) = 1, so both samplers find the
    optimum 1.0 and the gap 1 - 1.0 / 1.0 is zero.
    """
    # Arrange
    graph, vertex_cost, edge_weight = unit_cost_pipe

    # Act
    simulated_annealing_gaps, tabu_gaps = experiments.iterate_over_rho(
        graph, vertex_cost, edge_weight, 1, [2.0, 3.0], 1.0, num_reads=10, seed=7
    )

    # Assert
    assert simulated_annealing_gaps == pytest.approx([0.0, 0.0])
    assert tabu_gaps == pytest.approx([0.0, 0.0])


def test__iterate_over_rho__given_a_reference_below_the_qubo_optimum__returns_one_minus_their_ratio_for_each_rho(
    costly_sensor_vertex_costs,
) -> None:
    """Known oracle for the equality QUBO at s = 2 and the reference 0.2.

    rho = 1 is below the threshold max_i max(c_i, W_i - c_i) = 5, and the empty placement wins with
    0.2 + 1 * (0 - 2)^2 = 4.2, a gap of 1 - 0.2 / 4.2. rho = 6 enforces the budget: 10.0, a gap of 0.98.
    """
    # Arrange
    graph, vertex_cost, edge_weight = costly_sensor_vertex_costs
    expected = [1 - 0.2 / 4.2, 1 - 0.2 / 10.0]

    # Act
    simulated_annealing_gaps, tabu_gaps = experiments.iterate_over_rho(
        graph, vertex_cost, edge_weight, 2, [1.0, 6.0], 0.2, num_reads=10, seed=7
    )

    # Assert
    assert simulated_annealing_gaps == pytest.approx(expected)
    assert tabu_gaps == pytest.approx(expected)


def test__iterate_over_rho__given_an_inequality_budget__samples_the_inequality_qubo(costly_sensor_vertex_costs) -> None:
    """Known oracle: with at most 2 costly sensors the optimum places none (0.2), and both samplers reach it."""
    # Arrange
    graph, vertex_cost, edge_weight = costly_sensor_vertex_costs

    # Act
    simulated_annealing_gaps, tabu_gaps = experiments.iterate_over_rho(
        graph, vertex_cost, edge_weight, 2, [1.0], 0.2, budget="inequality", num_reads=10, seed=7
    )

    # Assert
    assert simulated_annealing_gaps == pytest.approx([0.0])
    assert tabu_gaps == pytest.approx([0.0])


def test__coverage_and_iterate_over_rho__given_an_unknown_budget_and_nothing_to_run__raise_value_error() -> None:
    """With an empty list of budgets or penalties, a bad budget string used to return empty results silently."""
    # Act / Assert
    with pytest.raises(ValueError, match="budget"):
        experiments.coverage(None, [], None, None, None, budget="<=")
    with pytest.raises(ValueError, match="budget"):
        experiments.iterate_over_rho(None, {}, {}, 1, [], 1.0, budget="<=")
