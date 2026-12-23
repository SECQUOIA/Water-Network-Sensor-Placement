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


@pytest.mark.xfail(
    reason="BUG-01: iterate_over_rho reads G, VC, EB and objective_value_list_MIP_min as globals that only "
    "exist in the notebook, so it raises NameError",
    raises=NameError,
)
def test__iterate_over_rho__given_rho_values__returns_one_gap_per_rho_for_each_sampler() -> None:
    # Act
    simulated_annealing_gaps, tabu_gaps = experiments.iterate_over_rho(1, [1.0, 2.0])

    # Assert
    assert len(simulated_annealing_gaps) == 2
    assert len(tabu_gaps) == 2
