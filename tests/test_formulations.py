"""Unit tests for src/formulations.py: the QUBO matrix, its dimod BQM and the Pyomo models.

Whether these models encode the sensor placement problem is tested in
tests/oracles/test_sensor_placement_oracles.py. This file tests the smaller promises of each function:
shapes, inputs it rejects, and side effects.

Test names follow test__function__given_condition__expected_outcome. Tests marked xfail document a
confirmed bug listed in docs/code_review.md; delete the marker when the bug is fixed.
"""

from __future__ import annotations

import itertools
import math

import networkx as nx
import numpy as np
import pyomo.environ as pyo
import pytest

from src import formulations


# =============================================================================
# slack_coefficients
# =============================================================================


@pytest.mark.parametrize(
    "s,expected",
    [
        (0, []),  # K = 0: no slack bits
        (1, [1]),  # K = 1: beta_1 = 1 - 1 + 1
        (2, [1, 1]),  # K = 2: beta_2 = 2 - 2 + 1
        (3, [1, 2]),
        (4, [1, 2, 1]),  # K = 3: beta_3 = 4 - 4 + 1
        (5, [1, 2, 2]),
        (7, [1, 2, 4]),
        (8, [1, 2, 4, 1]),  # K = 4: beta_4 = 8 - 8 + 1
        (87, [1, 2, 4, 8, 16, 32, 24]),  # Modena's budget: K = 7, beta_7 = 87 - 64 + 1
    ],
)
def test__slack_coefficients__given_a_budget__returns_the_bounded_binary_encoding_of_the_penalty_note(
    s: int, expected: list
) -> None:
    """Known oracle: K = floor(log2 s) + 1, beta_l = 2^(l-1) for l < K, beta_K = s - 2^(K-1) + 1, worked out by hand."""
    # Act
    coefficients = formulations.slack_coefficients(s)

    # Assert
    assert coefficients == expected


def test__slack_coefficients__given_budgets_0_to_129__have_floor_log2_s_plus_one_bits_whose_sums_are_exactly_0_to_s() -> None:
    """The property that Theorems 8, 9 and Corollary 10 of the penalty note need.

    B(y) takes every value 0, ..., s and no other, with K = floor(log2 s) + 1 bits.
    """
    for s in range(130):
        # Act
        coefficients = formulations.slack_coefficients(s)

        # Assert
        assert len(coefficients) == (math.floor(math.log2(s)) + 1 if s > 0 else 0), f"s={s}"
        all_slack = itertools.product((0, 1), repeat=len(coefficients))
        sums = {sum(c * y for c, y in zip(coefficients, bits)) for bits in all_slack}
        assert sums == set(range(s + 1)), f"s={s}"


def test__slack_coefficients__given_a_negative_budget__raises_value_error() -> None:
    # Act / Assert
    with pytest.raises(ValueError):
        formulations.slack_coefficients(-1)


def test__slack_coefficients__given_a_fractional_budget__raises_type_error() -> None:
    # Act / Assert
    with pytest.raises(TypeError):
        formulations.slack_coefficients(2.5)


# =============================================================================
# build_Q_matrix
# =============================================================================


def test__build_Q_matrix__given_a_network__returns_a_symmetric_matrix_with_one_row_per_node(path_graph_abc) -> None:
    # Arrange
    vertex_cost = {"a": 1.0, "b": 2.0, "c": 3.0}
    edge_weight = {("a", "b"): 0.4, ("b", "c"): 0.6}

    # Act
    Q, _ = formulations.build_Q_matrix(path_graph_abc, vertex_cost, edge_weight, s=1, rho=5.0)

    # Assert
    assert Q.shape == (3, 3)
    assert Q == pytest.approx(Q.T)


def test__build_Q_matrix__given_a_numpy_int8_budget__matches_the_python_int_budget(path_graph_abc) -> None:
    """Known oracle: cQ = rho s^2 + sum of edge weights = 2 * 144 + 1.0. An int8 s^2 would wrap to -112."""
    # Arrange
    vertex_cost = {"a": 1.0, "b": 2.0, "c": 3.0}
    edge_weight = {("a", "b"): 0.4, ("b", "c"): 0.6}

    # Act
    Q8, cQ8 = formulations.build_Q_matrix(path_graph_abc, vertex_cost, edge_weight, s=np.int8(12), rho=2.0)
    Q, cQ = formulations.build_Q_matrix(path_graph_abc, vertex_cost, edge_weight, s=12, rho=2.0)

    # Assert
    assert float(np.ravel(cQ8)[0]) == pytest.approx(2.0 * 144 + 1.0)
    assert np.ravel(cQ8) == pytest.approx(np.ravel(cQ))
    assert Q8 == pytest.approx(Q)


@pytest.mark.parametrize("s,slack_bits", [(0, 0), (1, 1), (2, 2), (3, 2)])
def test__build_Q_matrix__given_an_inequality_budget__adds_one_row_per_slack_bit(
    path_graph_abc, s: int, slack_bits: int
) -> None:
    # Arrange
    vertex_cost = {"a": 1.0, "b": 2.0, "c": 3.0}
    edge_weight = {("a", "b"): 0.4, ("b", "c"): 0.6}

    # Act
    Q, _ = formulations.build_Q_matrix(path_graph_abc, vertex_cost, edge_weight, s=s, rho=5.0, budget="inequality")

    # Assert
    assert Q.shape == (3 + slack_bits, 3 + slack_bits)
    assert Q == pytest.approx(Q.T)


@pytest.mark.xfail(reason="BUG-12: a self-loop's linear term is subtracted twice (-2w instead of -w)")
def test__build_Q_matrix__given_a_self_loop__encodes_its_edge_term_once() -> None:
    """Known oracle: for binary x, w (1 - x)(1 - x) = w (1 - x), so the energy at x = 1 must be 0."""
    # Arrange
    graph = nx.Graph()
    graph.add_node("a")
    vertex_cost = {"a": 0.0}
    edge_weight = {("a", "a"): 1.0}

    # Act
    Q, cQ = formulations.build_Q_matrix(graph, vertex_cost, edge_weight, s=0, rho=0.0)

    # Assert
    energy_with_sensor = Q[0, 0] + cQ
    assert energy_with_sensor == pytest.approx(0.0)


# =============================================================================
# QUBO_dimod
# =============================================================================


def test__QUBO_dimod__given_a_symmetric_matrix__merges_both_off_diagonal_entries_into_one_coupling() -> None:
    """dimod adds Q[0,1] and Q[1,0] into a single coupling, which is why build_Q_matrix stores w/2 twice.

    Note: the docstring of QUBO_dimod shows a different (wrong) result for this same input.
    """
    # Arrange
    Q = np.array([[1.0, -1.0], [-1.0, 2.0]])

    # Act
    bqm = formulations.QUBO_dimod(Q, beta=0.5)

    # Assert
    assert dict(bqm.linear) == pytest.approx({0: 1.0, 1: 2.0})
    assert bqm.quadratic[(0, 1)] == pytest.approx(-2.0)
    assert bqm.offset == pytest.approx(0.5)


# =============================================================================
# create_pyomo_model, MIQP, QUBO
# =============================================================================


def test__create_pyomo_model__given_a_network__has_one_binary_variable_per_node(path_graph_abc) -> None:
    # Arrange
    demand = {"a": 1.0, "b": 2.0, "c": 3.0}
    vertex_cost = {"a": 0.1, "b": 0.2, "c": 0.3}
    edge_weight = {("a", "b"): 0.5, ("b", "c"): 0.5}

    # Act
    model = formulations.create_pyomo_model(path_graph_abc, demand, vertex_cost, edge_weight, "pipe")

    # Assert
    assert sorted(model.x.keys()) == ["a", "b", "c"]
    assert all(model.x[node].domain is pyo.Binary for node in model.nodes)
    assert pyo.value(model.c["b"]) == pytest.approx(0.2)
    assert pyo.value(model.w[("a", "b")]) == pytest.approx(0.5)


def test__create_pyomo_model__given_no_graph__returns_none() -> None:
    # Act
    model = formulations.create_pyomo_model(None, {}, {}, {}, "Nowhere")

    # Assert
    assert model is None


@pytest.mark.parametrize(
    "build",
    [
        lambda g, m: formulations.MIQP(g, m, 1, budget="equality"),
        lambda g, m: formulations.MIQP(g, m, 1, budget="inequality"),
        lambda g, m: formulations.QUBO(g, m, 1, 2.0),
        lambda g, m: formulations.QUBO(g, m, 1, 2.0, budget="inequality"),
    ],
    ids=["MIQP_equality", "MIQP_inequality", "QUBO_equality", "QUBO_inequality"],
)
def test__MIQP_and_QUBO__given_a_base_model__leave_the_base_model_unchanged(path_graph_abc, build) -> None:
    """Both functions clone the base model, so the notebook can reuse it for every s (cell 12)."""
    # Arrange
    edge_weight = {("a", "b"): 0.5, ("b", "c"): 0.5}
    base = formulations.create_pyomo_model(path_graph_abc, {n: 1.0 for n in "abc"}, {n: 1.0 for n in "abc"}, edge_weight, "x")

    # Act
    built = build(path_graph_abc, base)

    # Assert
    assert hasattr(built, "obj")
    assert not hasattr(base, "obj")
    assert not hasattr(base, "y")


@pytest.mark.parametrize(
    "build",
    [lambda m: formulations.MIQP(None, m, 1, budget="equality"), lambda m: formulations.QUBO(None, m, 1, 2.0)],
    ids=["MIQP", "QUBO"],
)
def test__MIQP_and_QUBO__given_no_base_model__return_none(build) -> None:
    # Act
    result = build(None)

    # Assert
    assert result is None


def test__MIQP__given_no_budget__raises_type_error(path_graph_abc) -> None:
    """MIQP used sum x <= s while the QUBO used = s (BUG-03), so it has no default: an old call fails loudly."""
    # Arrange
    base = formulations.create_pyomo_model(path_graph_abc, {n: 1.0 for n in "abc"}, {n: 1.0 for n in "abc"}, {}, "x")

    # Act / Assert
    with pytest.raises(TypeError, match="budget"):
        formulations.MIQP(path_graph_abc, base, 1)


@pytest.mark.parametrize(
    "build",
    [
        lambda g, m: formulations.MIQP(g, m, 1, budget="<="),
        lambda g, m: formulations.QUBO(g, m, 1, 2.0, budget="<="),
        lambda g, m: formulations.build_Q_matrix(g, {n: 1.0 for n in "abc"}, {}, 1, 2.0, budget="<="),
    ],
    ids=["MIQP", "QUBO", "build_Q_matrix"],
)
def test__MIQP_QUBO_and_build_Q_matrix__given_an_unknown_budget__raise_value_error(path_graph_abc, build) -> None:
    # Arrange
    base = formulations.create_pyomo_model(path_graph_abc, {n: 1.0 for n in "abc"}, {n: 1.0 for n in "abc"}, {}, "x")

    # Act / Assert
    with pytest.raises(ValueError, match="budget"):
        build(path_graph_abc, base)


@pytest.mark.parametrize("s,slack_bits", [(0, 0), (1, 1), (5, 3)])
def test__QUBO__given_an_inequality_budget__adds_one_binary_slack_variable_per_slack_coefficient(
    path_graph_abc, s: int, slack_bits: int
) -> None:
    # Arrange
    base = formulations.create_pyomo_model(path_graph_abc, {n: 1.0 for n in "abc"}, {n: 1.0 for n in "abc"}, {}, "x")

    # Act
    model = formulations.QUBO(path_graph_abc, base, s, 2.0, budget="inequality")

    # Assert
    assert len(model.y) == slack_bits
    assert all(model.y[index].domain is pyo.Binary for index in model.y)
    coefficients = [pyo.value(model.slack_coefficient[index]) for index in model.slack_bits]
    assert coefficients == formulations.slack_coefficients(s)


def test__QUBO__given_the_default_budget__adds_no_slack_variables(path_graph_abc) -> None:
    # Arrange
    base = formulations.create_pyomo_model(path_graph_abc, {n: 1.0 for n in "abc"}, {n: 1.0 for n in "abc"}, {}, "x")

    # Act
    model = formulations.QUBO(path_graph_abc, base, 2, 2.0)

    # Assert
    assert not hasattr(model, "y")


@pytest.mark.parametrize("budget", ["equality", "inequality"])
@pytest.mark.parametrize("s", [np.int8(12), np.uint8(12), np.int64(12)], ids=["int8", "uint8", "int64"])
def test__QUBO__given_a_numpy_integer_budget__matches_build_Q_matrix_at_the_empty_placement(budget, s) -> None:
    """Known oracle: 13 isolated unit-cost nodes, rho = 2, every variable 0, energy = 2 * 12^2 = 288.

    An int8 s used to wrap in (sum x - s)^2 and give -224 (review of #31).
    """
    # Arrange
    graph = nx.empty_graph(13)
    cost = {node: 1.0 for node in graph}
    base = formulations.create_pyomo_model(graph, cost, cost, {}, "x")
    Q, cQ = formulations.build_Q_matrix(graph, cost, {}, s, 2.0, budget=budget)

    # Act
    model = formulations.QUBO(graph, base, s, 2.0, budget=budget)
    for var in model.component_data_objects(pyo.Var):
        var.set_value(0)

    # Assert
    assert float(np.ravel(cQ)[0]) == pytest.approx(288.0)
    assert pyo.value(model.obj) == pytest.approx(288.0)


@pytest.mark.parametrize(
    "build",
    [
        lambda g, m, s: formulations.MIQP(g, m, s, budget="equality"),
        lambda g, m, s: formulations.MIQP(g, m, s, budget="inequality"),
        lambda g, m, s: formulations.QUBO(g, m, s, 2.0),
        lambda g, m, s: formulations.QUBO(g, m, s, 2.0, budget="inequality"),
        lambda g, m, s: formulations.build_Q_matrix(g, {n: 1.0 for n in "abc"}, {}, s, 2.0),
        lambda g, m, s: formulations.build_Q_matrix(g, {n: 1.0 for n in "abc"}, {}, s, 2.0, budget="inequality"),
    ],
    ids=["MIQP_eq", "MIQP_le", "QUBO_eq", "QUBO_le", "matrix_eq", "matrix_le"],
)
@pytest.mark.parametrize("s,error", [(-1, ValueError), (1.5, TypeError)], ids=["negative", "fraction"])
def test__MIQP_QUBO_and_build_Q_matrix__given_an_invalid_budget_size__all_raise_the_same_error(
    path_graph_abc, build, s, error
) -> None:
    """The three builders used to disagree: equality QUBO and both MIQP modes accepted s = -1 and s = 1.5."""
    # Arrange
    base = formulations.create_pyomo_model(path_graph_abc, {n: 1.0 for n in "abc"}, {n: 1.0 for n in "abc"}, {}, "x")

    # Act / Assert
    with pytest.raises(error):
        build(path_graph_abc, base, s)
