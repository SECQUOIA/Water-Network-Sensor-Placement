"""Tests for the sensor placement model (build_Q_matrix, QUBO_dimod, QUBO, MIQP), sorted by test oracle.

A test oracle is whatever tells the test the expected behavior. Four kinds appear here:
- Known oracle: the expected answer, worked out by hand before the test runs.
- Differential oracle: several implementations of the same energy must agree on every placement.
- Pseudo-oracle: EnumerationSolver, a brute-force solver that tries every placement.
- Metamorphic relation: two related runs whose results must compare in a way you can prove, even when
  neither result is known.

The promises under test come from the notebook's formulation (cells 9 and 22) and from
docs/penalty_parameter/penalty_thresholds.tex. With f(x) = sum_i c_i x_i + sum_(i,j) w_ij (1 - x_i)(1 - x_j),
  equality budget (sum x = s):     energy(x)    = f(x) + rho (sum_i x_i - s)^2         = x^T Q x + cQ
  inequality budget (sum x <= s):  energy(x, y) = f(x) + rho (sum_i x_i + B(y) - s)^2  = z^T Q z + cQ, z = (x, y)
where B(y) = sum_l beta_l y_l is the note's slack encoding, and, for a large enough rho, the lowest-energy
placement satisfies the budget and is the optimum of the constrained problem.

Test names follow test__function__given_condition__expected_outcome, so a failing test reports in plain
words which promise was broken. Energies are compared with pytest.approx, never with ==.
"""

from __future__ import annotations

import itertools
import math
import random

import dimod
import networkx as nx
import numpy as np
import pyomo.environ as pyo
import pytest
from enumeration_solver import EnumerationSolver, enumerate_binary_pyomo_model, placement_cost

from src import formulations, network

# A fixed seed makes the random sweep generate the same networks on every run, so a failure can be
# reproduced and debugged.
SWEEP_SEED: int = 20261007
SWEEP_INSTANCES: int = 100
# The sweeps over Theorems 8, 9 and Corollary 10 of the penalty note set rho this far above a threshold, and count two
# energies as tied when they differ by less than THEOREM_TOL.
RHO_MARGIN: float = 1e-3
THEOREM_TOL: float = 1e-9


def qubo_energy(Q: np.ndarray, cQ: float, bits) -> float:
    """Returns x^T Q x + cQ, the energy the samplers minimize, for one placement."""
    x = np.asarray(bits, dtype=float)
    return float(x @ Q @ x + cQ)


def notebook_rho(vertex_cost: dict) -> float:
    """The penalty the notebook uses (cells 17 and 23): the sum of |c_i| plus one."""
    return float(np.sum(np.abs(list(vertex_cost.values()))) + 1)


def random_network(rng: random.Random, min_nodes: int = 2, max_nodes: int = 8):
    """Returns (G, VC, EB, water_consumption) for a random connected network, scored with centrality."""
    n = rng.randint(min_nodes, max_nodes)
    while True:
        graph = nx.gnp_random_graph(n, 0.5, seed=rng.randrange(10**9))
        if nx.is_connected(graph):
            break
    graph = nx.relabel_nodes(graph, {i: f"J-{i}" for i in graph.nodes()})
    water_consumption = {node: rng.uniform(1.0, 100.0) for node in graph.nodes()}
    vertex_cost, edge_weight = network.centrality(graph, water_consumption)
    return graph, vertex_cost, edge_weight, water_consumption


def random_generic_network(rng: random.Random, min_nodes: int = 2, max_nodes: int = 8):
    """Returns (G, VC, EB) for a random connected network with c_i ~ U[-1, 2] and w_ij ~ U[0, 2].

    These are the generic instances of the penalty note's verification script: negative costs make the
    unconstrained optimum place many sensors, so the inequality budget binds more often than with centrality.
    """
    n = rng.randint(min_nodes, max_nodes)
    while True:
        graph = nx.gnp_random_graph(n, rng.uniform(0.3, 0.8), seed=rng.randrange(10**9))
        if nx.is_connected(graph):
            break
    graph = nx.relabel_nodes(graph, {i: f"J-{i}" for i in graph.nodes()})
    vertex_cost = {node: rng.uniform(-1.0, 2.0) for node in graph.nodes()}
    edge_weight = {edge: rng.uniform(0.0, 2.0) for edge in graph.edges()}
    return graph, vertex_cost, edge_weight


def note_slack_coefficients(s: int) -> list:
    """beta_1, ..., beta_K from the penalty note, written out independently of src: K = floor(log2 s) + 1."""
    if s == 0:
        return []
    K = math.floor(math.log2(s)) + 1
    return [2 ** (l - 1) for l in range(1, K)] + [s - 2 ** (K - 1) + 1]


def incident_weight(vertex_cost: dict, edge_weight: dict) -> dict:
    """W_i, the total weight of the pipes at node i (equation (Wa) of the penalty note)."""
    W = {node: 0.0 for node in vertex_cost}
    for (i, j), weight in edge_weight.items():
        W[i] += weight
        W[j] += weight
    return W


def equality_threshold(vertex_cost: dict, edge_weight: dict) -> float:
    """rho_bar_= = max_i max(c_i, W_i - c_i): any larger rho is exact for the equality budget (Theorem 4)."""
    W = incident_weight(vertex_cost, edge_weight)
    return max(max(vertex_cost[i], W[i] - vertex_cost[i]) for i in vertex_cost)


def inequality_threshold(vertex_cost: dict, edge_weight: dict) -> float:
    """rho_bar_<= = max(0, max_i (W_i - c_i)): any larger rho is exact for the inequality budget (Theorem 8)."""
    W = incident_weight(vertex_cost, edge_weight)
    return max(0.0, max(W[i] - vertex_cost[i] for i in vertex_cost))


def inequality_budget_threshold(vertex_cost: dict, edge_weight: dict, s: int) -> float:
    """rho_bar_<=(s) = max(0, a_[s+1]) with a_[1] >= ... >= a_[n] and a_[n+1] = -inf (Corollary 10)."""
    W = incident_weight(vertex_cost, edge_weight)
    a = sorted((W[i] - vertex_cost[i] for i in vertex_cost), reverse=True)
    return max(0.0, a[s]) if s < len(a) else 0.0


def constrained_optima(vertex_cost: dict, edge_weight: dict, s: int) -> tuple:
    """(M_s, set of every placement, as a tuple of bits in vertex_cost order, with at most s sensors and cost M_s)."""
    nodes = list(vertex_cost)
    costs = {}
    for bits in itertools.product((0, 1), repeat=len(nodes)):
        if sum(bits) <= s:
            costs[bits] = placement_cost(vertex_cost, edge_weight, dict(zip(nodes, bits)))
    optimum = min(costs.values())
    return optimum, {bits for bits, cost in costs.items() if cost <= optimum + THEOREM_TOL}


def inequality_ground_states(graph, vertex_cost: dict, edge_weight: dict, s: int, rho: float):
    """Every lowest-energy (x, y) of the inequality QUBO, from build_Q_matrix and dimod's ExactSolver."""
    Q, cQ = formulations.build_Q_matrix(graph, vertex_cost, edge_weight, s, rho, budget="inequality")
    sampleset = dimod.ExactSolver().sample(formulations.QUBO_dimod(Q, cQ))
    lowest = sampleset.lowest(rtol=0.0, atol=THEOREM_TOL)
    n = graph.number_of_nodes()
    states = [[int(sample[k]) for k in range(Q.shape[0])] for sample in lowest.samples()]
    return lowest.first.energy, [(bits[:n], bits[n:]) for bits in states]


@pytest.fixture
def cheap_sensor_path():
    """A five-node pipe a - b - c - d - e with cheap sensors (0.1) and heavy pipes (1.0).

    Without a budget the optimum places 2 sensors (b and d, cost 0.2), so "<= s" binds at s = 0 and 1,
    and "= s" differs from "<= s" at s = 3, 4 and 5.
    """
    graph = nx.Graph([("a", "b"), ("b", "c"), ("c", "d"), ("d", "e")])
    vertex_cost = {node: 0.1 for node in graph.nodes()}
    edge_weight = {edge: 1.0 for edge in graph.edges()}
    water_consumption = {node: 1.0 for node in graph.nodes()}
    return graph, vertex_cost, edge_weight, water_consumption


@pytest.fixture
def kite_network():
    """A four-node network with a cycle and a dangling node, scored with centrality."""
    graph = nx.Graph()
    graph.add_edges_from([("J-1", "J-2"), ("J-2", "J-3"), ("J-3", "J-1"), ("J-3", "J-4")])
    water_consumption = {"J-1": 10.0, "J-2": 40.0, "J-3": 25.0, "J-4": 5.0}
    vertex_cost, edge_weight = network.centrality(graph, water_consumption)
    return graph, vertex_cost, edge_weight, water_consumption


# =============================================================================
# Known oracle
# =============================================================================


def test__build_Q_matrix__given_one_pipe_between_two_nodes__matches_the_hand_derived_matrix() -> None:
    """Known oracle: Q and cQ worked out by hand from the formulation in notebook cell 22.

    c = (1, 2), w_ab = 0.5, s = 1, rho = 3:
      Q_aa = c_a - w + rho - 2 rho s = 1 - 0.5 + 3 - 6 = -2.5
      Q_bb = c_b - w + rho - 2 rho s = 2 - 0.5 + 3 - 6 = -1.5
      Q_ab = Q_ba = w / 2 + rho = 0.25 + 3 = 3.25
      cQ   = rho s^2 + w = 3 + 0.5 = 3.5
    """
    # Arrange
    graph = nx.Graph([("a", "b")])
    vertex_cost = {"a": 1.0, "b": 2.0}
    edge_weight = {("a", "b"): 0.5}

    # Act
    Q, cQ = formulations.build_Q_matrix(graph, vertex_cost, edge_weight, s=1, rho=3.0)

    # Assert
    assert Q == pytest.approx(np.array([[-2.5, 3.25], [3.25, -1.5]]))
    assert cQ == pytest.approx(3.5)


def test__build_Q_matrix__given_one_pipe_and_an_inequality_budget__matches_the_hand_derived_matrix() -> None:
    """Known oracle: the same pipe with the budget x_a + x_b <= 1, one slack bit y (beta_1 = 1), z = (x_a, x_b, y).

    rho (x_a + x_b + y - 1)^2 adds rho to every entry, -2 rho s = -6 to the diagonal, and rho s^2 to cQ:
      Q_aa = 1 - 0.5 + 3 - 6 = -2.5,  Q_bb = 2 - 0.5 + 3 - 6 = -1.5,  Q_yy = 3 - 6 = -3
      Q_ab = 0.25 + 3 = 3.25,  Q_ay = Q_by = 3,  cQ = 3 + 0.5 = 3.5
    """
    # Arrange
    graph = nx.Graph([("a", "b")])
    vertex_cost = {"a": 1.0, "b": 2.0}
    edge_weight = {("a", "b"): 0.5}

    # Act
    Q, cQ = formulations.build_Q_matrix(graph, vertex_cost, edge_weight, s=1, rho=3.0, budget="inequality")

    # Assert
    assert Q == pytest.approx(np.array([[-2.5, 3.25, 3.0], [3.25, -1.5, 3.0], [3.0, 3.0, -3.0]]))
    assert cQ == pytest.approx(3.5)


def test__enumeration_solver__given_the_three_node_pipe__places_the_one_sensor_in_the_middle() -> None:
    """Checks the pseudo-oracle itself against a known answer before trusting it in the sweep below.

    With equal node costs, a sensor in the middle b covers both pipes (cost 1); a sensor at either end
    leaves the far pipe uncovered (cost 1 + 1 = 2).
    """
    # Arrange
    vertex_cost = {"a": 1.0, "b": 1.0, "c": 1.0}
    edge_weight = {("a", "b"): 1.0, ("b", "c"): 1.0}

    # Act
    placement = EnumerationSolver().run(vertex_cost, edge_weight, s=1)

    # Assert
    assert placement.sensors == {"a": 0, "b": 1, "c": 0}
    assert placement.objective_value == pytest.approx(1.0)


# =============================================================================
# Differential oracle: four implementations of the same energy
# =============================================================================


@pytest.mark.parametrize("s,rho", [(0, 1.0), (2, 2.5), (4, 10.0)])
def test__qubo_energy__given_every_placement_of_a_small_network__agrees_across_four_implementations(
    kite_network, s: int, rho: float
) -> None:
    """The Q matrix, the dimod BQM, the Pyomo QUBO objective and the formulation must give one energy.

    The notebook compares Gurobi (solving the Pyomo model) with samplers (solving the BQM built from Q).
    That comparison only means something if all of them encode the same function.
    """
    # Arrange
    graph, vertex_cost, edge_weight, water_consumption = kite_network
    nodes = list(graph.nodes())
    Q, cQ = formulations.build_Q_matrix(graph, vertex_cost, edge_weight, s, rho)
    bqm = formulations.QUBO_dimod(Q, beta=cQ)
    pyomo_model = formulations.QUBO(
        graph, formulations.create_pyomo_model(graph, water_consumption, vertex_cost, edge_weight, "kite"), s, rho
    )

    for bits in itertools.product((0, 1), repeat=len(nodes)):
        sensors = dict(zip(nodes, bits))
        for node, bit in sensors.items():
            pyomo_model.x[node].value = bit

        # Act
        from_definition = placement_cost(vertex_cost, edge_weight, sensors) + rho * (sum(bits) - s) ** 2
        from_q_matrix = qubo_energy(Q, cQ, bits)
        from_bqm = bqm.energy(dict(enumerate(bits)))
        from_pyomo = pyo.value(pyomo_model.obj)

        # Assert
        assert from_q_matrix == pytest.approx(from_definition), f"Q matrix, placement {bits}"
        assert from_bqm == pytest.approx(from_definition), f"BQM, placement {bits}"
        assert from_pyomo == pytest.approx(from_definition), f"Pyomo QUBO, placement {bits}"


@pytest.mark.parametrize("s,rho", [(0, 1.0), (1, 2.5), (2, 0.3), (3, 4.0), (4, 10.0)])
def test__qubo_energy__given_every_placement_and_slack_of_an_inequality_budget__agrees_across_four_implementations(
    kite_network, s: int, rho: float
) -> None:
    """The inequality QUBO of the Q matrix, the BQM and the Pyomo model must all be the note's G(x, y).

    G(x, y) = f(x) + rho (sum_i x_i + sum_l beta_l y_l - s)^2, with beta from the note's formula. Budgets 0 to
    4 use 0, 1, 2, 2 and 3 slack bits.
    """
    # Arrange
    graph, vertex_cost, edge_weight, water_consumption = kite_network
    nodes = list(graph.nodes())
    beta = note_slack_coefficients(s)
    Q, cQ = formulations.build_Q_matrix(graph, vertex_cost, edge_weight, s, rho, budget="inequality")
    bqm = formulations.QUBO_dimod(Q, beta=cQ)
    pyomo_model = formulations.QUBO(
        graph,
        formulations.create_pyomo_model(graph, water_consumption, vertex_cost, edge_weight, "kite"),
        s,
        rho,
        budget="inequality",
    )

    for bits in itertools.product((0, 1), repeat=len(nodes) + len(beta)):
        x, y = bits[: len(nodes)], bits[len(nodes):]
        sensors = dict(zip(nodes, x))
        for node, bit in sensors.items():
            pyomo_model.x[node].value = bit
        for index, bit in enumerate(y):
            pyomo_model.y[index].value = bit

        # Act
        residual = sum(x) + sum(b * bit for b, bit in zip(beta, y)) - s
        from_definition = placement_cost(vertex_cost, edge_weight, sensors) + rho * residual**2
        from_q_matrix = qubo_energy(Q, cQ, bits)
        from_bqm = bqm.energy(dict(enumerate(bits)))
        from_pyomo = pyo.value(pyomo_model.obj)

        # Assert
        assert from_q_matrix == pytest.approx(from_definition), f"Q matrix, placement {bits}"
        assert from_bqm == pytest.approx(from_definition), f"BQM, placement {bits}"
        assert from_pyomo == pytest.approx(from_definition), f"Pyomo QUBO, placement {bits}"


@pytest.mark.parametrize("budget,relation,other_relation", [("equality", "=", "<="), ("inequality", "<=", "=")])
@pytest.mark.parametrize("instance", ["kite_network", "cheap_sensor_path"])
def test__MIQP_and_QUBO__given_the_same_budget_type__have_the_same_optimum_at_every_budget(
    request, instance: str, budget: str, relation: str, other_relation: str
) -> None:
    """Gurobi solves MIQP() and the samplers minimize the QUBO, so for one budget type both must find one optimum.

    This must hold at every s, including the binding budgets where "= s" and "<= s" have different optima:
    there, before issue #10, MIQP() solved "<= s" while the QUBO solved "= s" (BUG-03). Four routes are
    compared with EnumerationSolver: the Pyomo MIQP, the Q matrix ground state (dimod's ExactSolver), and
    the Pyomo QUBO, all enumerated, with rho above the note's threshold for the budget type.
    """
    # Arrange
    graph, vertex_cost, edge_weight, water_consumption = request.getfixturevalue(instance)
    base = formulations.create_pyomo_model(graph, water_consumption, vertex_cost, edge_weight, instance)
    threshold = equality_threshold if budget == "equality" else inequality_threshold
    rho = threshold(vertex_cost, edge_weight) + 1.0
    differing_budgets = []

    for s in range(graph.number_of_nodes() + 1):
        reference = EnumerationSolver().run(vertex_cost, edge_weight, s, relation=relation).objective_value
        other = EnumerationSolver().run(vertex_cost, edge_weight, s, relation=other_relation).objective_value
        if abs(reference - other) > 1e-9:
            differing_budgets.append(s)

        # Act
        miqp = enumerate_binary_pyomo_model(formulations.MIQP(graph, base, s, budget=budget)).objective_value
        Q, cQ = formulations.build_Q_matrix(graph, vertex_cost, edge_weight, s, rho, budget=budget)
        qubo = dimod.ExactSolver().sample(formulations.QUBO_dimod(Q, cQ)).first.energy
        pyomo_qubo = enumerate_binary_pyomo_model(
            formulations.QUBO(graph, base, s, rho, budget=budget)
        ).objective_value

        # Assert
        assert miqp == pytest.approx(reference), f"MIQP, s={s}"
        assert qubo == pytest.approx(reference), f"Q matrix, s={s}"
        assert pyomo_qubo == pytest.approx(reference), f"Pyomo QUBO, s={s}"
    assert differing_budgets, "the instance has no budget where '=' and '<=' differ, so it cannot catch BUG-03"


# =============================================================================
# Pseudo-oracle: brute force on many random networks
# =============================================================================


def test__qubo_ground_state__given_random_small_networks_and_the_notebook_rho__is_the_constrained_optimum() -> (
    None
):
    """Pseudo-oracle: on random networks, the QUBO's lowest energy is the constrained optimum.

    This is the promise that justifies the notebook's choice rho = sum|c_i| + 1: with it, no infeasible
    placement can undercut the best feasible one. dimod's ExactSolver finds the true ground state of the
    BQM; EnumerationSolver finds the constrained optimum straight from the problem definition.
    """
    rng = random.Random(SWEEP_SEED)

    for _ in range(SWEEP_INSTANCES):
        # Arrange
        graph, vertex_cost, edge_weight, _ = random_network(rng)
        s = rng.randint(0, graph.number_of_nodes())
        rho = notebook_rho(vertex_cost)
        Q, cQ = formulations.build_Q_matrix(graph, vertex_cost, edge_weight, s, rho)
        bqm = formulations.QUBO_dimod(Q, beta=cQ)

        # Act
        ground_state = dimod.ExactSolver().sample(bqm).first
        reference = EnumerationSolver().run(vertex_cost, edge_weight, s)

        # Assert
        assert sum(ground_state.sample.values()) == s, f"infeasible ground state, s={s}, edges={edge_weight}"
        assert ground_state.energy == pytest.approx(reference.objective_value), f"s={s}, edges={edge_weight}"


# =============================================================================
# Metamorphic relations
# =============================================================================


def test__build_Q_matrix__given_the_nodes_in_reverse_order__has_the_same_ground_state_energy(kite_network) -> None:
    """Metamorphic relation: the order in which nodes are listed must not change the optimum."""
    # Arrange
    graph, vertex_cost, edge_weight, _ = kite_network
    reversed_graph = nx.Graph()
    reversed_graph.add_nodes_from(reversed(list(graph.nodes())))
    reversed_graph.add_edges_from(graph.edges())
    s, rho = 2, notebook_rho(vertex_cost)

    # Act
    Q, cQ = formulations.build_Q_matrix(graph, vertex_cost, edge_weight, s, rho)
    Q_rev, cQ_rev = formulations.build_Q_matrix(reversed_graph, vertex_cost, edge_weight, s, rho)
    original = dimod.ExactSolver().sample(formulations.QUBO_dimod(Q, cQ)).first.energy
    reordered = dimod.ExactSolver().sample(formulations.QUBO_dimod(Q_rev, cQ_rev)).first.energy

    # Assert
    assert reordered == pytest.approx(original)


@pytest.mark.parametrize("k", [0.5, 3.0, 100.0])
def test__build_Q_matrix__given_costs_weights_and_rho_multiplied_by_k__multiplies_every_energy_by_k(
    kite_network, k: float
) -> None:
    """Metamorphic relation: rescaling the whole problem rescales every energy and keeps the optimum."""
    # Arrange
    graph, vertex_cost, edge_weight, _ = kite_network
    s, rho = 2, 4.0
    scaled_cost = {node: k * value for node, value in vertex_cost.items()}
    scaled_weight = {edge: k * value for edge, value in edge_weight.items()}

    # Act
    Q, cQ = formulations.build_Q_matrix(graph, vertex_cost, edge_weight, s, rho)
    Q_k, cQ_k = formulations.build_Q_matrix(graph, scaled_cost, scaled_weight, s, k * rho)

    # Assert
    for bits in itertools.product((0, 1), repeat=graph.number_of_nodes()):
        assert qubo_energy(Q_k, cQ_k, bits) == pytest.approx(k * qubo_energy(Q, cQ, bits)), f"placement {bits}"


def test__build_Q_matrix__given_a_feasible_placement__has_an_energy_independent_of_rho(kite_network) -> None:
    """Metamorphic relation: the penalty is zero when exactly s sensors are placed, whatever rho is."""
    # Arrange
    graph, vertex_cost, edge_weight, _ = kite_network
    s = 2
    feasible = [bits for bits in itertools.product((0, 1), repeat=graph.number_of_nodes()) if sum(bits) == s]

    # Act
    Q_low, cQ_low = formulations.build_Q_matrix(graph, vertex_cost, edge_weight, s, rho=1.0)
    Q_high, cQ_high = formulations.build_Q_matrix(graph, vertex_cost, edge_weight, s, rho=50.0)

    # Assert
    for bits in feasible:
        assert qubo_energy(Q_high, cQ_high, bits) == pytest.approx(qubo_energy(Q_low, cQ_low, bits)), f"{bits}"


def test__build_Q_matrix__given_an_infeasible_placement__has_an_energy_that_grows_with_rho(kite_network) -> None:
    """Metamorphic relation: raising rho makes every placement with the wrong sensor count dearer."""
    # Arrange
    graph, vertex_cost, edge_weight, _ = kite_network
    s = 2
    infeasible = [bits for bits in itertools.product((0, 1), repeat=graph.number_of_nodes()) if sum(bits) != s]

    # Act
    Q_low, cQ_low = formulations.build_Q_matrix(graph, vertex_cost, edge_weight, s, rho=1.0)
    Q_high, cQ_high = formulations.build_Q_matrix(graph, vertex_cost, edge_weight, s, rho=50.0)

    # Assert
    for bits in infeasible:
        assert qubo_energy(Q_high, cQ_high, bits) > qubo_energy(Q_low, cQ_low, bits), f"placement {bits}"


def test__MIQP__given_a_larger_sensor_budget__does_not_raise_the_optimum(kite_network) -> None:
    """Metamorphic relation: the coverage curve (notebook cell 12) can only fall as s grows.

    coverage() solves MIQP() with the inequality budget sum x <= s, so a larger s only adds feasible
    placements. The notebook picks the "optimal number of sensors" as the first s where this curve reaches
    its minimum.
    """
    # Arrange
    graph, vertex_cost, edge_weight, water_consumption = kite_network
    base = formulations.create_pyomo_model(graph, water_consumption, vertex_cost, edge_weight, "kite")

    # Act
    optima = [
        enumerate_binary_pyomo_model(formulations.MIQP(graph, base, s, budget="inequality")).objective_value
        for s in range(5)
    ]

    # Assert
    for smaller_budget, larger_budget in zip(optima, optima[1:]):
        assert larger_budget <= smaller_budget + 1e-12


def test__MIQP__given_every_placement_of_the_kite__has_the_objective_of_placement_cost(kite_network) -> None:
    """Differential oracle: with x fixed to each of the 16 placements, the MIQP objective is the placement's
    cost. The test above passes for any objective, so this one pins the objective itself."""
    # Arrange
    graph, vertex_cost, edge_weight, water_consumption = kite_network
    model = formulations.MIQP(graph, formulations.create_pyomo_model(graph, water_consumption, vertex_cost, edge_weight, "kite"), 4,
                                  budget="inequality")
    nodes = list(vertex_cost)

    for bits in itertools.product((0, 1), repeat=len(nodes)):
        sensors = dict(zip(nodes, bits))
        # Act
        for node, bit in sensors.items():
            model.x[node].value = bit
        value = pyo.value(model.obj)

        # Assert
        assert value == pytest.approx(placement_cost(vertex_cost, edge_weight, sensors), abs=1e-12), sensors


# =============================================================================
# Pseudo-oracle: Theorems 8, 9 and Corollary 10 of docs/penalty_parameter/penalty_thresholds.tex on the code
# =============================================================================


def random_theorem_instance(rng: random.Random, index: int):
    """Alternates centrality-scored and generic networks, as the note's verification script does."""
    if index % 2 == 0:
        graph, vertex_cost, edge_weight, _ = random_network(rng)
    else:
        graph, vertex_cost, edge_weight = random_generic_network(rng)
    return graph, vertex_cost, edge_weight, rng.randint(0, graph.number_of_nodes())


def test__build_Q_matrix__given_an_inequality_budget_and_rho_above_the_threshold__has_exactly_the_constrained_optima_as_ground_states() -> (
    None
):
    """Theorem 8: if rho > max(0, max_i (W_i - c_i)), every ground state of G has residual d = 0 (so at most s
    sensors), the lowest energy is M_s, and the sensor parts of the ground states are exactly the optima of
    min {f(x) : sum x <= s}. The ground states come from build_Q_matrix through dimod's ExactSolver; M_s and the
    optima from enumerating f directly.
    """
    rng = random.Random(SWEEP_SEED)

    for index in range(SWEEP_INSTANCES):
        # Arrange
        graph, vertex_cost, edge_weight, s = random_theorem_instance(rng, index)
        beta = note_slack_coefficients(s)
        rho = inequality_threshold(vertex_cost, edge_weight) + RHO_MARGIN

        # Act
        lowest_energy, ground_states = inequality_ground_states(graph, vertex_cost, edge_weight, s, rho)
        optimum, optimal_placements = constrained_optima(vertex_cost, edge_weight, s)

        # Assert
        context = f"instance {index}, s={s}, rho={rho}"
        assert lowest_energy == pytest.approx(optimum, abs=THEOREM_TOL), context
        for x, y in ground_states:
            assert sum(x) + sum(b * bit for b, bit in zip(beta, y)) - s == 0, context
        assert {tuple(x) for x, _ in ground_states} == optimal_placements, context


def test__build_Q_matrix__given_an_inequality_budget_and_rho_at_the_threshold__has_the_constrained_optimum_as_lowest_energy() -> (
    None
):
    """Theorem 9: at rho = max(0, max_i (W_i - c_i)) > 0 the lowest energy of G is still M_s.

    Ground states with d != 0 may tie with the optimum here, so only the lowest energy is checked.
    """
    rng = random.Random(SWEEP_SEED + 1)
    checked = 0

    for index in range(SWEEP_INSTANCES):
        # Arrange
        graph, vertex_cost, edge_weight, s = random_theorem_instance(rng, index)
        rho = inequality_threshold(vertex_cost, edge_weight)
        if rho == 0:
            continue
        checked += 1

        # Act
        lowest_energy, _ = inequality_ground_states(graph, vertex_cost, edge_weight, s, rho)
        optimum, _ = constrained_optima(vertex_cost, edge_weight, s)

        # Assert
        assert lowest_energy == pytest.approx(optimum, abs=THEOREM_TOL), f"instance {index}, s={s}, rho={rho}"
    assert checked > SWEEP_INSTANCES // 2


def test__build_Q_matrix__given_an_inequality_budget_and_rho_above_the_budget_threshold__has_only_feasible_ground_states() -> (
    None
):
    """Corollary 10: if rho > max(0, a_[s+1]), where a_i = W_i - c_i sorted in decreasing order, the conclusions
    of Theorem 8 hold, although this rho can be far below the budget-independent threshold.
    """
    rng = random.Random(SWEEP_SEED + 2)

    for index in range(SWEEP_INSTANCES):
        # Arrange
        graph, vertex_cost, edge_weight, s = random_theorem_instance(rng, index)
        beta = note_slack_coefficients(s)
        rho = inequality_budget_threshold(vertex_cost, edge_weight, s) + RHO_MARGIN

        # Act
        lowest_energy, ground_states = inequality_ground_states(graph, vertex_cost, edge_weight, s, rho)
        optimum, optimal_placements = constrained_optima(vertex_cost, edge_weight, s)

        # Assert
        context = f"instance {index}, s={s}, rho={rho}"
        assert lowest_energy == pytest.approx(optimum, abs=THEOREM_TOL), context
        for x, y in ground_states:
            assert sum(x) + sum(b * bit for b, bit in zip(beta, y)) - s == 0, context
        assert {tuple(x) for x, _ in ground_states} == optimal_placements, context


# =============================================================================
# Regression tests for fixed bugs (see docs/code_review.md)
# =============================================================================


@pytest.fixture
def costly_sensor_pipe():
    """The three-node pipe a - b - c with costly sensors (5.0) and light pipes (0.1)."""
    graph = nx.Graph([("a", "b"), ("b", "c")])
    vertex_cost = {"a": 5.0, "b": 5.0, "c": 5.0}
    edge_weight = {("a", "b"): 0.1, ("b", "c"): 0.1}
    water_consumption = {"a": 1.0, "b": 1.0, "c": 1.0}
    return graph, vertex_cost, edge_weight, water_consumption


def test__MIQP__given_an_equality_budget__has_the_same_optimum_as_the_documented_equality_model(costly_sensor_pipe) -> None:
    """Known oracle (BUG-03, #10): with costly sensors, '= 2' must place two sensors (cost 10.0); '<= 2' places none."""
    # Arrange
    graph, vertex_cost, edge_weight, water_consumption = costly_sensor_pipe
    base = formulations.create_pyomo_model(graph, water_consumption, vertex_cost, edge_weight, "pipe")

    # Act
    miqp_optimum = enumerate_binary_pyomo_model(formulations.MIQP(graph, base, 2, budget="equality"))
    documented_optimum = EnumerationSolver().run(vertex_cost, edge_weight, s=2, relation="=")

    # Assert
    assert documented_optimum.objective_value == pytest.approx(10.0)
    assert miqp_optimum.objective_value == pytest.approx(documented_optimum.objective_value)


def test__MIQP__given_an_inequality_budget__places_no_costly_sensor(costly_sensor_pipe) -> None:
    """Known oracle (BUG-03, #10): with '<= 2', leaving both pipes unmonitored (0.1 + 0.1) beats any sensor (5.0)."""
    # Arrange
    graph, vertex_cost, edge_weight, water_consumption = costly_sensor_pipe
    base = formulations.create_pyomo_model(graph, water_consumption, vertex_cost, edge_weight, "pipe")

    # Act
    miqp_optimum = enumerate_binary_pyomo_model(formulations.MIQP(graph, base, 2, budget="inequality"))

    # Assert
    assert miqp_optimum.objective_value == pytest.approx(0.2)
    assert miqp_optimum.sensors == {"a": 0, "b": 0, "c": 0}
