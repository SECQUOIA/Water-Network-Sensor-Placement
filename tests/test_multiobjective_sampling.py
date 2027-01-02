"""Tests for qkp/multiobjective_sampling.py, random weightings of the three objectives (issue #25).

The QUBO tests compare with the objectives evaluated directly on every assignment. The sampling tests use
small graphs whose exact front and supported points come from brute force, so a sampler can never beat
them, and on such small graphs every solver reaches every supported point. The tests of the committed
results recompute every stored point from its placement.

Test names follow test__function__given_condition__expected_outcome.
"""

from __future__ import annotations

import importlib.util
import itertools
import json
import os
from pathlib import Path

import networkx as nx
import numpy as np
import pytest

from qkp import multiobjective as mo
from qkp import multiobjective_sampling as ms


def _has(module: str) -> bool:
    return importlib.util.find_spec(module) is not None


def _gurobi_available() -> bool:
    try:
        import gurobipy as gp

        with gp.Env(params={"OutputFlag": 0}):
            return True
    except Exception:  # missing package or license
        return False


needs_samplers = pytest.mark.skipif(not (_has("dwave.samplers") and _has("dimod")), reason="dwave-samplers missing")
needs_openjij = pytest.mark.skipif(not _has("openjij"), reason="openjij missing")
needs_gurobi = pytest.mark.skipif(not _gurobi_available(), reason="gurobipy with a license is not available")


def _objectives(seed: int, n: int = 8, m: int = 11) -> mo.SensorObjectives:
    """A connected random graph with random positive costs and pipe weights."""
    rng = np.random.default_rng(seed)
    graph = nx.gnm_random_graph(n, m, seed=seed)
    while not nx.is_connected(graph):
        seed += 1000
        graph = nx.gnm_random_graph(n, m, seed=seed)
    edges = np.array(sorted(graph.edges()))
    return mo.SensorObjectives(
        network=f"random_{seed}", items=tuple(f"J-{i}" for i in range(n)), costs=rng.uniform(0.1, 1.5, n),
        edges=edges, weights=rng.uniform(0.05, 0.5, len(edges)),
    )


def _all_placements(n: int) -> np.ndarray:
    return np.array(list(itertools.product([0, 1], repeat=n)), dtype=np.int8)


def test__random_weightings__given_a_seed__returns_reproducible_points_of_the_simplex() -> None:
    # Act
    first = ms.random_weightings(50, seed=3)
    again = ms.random_weightings(50, seed=3)

    # Assert
    assert first.shape == (50, 3)
    assert np.all(first >= 0)
    assert np.allclose(first.sum(axis=1), 1.0)
    assert np.array_equal(first, again)
    assert not np.array_equal(first, ms.random_weightings(50, seed=4))


def test__random_weightings__given_two_lengths__share_their_prefix_so_every_solver_sees_the_same_sequence() -> None:
    # Act / Assert
    assert np.array_equal(ms.random_weightings(3, seed=7), ms.random_weightings(10, seed=7)[:3])


@pytest.mark.parametrize("weighting", [(1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0), (0.2, 0.5, 0.3)])
@pytest.mark.parametrize("negative_cost", [False, True])
def test__normalized_weighted_qubo__given_every_assignment__equals_the_weighted_scaled_objectives(
    weighting, negative_cost
) -> None:
    """Oracle: sum_k l_k (f_k - ideal_k) / (reference_k - ideal_k), evaluated directly.

    A negative cost, an inflow junction, moves the ideal point of f1 below zero, so the shift by the
    ideal point is tested too.
    """
    # Arrange
    objectives = _objectives(1)
    if negative_cost:
        costs = objectives.costs.copy()
        costs[0] = -0.4
        objectives = mo.SensorObjectives(network=objectives.network, items=objectives.items, costs=costs,
                                         edges=objectives.edges, weights=objectives.weights)
        assert objectives.ideal_point()[0] < 0
    X = _all_placements(objectives.num_nodes)
    F = objectives.evaluate_many(X)
    ideal, scale = objectives.ideal_point(), objectives.reference_point() - objectives.ideal_point()
    expected = ((F - ideal) / scale) @ np.array(weighting)
    linear, quadratic, constant = ms.normalized_weighted_qubo(objectives, np.array(weighting))
    edges = objectives.edges

    # Act
    energy = X @ linear + (X[:, edges[:, 0]] * X[:, edges[:, 1]]) @ quadratic + constant

    # Assert
    assert np.allclose(energy, expected)
    assert expected.min() >= -1e-12 and expected.max() <= 1 + 1e-12


@needs_samplers
def test__binary_quadratic_model__given_every_assignment__matches_the_qubo_energy() -> None:
    # Arrange
    objectives = _objectives(2)
    weighting = np.array([0.3, 0.6, 0.1])
    bqm = ms.binary_quadratic_model(objectives, weighting)
    X = _all_placements(objectives.num_nodes)
    F = objectives.evaluate_many(X)
    ideal, scale = objectives.ideal_point(), objectives.reference_point() - objectives.ideal_point()

    # Act
    energies = bqm.energies((X, list(range(objectives.num_nodes))))

    # Assert
    assert np.allclose(energies, ((F - ideal) / scale) @ weighting)
    assert bqm.num_interactions == len(objectives.edges)


def test__archive_add__given_dominated_and_repeated_points__keeps_one_placement_per_nondominated_vector() -> None:
    # Arrange
    archive = ms.Archive(num_nodes=2)
    points = np.array([[1.0, 2.0, 1.0], [2.0, 1.0, 1.0], [2.0, 2.0, 1.0], [1.0, 2.0, 1.0]])
    placements = np.array([[1, 0], [0, 1], [1, 1], [0, 0]], dtype=np.int8)

    # Act
    archive.add(points, placements)
    archive.add(np.array([[0.5, 0.5, 2.0]]), np.array([[1, 1]], dtype=np.int8))

    # Assert
    assert sorted(map(tuple, archive.points)) == [(0.5, 0.5, 2.0), (1.0, 2.0, 1.0), (2.0, 1.0, 1.0)]
    first = [k for k, row in enumerate(archive.points) if tuple(row) == (1.0, 2.0, 1.0)][0]
    assert archive.placements[first].tolist() == [1, 0]  # the first placement of a repeated vector stays



@pytest.mark.parametrize("seed", range(5))
def test__archive_add__given_batches_with_ties__equals_one_filter_of_everything_added(seed: int) -> None:
    """Oracle: nondominated_mask on all points in the order they were added, which keeps the first of equal rows."""
    # Arrange
    rng = np.random.default_rng(seed)
    batches = [rng.integers(0, 6, size=(int(rng.integers(1, 30)), 3)).astype(float) for _ in range(12)]
    labels = [rng.integers(0, 2, size=(len(batch), 4)).astype(np.int8) for batch in batches]
    archive = ms.Archive(num_nodes=4)

    # Act
    for batch, label in zip(batches, labels):
        archive.add(batch, label)

    # Assert
    everything, every_label = np.vstack(batches), np.vstack(labels)
    kept = mo.nondominated_mask(everything)
    assert archive.points.tolist() == everything[kept].tolist()
    assert archive.placements.tolist() == every_label[kept].tolist()


def _brute_front(objectives: mo.SensorObjectives) -> tuple[set, set]:
    """Exact front and supported points of a small graph, by enumeration."""
    front, _ = mo.brute_force_front(objectives)
    supported = front[mo.supported_mask(front, objectives.reference_point(), objectives.ideal_point())]
    return ms._keys(front), ms._keys(supported)


def _sample_small(monkeypatch, tmp_path, objectives, solver, weightings=60, reads=20):
    """Run sample_front on a small graph with its brute-force front as the exact front."""
    front, placements = mo.brute_force_front(objectives)
    record = mo.front_record(objectives, "small.json", front, placements, {"name": "brute force"})
    (tmp_path / "small.json").write_text(json.dumps(record))
    monkeypatch.setattr(ms, "sensor_objectives", lambda _: objectives)
    monkeypatch.setattr(ms, "instance_path", lambda _: tmp_path / "small.json")
    return ms.sample_front("small", solver, time_limit=1e9, num_reads=reads, max_weightings=weightings,
                           fronts_dir=tmp_path)


@pytest.mark.parametrize("solver", [
    pytest.param("simulated_annealing", marks=needs_samplers),
    pytest.param("tabu", marks=needs_samplers),
    pytest.param("simulated_quantum_annealing", marks=[needs_samplers, needs_openjij]),
    pytest.param("gurobi", marks=needs_gurobi),
])
def test__sample_front__given_a_small_graph__never_beats_the_exact_front_and_reaches_every_supported_point(
    monkeypatch, tmp_path, solver
) -> None:
    """Oracle: the brute-force front. No sample can dominate a front point, and with 60 weightings every
    solver solves every weighted sum of an 8-junction graph, so it finds each supported point."""
    # Arrange
    objectives = _objectives(5)
    front_keys, supported_keys = _brute_front(objectives)

    # Act
    record = _sample_small(monkeypatch, tmp_path, objectives, solver)

    # Assert
    found = {tuple(point["objectives"]) for point in record["points"]}
    assert found <= front_keys
    final = record["trace"][-1]
    assert final["supported_points_found"] == len(supported_keys)
    assert final["hypervolume_ratio"] <= 1 + 1e-9
    assert final["hypervolume_ratio"] > 0.95


@needs_samplers
def test__sample_front__given_a_run__records_a_monotone_trace_and_points_that_recompute(monkeypatch, tmp_path) -> None:
    """Invariants: the archive only grows in hypervolume, time and reads only increase, and every stored
    point is the objective vector of its stored placement."""
    # Arrange
    objectives = _objectives(6)

    # Act
    record = _sample_small(monkeypatch, tmp_path, objectives, "simulated_annealing", weightings=20, reads=5)

    # Assert
    trace = record["trace"]
    assert trace[-1]["weightings"] == record["num_weightings"] == 20
    for before, after in zip(trace, trace[1:]):
        assert after["weightings"] > before["weightings"]
        assert after["hypervolume"] >= before["hypervolume"] - 1e-12
        assert after["seconds"] >= before["seconds"]
        assert after["reads"] == before["reads"] + 5 * (after["weightings"] - before["weightings"])
    for point in record["points"]:
        x = np.zeros(objectives.num_nodes, dtype=np.int8)
        x[point["sensors"]] = 1
        assert np.allclose(objectives.evaluate(x), point["objectives"], atol=1e-8)
    points = np.array([point["objectives"] for point in record["points"]])
    assert np.all(mo.nondominated_mask(points))



@needs_samplers
def test__sample_front__given_a_time_limit__stops_near_it_with_every_solver_on_one_thread(monkeypatch, tmp_path) -> None:
    """Tabu search spends 20 ms per read, so 5 reads take about 0.1 s and a 0.5 s limit allows about five
    weightings, far fewer than the cap."""
    # Arrange
    objectives = _objectives(8)
    front, placements = mo.brute_force_front(objectives)
    (tmp_path / "small.json").write_text(json.dumps(mo.front_record(objectives, "small.json", front, placements)))
    monkeypatch.setattr(ms, "sensor_objectives", lambda _: objectives)
    monkeypatch.setattr(ms, "instance_path", lambda _: tmp_path / "small.json")

    # Act
    record = ms.sample_front("small", "tabu", time_limit=0.5, num_reads=5, max_weightings=1000, fronts_dir=tmp_path)

    # Assert
    assert 2 <= record["num_weightings"] < 1000
    assert record["trace"][-1]["seconds"] <= 0.5 * 1.3
    assert record["settings"]["threads"] == 1
    assert record["settings"]["time_limit_seconds"] == 0.5


@needs_gurobi
def test__gurobi_weighted_sum__given_each_weighting__returns_a_brute_force_minimizer() -> None:
    """Oracle: the minimum of the weighted scaled objectives over every assignment."""
    # Arrange
    objectives = _objectives(7)
    X = _all_placements(objectives.num_nodes)
    F = objectives.evaluate_many(X)
    ideal, scale = objectives.ideal_point(), objectives.reference_point() - objectives.ideal_point()
    solver = ms.GurobiWeightedSum(objectives)

    try:
        for weighting in ms.random_weightings(15, seed=1):
            # Act
            placement, seconds = solver.solve(weighting)

            # Assert
            value = ((objectives.evaluate(placement[0]) - ideal) / scale) @ weighting
            assert value == pytest.approx((((F - ideal) / scale) @ weighting).min(), abs=1e-9)
            assert seconds >= 0
    finally:
        solver.close()


@needs_gurobi
def test__gurobi_weighted_sum__uses_an_optimality_tolerance_of_1e_9_and_scales_the_objective_by_1000() -> None:
    """At the default 1e-6 Gurobi returned unsupported points on ZJ, Modena and Kentucky."""
    solver = ms.GurobiWeightedSum(_objectives(5))
    try:
        assert solver.model.Params.OptimalityTol == 1e-9
        assert solver.objective_scale == 1000.0
        assert ms.SETTINGS["gurobi"]["optimality_tol"] == 1e-9
    finally:
        solver.close()


@needs_gurobi
def test__gurobi_weighted_sum__given_kentucky_weighting_296__no_committed_placement_beats_its_answer() -> None:
    """Oracle: the placements of the committed Kentucky archive, scored unrounded.

    Without the factor of 1000 Gurobi stops 7.3e-7 above the optimum of this weighting, and a placement in
    the archive scores lower than its answer.
    """
    # Arrange
    name = "kentucky_859nodes"
    objectives = mo.sensor_objectives(json.loads(ms.instance_path(name).read_text(encoding="utf-8")))
    ideal, scale = ms.objective_scale(objectives)
    record = json.loads((ms.RESULTS_DIR / f"{name}_gurobi.json").read_text(encoding="utf-8"))
    X = np.zeros((len(record["points"]), objectives.num_nodes), dtype=np.int8)
    for row, point in enumerate(record["points"]):
        X[row, point["sensors"]] = 1
    archive = (objectives.evaluate_many(X) - ideal) / scale
    weighting = ms.random_weightings(296, seed=0)[-1]
    solver = ms.GurobiWeightedSum(objectives)

    try:
        # Act
        placement, _ = solver.solve(weighting)
    finally:
        solver.close()

    # Assert
    value = ((objectives.evaluate(placement[0]) - ideal) / scale) @ weighting
    assert value <= (archive @ weighting).min() + 1e-9


def test__scaled_weights__given_an_objective_with_zero_range__gives_it_no_weight_without_a_warning() -> None:
    # Arrange
    weighting, scale = np.array([0.2, 0.5, 0.3]), np.array([2.0, 0.0, 4.0])

    # Act
    with np.errstate(all="raise"):
        scaled = ms.scaled_weights(weighting, scale)

    # Assert
    assert scaled.tolist() == [0.1, 0.0, 0.075]


def test__module__given_import__caps_blas_and_openmp_at_one_thread() -> None:
    """Spawned workers inherit these variables, so their NumPy uses one thread."""
    assert all(os.environ[name] == "1" for name in ms.ONE_THREAD)


def test__sample_front__given_gurobi__passes_each_solve_the_time_left_in_the_run(monkeypatch, tmp_path) -> None:
    """A fake solver takes 0.3 s per weighting, so with a 1 s limit the solves get 1.0, 0.7 and 0.4 s."""
    # Arrange
    objectives = _objectives(6)
    front, placements = mo.brute_force_front(objectives)
    (tmp_path / "small.json").write_text(json.dumps(mo.front_record(objectives, "small.json", front, placements)))
    monkeypatch.setattr(ms, "sensor_objectives", lambda _: objectives)
    monkeypatch.setattr(ms, "instance_path", lambda _: tmp_path / "small.json")
    limits = []

    class FakeGurobi:
        def __init__(self, objectives):
            self.time_limited = 0

        def solve(self, weighting, time_limit=None):
            limits.append(time_limit)
            return np.zeros((1, objectives.num_nodes), dtype=np.int8), 0.3

        def close(self):
            pass

    monkeypatch.setattr(ms, "GurobiWeightedSum", FakeGurobi)

    # Act
    record = ms.sample_front("small", "gurobi", time_limit=1.0, max_weightings=100, fronts_dir=tmp_path)

    # Assert
    assert limits == pytest.approx([1.0, 0.7, 0.4])
    assert record["num_weightings"] == 3
    assert record["time_limited_solves"] == 0


@needs_gurobi
def test__gurobi_weighted_sum__given_no_time_left__returns_without_an_error_and_counts_the_stop() -> None:
    # Arrange
    objectives = _objectives(12)
    solver = ms.GurobiWeightedSum(objectives)

    try:
        # Act
        placement, seconds = solver.solve(np.array([0.2, 0.5, 0.3]), time_limit=0.0)

        # Assert
        assert placement.shape == (0, objectives.num_nodes), "an unproven incumbent must not be returned"
        assert seconds < 1.0
        assert solver.time_limited == 1
    finally:
        solver.close()

@needs_gurobi
def test__gurobi_weighted_sum__given_a_stop_with_an_unproven_incumbent__returns_no_placement() -> None:
    """A fake model reports a time-limit stop that holds an incumbent, which may be an unsupported point."""
    # Arrange
    import gurobipy as gp

    class TimedOutWithIncumbent:
        Status = gp.GRB.TIME_LIMIT
        SolCount = 1
        Params = type("Params", (), {"TimeLimit": None})()

        def setObjective(self, *args) -> None:
            pass

        def optimize(self) -> None:
            pass

    objectives = _objectives(6)
    solver = ms.GurobiWeightedSum(objectives)
    real = solver.model
    solver.model = TimedOutWithIncumbent()

    try:
        # Act
        placement, _ = solver.solve(np.array([0.2, 0.5, 0.3]), time_limit=1.0)
    finally:
        solver.model = real
        solver.close()

    # Assert
    assert placement.shape == (0, objectives.num_nodes)
    assert solver.time_limited == 1


RESULTS = sorted(ms.RESULTS_DIR.glob("*_*.json")) if ms.RESULTS_DIR.exists() else []
RESULTS = [path for path in RESULTS if path.name != "summary.json"]
RECORD_KEYS = {
    "network", "instance_file", "solver", "settings", "num_weightings", "time_limited_solves", "weighting_seed",
    "num_nodes", "reference_point", "ideal_point", "trace", "points", "environment",
}


def _depth_above_hull(points: np.ndarray) -> np.ndarray:
    """Return how far each point lies above the lower convex hull, along (1, 1, 1).

    The far points add the upward directions, so every facet with a nonpositive normal is one that some
    nonnegative weighting minimizes. A point with depth 0 is the optimum of such a weighting.
    """
    spatial = pytest.importorskip("scipy.spatial")
    far = np.vstack([points + 50.0 * axis for axis in np.eye(3)])
    facets = spatial.ConvexHull(np.vstack([points, far])).equations
    facets = facets[(facets[:, :3] <= 1e-12).all(axis=1)]
    depth = np.full(len(points), np.inf)
    for start in range(0, len(facets), 2000):
        normals, offsets = facets[start:start + 2000, :3], facets[start:start + 2000, 3]
        depth = np.minimum(depth, (-(points @ normals.T + offsets) / -normals.sum(axis=1)).min(axis=1))
    return depth


def test__depth_above_hull__given_one_point_above_a_triangle__returns_its_hand_worked_depth() -> None:
    """The unit points span the plane x + y + z = 1, and (0.4, 0.4, 0.4) lies 1/15 above it."""
    # Arrange
    points = np.vstack([np.eye(3), np.full(3, 0.4)])

    # Act
    depth = _depth_above_hull(points)

    # Assert
    assert depth == pytest.approx([0.0, 0.0, 0.0, 1 / 15], abs=1e-12)


GUROBI_RESULTS = [path for path in RESULTS if path.stem.endswith("_gurobi")]


@pytest.mark.parametrize("path", GUROBI_RESULTS, ids=[path.stem for path in GUROBI_RESULTS])
def test__committed_results__given_each_gurobi_run__every_point_is_supported_in_its_archive(path: Path) -> None:
    """Each answer is the optimum of a weighted sum, so no mix of other points may beat it."""
    # Arrange
    record = json.loads(path.read_text(encoding="utf-8"))
    ideal, reference = np.array(record["ideal_point"]), np.array(record["reference_point"])
    points = (np.array([point["objectives"] for point in record["points"]]) - ideal) / (reference - ideal)

    # Act
    depth = _depth_above_hull(points)

    # Assert
    assert depth.max() <= 1e-9


@pytest.mark.parametrize("path", RESULTS, ids=[path.stem for path in RESULTS])
def test__committed_results__given_each_run__recompute_from_their_placements_and_the_instance(path: Path) -> None:
    """Every stored point is the objective vector of its placement, the points are nondominated, the final
    hypervolume recomputes, and no point beats the exact front where there is one."""
    # Arrange
    record = json.loads(path.read_text(encoding="utf-8"))
    objectives = mo.sensor_objectives(
        json.loads((mo.INSTANCE_DIR / record["instance_file"]).read_text(encoding="utf-8"))
    )

    # Act
    X = np.zeros((len(record["points"]), objectives.num_nodes), dtype=np.int8)
    for row, point in enumerate(record["points"]):
        X[row, point["sensors"]] = 1
    recomputed = objectives.evaluate_many(X)

    # Assert
    stored = np.array([point["objectives"] for point in record["points"]])
    assert np.allclose(recomputed, stored, atol=1e-7)
    assert np.all(mo.nondominated_mask(stored))
    final = record["trace"][-1]
    assert final["points"] == len(stored)
    assert mo.hypervolume(stored, objectives.reference_point()) == pytest.approx(final["hypervolume"], rel=1e-9)
    front = ms.load_front(record["network"])
    if front is not None:
        assert final["hypervolume_ratio"] <= 1 + 1e-9
        exact = np.array([p["objectives"] for p in front["points"]])
        rounded_exact = np.round(exact, mo.DECIMALS)
        for point in np.round(stored, mo.DECIMALS):
            beaten = np.all(point <= rounded_exact, axis=1) & np.any(point < rounded_exact, axis=1)
            assert not beaten.any(), "a sample dominates a point of the exact front"
        found = ms._keys(stored)
        supported = exact[[p["supported"] for p in front["points"]]]
        assert final["exact_points_found"] == len(found & ms._keys(exact))
        assert final["supported_points_found"] == len(found & ms._keys(supported))


@pytest.mark.parametrize("path", RESULTS, ids=[path.stem for path in RESULTS])
def test__committed_results__given_each_run__have_every_field_a_monotone_trace_and_match_the_summary(
    path: Path,
) -> None:
    # Arrange
    record = json.loads(path.read_text(encoding="utf-8"))
    summary = json.loads((ms.RESULTS_DIR / "summary.json").read_text(encoding="utf-8"))
    trace = record["trace"]

    # Act
    steps = {key: np.diff([entry[key] for entry in trace]) for key in ("seconds", "weightings", "reads")}
    growth = np.diff([entry["hypervolume"] for entry in trace])

    # Assert
    assert RECORD_KEYS <= set(record)
    assert set(record["environment"]) == {"versions", "workers", "load_average_at_start"}
    assert record["solver"] == "gurobi" or record["time_limited_solves"] == 0
    assert all((step >= 0).all() for step in steps.values()) and (steps["weightings"] > 0).all()
    assert (growth >= -1e-9 * trace[-1]["hypervolume"]).all()
    assert record["num_weightings"] == trace[-1]["weightings"]
    assert trace[-1]["seconds"] <= 1.01 * record["settings"]["time_limit_seconds"]
    assert summary["runs"][path.stem] == {key: value for key, value in record.items() if key != "points"}


def test__committed_summary__lists_exactly_the_committed_runs() -> None:
    summary = json.loads((ms.RESULTS_DIR / "summary.json").read_text(encoding="utf-8"))
    assert set(summary) == {"runs"}
    assert set(summary["runs"]) == {path.stem for path in RESULTS}
