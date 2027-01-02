"""Tests for the three-objective sensor placement and its exact Pareto fronts."""

from __future__ import annotations

import itertools
import json
import sys
from dataclasses import replace
from pathlib import Path

import networkx as nx
import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from qkp import multiobjective
from qkp.multiobjective import (
    RESULTS_DIR,
    brute_force_front,
    count_fronts,
    exact_pareto_front,
    front_name,
    hypervolume,
    network_instances,
    nondominated_mask,
    parallel_pareto_front,
    sensor_objectives,
    supported_mask,
    weighted_qubo,
    write_points_json,
)
from qkp.qkp_generation import sensor_placement_costs, wdn_qkp_instance

INSTANCE_DIR = REPO_ROOT / "qkp" / "instances"
FRONT_FILES = sorted(path for path in RESULTS_DIR.glob("*.json") if path.name != "summary.json")


def _objectives(graph: nx.Graph, demand: dict) -> object:
    return sensor_objectives(wdn_qkp_instance(graph, demand, 1, "test"))


def _path_graph() -> tuple[nx.Graph, dict[str, float]]:
    graph = nx.Graph()
    graph.add_edges_from([("a", "b"), ("b", "c")])
    return graph, {"a": 1.0, "b": 2.0, "c": 4.0}


def _small_graphs() -> dict[str, tuple[nx.Graph, dict]]:
    """Small graphs, two of them symmetric so that many placements tie."""
    random_graph = nx.gnm_random_graph(9, 14, seed=3)
    rng = np.random.default_rng(0)
    return {
        "path": _path_graph(),
        "cycle_equal_demand": (nx.cycle_graph(6), {i: 1.0 for i in range(6)}),
        "petersen_equal_demand": (nx.petersen_graph(), {i: 1.0 for i in range(10)}),
        "random": (random_graph, {i: float(rng.uniform(0, 5)) for i in random_graph}),
    }


def test_sensor_objectives_recover_the_costs_and_pipe_weights() -> None:
    graph, demand = _path_graph()
    costs, weights = sensor_placement_costs(graph, demand)

    objectives = _objectives(graph, demand)

    assert objectives.costs == pytest.approx([costs[node] for node in graph])
    recovered = {
        frozenset((objectives.items[i], objectives.items[j])): weight
        for (i, j), weight in zip(objectives.edges, objectives.weights)
    }
    assert recovered == pytest.approx({frozenset(edge): value for edge, value in weights.items()})


@pytest.mark.parametrize("points", [[], [{"objectives": [0.5, 1.0, 2.0], "sensors": [3, 7], "supported": True},
                                      {"objectives": [1.0, 0.25, 1.0], "sensors": [], "supported": False}]])
def test_write_points_json_reads_back_equal_with_one_point_per_line(tmp_path: Path, points: list) -> None:
    record = {"network": "toy", "solver": {"threads": 1}, "points": points}
    path = tmp_path / "front.json"

    write_points_json(path, record)

    text = path.read_text(encoding="utf-8")
    assert json.loads(text) == record
    lines = [line.rstrip(",") for line in text.splitlines()]
    for point in points:
        assert json.dumps(point, separators=(",", ":")) in lines


def test_sensor_objectives_reject_other_instance_families() -> None:
    raw = json.loads((INSTANCE_DIR / "random_qkp_010items_25pct_seed0.json").read_text())

    with pytest.raises(ValueError):
        sensor_objectives(raw)


def test_objective_vector_matches_hand_computed_values() -> None:
    # Path a-b-c with demands 1, 2, 4: c = (1/4 + 1/2, 2/4 + 1, 4/4 + 1/2), and each
    # pipe lies on two of the three shortest paths, so w = 2/3 for both.
    objectives = _objectives(*_path_graph())

    assert objectives.evaluate([0, 1, 0]) == pytest.approx([1.5, 0.0, 1.0])
    assert objectives.evaluate([1, 0, 0]) == pytest.approx([0.75, 2 / 3, 1.0])
    assert objectives.evaluate([0, 0, 0]) == pytest.approx([0.0, 4 / 3, 0.0])
    assert objectives.reference_point() == pytest.approx([3.75, 4 / 3, 3.0])
    assert objectives.ideal_point() == pytest.approx([0.0, 0.0, 0.0])


def test_reference_and_ideal_points_bound_every_placement_with_an_inflow() -> None:
    # Junction "a" has a negative demand, an inflow, so its cost is negative.
    graph, demand = _path_graph()
    objectives = _objectives(graph, {**demand, "a": -3.0})
    everything = objectives.evaluate_many(
        np.array(list(itertools.product((0, 1), repeat=objectives.num_nodes)))
    )
    front, _ = brute_force_front(objectives)
    reference, ideal = objectives.reference_point(), objectives.ideal_point()

    assert objectives.costs[0] < 0
    assert everything.max(axis=0) == pytest.approx(reference)
    assert everything.min(axis=0) == pytest.approx(ideal)
    assert 0 < hypervolume(front, reference) / np.prod(reference - ideal) <= 1


def test_weighted_qubo_matches_the_weighted_sum_on_every_assignment() -> None:
    graph, demand = _small_graphs()["random"]
    objectives = _objectives(graph, demand)
    weighting = (0.2, 0.5, 0.3)
    linear, quadratic, constant = weighted_qubo(objectives, weighting)

    for bits in itertools.product((0, 1), repeat=objectives.num_nodes):
        x = np.array(bits)
        energy = constant + linear @ x + quadratic @ (x[objectives.edges[:, 0]] * x[objectives.edges[:, 1]])
        assert energy == pytest.approx(np.dot(weighting, objectives.evaluate(x)))


def test_nondominated_mask_drops_dominated_and_repeated_points() -> None:
    points = np.array([[1, 2, 0], [2, 1, 0], [2, 2, 0], [1, 2, 0], [1, 2, 1], [0, 3, 1]])

    assert nondominated_mask(points).tolist() == [True, True, False, False, False, True]


def _nondominated_by_definition(points: np.ndarray) -> list[bool]:
    keep = []
    for i, point in enumerate(points):
        dominated = any(np.all(other <= point) and np.any(other < point) for other in points)
        repeated = any(np.array_equal(points[j], point) for j in range(i))
        keep.append(not dominated and not repeated)
    return keep


@pytest.mark.parametrize("seed", range(6))
def test_nondominated_mask_in_three_objectives_matches_the_definition(seed: int) -> None:
    # Large fronts take a sort-based filter for three objectives. Small integer
    # values make ties in every objective and repeated rows common.
    rng = np.random.default_rng(seed)
    points = rng.integers(0, 4, size=(120, 3)).astype(float)
    points[:, :2] += rng.choice([0.0, 0.5], size=(120, 2))

    assert nondominated_mask(points).tolist() == _nondominated_by_definition(points)


def test_hypervolume_of_one_point_is_its_box() -> None:
    assert hypervolume(np.array([[1.0, 2.0, 3.0]]), np.array([4.0, 4.0, 4.0])) == pytest.approx(6.0)


def test_hypervolume_of_two_points_follows_inclusion_exclusion() -> None:
    points = np.array([[1.0, 2.0, 0.0], [2.0, 0.5, 1.0]])
    reference = np.array([3.0, 3.0, 2.0])
    # Boxes 2*1*2 = 4 and 1*2.5*1 = 2.5 overlap in [2,3] x [2,3] x [1,2], volume 1.
    assert hypervolume(points, reference) == pytest.approx(4.0 + 2.5 - 1.0)


def test_hypervolume_ignores_dominated_points_and_points_outside_the_box() -> None:
    reference = np.array([5.0, 5.0, 5.0])
    base = np.array([[1.0, 3.0, 2.0], [3.0, 1.0, 1.0]])
    extra = np.array([[2.0, 4.0, 3.0], [6.0, 0.0, 0.0], [5.0, 0.0, 0.0]])

    assert hypervolume(np.vstack([base, extra]), reference) == pytest.approx(hypervolume(base, reference))


def test_hypervolume_matches_a_unit_cube_count() -> None:
    rng = np.random.default_rng(1)
    reference = np.array([6.0, 6.0, 6.0])
    for _ in range(20):
        points = rng.integers(0, 6, size=(int(rng.integers(1, 9)), 3)).astype(float)
        # With integer points, the unit cube at corner g is dominated exactly
        # when some point is at most g in every coordinate.
        corners = np.array(list(itertools.product(range(6), repeat=3)))
        count = sum(np.any(np.all(points <= corner, axis=1)) for corner in corners)

        assert hypervolume(points, reference) == pytest.approx(count)


def test_supported_mask_flags_a_point_above_the_convex_hull() -> None:
    # The three points with one sensor are mutually nondominated. f1 + f2 = 4 at the
    # two ends, and (2.2, 2.2) lies above that line, so no positive weighting picks
    # it. (5, 5) with no sensor wins when f3 weighs most.
    points = np.array([[0.0, 4.0, 1.0], [4.0, 0.0, 1.0], [2.2, 2.2, 1.0], [5.0, 5.0, 0.0]])

    supported = supported_mask(points, np.array([10.0, 10.0, 2.0]))

    assert supported.tolist() == [True, True, False, True]


def test_supported_mask_does_not_flag_a_point_within_1e_7_of_the_hull() -> None:
    # Known oracle: 0.25 * first + 0.75 * last = (1.0, 1.0, 1), which weakly dominates
    # the middle point, so no weighting with every weight positive makes it optimal.
    # The LP's default 1e-7 tolerances used to flag it anyway.
    points = np.array([[0.25, 1.6, 1.0], [1.0000001, 1.0, 1.0], [1.25, 0.8, 1.0]])

    supported = supported_mask(points, np.array([2.0, 2.0, 2.0]))

    assert supported.tolist() == [True, False, True]


@pytest.mark.parametrize("seed", range(4))
def test_supported_mask_matches_programs_against_every_point(seed: int) -> None:
    # Pseudo-oracle: the original programs, which compare each point with every
    # front point instead of only the hull's vertices.
    rng = np.random.default_rng(seed)
    sphere = rng.normal(size=(300, 3))
    sphere = np.abs(sphere) / np.linalg.norm(sphere, axis=1, keepdims=True)
    # Points on a sphere bulging towards the origin are all on the hull, and
    # points on one bulging away are mostly not, so both kinds occur.
    points = np.vstack([1.0 - sphere[:150], 0.4 + 0.6 * sphere[150:], rng.uniform(0.2, 1.0, size=(100, 3))])
    points = points[nondominated_mask(points)]
    reference = np.full(3, 1.5)

    supported = supported_mask(points, reference)

    expected, _ = multiobjective._supported_rows(points / reference, points / reference)
    assert supported.tolist() == expected.tolist()
    assert 0 < supported.sum() < len(points)


def test_supported_mask_checks_its_weights_against_every_point(monkeypatch: pytest.MonkeyPatch) -> None:
    # Compared with the two end points alone, (2.4, 1.4) lies below f1 + f2 = 4, so
    # equal weights make it optimal. Beating (2, 1.5) as well needs f2 to weigh at
    # least 4 times f1, and beating (4, 0) needs at most 8/7 times, so it is not
    # supported. Leaving (2, 1.5) out of the hull must not change the answer.
    points = np.array([[0.0, 4.0, 1.0], [4.0, 0.0, 1.0], [2.0, 1.5, 1.0], [2.4, 1.4, 1.0], [5.0, 5.0, 0.0]])
    reference = np.array([10.0, 10.0, 2.0])
    expected = supported_mask(points, reference)
    monkeypatch.setattr(multiobjective, "_hull_vertices", lambda scaled: np.array([0, 1, 3, 4]))

    supported = supported_mask(points, reference)

    assert supported.tolist() == expected.tolist()
    assert expected.tolist() == [True, True, True, False, True]


def test_supported_mask_split_over_processes_matches_one_process() -> None:
    record = json.loads((RESULTS_DIR / "apulia_24nodes.json").read_text(encoding="utf-8"))
    points = np.array([point["objectives"] for point in record["points"]])
    reference, ideal = np.array(record["reference_point"]), np.array(record["ideal_point"])

    split = supported_mask(points, reference, ideal, workers=3)

    assert split.tolist() == supported_mask(points, reference, ideal).tolist()
    assert split.tolist() == [point["supported"] for point in record["points"]]


def test_brute_force_front_rejects_large_networks() -> None:
    graph = nx.path_graph(5)

    with pytest.raises(ValueError):
        brute_force_front(_objectives(graph, {i: 1.0 for i in graph}), max_nodes=4)


@pytest.mark.parametrize("bound", ["f2", "f1"])
@pytest.mark.parametrize("name", sorted(_small_graphs()))
def test_exact_front_matches_brute_force_on_small_graphs(name: str, bound: str) -> None:
    pytest.importorskip("gurobipy")
    objectives = _objectives(*_small_graphs()[name])

    points, placements, solves = exact_pareto_front(objectives, bound=bound)
    expected, _ = brute_force_front(objectives)

    assert solves > len(points)
    assert points == pytest.approx(expected, abs=1e-8)
    assert objectives.evaluate_many(placements) == pytest.approx(points)


def test_parallel_front_matches_the_sequential_front_and_resumes(tmp_path: Path) -> None:
    pytest.importorskip("gurobipy")
    objectives = _objectives(*_small_graphs()["random"])
    expected, _, solves = exact_pareto_front(objectives)

    points, placements, record = parallel_pareto_front(objectives, tmp_path, workers=2)
    (tmp_path / "count_0003.npz").unlink()
    again, _, resumed = parallel_pareto_front(objectives, tmp_path)

    assert points == pytest.approx(expected, abs=1e-8)
    assert objectives.evaluate_many(placements) == pytest.approx(points)
    assert record["mip_solves"] == solves
    assert record["counts_solved_now"] == objectives.num_nodes + 1
    assert resumed["counts_solved_now"] == 1
    assert again == pytest.approx(expected, abs=1e-8)


def test_parallel_front_refuses_counts_saved_with_another_step(tmp_path: Path) -> None:
    pytest.importorskip("gurobipy")
    objectives = _objectives(*_path_graph())
    parallel_pareto_front(objectives, tmp_path)

    with pytest.raises(ValueError, match="other settings"):
        parallel_pareto_front(objectives, tmp_path, delta=1e-5)


def _folder_contents(folder: Path) -> dict[str, bytes]:
    return {path.name: path.read_bytes() for path in folder.iterdir()}


@pytest.mark.parametrize("change", [{"delta": 1e-5}, {"bound": "f1"}], ids=["step", "bound"])
def test_parallel_front_given_a_missing_count_refuses_other_settings_before_solving(
    tmp_path: Path, change: dict
) -> None:
    # Solving the missing count first would mix its settings into the folder before the error.
    pytest.importorskip("gurobipy")
    objectives = _objectives(*_path_graph())
    parallel_pareto_front(objectives, tmp_path)
    (tmp_path / "count_0001.npz").unlink()
    before = _folder_contents(tmp_path)

    with pytest.raises(ValueError, match="other settings"):
        parallel_pareto_front(objectives, tmp_path, **change)

    assert _folder_contents(tmp_path) == before


@pytest.mark.parametrize("field", ["items", "costs", "edges", "weights"])
@pytest.mark.parametrize("missing", [False, True], ids=["complete", "one_missing"])
def test_parallel_front_refuses_counts_saved_for_another_network(tmp_path: Path, field: str, missing: bool) -> None:
    # Same number of junctions and the same settings, so only the network itself tells them apart.
    pytest.importorskip("gurobipy")
    objectives = _objectives(*_path_graph())
    other = {
        "items": ("a", "b", "d"),
        "costs": objectives.costs + np.array([1.0, 0.0, 0.0]),
        "edges": np.array([[0, 1], [0, 2]]),
        "weights": objectives.weights * 2.0,
    }[field]
    parallel_pareto_front(objectives, tmp_path)
    if missing:
        (tmp_path / "count_0001.npz").unlink()
    before = _folder_contents(tmp_path)

    with pytest.raises(ValueError, match="another network"):
        parallel_pareto_front(replace(objectives, **{field: other}), tmp_path)

    assert _folder_contents(tmp_path) == before


def test_parallel_front_refuses_counts_that_do_not_say_which_network_they_are_for(tmp_path: Path) -> None:
    pytest.importorskip("gurobipy")
    objectives = _objectives(*_path_graph())
    parallel_pareto_front(objectives, tmp_path)
    path = tmp_path / "count_0000.npz"
    with np.load(path) as saved:
        older = {key: saved[key] for key in saved.files if key != "fingerprint"}
    np.savez_compressed(path, **older)

    with pytest.raises(ValueError, match="another network"):
        parallel_pareto_front(objectives, tmp_path)


def test_fingerprint_ignores_the_name_and_follows_the_data() -> None:
    objectives = _objectives(*_path_graph())
    again = _objectives(*_path_graph())

    assert replace(again, network="renamed").fingerprint() == objectives.fingerprint()
    assert replace(again, costs=again.costs + 1e-12).fingerprint() != objectives.fingerprint()
    # Two junction lists whose names join to the same text must still differ.
    assert replace(again, items=("ab", "c", "d")).fingerprint() != replace(again, items=("a", "bc", "d")).fingerprint()


def test_parallel_front_with_one_worker_starts_no_process(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("gurobipy")
    import concurrent.futures

    def no_pool(*args: object, **kwargs: object) -> None:
        raise AssertionError("one worker must solve in this process")

    monkeypatch.setattr(concurrent.futures, "ProcessPoolExecutor", no_pool)
    objectives = _objectives(*_path_graph())
    expected, _ = brute_force_front(objectives)

    points, _, record = parallel_pareto_front(objectives, tmp_path)

    assert points == pytest.approx(expected, abs=1e-8)
    assert record["counts_solved_now"] == objectives.num_nodes + 1


def _model_that_stops_early(stops: int) -> type:
    """A Gurobi model whose first ``stops`` solves report a numerical failure."""
    import gurobipy as gp

    class StopsEarly(gp.Model):
        _solves = 0

        def optimize(self) -> None:
            StopsEarly._solves += 1
            super().optimize()

        @property
        def Status(self) -> int:
            return gp.GRB.NUMERIC if StopsEarly._solves <= stops else super().Status

    return StopsEarly


def test_count_fronts_retries_a_solve_that_stops_early_and_counts_the_retries(monkeypatch: pytest.MonkeyPatch) -> None:
    gp = pytest.importorskip("gurobipy")
    objectives = _objectives(*_path_graph())
    [(_, expected, _, solves, _)] = list(count_fronts(objectives, [1]))
    monkeypatch.setattr(gp, "Model", _model_that_stops_early(multiobjective.SOLVE_RETRIES))

    with pytest.warns(RuntimeWarning, match="retrying"):
        [(_, points, _, solves_now, retries)] = list(count_fronts(objectives, [1]))

    assert points == pytest.approx(expected)
    assert retries == multiobjective.SOLVE_RETRIES
    assert solves_now == solves + multiobjective.SOLVE_RETRIES


def test_count_fronts_raises_when_every_retry_stops_early(monkeypatch: pytest.MonkeyPatch) -> None:
    gp = pytest.importorskip("gurobipy")
    monkeypatch.setattr(gp, "Model", _model_that_stops_early(multiobjective.SOLVE_RETRIES + 1))

    with pytest.warns(RuntimeWarning), pytest.raises(RuntimeError, match="after 3 retries"):
        list(count_fronts(_objectives(*_path_graph()), [1]))


def test_exact_front_raises_when_the_step_is_below_the_solver_tolerance() -> None:
    # With a step this small Gurobi's tolerances let it return the last placement
    # again with f2 just above the new bound, which must not be recorded.
    pytest.importorskip("gurobipy")
    objectives = _objectives(*_small_graphs()["random"])

    with pytest.raises(RuntimeError, match="outside its bounds"):
        exact_pareto_front(objectives, delta=1e-10)


def test_exact_front_stops_when_the_step_cannot_move_the_bound() -> None:
    # A step of 1e-13 sits inside the bounds check, so the same placement would pass
    # it again and again. The loop must stop with an error instead of running forever.
    pytest.importorskip("gurobipy")
    objectives = _objectives(*_path_graph())

    with pytest.raises(RuntimeError, match="too small to move the bound"):
        exact_pareto_front(objectives, delta=1e-13)


def test_exact_front_rejects_a_step_that_is_not_positive_or_an_unknown_bound() -> None:
    objectives = _objectives(*_path_graph())

    with pytest.raises(ValueError):
        exact_pareto_front(objectives, delta=0.0)
    with pytest.raises(ValueError):
        exact_pareto_front(objectives, bound="f3")


def test_exact_front_rejects_a_bad_step_or_bound_before_importing_gurobipy(monkeypatch: pytest.MonkeyPatch) -> None:
    # A None entry in sys.modules makes `import gurobipy` raise ImportError.
    monkeypatch.setitem(sys.modules, "gurobipy", None)
    objectives = _objectives(*_path_graph())

    with pytest.raises(ValueError):
        exact_pareto_front(objectives, delta=0.0)
    with pytest.raises(ValueError):
        exact_pareto_front(objectives, bound="f3")
    with pytest.raises(ValueError):
        list(count_fronts(objectives, [1], delta=0.0))
    with pytest.raises(ValueError):
        list(count_fronts(objectives, [1], bound="f3"))


def test_supported_mask_given_an_objective_with_zero_range_scales_only_the_others() -> None:
    # Known oracle: with f3 fixed at 1 the test of the first case above applies to f1 and f2 alone.
    points = np.array([[0.0, 4.0, 1.0], [4.0, 0.0, 1.0], [2.2, 2.2, 1.0], [1.0, 3.0, 1.0]])

    with np.errstate(all="raise"):
        supported = supported_mask(points, np.array([10.0, 10.0, 1.0]), np.array([0.0, 0.0, 1.0]))

    assert supported.tolist() == [True, True, False, True]


def test_supported_mask_raises_when_a_program_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    import scipy.optimize

    class Failed:
        status, message, fun, x = 4, "numerical difficulties", 0.0, np.zeros(4)

    monkeypatch.setattr(scipy.optimize, "linprog", lambda *args, **kwargs: Failed())
    points = np.array([[0.0, 4.0, 1.0], [4.0, 0.0, 1.0], [5.0, 5.0, 0.0]])

    with pytest.raises(RuntimeError, match="status 4"):
        supported_mask(points, np.array([10.0, 10.0, 2.0]))


def test_front_record_given_an_objective_with_zero_range_has_no_normalized_hypervolume() -> None:
    # A graph with no pipes leaves the pipe objective at 0 for every placement.
    graph = nx.Graph()
    graph.add_nodes_from(["a", "b"])
    objectives = _objectives(graph, {"a": 1.0, "b": 2.0})
    points, placements = brute_force_front(objectives)

    record = multiobjective.front_record(objectives, "test.json", points, placements)

    assert record["normalized_hypervolume"] is None


def test_write_points_json_given_only_points_writes_valid_json(tmp_path: Path) -> None:
    path = tmp_path / "only_points.json"
    record = {"points": [{"objectives": [1.0, 2.0, 3.0], "sensors": [0]}]}

    write_points_json(path, record)

    assert json.loads(path.read_text()) == record


def test_exact_front_records_a_nondominated_point_at_every_step() -> None:
    # On a cycle with equal demands every placement with k sensors costs the same,
    # so only the second, lexicographic solve picks the one with the least f2.
    pytest.importorskip("gurobipy")
    objectives = _objectives(*_small_graphs()["cycle_equal_demand"])
    everything = objectives.evaluate_many(
        np.array(list(itertools.product((0, 1), repeat=objectives.num_nodes)))
    )
    per_count = [
        int(nondominated_mask(everything[everything[:, 2] == k][:, :2]).sum())
        for k in range(objectives.num_nodes + 1)
    ]

    _, _, solves = exact_pareto_front(objectives)

    # Two solves per front point of each sensor count, and one infeasible solve.
    assert solves == sum(2 * count + 1 for count in per_count)


def test_network_instances_pick_one_file_per_network_with_12_to_45_junctions() -> None:
    names = [front_name(path) for path in network_instances(12, 45)]

    assert len(names) == len(set(names)) == 13
    assert names[0] == "fourteen_pipe_12nodes" and names[-1] == "fowm_45nodes"
    assert "apulia_24nodes" in names and "fossolo_37nodes" in names


@pytest.mark.parametrize("path", FRONT_FILES, ids=lambda path: path.stem)
def test_committed_fronts_recompute_from_their_instances(path: Path) -> None:
    record = json.loads(path.read_text(encoding="utf-8"))
    objectives = sensor_objectives(json.loads((INSTANCE_DIR / record["instance_file"]).read_text()))
    points = np.array([point["objectives"] for point in record["points"]])
    placements = np.zeros((len(points), objectives.num_nodes), dtype=int)
    for row, point in enumerate(record["points"]):
        placements[row, point["sensors"]] = 1
    reference, ideal = objectives.reference_point(), objectives.ideal_point()
    supported = supported_mask(points, reference, ideal)
    volume = hypervolume(points, reference)
    summary = json.loads((RESULTS_DIR / "summary.json").read_text(encoding="utf-8"))[path.stem]

    assert objectives.evaluate_many(placements) == pytest.approx(points)
    assert nondominated_mask(points).all()
    assert record["reference_point"] == pytest.approx(reference.tolist())
    assert record["num_points"] == len(points) and record["num_supported"] == supported.sum()
    assert [point["supported"] for point in record["points"]] == supported.tolist()
    assert record["ideal_point"] == pytest.approx(ideal.tolist())
    assert record["hypervolume"] == pytest.approx(volume)
    assert record["normalized_hypervolume"] == pytest.approx(volume / np.prod(reference - ideal))
    assert 0 < record["normalized_hypervolume"] <= 1
    assert summary["num_points"] == record["num_points"]
    assert summary["hypervolume"] == pytest.approx(record["hypervolume"])


@pytest.mark.parametrize(
    "path",
    [path for path in FRONT_FILES if json.loads(path.read_text())["num_nodes"] <= 20],
    ids=lambda path: path.stem,
)
def test_committed_fronts_match_brute_force(path: Path) -> None:
    record = json.loads(path.read_text(encoding="utf-8"))
    objectives = sensor_objectives(json.loads((INSTANCE_DIR / record["instance_file"]).read_text()))

    expected, _ = brute_force_front(objectives)

    assert np.array([point["objectives"] for point in record["points"]]) == pytest.approx(expected, abs=1e-8)


def test_main_rejects_an_unknown_network_name(tmp_path) -> None:
    # A misspelt name used to be dropped without a word, so nothing ran.
    from qkp.multiobjective import main

    with pytest.raises(SystemExit):
        main(["--networks", "apulia_24node", "--out", str(tmp_path)])


def test_main_needs_a_checkpoint_folder_for_more_than_one_worker(tmp_path) -> None:
    from qkp.multiobjective import main

    with pytest.raises(SystemExit):
        main(["--networks", "apulia_24nodes", "--workers", "4", "--out", str(tmp_path)])


@pytest.mark.parametrize("bound", ["f2", "f1"])
def test_main_given_a_network_with_a_zero_range_writes_its_front_and_the_summary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture, bound: str
) -> None:
    # With every cost zero the box has no volume, so there is no normalized hypervolume to print.
    pytest.importorskip("gurobipy")
    from qkp.multiobjective import main

    instance = wdn_qkp_instance(*_path_graph(), 1, "test")
    costs = sensor_objectives(instance).costs
    instance["values"] = [value - cost for value, cost in zip(instance["values"], costs)]
    (tmp_path / "wdn_flat_3nodes_1cap.json").write_text(json.dumps(instance), encoding="utf-8")
    monkeypatch.setattr(multiobjective, "INSTANCE_DIR", tmp_path)
    out = tmp_path / "out"

    main(["--networks", "flat_3nodes", "--bound", bound, "--out", str(out)])

    assert "normalized HV n/a" in capsys.readouterr().out
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary["flat_3nodes"]["normalized_hypervolume"] is None
    assert summary["flat_3nodes"]["solver"]["bound"] == bound
