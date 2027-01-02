"""Tests for the Gurobi times of rerun_baselines.py (issue #34): time to optimum and time to proof.

The time-to-optimum tests use hand-built incumbent logs with known answers. The Gurobi tests compare with
brute-force enumeration of the same objective and skip when gurobipy or its license is missing.

Test names follow test__function__given_condition__expected_outcome.
"""

from __future__ import annotations

import itertools
import json

import dimod
import networkx as nx
import numpy as np
import pytest

import rerun_baselines as rb
from src.formulations import build_Q_matrix
from src.network import centrality

# A path 0 - 1 - 2 with node costs 1, 2, 3 and pipe weights 0.5 and 0.25.
C = np.array([1.0, 2.0, 3.0])
EDGES = np.array([[0, 1], [1, 2]])
W = np.array([0.5, 0.25])
APULIA_OPTIMA = {"n": 24, "pipes": 34, "s_star": 6, "budgets": {"3_equality": {
        "s": 3, "budget": "equality", "f_star": 2.7042927159612313, "sensors": ["J-3", "J-6", "J-8"]}}}


def _gurobi_available() -> bool:
    try:
        import gurobipy as gp

        with gp.Env(params={"OutputFlag": 0}):
            return True
    except Exception:  # missing package or license
        return False


needs_gurobi = pytest.mark.skipif(not _gurobi_available(), reason="gurobipy with a license is not available")


def _entry(time, f, feasible=True):
    return {"time_seconds": time, "energy": f, "f": f, "sensors": 1, "feasible": feasible}


def _brute_force(c, edges, w, s, budget):
    def allowed(x):
        return s is None or (sum(x) == s if budget == "equality" else sum(x) <= s)

    candidates = [x for x in itertools.product([0, 1], repeat=len(c)) if allowed(x)]
    return rb.objective(np.array(candidates), c, edges, w).min()


def test__time_to_optimum__given_the_optimum_then_a_worse_incumbent__keeps_the_first_time() -> None:
    # Arrange
    log = [_entry(0.1, 5.0), _entry(0.2, 3.0), _entry(0.3, 4.0), _entry(0.4, 3.0)]

    # Act / Assert
    assert rb.time_to_optimum(log, 3.0) == 0.2


def test__time_to_optimum__given_an_infeasible_incumbent_below_the_optimum__ignores_it() -> None:
    # Arrange
    log = [_entry(0.1, 1.0, feasible=False), _entry(0.5, 3.0)]

    # Act / Assert
    assert rb.time_to_optimum(log, 3.0) == 0.5


def test__time_to_optimum__given_incumbents_within_and_beyond_the_tolerance__counts_only_those_within() -> None:
    # Arrange
    log = [_entry(0.1, 3.0 + 10 * rb.OPT_TOL), _entry(0.2, 3.0 + rb.OPT_TOL / 2)]

    # Act / Assert
    assert rb.time_to_optimum(log, 3.0) == 0.2


def test__time_to_optimum__given_no_incumbent_at_the_optimum__returns_none() -> None:
    # Act / Assert
    assert rb.time_to_optimum([_entry(0.1, 4.0)], 3.0) is None
    assert rb.time_to_optimum([], 3.0) is None


def test__incumbent_entry__given_a_penalized_energy__records_f_from_the_node_values() -> None:
    """f is the placement's objective, not the QUBO energy, which adds the penalty and the slack bits."""
    # Act
    entry = rb.incumbent_entry([1.0, 0.0, 0.0], 0.5, 99.0, C, EDGES, W, 2, "equality")

    # Assert
    assert entry["f"] == pytest.approx(1.25)  # c_0 + w_12 = 1 + 0.25
    assert entry["energy"] == 99.0
    assert entry["sensors"] == 1
    assert entry["feasible"] is False


@pytest.mark.parametrize(("x", "s", "budget", "feasible"), [
    ([1, 1, 0], 2, "equality", True), ([1, 0, 0], 2, "equality", False), ([1, 0, 0], 2, "inequality", True),
    ([1, 1, 1], 2, "inequality", False), ([1, 1, 1], None, "equality", True),
])
def test__incumbent_entry__given_each_budget__marks_feasibility_by_the_sensor_count(x, s, budget, feasible) -> None:
    # Act / Assert
    assert rb.incumbent_entry(x, 0.0, 0.0, C, EDGES, W, s, budget)["feasible"] is feasible


@pytest.mark.parametrize(("runtime", "monotonic"), [(10.0, 10.5), (600.0, 615.0), (0.01, 0.9)])
def test__check_clock__given_clocks_that_agree__passes(runtime, monotonic) -> None:
    # Act / Assert
    rb.check_clock(runtime, monotonic)


@pytest.mark.parametrize(("runtime", "monotonic"), [(600.0, 120.0), (5.0, 11000.0), (3.0, 0.5)])
def test__check_clock__given_a_jump_between_the_clocks__raises_clock_jump_error(runtime, monotonic) -> None:
    # Act / Assert
    with pytest.raises(rb.ClockJumpError):
        rb.check_clock(runtime, monotonic)


@needs_gurobi
@pytest.mark.parametrize(("s", "budget"), [(None, "equality"), (1, "equality"), (2, "equality"), (1, "inequality")])
def test__gurobi_solve__given_a_path__proves_the_brute_force_optimum_and_reaches_it_no_later_than_the_proof(s, budget) -> None:
    """Pseudo-oracle: brute-force enumeration. Invariants: time to optimum <= time to proof, and the
    final solution is the last improving incumbent in the log."""
    # Arrange
    expected = _brute_force(C, EDGES, W, s, budget)

    # Act
    record = rb.gurobi_solve(C, EDGES, W, s, budget)

    # Assert
    assert record["status"] == "optimal"
    assert record["f"] == pytest.approx(expected)
    assert 0 <= record["time_to_optimum_seconds"] <= record["time_to_proof_seconds"]
    assert record["incumbents"], "the callback logged no incumbent"
    assert min(entry["f"] for entry in record["incumbents"] if entry["feasible"]) == pytest.approx(expected)
    x = np.array([[int(i in record["sensors"]) for i in range(3)]])
    assert rb.objective(x, C, EDGES, W)[0] == pytest.approx(record["f"])


def _random_graph_problem(seed, n=8, m=12):
    """A connected random graph with the repository's node costs and pipe weights, as arrays and as the
    inputs of build_Q_matrix."""
    rng = np.random.default_rng(seed)
    G = nx.gnm_random_graph(n, m, seed=seed)
    while not nx.is_connected(G):
        seed += 1000
        G = nx.gnm_random_graph(n, m, seed=seed)
    demand = {node: float(rng.uniform(0.1, 1.0)) for node in G.nodes()}
    VC, EB = centrality(G, demand)
    nodes = list(G.nodes())
    index = {node: k for k, node in enumerate(nodes)}
    c = np.array([VC[node] for node in nodes])
    edges = np.array([(index[i], index[j]) for i, j in EB])
    w = np.array(list(EB.values()))
    return G, VC, EB, c, edges, w


@needs_gurobi
@pytest.mark.parametrize(("seed", "s", "budget"), [(1, 3, "equality"), (2, 2, "inequality"), (3, 4, "equality")])
def test__gurobi_qubo_solve__given_an_exact_penalty__reaches_and_proves_the_constrained_optimum(seed, s, budget) -> None:
    """Pseudo-oracle: brute force of the constrained problem. rho = 2 is exact for s < n (penalty note,
    Corollary 13), so the QUBO minimum is the constrained optimum."""
    # Arrange
    G, VC, EB, c, edges, w = _random_graph_problem(seed)
    f_star = _brute_force(c, edges, w, s, budget)
    Q, cQ = build_Q_matrix(G, VC, EB, s, 2.0, budget=budget)

    # Act
    record = rb.gurobi_qubo_solve(Q, cQ, len(c), c, edges, w, s, budget, f_star, time_limit=60)

    # Assert
    assert record["status"] == "optimal"
    assert record["feasible"]
    assert record["f"] == pytest.approx(f_star)
    assert record["gap_percent"] == 0.0
    assert record["energy"] == pytest.approx(f_star)
    assert 0 <= record["time_to_optimum_seconds"] <= record["time_to_proof_seconds"]
    assert record["time_limit_seconds"] == 60


@needs_gurobi
def test__gurobi_qubo_solve__given_an_optimum_it_cannot_reach__reports_no_time_to_optimum() -> None:
    """An f_star below every feasible value (here the true optimum minus 1) is never reached, so the time
    to optimum stays None even though Gurobi proves its own optimum."""
    # Arrange
    G, VC, EB, c, edges, w = _random_graph_problem(1)
    f_star = _brute_force(c, edges, w, 3, "equality")
    Q, cQ = build_Q_matrix(G, VC, EB, 3, 2.0)

    # Act
    record = rb.gurobi_qubo_solve(Q, cQ, len(c), c, edges, w, 3, "equality", f_star - 1.0, time_limit=60)

    # Assert
    assert record["status"] == "optimal"
    assert record["time_to_optimum_seconds"] is None
    assert record["gap_percent"] > 0


@needs_gurobi
@pytest.mark.integration
def test__gurobi_qubo_solve__given_a_short_time_limit__reports_the_limit_and_the_gap_instead_of_failing() -> None:
    """Apulia's QUBO at s = 6, rho = 2 takes Gurobi more than 100 s to prove, so a 1 s limit stops it."""
    # Arrange
    optima = rb.gurobi_optima("Apulia")
    entry = optima["budgets"][f"{optima['s_star']}_equality"]

    # Act
    _, _, _, record = rb.run_qubo(("Apulia", entry["s"], "equality", "2", entry["f_star"], 1.0))

    # Assert
    assert record["status"] == "time_limit"
    assert record["time_limit_seconds"] == 1.0
    assert record["time_to_proof_seconds"] is None
    assert record["mip_gap"] > 0
    assert record["runtime_seconds"] >= 1.0
    assert record["bound"] <= record["energy"] + 1e-9
    if record["time_to_optimum_seconds"] is not None:
        assert record["time_to_optimum_seconds"] <= record["runtime_seconds"]


@needs_gurobi
@pytest.mark.integration
def test__main__given_gurobi_only__writes_both_times_for_every_budget_type_and_penalty_and_no_sampler_runs(tmp_path) -> None:
    # Act
    rb.main(["--networks", "Apulia", "--penalties", "2", "nb", "--time-limit", "2", "--gurobi-only",
             "--out", str(tmp_path)])

    # Assert
    data = json.loads((tmp_path / "gurobi.json").read_text())
    assert data["settings"]["qubo_time_limit_seconds"] == 2
    budgets = data["networks"]["Apulia"]["budgets"]
    assert len(budgets) == 4  # s* and floor(s*/2), each with both budget types
    for entry in budgets.values():
        assert entry["time_to_optimum_seconds"] <= entry["time_to_proof_seconds"]
        assert set(entry["qubo"]) == {"2", "nb"}
        for solve in entry["qubo"].values():
            assert solve["status"] in {"optimal", "time_limit"}
            assert (solve["time_to_proof_seconds"] is None) == (solve["status"] == "time_limit")
            assert solve["runtime_seconds"] <= 2 + 1.0
    assert not (tmp_path / "summary.csv").exists()


# Equal resources: every solver gets one thread and the same time limit per run.

def _tiny_bqm():
    return dimod.BinaryQuadraticModel({0: -1.0, 1: 0.5, 2: -0.2}, {(0, 1): 1.0, (1, 2): -0.7}, 0.0, "BINARY")


def test__sample__given_a_time_limit_too_short_for_every_read__stops_at_the_limit() -> None:
    """Tabu search spends 20 ms per read, so 60 reads need about 1.2 s and a 0.5 s limit stops it early."""
    pytest.importorskip("tabu")

    # Act
    result, seconds, settings = rb.sample("TabuSearch", _tiny_bqm(), 60, seed=1, time_limit=0.5)

    # Assert
    reads = int(np.sum(result.record.num_occurrences))
    assert rb.PILOT_READS <= reads < 60
    assert settings["stopped_by"] == "time_limit"
    assert settings["time_limit_seconds"] == 0.5
    assert seconds <= 0.5 * 1.3


def test__sample__given_a_generous_time_limit__makes_every_requested_read() -> None:
    # Act
    result, seconds, settings = rb.sample("SimulatedAnnealing", _tiny_bqm(), 50, seed=1, time_limit=60.0)

    # Assert
    assert int(np.sum(result.record.num_occurrences)) == 50
    assert settings["stopped_by"] == "reads"
    assert settings["num_reads_requested"] == 50
    assert 0 < seconds < 60


def test__main__given_reuse_gurobi_with_a_different_time_limit__refuses_to_run(tmp_path) -> None:
    """The samplers must get the same time limit as the stored Gurobi QUBO solves."""
    # Arrange
    (tmp_path / "gurobi.json").write_text(json.dumps({"settings": {"qubo_time_limit_seconds": 600.0}, "networks": {}}))

    # Act / Assert
    with pytest.raises(SystemExit, match="600"):
        rb.main(["--networks", "Apulia", "--reuse-gurobi", "--time-limit", "30", "--out", str(tmp_path)])


@pytest.mark.integration
def test__main__given_reuse_gurobi__runs_the_samplers_without_solving_again(tmp_path, monkeypatch) -> None:
    # Arrange
    stored = {"settings": {"qubo_time_limit_seconds": 5.0}, "networks": {"Apulia": APULIA_OPTIMA}}
    (tmp_path / "gurobi.json").write_text(json.dumps(stored))
    monkeypatch.setattr(rb, "gurobi_optima", lambda city: pytest.fail("Gurobi ran again"))

    # Act
    rb.main(["--networks", "Apulia", "--solvers", "SimulatedAnnealing", "--penalties", "2", "--num-reads", "20",
             "--reuse-gurobi", "--time-limit", "5", "--out", str(tmp_path)])

    # Assert
    settings = json.loads((tmp_path / "run_settings.json").read_text())
    assert settings["time_limit_seconds"] == 5.0 and settings["threads"] == 1
    run = json.loads((tmp_path / "Apulia_s3_equality_rho2_SimulatedAnnealing.json").read_text())
    assert run["settings"]["time_limit_seconds"] == 5.0
    assert json.loads((tmp_path / "gurobi.json").read_text()) == stored


def test__sample__given_no_read_cap__samples_in_chunks_until_the_limit_is_used() -> None:
    """Equal resources: with no cap a fast sampler keeps sampling, so it uses the whole limit."""
    # Arrange
    bqm = _tiny_bqm()

    # Act
    result, elapsed, settings = rb.sample("SimulatedAnnealing", bqm, None, seed=3, time_limit=1.0)

    # Assert
    assert 0.9 <= elapsed <= 1.05
    assert settings["stopped_by"] == "time_limit" and settings["sampler_calls"] > 1
    assert sum(result.record.num_occurrences) > rb.PILOT_READS


def test__sample__given_neither_a_cap_nor_a_limit__refuses() -> None:
    with pytest.raises(ValueError):
        rb.sample("TabuSearch", _tiny_bqm(), None, seed=0)


# Hardening: callback errors, solves without an incumbent, guards on stored files, seeds and threads.

@needs_gurobi
def test__gurobi_solve__given_a_callback_that_fails__stops_and_raises_the_callback_error(monkeypatch) -> None:
    """Gurobi ignores errors raised in a callback, so without the guard the solve would run on."""
    # Arrange
    def broken(*args, **kwargs):
        raise ValueError("broken incumbent")

    monkeypatch.setattr(rb, "incumbent_entry", broken)

    # Act / Assert
    with pytest.raises(RuntimeError, match="logging an incumbent failed") as caught:
        rb.gurobi_solve(C, EDGES, W, 1, "equality")
    assert isinstance(caught.value.__cause__, ValueError)


@needs_gurobi
def test__gurobi_qubo_solve__given_no_time_for_a_first_incumbent__records_an_unreached_run() -> None:
    # Arrange
    Q = np.array([[-1.0, 2.0, 0.0], [0.0, -1.0, 2.0], [0.0, 0.0, -1.0]])

    # Act
    record = rb.gurobi_qubo_solve(Q, np.array([0.0]), 3, C, EDGES, W, 1, "equality", 1.0, time_limit=0.0)

    # Assert
    assert record["status"] == "time_limit"
    assert record["f"] is None and record["energy"] is None and record["sensors"] == []
    assert record["feasible"] is False and record["gap_percent"] is None
    assert record["best_feasible_f"] is None and record["time_to_optimum_seconds"] is None


def test__best_feasible_f__given_an_infeasible_last_incumbent__returns_the_best_feasible_one() -> None:
    # Arrange
    incumbents = [{"f": 5.0, "feasible": True}, {"f": 4.0, "feasible": True}, {"f": 1.0, "feasible": False}]

    # Act / Assert
    assert rb.best_feasible_f(incumbents) == 4.0
    assert rb.best_feasible_f(incumbents[2:]) is None
    assert rb.gap_percent(4.0, 2.0) == pytest.approx(100.0)
    assert rb.gap_percent(2.0 + rb.OPT_TOL / 2, 2.0) == 0.0


def test__retry_clock_jumps__given_two_jumps__succeeds_on_the_third_attempt_and_raises_after_three() -> None:
    # Arrange
    calls = []

    def jumpy(fail_times):
        calls.append(1)
        if len(calls) <= fail_times:
            raise rb.ClockJumpError("jump")
        return "solved"

    # Act / Assert
    assert rb.retry_clock_jumps(jumpy, 2) == ("solved", 3)
    calls.clear()
    with pytest.raises(rb.ClockJumpError):
        rb.retry_clock_jumps(jumpy, rb.CLOCK_ATTEMPTS)
    assert len(calls) == rb.CLOCK_ATTEMPTS


def test__main__given_gurobi_only_and_a_stored_gurobi_json__refuses_to_overwrite_it(tmp_path, monkeypatch) -> None:
    # Arrange
    (tmp_path / "gurobi.json").write_text("{}")
    monkeypatch.setattr(rb, "gurobi_optima", lambda city: pytest.fail("Gurobi ran"))

    # Act / Assert
    with pytest.raises(SystemExit):
        rb.main(["--networks", "Apulia", "--gurobi-only", "--out", str(tmp_path)])
    assert (tmp_path / "gurobi.json").read_text() == "{}"


def test__main__given_reuse_gurobi_without_qubo_solves__refuses_to_run(tmp_path) -> None:
    # Arrange
    stored = {"settings": {"qubo_time_limit_seconds": None}, "networks": {"Apulia": APULIA_OPTIMA}}
    (tmp_path / "gurobi.json").write_text(json.dumps(stored))

    # Act / Assert
    with pytest.raises(SystemExit, match="no QUBO solves"):
        rb.main(["--networks", "Apulia", "--reuse-gurobi", "--out", str(tmp_path)])


@pytest.mark.parametrize(("field", "value", "message"), [
    ("pipes", 33, "nodes and 33 pipes"),
    ("sensors", ["J-1", "J-2", "J-4"], "now scores"),
])
def test__check_stored_optima__given_optima_that_no_longer_fit_the_network__raises(field, value, message) -> None:
    # Arrange
    record = json.loads(json.dumps(APULIA_OPTIMA))
    target = record if field == "pipes" else record["budgets"]["3_equality"]
    target[field] = value

    # Act / Assert
    with pytest.raises(SystemExit, match=message):
        rb.check_stored_optima("Apulia", record)
    rb.check_stored_optima("Apulia", APULIA_OPTIMA)


def test__sample__given_zero_reads__raises() -> None:
    with pytest.raises(ValueError, match="at least 1"):
        rb.sample("SimulatedAnnealing", _tiny_bqm(), 0, seed=1, time_limit=1.0)


def test__sample__given_a_seed_near_the_top__keeps_every_call_seed_below_2_to_the_31(monkeypatch) -> None:
    # Arrange
    seeds = []

    def fake_call(solver, bqm, num_reads, seed):
        seeds.append(seed)
        sampleset = dimod.SampleSet.from_samples([{0: 0, 1: 0, 2: 0}] * num_reads, "BINARY", [0.0] * num_reads)
        return sampleset, 0.001 * num_reads, {}

    monkeypatch.setattr(rb, "_sample_call", fake_call)

    # Act
    rb.sample("SimulatedAnnealing", _tiny_bqm(), 100, seed=2**31 - 1, time_limit=10.0)

    # Assert
    assert len(seeds) >= 2
    assert all(0 <= seed < 2**31 for seed in seeds)


def test__module__given_import__caps_blas_and_openmp_at_one_thread() -> None:
    """Spawned workers inherit these variables, so their NumPy uses one thread."""
    import os

    assert all(os.environ[name] == "1" for name in rb.ONE_THREAD)


def test__main__given_reuse_gurobi_with_optima_of_an_older_network__refuses_to_run(tmp_path, monkeypatch) -> None:
    # Arrange
    stale = json.loads(json.dumps(APULIA_OPTIMA))
    stale["pipes"] = 33
    stored = {"settings": {"qubo_time_limit_seconds": 600.0}, "networks": {"Apulia": stale}}
    (tmp_path / "gurobi.json").write_text(json.dumps(stored))
    monkeypatch.setattr(rb, "run_one", lambda task: pytest.fail("the samplers ran"))

    # Act / Assert
    with pytest.raises(SystemExit, match="33 pipes"):
        rb.main(["--networks", "Apulia", "--reuse-gurobi", "--out", str(tmp_path)])


@needs_gurobi
def test__gurobi_qubo_solve__given_an_infeasible_final_answer__reports_the_best_feasible_incumbent(monkeypatch) -> None:
    """The QUBO's minimum puts a sensor on every node, which breaks s = 1. A feasible incumbent with f = 3
    is added to the front of the log, so the best feasible f is 3 while the final answer has no gap."""
    # Arrange
    real = rb._optimize_logged

    def with_an_early_feasible_incumbent(*args):
        early = {"time_seconds": 0.0, "energy": 0.0, "f": 3.0, "sensors": 1, "feasible": True}
        return [early, *real(*args)]

    monkeypatch.setattr(rb, "_optimize_logged", with_an_early_feasible_incumbent)
    Q = -np.eye(3)

    # Act
    record = rb.gurobi_qubo_solve(Q, np.array([0.0]), 3, C, EDGES, W, 1, "equality", 2.0, time_limit=10.0)

    # Assert
    assert record["feasible"] is False and record["gap_percent"] is None
    assert record["best_feasible_f"] == 3.0
    assert record["best_feasible_gap_percent"] == pytest.approx(50.0)
