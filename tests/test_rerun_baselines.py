"""Tests for rerun_baselines.py, the script behind the annealing reruns of issue #13.

The metric tests use hand-built reads with known answers. The Gurobi tests compare Gurobi with brute-force
enumeration of the same objective and skip when gurobipy or its license is missing. The end-to-end test
runs the script on Apulia with a few reads per run.

Test names follow test__function__given_condition__expected_outcome.
"""

from __future__ import annotations

import csv
import itertools
import json
import math
from pathlib import Path

import dimod
import numpy as np
import pytest

import rerun_baselines as rb

APULIA_OPTIMA = {"n": 24, "pipes": 34, "s_star": 6, "budgets": {"3_equality": {
        "s": 3, "budget": "equality", "f_star": 2.7042927159612313, "sensors": ["J-3", "J-6", "J-8"]}}}

# A path 0 - 1 - 2 with node costs 1, 2, 3 and pipe weights 0.5 and 0.25.
C = np.array([1.0, 2.0, 3.0])
EDGES = np.array([[0, 1], [1, 2]])
W = np.array([0.5, 0.25])


def _gurobi_available() -> bool:
    try:
        import gurobipy as gp

        with gp.Env(params={"OutputFlag": 0}):
            return True
    except Exception:  # missing package or license
        return False


needs_gurobi = pytest.mark.skipif(not _gurobi_available(), reason="gurobipy with a license is not available")


@pytest.mark.parametrize(
    ("x", "expected"),
    [([0, 0, 0], 0.75), ([1, 0, 0], 1.25), ([0, 1, 0], 2.0), ([1, 1, 1], 6.0)],
)
def test__objective__given_a_placement_on_a_path__adds_sensor_costs_and_unmonitored_pipe_weights(x, expected) -> None:
    """Known oracle: f = sum of the costs of the sensors plus the weights of the pipes with no sensor at
    either end."""
    # Act
    f = rb.objective(np.array([x]), C, EDGES, W)

    # Assert
    assert f[0] == pytest.approx(expected)


def test__summarize_reads__given_an_equality_budget__counts_only_reads_with_exactly_s_sensors() -> None:
    """Known oracle: with s = 1, reads with 1, 1, 0 and 2 sensors give p_fea = 0.5; the optimum f* = 1.25
    is the read [1, 0, 0], read once in 4, and each read takes 0.5 s of the 2 s run."""
    # Arrange
    X = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 0], [1, 1, 0]])

    # Act
    summary = rb.summarize_reads(X, [1, 1, 1, 1], 3, 1, "equality", C, EDGES, W, f_star=1.25, run_time=2.0)

    # Assert
    assert summary["feasible_fraction"] == pytest.approx(0.5)
    assert summary["optimal_fraction"] == pytest.approx(0.25)
    assert summary["best_feasible_objective"] == pytest.approx(1.25)
    assert summary["gap_percent"] == 0.0
    assert summary["time_per_read_seconds"] == pytest.approx(0.5)
    assert summary["tts99_optimal_seconds"] == pytest.approx(0.5 * math.log(0.01) / math.log(0.75))
    assert summary["tts99_feasible_seconds"] == pytest.approx(0.5 * math.log(0.01) / math.log(0.5))
    assert summary["sensor_count_distribution"] == {0: 1, 1: 2, 2: 1}


def test__summarize_reads__given_an_inequality_budget__ignores_the_slack_bits_and_accepts_fewer_sensors() -> None:
    """Known oracle: the fourth column is a slack bit. With s = 1 and at most 1 sensor, the reads with 0
    and 1 sensors are feasible even when their slack bit is set; the read with 2 sensors is not."""
    # Arrange
    X = np.array([[1, 0, 0, 1], [0, 0, 0, 1], [1, 1, 0, 0]])

    # Act
    summary = rb.summarize_reads(X, [2, 1, 1], 3, 1, "inequality", C, EDGES, W, f_star=0.75, run_time=4.0)

    # Assert
    assert summary["num_reads"] == 4
    assert summary["feasible_fraction"] == pytest.approx(0.75)
    assert summary["optimal_fraction"] == pytest.approx(0.25)  # only [0, 0, 0] reaches f* = 0.75
    assert summary["best_feasible_objective"] == pytest.approx(0.75)


def test__summarize_reads__given_no_feasible_read__reports_no_objective_and_infinite_tts() -> None:
    # Act
    summary = rb.summarize_reads(np.array([[1, 1, 1]]), [5], 3, 1, "equality", C, EDGES, W, f_star=1.25, run_time=1.0)

    # Assert
    assert summary["feasible_fraction"] == 0.0
    assert summary["best_feasible_objective"] is None and summary["gap_percent"] is None
    assert math.isinf(summary["tts99_optimal_seconds"]) and math.isinf(summary["tts99_feasible_seconds"])


def test__summarize_reads__given_a_feasible_read_above_the_optimum__reports_its_gap_in_percent() -> None:
    # Act
    summary = rb.summarize_reads(np.array([[0, 1, 0]]), [1], 3, 1, "equality", C, EDGES, W, f_star=1.25, run_time=1.0)

    # Assert
    assert summary["gap_percent"] == pytest.approx(100 * (2.0 - 1.25) / 1.25)
    assert summary["optimal_fraction"] == 0.0


def test__penalty_value__given_each_label__returns_two_or_the_notebook_rule() -> None:
    # Act / Assert
    assert rb.penalty_value("2", C) == 2.0
    assert rb.penalty_value("nb", np.array([1.0, -2.0, 3.0])) == pytest.approx(7.0)
    with pytest.raises(ValueError, match="unknown penalty"):
        rb.penalty_value("3", C)


def test__reads_matrix__given_variables_out_of_order__returns_columns_in_label_order() -> None:
    # Arrange
    sampleset = dimod.SampleSet.from_samples(([[1, 0, 1], [0, 0, 1]], [2, 0, 1]), "BINARY", energy=[0.0, 1.0])

    # Act
    X, occurrences = rb.reads_matrix(sampleset, 3)

    # Assert
    assert X.tolist() == [[0, 1, 1], [0, 1, 0]]
    assert occurrences.tolist() == [1, 1]


def test__reads_matrix__given_missing_variables__raises_value_error() -> None:
    # Arrange
    sampleset = dimod.SampleSet.from_samples(([[1, 0]], [0, 1]), "BINARY", energy=[0.0])

    # Act / Assert
    with pytest.raises(ValueError, match="variables 0 to"):
        rb.reads_matrix(sampleset, 3)


@needs_gurobi
@pytest.mark.parametrize(("s", "budget"), [(None, "equality"), (1, "equality"), (2, "equality"), (1, "inequality")])
def test__gurobi_solve__given_a_path__matches_brute_force_enumeration(s, budget) -> None:
    """Pseudo-oracle: the minimum of f over every 0/1 vector that meets the budget."""
    # Arrange
    def allowed(x):
        return s is None or (sum(x) == s if budget == "equality" else sum(x) <= s)

    candidates = [x for x in itertools.product([0, 1], repeat=3) if allowed(x)]
    expected = rb.objective(np.array(candidates), C, EDGES, W).min()

    # Act
    record = rb.gurobi_solve(C, EDGES, W, s, budget)

    # Assert
    assert record["f"] == pytest.approx(expected)
    x = np.array([[int(i in record["sensors"]) for i in range(3)]])
    assert rb.objective(x, C, EDGES, W)[0] == pytest.approx(record["f"])


@needs_gurobi
@pytest.mark.integration
def test__main__given_apulia_and_a_few_reads__writes_a_run_per_budget_and_solver_and_the_gurobi_optima(tmp_path) -> None:
    """Metamorphic relations: at s* the budget does not bind, so the equality, inequality and unconstrained
    optima agree, and the binding budget floor(s*/2) cannot do better."""
    # Act
    rb.main(["--networks", "Apulia", "--solvers", "SimulatedAnnealing", "TabuSearch", "--penalties", "2",
             "--num-reads", "5", "--skip-qubo", "--out", str(tmp_path)])

    # Assert
    optima = json.loads((tmp_path / "gurobi.json").read_text())["networks"]["Apulia"]
    s_star = optima["s_star"]
    at = {key: entry["f_star"] for key, entry in optima["budgets"].items()}
    assert at[f"{s_star}_equality"] == pytest.approx(optima["f_unconstrained"])
    assert at[f"{s_star}_inequality"] == pytest.approx(optima["f_unconstrained"])
    assert at[f"{s_star // 2}_equality"] >= optima["f_unconstrained"] - 1e-9
    with open(tmp_path / "summary.csv") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 2 * 2 * 1 * 2  # budgets x budget types x penalties x solvers
    for row in rows:
        record = json.loads((tmp_path / f"{rb.run_name(row['city'], row['s'], row['budget'], row['penalty'], row['solver'])}.json").read_text())
        assert record["num_reads"] == 5
        assert 0.0 <= record["feasible_fraction"] <= 1.0
        if record["best_feasible_objective"] is not None:
            assert record["best_feasible_objective"] >= record["f_star"] - 1e-9


REPO_ROOT = Path(rb.__file__).resolve().parent


@pytest.mark.skipif(not (REPO_ROOT / "logs" / "reruns" / "summary.csv").is_file(), reason="no logs/reruns/summary.csv")
def test__notebook_cell_52__given_the_committed_reruns__builds_one_tts_per_network(monkeypatch) -> None:
    """Contract test: the notebook's TTS table (cell 52) reads logs/reruns as rerun_baselines.py writes it."""
    # Arrange
    notebook = json.loads((REPO_ROOT / "WDN_Sensor_Placement_Latest.ipynb").read_text(encoding="utf-8"))
    source = "".join(notebook["cells"][52]["source"])
    monkeypatch.chdir(REPO_ROOT)
    namespace: dict = {}

    # Act
    exec(compile(source, "cell 52", "exec"), namespace)

    # Assert
    assert namespace["networks"] == list(rb.NETWORKS)
    for name in ("gurobi_tts_MIP", "sim_ann_tts_best", "sim_ann_tts_feasible", "tabu_search_tts_best",
                 "tabu_search_tts_feasible", "sqa_tts_best", "sqa_tts_feasible"):
        values = namespace[name]
        assert len(values) == len(rb.NETWORKS) and all(isinstance(v, float) and v > 0 for v in values), name


def test__main__given_a_folder_with_run_files__refuses_without_force(tmp_path) -> None:
    """A partial rerun into the committed folder used to replace its summary with the partial one."""
    # Arrange
    (tmp_path / "Apulia_s6_equality_rho2_SimulatedAnnealing.json").write_text("{}")

    # Act / Assert
    with pytest.raises(SystemExit):
        rb.main(["--networks", "Apulia", "--out", str(tmp_path)])
    assert (tmp_path / "Apulia_s6_equality_rho2_SimulatedAnnealing.json").exists()


def test__main__given_force__removes_the_old_run_files_before_sampling(tmp_path, monkeypatch) -> None:
    # Arrange
    old = tmp_path / "Apulia_s6_equality_rho2_SimulatedAnnealing.json"
    old.write_text("{}")
    stored = {"settings": {"qubo_time_limit_seconds": 600.0}, "networks": {"Apulia": APULIA_OPTIMA}}
    (tmp_path / "gurobi.json").write_text(json.dumps(stored))

    def stop(task):
        raise RuntimeError("reached the samplers")

    monkeypatch.setattr(rb, "run_one", stop)

    # Act / Assert
    with pytest.raises(RuntimeError, match="reached the samplers"):
        rb.main(["--networks", "Apulia", "--solvers", "SimulatedAnnealing", "--penalties", "2", "--reuse-gurobi",
                 "--out", str(tmp_path), "--force"])
    assert not old.exists()
    assert (tmp_path / "gurobi.json").exists()


def test__gurobi_optima__given_a_solve_without_a_proof__raises_instead_of_storing_it(monkeypatch) -> None:
    """f* and s* score every other solver, so an unproved incumbent must not become one."""
    # Arrange
    def unproved(*args, **kwargs):
        return {"f": 1.0, "sensors": [0], "status": "time_limit", "time_to_proof_seconds": None,
                "time_to_optimum_seconds": 0.1, "incumbents": []}

    monkeypatch.setattr(rb, "gurobi_solve", unproved)

    # Act / Assert
    with pytest.raises(RuntimeError, match="did not prove"):
        rb.gurobi_optima("Apulia")


def test__refresh_tts__given_a_stale_run_file__recomputes_tts_with_the_one_read_floor(tmp_path) -> None:
    """Known oracle: p_opt = 0.999 and p_fea = 0.5 at 0.02 s per read give 0.02 s and 0.02 log(0.01)/log(0.5) s."""
    # Arrange
    record = {"city": "Apulia", "s": 3, "budget": "equality", "penalty": "2", "rho": 2.0, "solver": "TabuSearch",
              "num_reads": 1000, "run_time_seconds": 20.0, "feasible_fraction": 0.5, "optimal_fraction": 0.999,
              "f_star": 1.0, "best_feasible_objective": 1.0, "gap_percent": 0.0, "time_per_read_seconds": 0.02,
              "tts99_optimal_seconds": 0.0133, "tts99_feasible_seconds": -1.0, "seed": 7}
    (tmp_path / "Apulia_s3_equality_rho2_TabuSearch.json").write_text(json.dumps(record))
    (tmp_path / "gurobi.json").write_text("{}")

    # Act
    rb.refresh_tts(tmp_path)

    # Assert
    saved = json.loads((tmp_path / "Apulia_s3_equality_rho2_TabuSearch.json").read_text())
    rows = list(csv.DictReader((tmp_path / "summary.csv").open()))
    assert saved["tts99_optimal_seconds"] == pytest.approx(0.02)
    assert saved["tts99_feasible_seconds"] == pytest.approx(0.02 * math.log(0.01) / math.log(0.5))
    assert float(rows[0]["tts99_optimal_seconds"]) == pytest.approx(0.02)
    assert saved["seed"] == 7
