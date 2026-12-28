"""Tests for rho_sweep.py, the penalty sweep of issue #35.

The threshold tests compare with the functions of the penalty note's verification script on random inputs.
The PAR and summary tests use hand-built values. The run tests sample Apulia's QUBO with a few reads and check
the relations that must hold between the fractions, the gap and the times.

Test names follow test__function__given_condition__expected_outcome.
"""

from __future__ import annotations

import csv
import importlib.util
import itertools
import math
from pathlib import Path

import numpy as np
import pytest

import rerun_baselines as rb
import rho_sweep as rs

REPO_ROOT = Path(rs.__file__).resolve().parent


def _verify_module():
    path = REPO_ROOT / "docs" / "penalty_parameter" / "verify_penalty_thresholds.py"
    spec = importlib.util.spec_from_file_location("verify_penalty_thresholds", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _gurobi_available() -> bool:
    try:
        import gurobipy as gp

        with gp.Env(params={"OutputFlag": 0}):
            return True
    except Exception:  # missing package or license
        return False


needs_gurobi = pytest.mark.skipif(not _gurobi_available(), reason="gurobipy with a license is not available")


@pytest.mark.parametrize("seed", range(20))
def test__threshold__given_random_costs__matches_corollaries_6_and_10_of_the_verification_script(seed) -> None:
    """Cross-implementation oracle: rho_bar_eq_budget and rho_bar_le_budget of verify_penalty_thresholds.py."""
    # Arrange
    verify = _verify_module()
    rng = np.random.default_rng(seed)
    n = int(rng.integers(2, 12))
    c, W = rng.uniform(0, 1.5, n), rng.uniform(0, 1.9, n)

    # Act / Assert
    for s in range(n + 1):
        assert rs.threshold(c, W, s, "equality") == pytest.approx(verify.rho_bar_eq_budget(c, W, s))
        assert rs.threshold(c, W, s, "inequality") == pytest.approx(verify.rho_bar_le_budget(c, W, s))


def test__incident_weight__given_a_path__sums_the_pipe_weights_at_each_junction() -> None:
    # Act / Assert
    assert rs.incident_weight(np.array([[0, 1], [1, 2]]), np.array([0.5, 0.25]), 3).tolist() == [0.5, 0.75, 0.25]


@pytest.mark.parametrize(("tts", "expected"), [(3.0, (3.0, True)), (math.inf, (300.0, False)), (None, (300.0, False))])
def test__par__given_reached_and_unreached_targets__keeps_tts_or_charges_ten_times_the_limit(tts, expected) -> None:
    # Act / Assert
    assert rs.par(tts, 30.0) == expected


def test__rho_value__given_grid_labels__returns_numbers_and_the_notebook_rule() -> None:
    # Arrange
    c = np.array([0.5, -0.25, 1.0])

    # Act / Assert
    assert rs.rho_value("1.5", c) == 1.5
    assert rs.rho_value("0.0", c) == 0.0
    assert rs.rho_value("nb", c) == pytest.approx(2.75)


def test__grid__given_the_default__brackets_every_network_threshold_and_includes_rho_two() -> None:
    """The thresholds of the five networks lie between 0.026 and 1.130 (penalty note)."""
    # Act / Assert
    assert rs.GRID[0] == 0.0 and max(rs.GRID) >= 20
    assert 2.0 in rs.GRID
    assert any(value < 0.026 for value in rs.GRID) and any(value > 1.130 for value in rs.GRID)
    assert list(rs.GRID) == sorted(rs.GRID)


def test__tasks_for__given_optima__makes_one_task_per_budget_rho_and_solver_largest_network_first(tmp_path) -> None:
    # Arrange
    optima = {"A": {"n": 5, "budgets": {"2_equality": {"s": 2, "budget": "equality", "f_star": 1.0}}},
              "B": {"n": 9, "budgets": {"3_equality": {"s": 3, "budget": "equality", "f_star": 2.0},
                                        "3_inequality": {"s": 3, "budget": "inequality", "f_star": 2.0}}}}

    # Act
    tasks = rs.tasks_for(optima, ["A", "B"], ["0.0", "2.0"], ["TabuSearch", "Gurobi"], 100, 30.0, tmp_path)

    # Assert
    assert len(tasks) == 3 * 2 * 2
    assert [task[0] for task in tasks[:8]] == ["B"] * 8
    assert {task[7] for task in tasks} == {30.0}  # one time limit for every solver


def test__write_summary__given_an_unreached_target__writes_inf_and_the_par_time(tmp_path) -> None:
    # Arrange
    record = {column: 0 for column in rs.COLUMNS}
    record.update({"city": "Apulia", "s": 3, "budget": "equality", "rho": 0.0, "solver": "TabuSearch",
                   "tts99_optimal_seconds": math.inf, "tts99_optimal_par_seconds": 300.0})

    # Act
    rs.write_summary([record], tmp_path / "summary.csv")

    # Assert
    with open(tmp_path / "summary.csv") as handle:
        row = next(csv.DictReader(handle))
    assert row["tts99_optimal_seconds"] == "inf"
    assert float(row["tts99_optimal_par_seconds"]) == 300.0


def _apulia_binding():
    optima = rb.gurobi_optima("Apulia")
    return optima["budgets"][f"{optima['s_star'] // 2}_equality"]


@needs_gurobi
@pytest.mark.integration
@pytest.mark.parametrize("label", ["0.0", "2.0"])
def test__run_task__given_apulia_at_the_binding_budget__keeps_the_fractions_ordered_and_the_par_rule(tmp_path, label) -> None:
    """Invariants: optimal <= within 1% <= feasible, the gap is None exactly when no read is feasible, and an
    unreached target costs ten times the time limit. At rho = 2 (exact) some read is feasible."""
    # Arrange
    entry = _apulia_binding()
    task = ("Apulia", entry["s"], "equality", label, "SimulatedAnnealing", entry["f_star"], 20, 5.0, str(tmp_path))

    # Act
    record = rs.run_task(task)

    # Assert
    assert record["optimal_fraction"] <= record["within_fraction"] <= record["feasible_fraction"]
    assert (record["gap_percent"] is None) == (record["feasible_fraction"] == 0)
    assert record["run_time_seconds"] <= 5.0 * 1.3
    for target in ("optimal", "within"):
        if not record[f"{target}_reached"]:
            assert record[f"tts99_{target}_par_seconds"] == 50.0
    assert record["sufficient_bound"] > 0 and "threshold" not in record
    if label == "2.0":
        assert record["feasible_fraction"] > 0
    assert (tmp_path / f"{record['run']}.json").exists()


@needs_gurobi
@pytest.mark.integration
def test__run_task__given_gurobi_above_the_threshold__reaches_the_optimum_within_the_limit(tmp_path) -> None:
    """rho = 2 is exact, and Gurobi holds Apulia's optimum within milliseconds, so it reaches both targets."""
    # Arrange
    entry = _apulia_binding()
    task = ("Apulia", entry["s"], "equality", "2.0", "Gurobi", entry["f_star"], 1, 5.0, str(tmp_path))

    # Act
    record = rs.run_task(task)

    # Assert
    assert record["optimal_reached"] and record["within_reached"]
    assert record["tts99_optimal_seconds"] <= record["run_time_seconds"] <= 5.0 * 1.3
    assert record["gap_percent"] == 0.0


def _fake_record(city, s, budget, rho, solver, reached):
    return {"run": rs.run_name(city, s, budget, str(rho), solver), "city": city, "s": s, "budget": budget,
            "rho": rho, "solver": solver, "critical_rho": 0.5, "time_limit_seconds": 30.0,
            "feasible_fraction": 1.0 if rho >= 0.5 else 0.0, "gap_percent": 0.0 if rho >= 0.5 else None,
            "tts99_optimal_par_seconds": 0.1 if reached else 300.0, "tts99_within_par_seconds": 0.05}


def test_series__missing_gap__skips_the_rho_without_a_feasible_read() -> None:
    import rho_sweep_figures as fig

    records = [_fake_record("Apulia", 3, "equality", rho, "TabuSearch", True) for rho in (0.0, 0.3, 1.0, 2.0)]

    xs, ys = fig.series(records, "Apulia", 3, "equality", "TabuSearch", "gap_percent")

    assert xs == [1.0, 2.0]
    assert ys == [0.0, 0.0]


def test_make_figures__two_networks__writes_every_budget_type_and_count(tmp_path: Path) -> None:
    import json

    import rho_sweep_figures as fig

    for city, counts in (("Apulia", (3, 6)), ("Fossolo", (1,))):
        for s in counts:
            for budget in ("equality", "inequality"):
                for rho in (0.0, 0.5, 2.0, 20.0):
                    for solver in rs.SOLVERS:
                        record = _fake_record(city, s, budget, rho, solver, rho >= 2.0)
                        (tmp_path / f"{record['run']}.json").write_text(json.dumps(record))
    (tmp_path / "run_settings.json").write_text(json.dumps({"threads": 1}))

    written = fig.make_figures(tmp_path)

    names = sorted(path.name for path in written)
    assert len(names) == 2 * 2 * 2 * 2
    assert "rho_tts_inequality_binding.pdf" in names
    assert all(path.stat().st_size > 1000 for path in written)


@pytest.mark.parametrize(("counts", "which", "expected"),
                         [([3, 6], "binding", 3), ([3, 6], "unbudgeted", 6), ([1], "binding", None), ([1], "unbudgeted", 1)])
def test__panel_count__given_a_network_without_a_binding_count__leaves_it_out_of_the_binding_panels(
        counts, which, expected) -> None:
    """Known oracle: Fossolo has only its unbudgeted count 1, so it has no binding panel."""
    import rho_sweep_figures as fig

    assert fig.panel_count(counts, which) == expected


def _brute_critical(c, edges, w, s, budget, grid):
    """Smallest grid rho at which every minimizer of the penalized objective meets the budget, by enumeration.

    The inequality QUBO's slack bits can always make d = 0 when sum x <= s, so its minimum over them is f(x) for
    sum x <= s and f(x) + rho (k - s)^2 for sum x = k > s (proof of Proposition 15)."""
    n = len(c)
    xs = np.array(list(itertools.product((0, 1), repeat=n)), dtype=float)
    f = rb.objective(xs, c, edges, w)
    k = xs.sum(axis=1)
    for rho in grid:
        if budget == rb.EQUALITY:
            g = f + rho * (k - s) ** 2
            ok = k == s
        else:
            g = np.where(k <= s, f, f + rho * (k - s) ** 2)
            ok = k <= s
        if rho > 0 and np.all(ok[np.isclose(g, g.min(), rtol=0, atol=1e-12)]):
            return rho
    return None


@needs_gurobi
@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("budget", [rb.EQUALITY, rb.INEQUALITY])
def test__critical_rho__given_random_small_networks__matches_brute_force_on_a_fine_grid(seed, budget) -> None:
    """Pseudo-oracle: enumerate all 2^7 placements and scan rho upward; the first exact rho on the grid must be
    the first grid point strictly above rho* from the Gurobi coverage curve."""
    # Arrange
    rng = np.random.default_rng(seed)
    n = 7
    edges = np.array([(i, j) for i in range(n) for j in range(i + 1, n) if rng.random() < 0.45] or [(0, 1)])
    w = rng.uniform(0.05, 0.6, len(edges))
    c = rng.uniform(0.0, 0.5, n)
    grid = np.round(np.arange(1, 4001) * 0.0005, 6)

    # Act
    m, M = rs.coverage_curves(c, edges, w)

    # Assert
    for s in range(1, n):
        crit = rs.critical_rho(m, M, s, budget)
        expected = grid[grid > crit + 1e-9][0]
        assert _brute_critical(c, edges, w, s, budget, grid) == pytest.approx(expected)


def test__best_feasible__given_a_feasible_early_incumbent__keeps_it_when_the_final_answer_breaks_the_budget() -> None:
    """Known oracle: the empty placement (f = 3.4) is feasible, the final answer (f = 2.48) is not."""
    incumbents = [{"time_seconds": 0.0, "f": 3.4, "feasible": True}, {"time_seconds": 0.1, "f": 2.48, "feasible": False}]

    best = rs.best_feasible(incumbents, None)

    assert best == 3.4
    assert rs.gap_percent(best, 2.7) == pytest.approx(100 * 0.7 / 2.7)


@pytest.mark.parametrize(("budget", "expected"), [(rb.EQUALITY, 1.5), (rb.INEQUALITY, 0.5)])
def test__critical_rho__given_a_curve_where_exact_and_at_most_differ__uses_each_budgets_curve(budget, expected) -> None:
    """Known oracle: m = (1, 2, 0.5) and M = (1, 1, 0.5) at s = 1. Equality: max((2 - 1)/1, (2 - 0.5)/1) = 1.5.
    Inequality: (M_1 - M_2)/1 = 0.5, not (m_1 - m_2)/1 = 1.5."""
    m = np.array([1.0, 2.0, 0.5])

    assert rs.critical_rho(m, np.minimum.accumulate(m), 1, budget) == pytest.approx(expected)


def test__main__given_a_folder_with_run_files__refuses_without_force(tmp_path) -> None:
    """A partial run would otherwise mix its settings with the committed sweep."""
    # Arrange
    run = tmp_path / "Apulia_s3_equality_rho0.2_SimulatedAnnealing.json"
    run.write_text("{}")

    # Act / Assert
    with pytest.raises(SystemExit):
        rs.main(["--networks", "Apulia", "--out", str(tmp_path)])
    assert run.exists()

