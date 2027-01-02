"""Check the committed reruns in logs/reruns against the networks and the Gurobi optima.

Every sampler run must exist once, use the whole common time limit, and hold numbers that recompute from
its stored sensors, its read counts and the Gurobi optimum of the same budget.
"""

from __future__ import annotations

import csv
import functools
import json
import math
from pathlib import Path

import numpy as np
import pytest

import rerun_baselines as rb

RERUNS = Path(__file__).resolve().parents[1] / "logs" / "reruns"
RUN_FILES = sorted(path for path in RERUNS.glob("*.json") if path.name not in {"gurobi.json", "run_settings.json"})

pytestmark = pytest.mark.skipif(not RUN_FILES, reason="no committed reruns")


@functools.lru_cache(maxsize=None)
def _network(city: str):
    _, nodes, c, edge_index, w, _, _ = rb.load_network(city)
    return {node: k for k, node in enumerate(nodes)}, c, edge_index, w


def _load(name: str) -> dict:
    return json.loads((RERUNS / name).read_text(encoding="utf-8"))


def test__committed_reruns__given_the_settings__cover_every_run_once_with_one_time_limit_on_one_thread():
    # Arrange
    settings = _load("run_settings.json")
    gurobi = _load("gurobi.json")
    expected = {rb.run_name(city, data["budgets"][key]["s"], data["budgets"][key]["budget"], penalty, solver)
                for city, data in gurobi["networks"].items() for key in data["budgets"]
                for penalty in rb.PENALTIES for solver in rb.SOLVERS}

    # Act
    found = [path.stem for path in RUN_FILES]

    # Assert
    assert settings["threads"] == 1 and settings["num_reads"] is None
    assert settings["time_limit_seconds"] == gurobi["settings"]["qubo_time_limit_seconds"]
    assert sorted(found) == sorted(expected)
    assert len(found) == 108


@pytest.mark.parametrize("path", RUN_FILES, ids=[path.stem for path in RUN_FILES])
def test__committed_reruns__given_each_run__recompute_from_their_sensors_and_read_counts(path):
    # Arrange
    run = json.loads(path.read_text(encoding="utf-8"))
    limit = _load("run_settings.json")["time_limit_seconds"]
    optimum = _load("gurobi.json")["networks"][run["city"]]["budgets"][f"{run['s']}_{run['budget']}"]
    index, c, edge_index, w = _network(run["city"])
    x = np.zeros((1, len(c)))
    x[0, [index[node] for node in run["best_feasible_sensors"]]] = 1

    # Act
    best = float(rb.objective(x, c, edge_index, w)[0])
    counts = {int(k): m for k, m in run["sensor_count_distribution"].items()}
    fits = {k: m for k, m in counts.items() if (k == run["s"] if run["budget"] == rb.EQUALITY else k <= run["s"])}

    # Assert
    assert path.stem == rb.run_name(run["city"], run["s"], run["budget"], run["penalty"], run["solver"])
    assert run["f_star"] == optimum["f_star"]
    assert run["rho"] == pytest.approx(rb.penalty_value(run["penalty"], c), rel=1e-12)
    assert run["settings"]["time_limit_seconds"] == limit and run["settings"]["stopped_by"] == "time_limit"
    assert 0.99 * limit <= run["run_time_seconds"] <= 1.01 * limit
    assert sum(counts.values()) == run["num_reads"]
    assert run["feasible_fraction"] == pytest.approx(sum(fits.values()) / run["num_reads"], abs=1e-12)
    assert len(run["best_feasible_sensors"]) in fits
    assert best == pytest.approx(run["best_feasible_objective"], abs=1e-9)
    assert best >= run["f_star"] - rb.OPT_TOL
    assert run["optimal_fraction"] <= run["feasible_fraction"]
    if run["optimal_fraction"] > 0:
        assert run["gap_percent"] == 0.0
    else:
        assert run["gap_percent"] == pytest.approx(100 * (best - run["f_star"]) / run["f_star"], rel=1e-9)
    single = run["run_time_seconds"] / run["num_reads"]
    assert run["time_per_read_seconds"] == pytest.approx(single, rel=1e-12)
    expected_tts = rb.tts_99(single, run["optimal_fraction"])
    assert run["tts99_optimal_seconds"] == pytest.approx(expected_tts, rel=1e-12) or (
        math.isinf(expected_tts) and math.isinf(run["tts99_optimal_seconds"]))


def test__committed_reruns__given_the_summary__has_one_matching_row_per_run():
    # Arrange
    with open(RERUNS / "summary.csv", newline="") as handle:
        rows = {rb.run_name(row["city"], int(row["s"]), row["budget"], row["penalty"], row["solver"]): row
                for row in csv.DictReader(handle)}

    # Act
    runs = {path.stem: json.loads(path.read_text(encoding="utf-8")) for path in RUN_FILES}

    # Assert
    assert set(rows) == set(runs)
    for name, run in runs.items():
        assert int(rows[name]["num_reads"]) == run["num_reads"]
        assert float(rows[name]["gap_percent"]) == pytest.approx(run["gap_percent"], abs=1e-12)
        assert float(rows[name]["run_time_seconds"]) == pytest.approx(run["run_time_seconds"], rel=1e-12)


def _qubo_solves():
    gurobi = _load("gurobi.json")["networks"]
    return [(city, key, penalty, solve) for city, record in gurobi.items()
            for key, entry in record["budgets"].items() for penalty, solve in entry.get("qubo", {}).items()]


@pytest.mark.parametrize("city,key,penalty,solve", _qubo_solves(), ids=lambda value: str(value)[:20])
def test__committed_gurobi__given_each_qubo_solve__has_times_and_gaps_that_recompute_from_its_incumbents(
    city, key, penalty, solve
):
    # Arrange
    f_star = _load("gurobi.json")["networks"][city]["budgets"][key]["f_star"]
    incumbents = solve["incumbents"]
    times = [entry["time_seconds"] for entry in incumbents]

    # Act
    best = rb.best_feasible_f(incumbents)

    # Assert
    assert times == sorted(times) and times[-1] <= solve["runtime_seconds"]
    assert solve["best_feasible_f"] == best
    assert solve["best_feasible_gap_percent"] == rb.gap_percent(best, f_star)
    assert solve["gap_percent"] == rb.gap_percent(solve["f"] if solve["feasible"] else None, f_star)
    assert solve["time_to_optimum_seconds"] == rb.time_to_optimum(incumbents, f_star)
