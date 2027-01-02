"""Check the committed rho sweep in logs/rho_sweep against the networks, the penalty note and the Gurobi optima.

Every run must exist once, use the common time limit on one thread, and hold a rho, threshold, TTS99 and PAR
time that recompute from its stored fields.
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
import rho_sweep as rs

ROOT = Path(__file__).resolve().parents[1]
SWEEP = ROOT / "logs" / "rho_sweep"
RUN_FILES = sorted(path for path in SWEEP.glob("*.json") if path.name not in ("run_settings.json", "critical_rho.json"))

pytestmark = pytest.mark.skipif(not RUN_FILES, reason="no committed rho sweep")


@functools.lru_cache(maxsize=None)
def _network(city: str):
    _, _, c, edge_index, w, _, _ = rb.load_network(city)
    return c, rs.incident_weight(edge_index, w, len(c))


@functools.lru_cache(maxsize=None)
def _json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _same(value: float, expected: float) -> bool:
    return (math.isinf(value) and math.isinf(expected)) or value == pytest.approx(expected, rel=1e-12)


def test__committed_rho_sweep__given_the_settings__cover_every_run_once_on_one_thread():
    # Arrange
    settings = _json(SWEEP / "run_settings.json")
    optima = _json(ROOT / "logs" / "reruns" / "gurobi.json")["networks"]
    expected = {rs.run_name(city, budget["s"], budget["budget"], label, solver)
                for city, data in optima.items() for budget in data["budgets"].values()
                for label in settings["grid"] for solver in rs.SOLVERS}

    # Act
    found = [path.stem for path in RUN_FILES]

    # Assert
    assert settings["threads"] == 1 and settings["num_reads"] is None
    assert settings["grid"] == [str(value) for value in rs.GRID] + ["nb"]
    assert sorted(found) == sorted(expected)
    assert len(found) == 1440


CRITICAL = SWEEP / rs.CRITICAL_FILE


def test__committed_rho_sweep__given_the_critical_file__keeps_rho_star_at_or_below_the_bound_and_zero_at_s_star():
    """Proposition 15 never exceeds Corollaries 6 and 10, and Proposition 16 gives rho* = 0 at the unbudgeted count."""
    critical = _json(CRITICAL)
    optima = _json(ROOT / "logs" / "reruns" / "gurobi.json")["networks"]
    for city, record in critical.items():
        c, W = _network(city)
        m = np.array(record["m"])
        for key, entry in record["budgets"].items():
            bound = rs.threshold(c, W, entry["s"], entry["budget"])
            assert entry["critical_rho"] <= bound + 1e-12
            assert entry["critical_rho"] == pytest.approx(
                rs.critical_rho(m, np.minimum.accumulate(m), entry["s"], entry["budget"]), abs=0)
            if entry["s"] == optima[city]["s_star"]:
                assert entry["critical_rho"] == 0.0


@pytest.mark.parametrize("path", RUN_FILES, ids=[path.stem for path in RUN_FILES])
def test__committed_rho_sweep__given_each_run__recomputes_rho_threshold_tts_and_par(path):
    # Arrange
    run = _json(path)
    limit = _json(SWEEP / "run_settings.json")["time_limit_seconds"]
    optimum = _json(ROOT / "logs" / "reruns" / "gurobi.json")["networks"][run["city"]]["budgets"]
    c, W = _network(run["city"])

    # Act
    threshold = rs.threshold(c, W, run["s"], run["budget"])
    critical = _json(CRITICAL)[run["city"]]["budgets"][f"{run['s']}_{run['budget']}"]["critical_rho"]

    # Assert
    assert path.stem == rs.run_name(run["city"], run["s"], run["budget"], run["rho_label"], run["solver"])
    assert run["f_star"] == optimum[f"{run['s']}_{run['budget']}"]["f_star"]
    assert run["rho"] == pytest.approx(rs.rho_value(run["rho_label"], c), rel=1e-12)
    assert run["sufficient_bound"] == pytest.approx(threshold, rel=1e-12, abs=1e-15)
    assert "threshold" not in run and "rho_over_threshold" not in run
    assert run["critical_rho"] == critical
    assert _same(run["rho_over_critical"], run["rho"] / critical) if critical > 0 else run["rho_over_critical"] is None
    assert run["time_limit_seconds"] == limit
    if run["solver"] == "Gurobi":
        # Gurobi's fractions say whether it ever held such an answer, its feasible fraction whether its final
        # answer fits, so only the first two are ordered with the feasible incumbents.
        assert run["optimal_fraction"] <= run["within_fraction"] <= float(run["any_feasible_incumbent"])
    else:
        assert run["optimal_fraction"] <= run["within_fraction"] <= run["feasible_fraction"]
    if run["best_feasible_objective"] is not None:
        assert run["best_feasible_objective"] >= run["f_star"] - rb.OPT_TOL
    if run["optimal_fraction"] > 0:
        assert run["gap_percent"] == 0.0
    for target in ("optimal", "within"):
        expected_par, reached = rs.par(run[f"tts99_{target}_seconds"], limit)
        assert run[f"{target}_reached"] is reached
        assert _same(run[f"tts99_{target}_par_seconds"], expected_par)
        # The figures move only a zero time, so a positive one is drawn as it is stored here.
        assert run[f"tts99_{target}_par_seconds"] > 0
    if run["solver"] == "Gurobi":
        assert run["settings"]["threads"] == 1 and run["num_reads"] == 1
        assert run["run_time_seconds"] <= limit * 1.02
        found = rb.time_to_optimum(run["incumbents"], run["f_star"])
        assert _same(run["tts99_optimal_seconds"], math.inf if found is None else found)
        early = [entry["f"] for entry in run["incumbents"] if entry["feasible"]]
        assert run["any_feasible_incumbent"] is bool(early)
        if early:
            assert run["best_feasible_objective"] == min(early)
        assert run["feasible_fraction"] == float(bool(run["incumbents"]) and run["incumbents"][-1]["feasible"])
        if run["gurobi"]["status"] == "optimal" and run["rho_over_critical"] is not None \
                and run["rho_over_critical"] < 1 - 1e-9:
            # Below rho*, every QUBO minimizer breaks the budget, so a proved minimum cannot fit.
            assert run["feasible_fraction"] == 0.0
        return
    single = run["run_time_seconds"] / run["num_reads"]
    counts = {int(k): m for k, m in run["sensor_count_distribution"].items()}
    fits = sum(m for k, m in counts.items() if (k == run["s"] if run["budget"] == rb.EQUALITY else k <= run["s"]))
    assert run["settings"]["time_limit_seconds"] == limit and run["settings"]["stopped_by"] == "time_limit"
    assert limit - 2 * single <= run["run_time_seconds"] <= 1.12 * limit
    assert sum(counts.values()) == run["num_reads"]
    assert run["feasible_fraction"] == pytest.approx(fits / run["num_reads"], abs=1e-12)
    assert run["time_per_read_seconds"] == pytest.approx(single, rel=1e-12)
    assert _same(run["tts99_optimal_seconds"], rb.tts_99(single, run["optimal_fraction"]))
    assert _same(run["tts99_within_seconds"], rb.tts_99(single, run["within_fraction"]))
    for target in ("optimal", "feasible", "within"):
        assert run[f"tts99_{target}_seconds"] >= run["time_per_read_seconds"]


def test__committed_rho_sweep__given_the_summary__has_one_matching_row_per_run():
    # Arrange
    with open(SWEEP / "summary.csv", newline="") as handle:
        rows = {rs.run_name(row["city"], int(row["s"]), row["budget"], row["rho_label"], row["solver"]): row
                for row in csv.DictReader(handle)}

    # Act
    runs = {path.stem: _json(path) for path in RUN_FILES}

    # Assert
    assert set(rows) == set(runs)
    for name, run in runs.items():
        assert int(rows[name]["num_reads"]) == run["num_reads"]
        assert float(rows[name]["run_time_seconds"]) == pytest.approx(run["run_time_seconds"], rel=1e-12)
        assert _same(float(rows[name]["tts99_optimal_par_seconds"]), run["tts99_optimal_par_seconds"])
