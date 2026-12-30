"""Tests for the classical baselines on the hard QKP instances."""

from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from qkp.classical_baselines import (
    INSTANCE_DIR,
    INSTANCE_PATTERN,
    PILOT_READS,
    RESULTS_FILE,
    SAMPLER_SETTINGS,
    UNBALANCED_STRENGTHS,
    fits,
    gurobi_run,
    gurobi_seconds_to_reach,
    sample_qubo,
    swap_search,
)
from qkp.multigroup_qkp_generation import multigroup_qkp_instance
from qkp.qkp_generation import qkp_objective
from qkp.quantum_hardware_fit import qubo, qubo_energy

SMALL = multigroup_qkp_instance(
    12, 1000, groups=3, pair_strength=0.5, density=100, seed=5, small_max=50
)


@pytest.fixture(autouse=True)
def _short_tabu(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(SAMPLER_SETTINGS, "tabu", {"timeout": 200})


def _brute_force(raw: dict[str, Any]) -> float:
    items = range(len(raw["values"]))
    return max(
        qkp_objective(raw, chosen)
        for size in range(len(raw["values"]) + 1)
        for chosen in itertools.combinations(items, size)
        if fits(raw, list(chosen))
    )


def test_fits__weights_against_capacity__counts_the_capacity_as_allowed() -> None:
    raw = {"weights": [3, 4, 5], "capacity": 7}

    assert fits(raw, [0, 1])
    assert not fits(raw, [1, 2])
    assert fits(raw, [])


def test_swap_search__small_instance__reaches_brute_force_optimum() -> None:
    chosen, objective, seconds = swap_search(SMALL, time_limit=1.0, seed=0)

    assert fits(SMALL, chosen)
    assert qkp_objective(SMALL, chosen) == objective
    assert objective == _brute_force(SMALL)
    assert 0 <= seconds <= 1.0


@pytest.mark.parametrize("sampler", ["simulated_annealing", "tabu"])
def test_sample_qubo__small_slack_qubo__answers_fit_and_are_scored_correctly(
    sampler: str,
) -> None:
    pytest.importorskip("dwave.samplers")

    result = sample_qubo(SMALL, "slack", sampler, seed=0, time_limit=1.0)

    assert fits(SMALL, result["chosen"])
    assert qkp_objective(SMALL, result["chosen"]) == result["objective"]
    assert result["objective"] <= _brute_force(SMALL)
    assert 0 < result["feasible_samples"] <= result["samples"]


def test_sample_qubo__simulated_annealing_on_small_slack_qubo__finds_optimum() -> None:
    pytest.importorskip("dwave.samplers")

    # About 0.6% of the reads hit the optimum, so 15 s gives over 1,600 reads even on a busy CPU and a
    # miss probability below 1e-4.
    result = sample_qubo(SMALL, "slack", "simulated_annealing", seed=0, time_limit=15.0)

    assert result["objective"] == _brute_force(SMALL)


def test_sample_qubo__small_unbalanced_qubo__lowest_energy_matches_hardware_fit_qubo() -> None:
    pytest.importorskip("dwave.samplers")
    linear, quadratic, constant, num_vars = qubo(SMALL, "unbalanced", UNBALANCED_STRENGTHS)
    energies = {
        x: qubo_energy(linear, quadratic, constant, list(x))
        for x in itertools.product((0, 1), repeat=num_vars)
    }
    lowest = min(energies, key=energies.get)

    result = sample_qubo(SMALL, "unbalanced", "simulated_annealing", seed=0, time_limit=1.0)

    assert result["lowest_energy"] == pytest.approx(energies[lowest])
    picked = [i for i, bit in enumerate(lowest) if bit]
    assert result["lowest_energy_feasible"] == fits(SMALL, picked)


@pytest.mark.parametrize("sampler", ["simulated_annealing", "tabu"])
def test_sample_qubo__time_limit__fills_the_limit_without_running_past_it(sampler: str) -> None:
    """Every method gets the same time: the sampler stops within a few reads of the limit, never past it."""
    pytest.importorskip("dwave.samplers")

    result = sample_qubo(SMALL, "slack", sampler, seed=0, time_limit=1.0)

    assert result["samples"] > PILOT_READS[sampler]
    per_read = result["seconds"] / result["samples"]
    assert 1.0 - 3.5 * per_read <= result["seconds"] <= 1.05


def test_sample_qubo__tabu_reads_of_fixed_length__fill_the_limit_with_a_last_read_of_the_time_left() -> None:
    pytest.importorskip("dwave.samplers")

    # Reads of 200 ms: halving stops once less than two reads of time are left, so a last read whose
    # timeout is the time left, up to about two reads long, reaches the limit. The upper bound allows for
    # a busy CPU.
    result = sample_qubo(SMALL, "slack", "tabu", seed=0, time_limit=1.0)

    assert 0.97 <= result["seconds"] <= 1.05


def test_gurobi_run__small_instance__reaches_brute_force_optimum_within_the_limit() -> None:
    pytest.importorskip("gurobipy")

    result = gurobi_run(SMALL, time_limit=10.0, seed=0)

    assert fits(SMALL, result["chosen"])
    assert result["objective"] == _brute_force(SMALL)
    assert result["proven_optimal"]
    assert 0 <= result["seconds"] <= 10.0


def test_gurobi_seconds_to_reach__incumbent_log__reads_first_incumbent_at_least_as_good() -> None:
    raw = {
        "gurobi": {
            "incumbents": [
                {"time": 1.0, "objective": 10},
                {"time": 5.0, "objective": 20},
            ]
        }
    }

    assert gurobi_seconds_to_reach(raw, 10) == 1.0
    assert gurobi_seconds_to_reach(raw, 15) == 5.0
    assert gurobi_seconds_to_reach(raw, 21) is None
    assert gurobi_seconds_to_reach(raw, None) is None


def test_committed_results__every_hard_instance__recompute_from_stored_answers() -> None:
    results = json.loads(RESULTS_FILE.read_text(encoding="utf-8"))

    assert results["settings"]["unbalanced_strengths"] == list(UNBALANCED_STRENGTHS)
    assert results["settings"]["threads"] == 1
    limit = results["settings"]["time_limit_seconds"]
    expected = sorted(path.stem for path in INSTANCE_DIR.glob(INSTANCE_PATTERN))
    assert [row["instance"] for row in results["instances"]] == expected
    assert len(expected) == 12
    for row in results["instances"]:
        raw = json.loads((INSTANCE_DIR / f"{row['instance']}.json").read_text(encoding="utf-8"))
        assert row["gurobi"]["objective"] == raw["best_known_objective"]
        assert row["gurobi"]["upper_bound"] == raw["gurobi"]["upper_bound"]
        assert set(row["methods"]) == {"swap_search", "gurobi"} | {
            f"{sampler}_{encoding}" for sampler in SAMPLER_SETTINGS for encoding in ("slack", "unbalanced")}
        for encoding in ("slack", "unbalanced"):
            assert row["methods"][f"tabu_{encoding}"]["seconds"] >= 0.99 * limit
        for result in row["methods"].values():
            assert result["seconds"] <= limit * 1.02
            if "samples" in result:
                assert result["seconds"] >= limit - 3.5 * result["seconds"] / result["samples"]
            assert result["gurobi_seconds_to_reach"] == gurobi_seconds_to_reach(
                raw, result["objective"]
            )
            if result["objective"] is None:
                assert result["chosen"] == []
                continue
            assert fits(raw, result["chosen"])
            assert qkp_objective(raw, result["chosen"]) == result["objective"]
            assert result["objective"] <= raw["gurobi"]["upper_bound"]


def test_classical_baselines__imported__caps_blas_and_openmp_at_one_thread() -> None:
    """The headline promise is one thread per method, so the module must not rely on the shell to set this."""
    import os

    from qkp import classical_baselines

    assert {os.environ[name] for name in classical_baselines.ONE_THREAD} == {"1"}
