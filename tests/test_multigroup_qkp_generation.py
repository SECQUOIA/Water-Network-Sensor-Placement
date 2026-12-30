"""Tests for the multigroup QKP generator built on Jooken's knapsack recipe."""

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

import qkp.multigroup_qkp_generation as mg
from qkp.multigroup_qkp_generation import (
    ClockJumpWarning,
    _best_known_entries,
    _log_if_better,
    _warn_on_clock_jump,
    instance_filename,
    multigroup_qkp_instance,
    write_multigroup_instances,
)
from qkp.qkp_generation import qkp_objective

INSTANCE_DIR = REPO_ROOT / "qkp" / "instances"
MULTIGROUP_FILES = sorted(INSTANCE_DIR.glob("multigroup_qkp_*.json"))
SOLUTION_KEYS = ("best_known_objective", "best_known_solution", "proven_optimal", "gurobi")


def _pairs(raw: dict) -> dict[tuple[int, int], int]:
    return {tuple(term["items"]): term["value"] for term in raw["quadratic_values"]}


def _brute_force(instance: dict[str, Any]) -> float:
    """Return the optimal objective of a small maximization QKP by enumeration."""
    n = instance["num_items"]
    return max(
        qkp_objective(instance, list(chosen))
        for size in range(n + 1)
        for chosen in itertools.combinations(range(n), size)
        if sum(instance["weights"][i] for i in chosen) <= instance["capacity"]
    )


def test_multigroup_tiers_match_a_hand_computed_example() -> None:
    # With small_max = 1 every noise term is 1, so the instance is fixed:
    # 10 items, 2 small ones, and 4 items in each of the tiers 1000/2 and 1000/4.
    raw = multigroup_qkp_instance(
        10, capacity=1000, groups=3, pair_strength=0, density=100, seed=0,
        small_fraction=0.2, epsilon=0, small_max=1,
    )

    expected = [501] * 4 + [251] * 4 + [1, 1]
    assert raw["values"] == expected
    assert raw["weights"] == expected
    assert raw["quadratic_values"] == []


def test_multigroup_epsilon_shifts_every_tier_by_the_same_share_of_capacity() -> None:
    raw = multigroup_qkp_instance(
        10, capacity=1000, groups=3, pair_strength=0, density=0, seed=0,
        small_fraction=0.2, epsilon=0.01, small_max=1,
    )

    assert raw["weights"] == [511] * 4 + [261] * 4 + [1, 1]


def test_multigroup_items_are_worth_about_what_they_weigh_in_halving_tiers() -> None:
    raw = multigroup_qkp_instance(100, 10**8, groups=6, pair_strength=0, density=0, seed=4)

    tiered = 100 - int(100 * 0.2)
    per_tier = tiered // 5
    for item in range(tiered):
        tier = item // per_tier + 1
        assert abs(raw["values"][item] - raw["weights"][item]) < 300
        assert raw["weights"][item] == pytest.approx(10**8 / 2**tier, rel=1e-3)
    assert all(1 <= raw["weights"][i] <= 300 for i in range(per_tier * 5, 100))


def test_multigroup_pair_bonus_stays_below_strength_times_smaller_value() -> None:
    raw = multigroup_qkp_instance(60, 10**6, groups=10, pair_strength=0.1, density=100, seed=2)

    assert raw["quadratic_values"]
    for (i, j), bonus in _pairs(raw).items():
        assert i < j
        assert isinstance(bonus, int) and bonus >= 1
        assert bonus <= 0.1 * min(raw["values"][i], raw["values"][j])


def test_multigroup_seed_fixes_items_across_pair_settings() -> None:
    sparse = multigroup_qkp_instance(50, 10**10, 14, pair_strength=0.01, density=25, seed=7)
    dense = multigroup_qkp_instance(50, 10**10, 14, pair_strength=0.01, density=100, seed=7)
    plain = multigroup_qkp_instance(50, 10**10, 14, pair_strength=0, density=100, seed=7)

    assert sparse["values"] == dense["values"] == plain["values"]
    assert sparse["weights"] == dense["weights"] == plain["weights"]
    assert _pairs(sparse).items() <= _pairs(dense).items()
    assert len(_pairs(sparse)) < len(_pairs(dense))
    assert plain["quadratic_values"] == []


def test_multigroup_same_arguments_give_the_same_instance() -> None:
    first = multigroup_qkp_instance(80, 10**8, 10, pair_strength=0.1, density=25, seed=3)
    again = multigroup_qkp_instance(80, 10**8, 10, pair_strength=0.1, density=25, seed=3)
    other = multigroup_qkp_instance(80, 10**8, 10, pair_strength=0.1, density=25, seed=4)

    assert first == again
    assert first["weights"] != other["weights"]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"groups": 1},
        {"capacity": 0},
        {"pair_strength": -0.1},
        {"density": 101},
        {"small_fraction": 1.0},
        {"num_items": 12, "groups": 14},
        {"capacity": 100, "small_max": 300},
        {"epsilon": -0.5},
        {"small_max": 0},
    ],
)
def test_multigroup_rejects_arguments_that_cannot_give_an_instance(kwargs: dict) -> None:
    args = {"num_items": 50, "capacity": 10**6, "groups": 10, "pair_strength": 0.1,
            "density": 25, "seed": 0} | kwargs

    with pytest.raises(ValueError):
        multigroup_qkp_instance(**args)


def test_multigroup_written_files_reload_to_the_generated_instance(tmp_path: Path) -> None:
    settings = [
        {"num_items": 50, "capacity": 10**10, "groups": 14, "pair_strength": 0.01,
         "density": 25, "seed": 0},
        {"num_items": 30, "capacity": 10**6, "groups": 10, "pair_strength": 0,
         "density": 100, "seed": 1},
    ]

    paths = write_multigroup_instances(settings, tmp_path)

    assert [p.name for p in paths] == [
        "multigroup_qkp_050items_cap10000000000_14groups_q0.01_25pct_seed0.json",
        "multigroup_qkp_030items_cap1000000_10groups_q0_100pct_seed1.json",
    ]
    for path, kwargs in zip(paths, settings):
        raw = multigroup_qkp_instance(**kwargs)
        assert json.loads(path.read_text(encoding="utf-8")) == raw
        assert instance_filename(raw) == path.name


def test_multigroup_gurobi_log_finds_the_brute_force_optimum(tmp_path: Path) -> None:
    pytest.importorskip("gurobipy")
    settings = [{"num_items": 12, "capacity": 1000, "groups": 3, "pair_strength": 0.5,
                 "density": 100, "seed": 5, "small_max": 50}]

    (path,) = write_multigroup_instances(settings, tmp_path, time_limit=30)

    raw = json.loads(path.read_text(encoding="utf-8"))
    times = [step["time"] for step in raw["gurobi"]["incumbents"]]
    found = [step["objective"] for step in raw["gurobi"]["incumbents"]]
    assert raw["proven_optimal"] is True
    assert raw["best_known_objective"] == _brute_force(raw)
    assert raw["gurobi"]["upper_bound"] == raw["best_known_objective"]
    assert times == sorted(times) and found == sorted(set(found))
    assert found[-1] == raw["best_known_objective"]


def test_multigroup_gurobi_log_keeps_only_improvements() -> None:
    incumbents: list[dict[str, float]] = []

    for runtime, found in [(0.1, 5), (0.2, 5), (0.3, 7), (0.4, 6)]:
        _log_if_better(incumbents, runtime, found)

    assert incumbents == [{"time": 0.1, "objective": 5}, {"time": 0.3, "objective": 7}]


def test_multigroup_gurobi_log_warns_when_the_wall_clock_jumps() -> None:
    with pytest.warns(ClockJumpWarning, match="machine was awake"):
        _warn_on_clock_jump(gurobi_seconds=1800.0, monotonic_seconds=600.0)


def test_multigroup_rejects_negative_epsilon_and_empty_noise_with_its_own_message() -> None:
    args = {"num_items": 20, "capacity": 1000, "groups": 4, "pair_strength": 0.1,
            "density": 25, "seed": 0}

    for bad in ({"epsilon": -0.5}, {"small_max": 0}):
        with pytest.raises(ValueError, match="epsilon >= 0 and small_max >= 1"):
            multigroup_qkp_instance(**args | bad)


def test_multigroup_write_refuses_to_save_times_after_a_clock_jump(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def jumping_solve(raw: dict, time_limit: float) -> dict:
        _warn_on_clock_jump(gurobi_seconds=1800.0, monotonic_seconds=600.0)
        return {"best_known_objective": 0}

    monkeypatch.setattr(mg, "solve_with_incumbent_log", jumping_solve)
    settings = [{"num_items": 12, "capacity": 1000, "groups": 3, "pair_strength": 0.5,
                 "density": 100, "seed": 5, "small_max": 50}]

    with pytest.raises(ClockJumpWarning):
        write_multigroup_instances(settings, tmp_path, time_limit=30)

    assert list(tmp_path.iterdir()) == []


class _StoppedModel:
    """Stand-in for a Gurobi model that stopped with the given bound."""

    def __init__(self, bound: float) -> None:
        self.ObjBound = bound


def _tiny_instance(constant: float = 0) -> dict[str, Any]:
    return {"num_items": 3, "capacity": 10, "weights": [6, 5, 4], "values": [7, 5, 0],
            "quadratic_values": [{"items": [1, 2], "value": 3}], "constant": constant}


def test_multigroup_entries_without_a_finite_bound_are_not_proven() -> None:
    pytest.importorskip("gurobipy")
    log = [{"time": 0.1, "objective": 7}]

    entries = _best_known_entries(_tiny_instance(), [0], _StoppedModel(float("inf")), 1, log)

    assert entries["proven_optimal"] is False
    assert entries["gurobi"]["upper_bound"] is None
    assert entries["gurobi"]["relative_gap"] is None


def test_multigroup_entries_with_a_zero_objective_have_no_relative_gap() -> None:
    pytest.importorskip("gurobipy")
    log = [{"time": 0.1, "objective": 0}]

    entries = _best_known_entries(_tiny_instance(), [2], _StoppedModel(8.0), 1, log)

    assert entries["gurobi"]["upper_bound"] == 8
    assert entries["gurobi"]["relative_gap"] is None


def test_multigroup_entries_reject_a_final_choice_that_overfills() -> None:
    pytest.importorskip("gurobipy")
    log = [{"time": 0.1, "objective": 12}]

    with pytest.raises(RuntimeError, match="overfills"):
        _best_known_entries(_tiny_instance(), [0, 1], _StoppedModel(12.0), 1, log)


def test_multigroup_gurobi_counts_the_constant_in_its_bound() -> None:
    pytest.importorskip("gurobipy")
    instance = _tiny_instance(constant=-4)

    entries = mg.solve_with_incumbent_log(instance, time_limit=30)

    # Items 1 and 2 fit (weight 9) and score 5 + 0 + 3 - 4 = 4, beating item 0 alone (3).
    assert entries["best_known_objective"] == 4
    assert entries["best_known_solution"] == [1, 2]
    assert entries["proven_optimal"] is True
    assert entries["gurobi"]["upper_bound"] == 4


@pytest.mark.parametrize("path", MULTIGROUP_FILES, ids=lambda p: p.stem)
def test_committed_multigroup_instances_rebuild_from_their_generator_entry(path: Path) -> None:
    raw = json.loads(path.read_text(encoding="utf-8"))
    options = {k: v for k, v in raw["generator"].items() if k != "module"}

    rebuilt = multigroup_qkp_instance(**options)

    assert {k: v for k, v in raw.items() if k not in SOLUTION_KEYS} == rebuilt
    assert instance_filename(rebuilt) == path.name


@pytest.mark.parametrize("path", MULTIGROUP_FILES, ids=lambda p: p.stem)
def test_committed_multigroup_best_known_solutions_are_consistent(path: Path) -> None:
    raw = json.loads(path.read_text(encoding="utf-8"))
    chosen = raw["best_known_solution"]
    gurobi = raw["gurobi"]
    best = raw["best_known_objective"]

    assert sum(raw["weights"][i] for i in chosen) <= raw["capacity"]
    assert qkp_objective(raw, chosen) == best
    assert gurobi["upper_bound"] >= best
    assert raw["proven_optimal"] == (gurobi["upper_bound"] == best)
    assert gurobi["relative_gap"] == pytest.approx((gurobi["upper_bound"] - best) / best)
    steps = gurobi["incumbents"]
    assert [s["time"] for s in steps] == sorted(s["time"] for s in steps)
    assert all(a["objective"] < b["objective"] for a, b in zip(steps, steps[1:]))
    assert steps[-1]["objective"] == best
