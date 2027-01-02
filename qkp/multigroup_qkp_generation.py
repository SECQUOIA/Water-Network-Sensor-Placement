"""Quadratic knapsack (QKP) instances built on the 0-1 knapsack recipe of Jooken et al.

Jooken, Leyman and De Causmaecker (2022) build 0-1 knapsack instances that the
best exact knapsack solvers struggle with. Most items fall into ``groups - 1``
size tiers. An item in tier ``t`` (t = 1, 2, ...) has a value and a weight that
both equal ``(1 / 2**t + epsilon) * capacity`` plus independent noise from 1 to
``small_max``, so each item is worth about what it weighs and each tier is half
the size of the one before. The remaining ``small_fraction`` of the items are
small, with value and weight drawn independently from 1 to ``small_max``.
Because value tracks weight, any packing with no room left for another item
scores close to the optimum, and exact solvers find little to prune.

This module keeps those values and weights and adds a bonus for pairs of items.
Each pair gets a bonus with probability ``density / 100``. The bonus is a
uniform fraction of ``pair_strength`` times the smaller of the two item values,
so no bonus is worth more than ``pair_strength`` times either item on its own.
``pair_strength = 0`` gives Jooken's 0-1 knapsack instance unchanged. The
problem is

    max  sum_i v_i x_i + sum_(i<j) p_ij x_i x_j
    s.t. sum_i w_i x_i <= c,   x in {0, 1}^n.

The seed fixes every random draw, and ``pair_strength`` and ``density`` only
act on those draws afterwards. Instances that differ only in these two settings
therefore share their values and weights, and a higher density keeps every pair
of a lower one.

Gurobi does not prove optimality for the committed instances within 30
minutes, so each file records Gurobi's best solution as ``best_known_*``, its
upper bound, and the time of every improved solution it found. Run
``python -m qkp.multigroup_qkp_generation --solve 1800`` to rewrite them in
``qkp/instances``. ``--solve`` needs ``gurobipy``.
"""

from __future__ import annotations

import argparse
import json
import math
import time
import warnings
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np

from qkp.qkp_generation import qkp_objective

DEFAULT_SMALL_FRACTION = 0.2
DEFAULT_EPSILON = 1e-5
DEFAULT_SMALL_MAX = 300


def multigroup_qkp_instance(
    num_items: int,
    capacity: int,
    groups: int,
    pair_strength: float,
    density: int,
    seed: int,
    small_fraction: float = DEFAULT_SMALL_FRACTION,
    epsilon: float = DEFAULT_EPSILON,
    small_max: int = DEFAULT_SMALL_MAX,
) -> dict[str, Any]:
    """Draw a QKP instance from Jooken's knapsack recipe plus pair bonuses.

    Args:
        num_items: Number of items.
        capacity: Knapsack capacity.
        groups: Number of item groups, the size tiers plus the small items.
        pair_strength: Largest pair bonus as a fraction of the smaller item's
            value. Zero gives a 0-1 knapsack instance.
        density: Chance in percent, from 0 to 100, that a pair gets a bonus.
        seed: Seed for the random generator. The same arguments always give the
            same instance.
        small_fraction: Share of the items that are small.
        epsilon: Offset added to each tier's share of the capacity.
        small_max: Largest noise term and largest small-item value or weight.

    Returns:
        A JSON-serializable QKP instance to maximize. Its ``generator`` entry
        holds the arguments that rebuild it.

    Raises:
        ValueError: If an argument is out of range, a tier would be empty, or
            an item would not fit in the knapsack on its own.
    """
    _check_arguments(
        num_items, capacity, groups, pair_strength, density, small_fraction, epsilon, small_max
    )
    rng = np.random.default_rng(seed)
    noise = rng.integers(1, small_max + 1, size=(num_items, 2))
    pair_draw = rng.random((num_items, num_items))
    bonus_draw = rng.random((num_items, num_items))
    values, weights = _tiered_items(num_items, capacity, groups, small_fraction, epsilon, noise)
    if max(weights) > capacity:
        raise ValueError(f"An item weighs {max(weights)}, more than the capacity {capacity}")
    quadratic = _pair_bonuses(values, pair_strength, density, pair_draw, bonus_draw)

    return {
        "Description": (
            f"Quadratic knapsack instance with {num_items} items from the 0-1 knapsack "
            f"recipe of Jooken, Leyman and De Causmaecker (2022) with {groups} groups, "
            f"plus pair bonuses on {density}% of pairs worth up to {pair_strength:g} times "
            "the smaller item's value. Maximize sum_i v_i x_i + sum_(i<j) p_ij x_i x_j "
            f"subject to sum_i w_i x_i <= {capacity}."
        ),
        "family": "multigroup_qkp",
        "sense": "maximize",
        "values": values,
        "quadratic_values": quadratic,
        "constant": 0,
        "weights": weights,
        "capacity": capacity,
        "num_items": num_items,
        "generator": {
            "module": "qkp.multigroup_qkp_generation",
            "num_items": num_items,
            "capacity": capacity,
            "groups": groups,
            "pair_strength": pair_strength,
            "density": density,
            "seed": seed,
            "small_fraction": small_fraction,
            "epsilon": epsilon,
            "small_max": small_max,
        },
    }


def _check_arguments(
    num_items: int,
    capacity: int,
    groups: int,
    pair_strength: float,
    density: int,
    small_fraction: float,
    epsilon: float,
    small_max: int,
) -> None:
    """Raise ValueError if the generator arguments cannot give a valid instance."""
    if epsilon < 0 or small_max < 1:
        raise ValueError(f"Need epsilon >= 0 and small_max >= 1, got {epsilon} and {small_max}")
    if groups < 2 or capacity < 1 or pair_strength < 0 or not 0 <= density <= 100:
        raise ValueError(
            "Need groups >= 2, capacity >= 1, pair_strength >= 0 and 0 <= density <= 100, "
            f"got {groups}, {capacity}, {pair_strength} and {density}"
        )
    if not 0 <= small_fraction < 1:
        raise ValueError(f"Need 0 <= small_fraction < 1, got {small_fraction}")
    if num_items - int(num_items * small_fraction) < groups - 1:
        raise ValueError(f"{num_items} items leave some of the {groups - 1} tiers empty")


def _tiered_items(
    num_items: int,
    capacity: int,
    groups: int,
    small_fraction: float,
    epsilon: float,
    noise: np.ndarray,
) -> tuple[list[int], list[int]]:
    """Return item values and weights, following Jooken's ``generator.cpp``."""
    per_tier = (num_items - int(num_items * small_fraction)) // (groups - 1)
    values, weights = [], []
    for item in range(num_items):
        tier = item // per_tier + 1
        base = (0.5**tier + epsilon) * capacity if tier < groups else 0
        values.append(int(base + noise[item, 0]))
        weights.append(int(base + noise[item, 1]))
    return values, weights


def _pair_bonuses(
    values: list[int],
    pair_strength: float,
    density: int,
    pair_draw: np.ndarray,
    bonus_draw: np.ndarray,
) -> list[dict[str, Any]]:
    """Return the nonzero pair bonuses as ``quadratic_values`` entries."""
    smaller = np.minimum.outer(values, values).astype(float)
    bonus = np.floor(pair_strength * smaller * bonus_draw).astype(np.int64)
    keep = np.triu(pair_draw < density / 100, k=1) & (bonus > 0)
    return [
        {"items": [int(i), int(j)], "value": int(bonus[i, j])}
        for i, j in zip(*np.nonzero(keep))
    ]


def instance_filename(raw: dict[str, Any]) -> str:
    """Return the file name that identifies a multigroup instance by its settings.

    Args:
        raw: Instance from ``multigroup_qkp_instance``.

    Returns:
        A name such as
        ``multigroup_qkp_150items_cap1000000_10groups_q0.01_100pct_seed0.json``.
    """
    gen = raw["generator"]
    return (
        f"multigroup_qkp_{gen['num_items']:03d}items_cap{gen['capacity']}"
        f"_{gen['groups']}groups_q{gen['pair_strength']:g}_{gen['density']}pct"
        f"_seed{gen['seed']}.json"
    )


def solve_with_incumbent_log(
    instance: dict[str, Any],
    time_limit: float,
    seed: int = 0,
) -> dict[str, Any]:
    """Run Gurobi on a maximization QKP instance and log every improved solution.

    Gurobi runs on one thread with a relative gap of zero. Its integrality and
    feasibility tolerances are tightened to 1e-9, because the defaults times
    item values and weights near a million let Gurobi overstate its objective
    or round to a choice that overfills the knapsack. Every logged objective is
    recomputed from the chosen items with ``qkp_objective``, and a rounded
    choice that overfills the knapsack is not logged.

    Args:
        instance: Maximization QKP instance in the ``qkp/instances`` format.
        time_limit: Gurobi time limit in seconds.
        seed: Gurobi's random seed.

    Returns:
        The ``best_known_objective``, ``best_known_solution`` and
        ``proven_optimal`` entries of a solved instance, plus a ``gurobi``
        entry with the version, settings, upper bound, relative gap and the
        ``incumbents`` list of times and objectives.

    Raises:
        RuntimeError: If Gurobi finds no feasible solution, its rounded final
            solution overfills the knapsack, or its final solution is missing
            from the log, which happens when the callback fails, since Gurobi
            ignores errors raised there.

    Warns:
        ClockJumpWarning: If Gurobi's clock ran ahead of the machine's, so the
            logged times are too large.
    """
    import gurobipy as gp

    incumbents: list[dict[str, float]] = []
    with gp.Env(params={"OutputFlag": 0}) as env, gp.Model(env=env) as model:
        x = model.addVars(instance["num_items"], vtype=gp.GRB.BINARY)
        x_list = list(x.values())
        model.setObjective(
            instance.get("constant", 0)
            + gp.quicksum(v * x[i] for i, v in enumerate(instance["values"]))
            + gp.quicksum(t["value"] * x[t["items"][0]] * x[t["items"][1]]
                          for t in instance["quadratic_values"]),
            gp.GRB.MAXIMIZE,
        )
        model.addConstr(
            gp.quicksum(w * x[i] for i, w in enumerate(instance["weights"]))
            <= instance["capacity"]
        )
        model.Params.MIPGap = 0.0
        model.Params.IntFeasTol = 1e-9
        model.Params.FeasibilityTol = 1e-9
        model.Params.Threads = 1
        model.Params.Seed = seed
        model.Params.TimeLimit = time_limit

        def log_improvement(m: Any, where: int) -> None:
            if where == gp.GRB.Callback.MIPSOL:
                chosen = [i for i, v in enumerate(m.cbGetSolution(x_list)) if v > 0.5]
                if not _fits(instance, chosen):
                    return
                runtime = round(m.cbGet(gp.GRB.Callback.RUNTIME), 3)
                _log_if_better(incumbents, runtime, round(qkp_objective(instance, chosen)))

        start = time.monotonic()
        model.optimize(log_improvement)
        _warn_on_clock_jump(model.Runtime, time.monotonic() - start)
        if model.SolCount == 0:
            raise RuntimeError(f"Gurobi found no solution, status {model.Status}")
        chosen = [i for i in range(instance["num_items"]) if x[i].X > 0.5]
        return _best_known_entries(instance, chosen, model, time_limit, incumbents)


def _log_if_better(incumbents: list[dict[str, float]], runtime: float, found: int) -> None:
    """Append a solution to the log only if it beats the last logged one."""
    if not incumbents or found > incumbents[-1]["objective"]:
        incumbents.append({"time": runtime, "objective": found})


def _fits(instance: dict[str, Any], chosen: list[int]) -> bool:
    """Return whether the chosen items fit within the capacity."""
    return sum(instance["weights"][i] for i in chosen) <= instance["capacity"]


class ClockJumpWarning(UserWarning):
    """Gurobi's wall clock ran ahead of the machine's, so its logged times are too large."""


def _warn_on_clock_jump(gurobi_seconds: float, monotonic_seconds: float) -> None:
    """Warn when Gurobi's wall clock ran ahead, as it does if the machine sleeps."""
    if gurobi_seconds - monotonic_seconds > 1.0:
        warnings.warn(
            f"Gurobi timed {gurobi_seconds:.0f} s but only {monotonic_seconds:.0f} s passed "
            "while the machine was awake, so the incumbent times are too large",
            ClockJumpWarning,
            stacklevel=3,
        )


def _best_known_entries(
    instance: dict[str, Any],
    chosen: list[int],
    model: Any,
    time_limit: float,
    incumbents: list[dict[str, float]],
) -> dict[str, Any]:
    """Return the solution entries that ``solve_with_incumbent_log`` adds to a file."""
    import gurobipy as gp

    if not _fits(instance, chosen):
        raise RuntimeError("Gurobi's rounded final solution overfills the knapsack")
    best = round(qkp_objective(instance, chosen))
    if not incumbents or incumbents[-1]["objective"] != best:
        raise RuntimeError("The incumbent log does not end at Gurobi's final solution")
    # Gurobi reports an infinite bound when it stops before solving the root relaxation.
    bound = max(math.floor(model.ObjBound + 1e-6), best) if math.isfinite(model.ObjBound) else None
    return {
        "best_known_objective": best,
        "best_known_solution": chosen,
        "proven_optimal": bound == best,
        "gurobi": {
            "version": ".".join(map(str, gp.gurobi.version())),
            "time_limit": time_limit,
            "threads": 1,
            "upper_bound": bound,
            "relative_gap": None if bound is None or best == 0 else (bound - best) / best,
            "incumbents": incumbents,
        },
    }


def write_multigroup_instances(
    settings: Iterable[dict[str, Any]],
    out_dir: Path,
    time_limit: float | None = None,
) -> list[Path]:
    """Write one instance per entry of ``settings``.

    Args:
        settings: Keyword arguments for ``multigroup_qkp_instance``, one dict
            per instance.
        out_dir: Folder to write the ``.json`` instances to.
        time_limit: When given, run ``solve_with_incumbent_log`` with this many
            seconds on each instance and record its entries.

    Returns:
        Paths of the written files.

    Raises:
        ClockJumpWarning: If Gurobi's clock jumps during a solve. That
            instance and the ones after it are not written, so no file holds
            inflated times.
    """
    paths = []
    for kwargs in settings:
        raw = multigroup_qkp_instance(**kwargs)
        if time_limit is not None:
            with warnings.catch_warnings():
                warnings.simplefilter("error", ClockJumpWarning)
                raw |= solve_with_incumbent_log(raw, time_limit)
        path = out_dir / instance_filename(raw)
        path.write_text(json.dumps(raw, indent=2) + "\n", encoding="utf-8")
        paths.append(path)
    return paths


def main(argv: list[str] | None = None) -> None:
    """Write multigroup QKP instances from the command line.

    The defaults rebuild the committed instances.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sizes", type=int, nargs="+", default=[150])
    parser.add_argument("--capacities", type=int, nargs="+", default=[1_000_000])
    parser.add_argument("--groups", type=int, nargs="+", default=[10])
    parser.add_argument("--pair-strengths", type=float, nargs="+", default=[0.001, 0.01])
    parser.add_argument("--densities", type=int, nargs="+", default=[100])
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(6)))
    parser.add_argument("--out", type=Path, default=Path("qkp/instances"))
    parser.add_argument("--solve", type=float, metavar="SECONDS",
                        help="run Gurobi for this long on each instance and record the results")
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    settings = (
        {"num_items": n, "capacity": c, "groups": g, "pair_strength": q,
         "density": d, "seed": s}
        for n in args.sizes for c in args.capacities for g in args.groups
        for q in args.pair_strengths for d in args.densities for s in args.seeds
    )
    for path in write_multigroup_instances(settings, args.out, args.solve):
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
