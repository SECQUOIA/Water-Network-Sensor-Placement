"""Compare classical solvers with Gurobi on the hard QKP instances.

Each instance is solved by a swap local search on the constrained problem, and
by simulated annealing and tabu search from ``dwave-samplers`` on the slack and
unbalanced QUBOs that ``qkp.quantum_hardware_fit`` builds for the QAOA circuits.
Every answer keeps only the items, is checked against the capacity and is scored
with ``qkp_objective``, then compared with Gurobi's 30-minute answer and the
incumbent log stored in the instance file.

Every method gets the same resources, one thread and the same time limit per
instance (60 s by default). The swap search stops at the limit, simulated
annealing and tabu search make as many reads as fit in it after a few pilot reads
measure the time of one read, and Gurobi runs on one thread with the limit as its
time limit, which gives the time-matched answer next to the stored 30-minute run.

Run from the repository root (needs ``numpy``, ``dwave-samplers`` and ``gurobipy``)::

    python -m qkp.classical_baselines

It rewrites ``qkp/results/classical_baselines.json`` in about 24 minutes with
three worker processes, one instance each. Every method stops on the clock, so
the answers can differ between runs and machines.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import time
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import version
from pathlib import Path
from typing import Any

# Every method gets one thread. BLAS and OpenMP read these variables once, when NumPy is first
# imported, so set them before importing NumPy, and start the workers fresh (spawn) so that their
# NumPy reads them too. Otherwise the swap search's matrix products use every core.
ONE_THREAD = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
for _name in ONE_THREAD:
    os.environ[_name] = "1"

import numpy as np  # noqa: E402

from qkp.qkp_generation import qkp_objective
from qkp.quantum_hardware_fit import qubo

INSTANCE_DIR = Path(__file__).parent / "instances"
INSTANCE_PATTERN = "multigroup_qkp_*.json"
RESULTS_FILE = Path(__file__).parent / "results" / "classical_baselines.json"
ENCODINGS = ("slack", "unbalanced")
UNBALANCED_STRENGTHS = (1.0, 1.0)
SAMPLER_SETTINGS = {
    "simulated_annealing": {"num_sweeps": 10_000},
    "tabu": {"timeout": 3_000},
}
# Reads of the first sampler call, which measures the time of one read.
PILOT_READS = {"simulated_annealing": 10, "tabu": 2}
MAX_CHUNK = 50_000  # most reads of one sampler call, so the time of one read is measured again
FILL_FRACTION = 0.5  # share of the time left that the next sampler call is sized to fill
TABU_MARGIN_MS = 10  # the last tabu read stops this long before the limit
DEFAULT_TIME_LIMIT = 60.0
# Gurobi reruns a solve whose clock jumped, as it does when the machine sleeps.
CLOCK_ATTEMPTS = 3
DEFAULT_WORKERS = 3


def swap_search(
    raw: dict[str, Any], time_limit: float, seed: int
) -> tuple[list[int], int, float]:
    """Run an iterated local search with add and swap moves.

    From a local optimum it drops one to three random items, refills the
    knapsack in random order, climbs back to a local optimum, and keeps the
    result if it is no worse.

    Args:
        raw: QKP instance in the ``qkp/instances`` format.
        time_limit: Seconds to search.
        seed: Seed for the random drops.

    Returns:
        The chosen items, their objective and the seconds taken to find them.
    """
    rng = np.random.default_rng(seed)
    data = _arrays(raw)
    start = time.perf_counter()
    empty = np.zeros(len(data[0]), dtype=bool)
    current = _climb(_fill(empty, data[1], data[3], rng), *data)
    best, best_time = current, time.perf_counter() - start
    while time.perf_counter() - start < time_limit:
        trial = current.copy()
        packed = np.flatnonzero(trial)
        drop = min(len(packed), int(rng.integers(1, 4)))
        trial[rng.choice(packed, size=drop, replace=False)] = False
        trial = _climb(_fill(trial, data[1], data[3], rng), *data)
        if _value(trial, *data) >= _value(current, *data):
            current = trial
        if _value(current, *data) > _value(best, *data):
            best, best_time = current, time.perf_counter() - start
    return np.flatnonzero(best).tolist(), _value(best, *data), best_time


def _arrays(raw: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Return the values, weights, symmetric pair-bonus matrix and capacity."""
    values = np.array(raw["values"], dtype=float)
    pairs = np.zeros((len(values), len(values)))
    for pair in raw.get("quadratic_values", []):
        i, j = pair["items"]
        pairs[i, j] = pairs[j, i] = pair["value"]
    return values, np.array(raw["weights"]), pairs, int(raw["capacity"])


def _fill(
    x: np.ndarray, weights: np.ndarray, capacity: int, rng: np.random.Generator
) -> np.ndarray:
    """Add items in random order while they fit."""
    x = x.copy()
    load = weights @ x
    for i in rng.permutation(len(x)):
        if not x[i] and load + weights[i] <= capacity:
            x[i] = True
            load += weights[i]
    return x


def _value(
    x: np.ndarray, values: np.ndarray, _w: Any, pairs: np.ndarray, _c: int
) -> int:
    """Return the objective of the packing ``x``."""
    return round(values @ x + x @ pairs @ x / 2)


def _climb(
    x: np.ndarray,
    values: np.ndarray,
    weights: np.ndarray,
    pairs: np.ndarray,
    capacity: int,
) -> np.ndarray:
    """Apply the best add or swap move until none improves the objective."""
    x = x.copy()
    while True:
        gain = values + pairs @ x
        load = weights @ x
        inside, outside = np.flatnonzero(x), np.flatnonzero(~x)
        add = np.where(load + weights[outside] <= capacity, gain[outside], -np.inf)
        swap = (
            gain[outside][None, :]
            - gain[inside][:, None]
            - pairs[np.ix_(inside, outside)]
        )
        fits = load - weights[inside][:, None] + weights[outside][None, :] <= capacity
        swap = np.where(fits, swap, -np.inf)
        if add.size and add.max() > 0 and (not swap.size or add.max() >= swap.max()):
            x[outside[add.argmax()]] = True
        elif swap.size and swap.max() > 0:
            i, j = np.unravel_index(swap.argmax(), swap.shape)
            x[inside[i]], x[outside[j]] = False, True
        else:
            return x


def fits(raw: dict[str, Any], chosen: list[int]) -> bool:
    """Return whether the ``chosen`` items fit in the knapsack."""
    return sum(raw["weights"][i] for i in chosen) <= raw["capacity"]


def sample_qubo(
    raw: dict[str, Any], method: str, sampler: str, seed: int, time_limit: float = DEFAULT_TIME_LIMIT
) -> dict[str, Any]:
    """Sample a QKP instance's QUBO with ``dwave-samplers`` and keep the best answer that fits.

    The sampler first makes ``PILOT_READS`` reads, which give the time of one
    read. Each further call is sized to fill ``FILL_FRACTION`` of what is left
    of ``time_limit``, at most ``MAX_CHUNK`` reads, with the slower of the mean
    and the last call's time per read. So the time left halves with each call
    and the time per read is measured again as the CPU leaves its short boost,
    and the sampler stops within a few reads of the limit without passing it.
    A tabu read lasts its fixed timeout, so halving leaves up to two reads of
    time unused. Tabu therefore makes one last read whose timeout is the time
    left, less ``TABU_MARGIN_MS`` and the measured overhead of one read.

    Args:
        raw: QKP instance in the ``qkp/instances`` format.
        method: ``"slack"`` or ``"unbalanced"``, passed to ``quantum_hardware_fit.qubo``
            with ``UNBALANCED_STRENGTHS`` as ``(l1, l2)``.
        sampler: ``"simulated_annealing"`` or ``"tabu"``.
        seed: Sampler seed. Each further call adds one to it.
        time_limit: Seconds of sampling, the same for every method.

    Returns:
        The best objective among the samples that fit and its items (``None``
        and an empty list if no sample fits), the number of samples that fit,
        the number of samples, the sampling time in seconds, the lowest QUBO
        energy found and whether that lowest-energy sample fits.
    """
    import dimod
    from dwave.samplers import SimulatedAnnealingSampler, TabuSampler

    linear, quadratic, constant, num_vars = qubo(raw, method, UNBALANCED_STRENGTHS)
    bqm = dimod.BinaryQuadraticModel(dimod.BINARY)
    bqm.add_variables_from({i: linear.get(i, 0.0) for i in range(num_vars)})
    bqm.add_quadratic_from(quadratic)
    bqm.offset = constant
    solver = (
        SimulatedAnnealingSampler()
        if sampler == "simulated_annealing"
        else TabuSampler()
    )
    reads = PILOT_READS[sampler]
    start = time.perf_counter()
    parts = [solver.sample(bqm, seed=seed, num_reads=reads, **SAMPLER_SETTINGS[sampler])]
    seconds = time.perf_counter() - start
    per_read = seconds / reads
    while True:
        more = int(min(MAX_CHUNK, FILL_FRACTION * max(0.0, time_limit - seconds) // per_read))
        if more <= 0:
            break
        start = time.perf_counter()
        parts.append(solver.sample(bqm, seed=seed + len(parts), num_reads=more, **SAMPLER_SETTINGS[sampler]))
        call = time.perf_counter() - start
        seconds += call
        reads += more
        per_read = max(seconds / reads, call / more)
    if sampler == "tabu":
        overhead = max(0.0, per_read - SAMPLER_SETTINGS["tabu"]["timeout"] / 1000)
        last_ms = int(1000 * (time_limit - seconds - overhead)) - TABU_MARGIN_MS
        if last_ms > 0:
            start = time.perf_counter()
            settings = {**SAMPLER_SETTINGS["tabu"], "timeout": last_ms}
            parts.append(solver.sample(bqm, seed=seed + len(parts), num_reads=1, **settings))
            seconds += time.perf_counter() - start
    samples = dimod.concatenate(parts) if len(parts) > 1 else parts[0]
    items = range(len(raw["weights"]))
    best, chosen, feasible = None, [], 0
    for sample in samples.samples():
        picked = [i for i in items if sample[i]]
        if not fits(raw, picked):
            continue
        feasible += 1
        value = round(qkp_objective(raw, picked))
        if best is None or value > best:
            best, chosen = value, picked
    lowest = samples.first.sample
    return {
        "objective": best,
        "chosen": chosen,
        "feasible_samples": feasible,
        "samples": len(samples),
        "seconds": round(seconds, 3),
        "lowest_energy": float(samples.first.energy),
        "lowest_energy_feasible": fits(raw, [i for i in items if lowest[i]]),
    }


def gurobi_seconds_to_reach(raw: dict[str, Any], objective: int | None) -> float | None:
    """Return when Gurobi's log first reached ``objective``, or ``None`` if it never did."""
    if objective is None:
        return None
    for step in raw["gurobi"]["incumbents"]:
        if step["objective"] >= objective:
            return step["time"]
    return None


def gurobi_run(raw: dict[str, Any], time_limit: float, seed: int) -> dict[str, Any]:
    """Run Gurobi on one thread for ``time_limit`` seconds and return its answer.

    Uses ``solve_with_incumbent_log``, the same call as the stored 30-minute runs,
    with the shorter limit.

    Returns:
        The objective and items of Gurobi's last incumbent, the time it found it,
        its upper bound and whether it proved optimality.

    Raises:
        RuntimeError: If Gurobi's clock jumps on every attempt.
    """
    import warnings

    from qkp.multigroup_qkp_generation import solve_with_incumbent_log

    for _attempt in range(CLOCK_ATTEMPTS):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            entries = solve_with_incumbent_log(raw, time_limit, seed)
        if not any("machine was awake" in str(w.message) for w in caught):
            break
    else:
        raise RuntimeError(f"Gurobi's clock jumped on all {CLOCK_ATTEMPTS} attempts")
    return {
        "objective": entries["best_known_objective"],
        "chosen": entries["best_known_solution"],
        "seconds": entries["gurobi"]["incumbents"][-1]["time"],
        "upper_bound": entries["gurobi"]["upper_bound"],
        "proven_optimal": entries["proven_optimal"],
    }


def compare_instance(path: Path, time_limit: float, seed: int) -> dict[str, Any]:
    """Run every method on one instance file with the same time limit and one thread.

    Args:
        path: Instance file.
        time_limit: Seconds for every method.
        seed: Seed for the swap search, the samplers and Gurobi.

    Returns:
        Gurobi's stored 30-minute answer and each method's answer, with how long
        the 30-minute run took to reach that answer.
    """
    raw = json.loads(path.read_text(encoding="utf-8"))
    chosen, objective, seconds = swap_search(raw, time_limit, seed)
    methods = {
        "swap_search": {
            "objective": objective,
            "chosen": chosen,
            "seconds": round(seconds, 3),
        }
    }
    for encoding in ENCODINGS:
        for sampler in SAMPLER_SETTINGS:
            methods[f"{sampler}_{encoding}"] = sample_qubo(raw, encoding, sampler, seed, time_limit)
    methods["gurobi"] = gurobi_run(raw, time_limit, seed)
    for result in methods.values():
        result["gurobi_seconds_to_reach"] = gurobi_seconds_to_reach(
            raw, result["objective"]
        )
    return {
        "instance": path.stem,
        "gurobi": {
            "objective": raw["best_known_objective"],
            "upper_bound": raw["gurobi"]["upper_bound"],
            "seconds_to_final": raw["gurobi"]["incumbents"][-1]["time"],
        },
        "methods": methods,
    }


def main(argv: list[str] | None = None) -> None:
    """Run the baselines on every hard instance and write the results file."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--time-limit", type=float, default=DEFAULT_TIME_LIMIT,
                        help="seconds every method gets per instance, on one thread")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    parser.add_argument("--out", type=Path, default=RESULTS_FILE)
    args = parser.parse_args(argv)
    paths = sorted(INSTANCE_DIR.glob(INSTANCE_PATTERN))
    load_average = list(os.getloadavg())
    with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        rows = list(
            pool.map(
                compare_instance,
                paths,
                [args.time_limit] * len(paths),
                [args.seed] * len(paths),
            )
        )
    settings = {
        "time_limit_seconds": args.time_limit,
        "threads": 1,
        "workers": args.workers,
        "load_average_at_start": load_average,
        "seed": args.seed,
        "unbalanced_strengths": list(UNBALANCED_STRENGTHS),
        "dwave_samplers_version": version("dwave-samplers"),
        "gurobipy_version": version("gurobipy"),
        "pilot_reads": PILOT_READS,
        **SAMPLER_SETTINGS,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps({"settings": settings, "instances": rows}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
