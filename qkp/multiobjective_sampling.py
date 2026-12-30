"""Sample random weightings of the three sensor-placement objectives.

Following Kotil et al., "Quantum approximate multi-objective optimization", Nat.
Comput. Sci. 5, 1168-1177 (2025), this module draws weight vectors uniformly from
the simplex, builds the QUBO of the weighted sum of the three objectives of
``multiobjective.py`` for each, samples it, and keeps the nondominated samples.
The objectives are scaled to ``[0, 1]`` between the individual minima and maxima
before weighting, so that a weight reflects the share of an objective's range.
The weighted sum needs no penalty, because the number of sensors is an objective
and not a constraint, so its QUBO couples only the two ends of each pipe.

Four solvers sample each weighting.

- ``simulated_annealing`` and ``tabu`` from ``dwave-samplers``, with the settings
  of the single-objective reruns (1000 sweeps on a geometric schedule, and 20 ms
  per read).
- ``simulated_quantum_annealing``, OpenJij's ``SQASampler`` with 1000 sweeps and 8
  Trotter slices, in place of a quantum annealer.
- ``gurobi``, which solves each weighted sum to optimality on one thread and so
  returns one supported point per weighting. A solve that the time limit stops
  returns nothing.

Every solver gets the same resources, one thread and the same time limit per
network, 600 s by default, and samples new weightings until the next one would
not fit in what is left of it. All solvers see the same sequence of weightings.
At log-spaced fractions of the time limit the module records the cumulative
solver time, the number of weightings and the hypervolume of the nondominated
samples. Where an exact front from ``multiobjective.py`` exists, it also records
the hypervolume ratio and how many exact and supported front points the samples
found. Only the calls to the samplers and to Gurobi are timed, not the
bookkeeping. Each run record also stores the package versions, the number of runs
at a time and the load average when the run started.

Run from the repository root (needs ``numpy``, ``scipy``, ``dimod``,
``dwave-samplers``, ``openjij`` and ``gurobipy``)::

    python -m qkp.multiobjective_sampling --workers 3

It writes one file per network and solver to
``qkp/results/weighted_sampling/`` and a ``summary.json``.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import platform
import time
import zlib
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

# Every run gets one thread. BLAS and OpenMP read these variables once, when NumPy is first
# imported, so set them before importing NumPy, and start the workers fresh (spawn) so that their
# NumPy reads them too.
ONE_THREAD = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
for _name in ONE_THREAD:
    os.environ[_name] = "1"

import numpy as np  # noqa: E402

from qkp.multiobjective import (
    DECIMALS,
    INSTANCE_DIR,
    RESULTS_DIR as FRONTS_DIR,
    SensorObjectives,
    _rounded,
    hypervolume,
    nondominated_mask,
    sensor_objectives,
    weighted_qubo,
    write_points_json,
)

RESULTS_DIR = Path(__file__).parent / "results" / "weighted_sampling"
NETWORKS = ("apulia_24nodes", "fossolo_37nodes", "zj_114nodes", "modena_272nodes", "kentucky_859nodes")
SOLVERS = ("simulated_annealing", "tabu", "simulated_quantum_annealing", "gurobi")
SETTINGS: dict[str, dict[str, Any]] = {
    "simulated_annealing": {"num_sweeps": 1000, "beta_schedule_type": "geometric"},
    "tabu": {"timeout_ms": 20},
    "simulated_quantum_annealing": {"num_sweeps": 1000, "trotter": 8},
    "gurobi": {"threads": 1, "mip_gap": 0.0, "optimality_tol": 1e-9, "objective_scale": 1000.0},
}
DEFAULT_TIME_LIMIT = 600.0
DEFAULT_READS = 100
MAX_WEIGHTINGS = 1_000_000
# The trace records the hypervolume when the solver time first reaches each of these fractions of the limit.
TIME_MARKS = (0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0)
PACKAGES = ("numpy", "scipy", "dimod", "dwave-samplers", "openjij", "gurobipy")


def random_weightings(count: int, seed: int) -> np.ndarray:
    """Return the first ``count`` weight vectors of ``weighting_stream(seed)``, shape ``(count, 3)``."""
    stream = weighting_stream(seed)
    return np.array([next(stream) for _ in range(count)]).reshape(count, 3)


def weighting_stream(seed: int):
    """Yield weight vectors drawn uniformly from the simplex, the same sequence for every solver."""
    rng = np.random.default_rng(seed)
    while True:
        yield rng.dirichlet(np.ones(3))


def objective_scale(objectives: SensorObjectives) -> tuple[np.ndarray, np.ndarray]:
    """Return the individual minima and the range ``reference - ideal`` of each objective."""
    ideal = objectives.ideal_point()
    return ideal, objectives.reference_point() - ideal


def scaled_weights(weighting: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """Return ``weighting / scale``, with 0 for an objective whose range is 0.

    An objective with a zero range is the same for every placement, so it cannot
    change which placement is best and gets no weight.
    """
    weighting = np.asarray(weighting, dtype=float)
    return np.divide(weighting, scale, out=np.zeros_like(weighting), where=scale > 0)


def normalized_weighted_qubo(
    objectives: SensorObjectives, weighting: np.ndarray
) -> tuple[np.ndarray, np.ndarray, float]:
    """Return the QUBO of ``sum_k l_k (f_k - ideal_k) / range_k`` for ``weighting = l``.

    Returns:
        The coefficient of each ``x_i``, the coefficient of ``x_i x_j`` for each
        pipe in ``objectives.edges`` order, and the constant.
    """
    ideal, scale = objective_scale(objectives)
    scaled = scaled_weights(weighting, scale)
    linear, quadratic, constant = weighted_qubo(objectives, tuple(scaled))
    return linear, quadratic, constant - float(scaled @ ideal)


def binary_quadratic_model(objectives: SensorObjectives, weighting: np.ndarray):
    """Return the weighted QUBO as a ``dimod.BinaryQuadraticModel`` on variables ``0 .. n-1``."""
    import dimod

    linear, quadratic, constant = normalized_weighted_qubo(objectives, weighting)
    bqm = dimod.BinaryQuadraticModel(vartype="BINARY")
    bqm.add_variables_from((i, float(value)) for i, value in enumerate(linear))
    bqm.add_interactions_from(
        (int(i), int(j), float(value)) for (i, j), value in zip(objectives.edges, quadratic)
    )
    bqm.offset = constant
    return bqm


def _reads(sampleset, num_variables: int) -> np.ndarray:
    labels = list(sampleset.variables)
    order = np.argsort(labels)
    if [labels[k] for k in order] != list(range(num_variables)):
        raise ValueError("the sampleset does not hold the variables 0 to num_variables - 1")
    return np.asarray(sampleset.record.sample)[:, order].astype(np.int8)


def sample_weighting(solver: str, bqm, num_reads: int, seed: int) -> tuple[np.ndarray, float]:
    """Sample one weighted QUBO with an annealing solver.

    Returns:
        The reads as a 0/1 matrix with one column per junction, and the wall-clock
        seconds of the sample call.
    """
    settings = SETTINGS[solver]
    if solver == "simulated_annealing":
        from dwave.samplers import SimulatedAnnealingSampler

        start = time.perf_counter()
        result = SimulatedAnnealingSampler().sample(
            bqm, num_reads=num_reads, num_sweeps=settings["num_sweeps"],
            beta_schedule_type=settings["beta_schedule_type"], seed=seed,
        )
    elif solver == "tabu":
        from dwave.samplers import TabuSampler

        start = time.perf_counter()
        result = TabuSampler().sample(bqm, num_reads=num_reads, timeout=settings["timeout_ms"], seed=seed)
    elif solver == "simulated_quantum_annealing":
        import openjij as oj

        start = time.perf_counter()
        result = oj.SQASampler().sample(
            bqm, num_reads=num_reads, num_sweeps=settings["num_sweeps"], trotter=settings["trotter"],
            seed=seed, num_threads=1,
        )
    else:
        raise ValueError(f"unknown sampler {solver!r}")
    seconds = time.perf_counter() - start
    return _reads(result, bqm.num_variables), seconds


class GurobiWeightedSum:
    """Solve weighted sums of the three objectives to optimality with Gurobi.

    The model is built once. ``f2`` is linear in ``y_ij >= 1 - x_i - x_j``, the
    indicator that pipe ``(i, j)`` has no sensor at either end, and each call only
    changes the objective. Gurobi runs on one thread with a zero optimality gap
    and an optimality tolerance of 1e-9. The scaled weighted sum lies in
    ``[0, 1]``, so it is multiplied by 1000 before solving. Without that factor a
    few answers on the larger networks were up to 1e-6 above the optimum, and
    such answers can be unsupported points.
    """

    def __init__(self, objectives: SensorObjectives) -> None:
        import gurobipy as gp

        self.objectives = objectives
        settings = SETTINGS["gurobi"]
        self.objective_scale = settings["objective_scale"]
        self.env = gp.Env(params={
            "OutputFlag": 0, "Threads": settings["threads"], "MIPGap": settings["mip_gap"],
            "OptimalityTol": settings["optimality_tol"],
        })
        self.model = gp.Model(env=self.env)
        n = objectives.num_nodes
        self.x = self.model.addMVar(n, vtype=gp.GRB.BINARY)
        self.y = self.model.addMVar(len(objectives.edges), lb=0.0, ub=1.0)
        edges = objectives.edges
        self.model.addConstr(self.y >= 1 - self.x[edges[:, 0]] - self.x[edges[:, 1]])
        self.time_limited = 0

    def solve(self, weighting: np.ndarray, time_limit: float | None = None) -> tuple[np.ndarray, float]:
        """Return the best placement of one weighted sum as a 1 x n matrix, and the solve seconds.

        ``time_limit`` caps the seconds of this solve, so one hard weighting cannot run past
        the budget of a run. A solve stopped by it returns a 0 x n matrix, even when it has
        an incumbent, because an incumbent that is not proven optimal may be an unsupported
        point. ``self.time_limited`` counts the solves it stopped.
        """
        import gurobipy as gp

        _, scale = objective_scale(self.objectives)
        l1, l2, l3 = self.objective_scale * scaled_weights(weighting, scale)
        self.model.setObjective(
            (l1 * self.objectives.costs + l3) @ self.x + (l2 * self.objectives.weights) @ self.y,
            gp.GRB.MINIMIZE,
        )
        self.model.Params.TimeLimit = gp.GRB.INFINITY if time_limit is None else max(0.0, time_limit)
        start = time.perf_counter()
        self.model.optimize()
        seconds = time.perf_counter() - start
        if self.model.Status == gp.GRB.TIME_LIMIT:
            self.time_limited += 1
            return np.empty((0, self.objectives.num_nodes), dtype=np.int8), seconds
        if self.model.Status != gp.GRB.OPTIMAL:
            raise RuntimeError(f"Gurobi status {self.model.Status}")
        return (self.x.X > 0.5).astype(np.int8)[None, :], seconds

    def close(self) -> None:
        self.model.dispose()
        self.env.dispose()


class Archive:
    """The nondominated objective vectors found so far, each with one placement."""

    def __init__(self, num_nodes: int) -> None:
        self.points = np.empty((0, 3))
        self.placements = np.empty((0, num_nodes), dtype=np.int8)

    def add(self, points: np.ndarray, placements: np.ndarray) -> None:
        """Merge new samples and keep only the nondominated ones, one placement per objective vector.

        The result equals ``nondominated_mask`` applied to the archive followed by the new
        points. The archive is already nondominated, so only the new points are compared
        with it and with each other. That costs about m K comparisons for m new points and
        K archived ones, instead of K squared for filtering the merged set again.
        """
        points = np.asarray(points, dtype=float)
        if not len(points):
            return
        new = nondominated_mask(points)
        points, placements = points[new], placements[new]
        if len(self.points):
            old, fresh = _rounded(self.points), _rounded(points)
            covered = np.array([np.all(old <= row, axis=1).any() for row in fresh])
            points, placements, fresh = points[~covered], placements[~covered], fresh[~covered]
            beaten = np.zeros(len(old), dtype=bool)
            for row in fresh:
                beaten |= np.all(row <= old, axis=1) & np.any(row < old, axis=1)
            self.points, self.placements = self.points[~beaten], self.placements[~beaten]
        self.points = np.vstack([self.points, points])
        self.placements = np.vstack([self.placements, placements])


def _keys(points: np.ndarray) -> set[tuple[float, ...]]:
    return {tuple(row) for row in np.round(points, DECIMALS)}


def load_front(name: str, fronts_dir: Path = FRONTS_DIR) -> dict[str, Any] | None:
    """Return the exact front record of a network, or None when there is none."""
    path = fronts_dir / f"{name}.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def instance_path(name: str) -> Path:
    """Return one ``wdn_*`` instance file of a network, such as ``apulia_24nodes``."""
    matches = sorted(INSTANCE_DIR.glob(f"wdn_{name}_*cap.json"))
    if not matches:
        raise FileNotFoundError(f"no instance of {name}")
    return matches[0]


def run_seed(name: str, solver: str, index: int) -> int:
    """Return the seed of one weighting, fixed by the network, the solver and the weighting index."""
    return zlib.crc32(f"{name}_{solver}_{index}".encode()) % (2**31)


def sample_front(
    name: str,
    solver: str,
    time_limit: float = DEFAULT_TIME_LIMIT,
    num_reads: int = DEFAULT_READS,
    weighting_seed: int = 0,
    max_weightings: int = MAX_WEIGHTINGS,
    fronts_dir: Path = FRONTS_DIR,
) -> dict[str, Any]:
    """Sample random weightings of one network with one solver until the time limit.

    Every solver sees the same sequence of weightings. Gurobi returns one placement
    per weighting, the samplers ``num_reads`` each. A new weighting starts only
    when the mean time of a weighting so far still fits in what is left of the
    limit, so the solver time never runs far past it. ``max_weightings`` caps the
    number of weightings.

    Returns:
        The run record with its settings, the trace of solver time, weightings and
        hypervolume at each time mark and at the end, and the final nondominated
        points with one placement each.
    """
    objectives = sensor_objectives(json.loads(instance_path(name).read_text(encoding="utf-8")))
    reference = objectives.reference_point()
    ideal, scale = objective_scale(objectives)
    box = float(np.prod(scale))
    front = load_front(name, fronts_dir)
    if front is not None:
        exact = np.array([point["objectives"] for point in front["points"]])
        exact_keys = _keys(exact)
        supported_keys = _keys(exact[[point["supported"] for point in front["points"]]])
        exact_hypervolume = float(front["hypervolume"])
    stream = weighting_stream(weighting_seed)
    archive = Archive(objectives.num_nodes)
    gurobi = GurobiWeightedSum(objectives) if solver == "gurobi" else None
    marks = [fraction * time_limit for fraction in TIME_MARKS]
    trace: list[dict[str, Any]] = []
    seconds, reads, index = 0.0, 0, 0

    def record_trace() -> None:
        volume = hypervolume(archive.points, reference)
        entry = {
            "weightings": index, "reads": reads, "seconds": seconds, "points": len(archive.points),
            "hypervolume": volume, "normalized_hypervolume": volume / box,
        }
        if front is not None:
            found = _keys(archive.points)
            entry.update({
                "hypervolume_ratio": volume / exact_hypervolume,
                "exact_points_found": len(found & exact_keys),
                "supported_points_found": len(found & supported_keys),
            })
        trace.append(entry)

    try:
        while index < max_weightings and (index == 0 or seconds + seconds / index <= time_limit):
            weighting = next(stream)
            index += 1
            if gurobi is not None:
                placements, elapsed = gurobi.solve(weighting, time_limit - seconds)
            else:
                bqm = binary_quadratic_model(objectives, weighting)
                placements, elapsed = sample_weighting(solver, bqm, num_reads, run_seed(name, solver, index))
            seconds += elapsed
            reads += len(placements)
            archive.add(objectives.evaluate_many(placements), placements)
            if marks and seconds >= marks[0]:
                while marks and seconds >= marks[0]:
                    marks.pop(0)
                record_trace()
        if not trace or trace[-1]["weightings"] != index:
            record_trace()
        time_limited = gurobi.time_limited if gurobi is not None else 0
    finally:
        if gurobi is not None:
            gurobi.close()
    order = np.lexsort(archive.points.T[::-1])
    record: dict[str, Any] = {
        "network": name,
        "instance_file": instance_path(name).name,
        "solver": solver,
        "settings": {**SETTINGS[solver], "num_reads": 1 if solver == "gurobi" else num_reads,
                     "threads": 1, "time_limit_seconds": time_limit, "max_weightings": max_weightings},
        "num_weightings": index,
        "time_limited_solves": time_limited,
        "weighting_seed": weighting_seed,
        "num_nodes": objectives.num_nodes,
        "reference_point": reference.tolist(),
        "ideal_point": ideal.tolist(),
        "trace": trace,
        "points": [
            {"objectives": [round(float(v), DECIMALS) for v in archive.points[k]],
             "sensors": np.flatnonzero(archive.placements[k]).tolist()}
            for k in order
        ],
    }
    if front is not None:
        record.update({
            "exact_front_points": len(exact_keys), "exact_supported_points": len(supported_keys),
            "exact_hypervolume": exact_hypervolume,
        })
    return record


def versions() -> dict[str, str | None]:
    found: dict[str, str | None] = {"python": platform.python_version()}
    for package in PACKAGES:
        try:
            found[package] = version(package)
        except PackageNotFoundError:
            found[package] = None
    return found


def _run(task: tuple) -> dict[str, Any]:
    name, solver, time_limit, num_reads, out, workers = task
    load = list(os.getloadavg())
    record = sample_front(name, solver, time_limit, num_reads)
    record["environment"] = {"versions": versions(), "workers": workers, "load_average_at_start": load}
    write_points_json(Path(out, f"{name}_{solver}.json"), record)
    final = record["trace"][-1]
    print(f"{name} {solver}: {final['points']} points, normalized HV {final['normalized_hypervolume']:.4f}, "
          f"{final['weightings']} weightings, {final['seconds']:.1f} s", flush=True)
    return {key: value for key, value in record.items() if key != "points"}


def main(argv: list[str] | None = None) -> None:
    """Sample every network with every solver from the command line."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--networks", nargs="+", default=list(NETWORKS))
    parser.add_argument("--solvers", nargs="+", default=list(SOLVERS), choices=SOLVERS)
    parser.add_argument("--time-limit", type=float, default=DEFAULT_TIME_LIMIT,
                        help="solver seconds per network, the same for every solver")
    parser.add_argument("--reads", type=int, default=DEFAULT_READS)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--out", type=Path, default=RESULTS_DIR)
    args = parser.parse_args(argv)

    args.out.mkdir(parents=True, exist_ok=True)
    tasks = [(name, solver, args.time_limit, args.reads, str(args.out), args.workers)
             for name in args.networks for solver in args.solvers]
    tasks.sort(key=lambda task: int(task[0].split("_")[-1][:-5]), reverse=True)
    if args.workers > 1:
        with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
            records = list(pool.map(_run, tasks))
    else:
        records = [_run(task) for task in tasks]
    summary_path = args.out / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
    summary.setdefault("runs", {})
    summary.pop("settings", None)  # each run stores its own settings and environment
    for record in records:
        summary["runs"][f"{record['network']}_{record['solver']}"] = record
    summary_path.write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
