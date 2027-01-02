"""Three-objective sensor placement and its exact Pareto fronts.

The ``wdn_*`` instances minimize ``f1 + f2`` under a sensor budget, where
``f1 = sum_i c_i x_i`` is the cost of the junctions with a sensor and
``f2 = sum_(i,j) w_ij (1 - x_i)(1 - x_j)`` is the edge betweenness of the pipes
with no sensor at either end. Following Kotil et al., "Quantum approximate
multi-objective optimization", Nat. Comput. Sci. 5, 1168-1177 (2025), this module
treats these two terms and ``f3 = sum_i x_i``, the number of sensors, as three
objectives. Each is a QUBO on the same variables, so every weighted sum is a QUBO
whose couplings sit on the pipes, and the budget needs no penalty.

``exact_pareto_front`` enumerates the Pareto front with the epsilon-constraint
method and Gurobi. For each sensor count ``k`` it minimizes ``f1`` and then ``f2``,
lowers the bound on ``f2`` just below the point it found and repeats until the
model is infeasible. Points dominated by a point with fewer sensors are then
removed. ``brute_force_front`` enumerates every placement and checks it on small
networks.

Run from the repository root (needs ``numpy``, ``scipy`` and ``gurobipy``)::

    python -m qkp.multiobjective

It writes the front of every network with 12 to 45 junctions to
``qkp/results/pareto_fronts/`` with a ``summary.json``. The fronts are exact, so
they do not depend on the machine, but the recorded times do.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import time
import warnings
from dataclasses import dataclass
from functools import partial
from importlib.metadata import version
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator

# One thread for BLAS and OpenMP in this process and in the spawned workers, which would
# otherwise compete for the same cores. NumPy reads these variables once, when it is first
# imported, so they are set before importing it.
ONE_THREAD = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
for _name in ONE_THREAD:
    os.environ[_name] = "1"

import numpy as np  # noqa: E402

INSTANCE_DIR = Path(__file__).parent / "instances"
RESULTS_DIR = Path(__file__).parent / "results" / "pareto_fronts"
OBJECTIVE_NAMES = ("node cost", "betweenness of unmonitored pipes", "number of sensors")

# Objective vectors are compared after rounding to this many decimals, so that
# placements whose objectives differ only by floating-point noise count as equal.
DECIMALS = 8
# The epsilon-constraint step. Two front points with the same sensor count must
# differ by more than this in f2. Nothing guarantees that in general, and the
# brute-force tests confirm it only on networks of at most BRUTE_FORCE_MAX_NODES.
DEFAULT_DELTA = 1e-6
# A point is supported when some weighting with every weight above this, after
# scaling each objective by its reference value, makes it optimal.
SUPPORT_TOL = 1e-7
# Feasibility tolerance of the supported-point programs, and of the check of their weights.
SUPPORT_LP_TOL = 1e-10
BRUTE_FORCE_MAX_NODES = 24
# A solve that Gurobi stops without proving optimal or infeasible is retried this
# many times from scratch, each with a new random seed, before the front fails.
SOLVE_RETRIES = 3


@dataclass(frozen=True)
class SensorObjectives:
    """The three sensor-placement objectives of one network.

    Attributes:
        network: Network name.
        items: Junction names. Junction ``i`` is variable ``x_i``.
        costs: Junction costs ``c_i``, shape ``(n,)``.
        edges: Pipes as index pairs ``(i, j)`` with ``i < j``, shape ``(m, 2)``.
        weights: Pipe weights ``w_ij``, the edge betweenness, shape ``(m,)``.
    """

    network: str
    items: tuple[str, ...]
    costs: np.ndarray
    edges: np.ndarray
    weights: np.ndarray

    @property
    def num_nodes(self) -> int:
        """Number of junctions ``n``."""
        return len(self.costs)

    def fingerprint(self) -> str:
        """Return a SHA-256 of the junctions, costs, pipes and pipe weights.

        It is the same on every machine and changes with any of the four, so a
        saved result can say which network it belongs to. The network's name is
        left out, because it does not change the front.
        """
        digest = hashlib.sha256(json.dumps([str(item) for item in self.items]).encode("utf-8"))
        for values, kind in ((self.costs, "<f8"), (self.edges, "<i8"), (self.weights, "<f8")):
            array = np.ascontiguousarray(values, dtype=kind)
            digest.update(str(array.shape).encode("ascii"))
            digest.update(array.tobytes())
        return digest.hexdigest()

    def incident_weights(self) -> np.ndarray:
        """Return ``W_i``, the summed weight of the pipes at each junction."""
        incident = np.zeros(self.num_nodes)
        np.add.at(incident, self.edges[:, 0], self.weights)
        np.add.at(incident, self.edges[:, 1], self.weights)
        return incident

    def evaluate(self, x: np.ndarray) -> np.ndarray:
        """Return ``(f1, f2, f3)`` of one placement given as a 0/1 vector."""
        return self.evaluate_many(np.asarray(x)[None, :])[0]

    def evaluate_many(self, placements: np.ndarray) -> np.ndarray:
        """Return the objective vectors of the rows of a 0/1 matrix, shape ``(N, 3)``."""
        placed = np.asarray(placements, dtype=float)
        free = 1.0 - placed
        f1 = placed @ self.costs
        f2 = (free[:, self.edges[:, 0]] * free[:, self.edges[:, 1]]) @ self.weights
        return np.column_stack([f1, f2, placed.sum(axis=1)])

    def reference_point(self) -> np.ndarray:
        """Return the individual maxima ``(sum_i max(c_i, 0), sum_(i,j) w_ij, n)``.

        No placement exceeds this point in any objective. A junction with a
        negative demand, an inflow in EPANET, has a negative cost, so the largest
        ``f1`` sums only the positive costs.
        """
        return np.array(
            [np.clip(self.costs, 0.0, None).sum(), self.weights.sum(), float(self.num_nodes)]
        )

    def ideal_point(self) -> np.ndarray:
        """Return the individual minima ``(sum_i min(c_i, 0), 0, 0)``.

        With ``reference_point`` it bounds the objective space, so
        ``hypervolume / prod(reference_point() - ideal_point())`` lies in ``[0, 1]``.
        """
        return np.array([np.clip(self.costs, None, 0.0).sum(), 0.0, 0.0])


def sensor_objectives(instance: dict[str, Any]) -> SensorObjectives:
    """Split a ``wdn_*`` QKP instance into its three objectives.

    The instance stores ``f1 + f2`` expanded as ``constant + sum_i values_i x_i +
    sum_(i,j) w_ij x_i x_j`` with ``values_i = c_i - W_i``, where ``W_i`` is the
    summed weight of the pipes at junction ``i``. So ``w_ij`` is the quadratic
    value and ``c_i = values_i + W_i``.

    Args:
        instance: A sensor-placement instance in the ``qkp/instances`` format.

    Returns:
        The costs, pipes and pipe weights of the network.

    Raises:
        ValueError: If the instance is not a minimizing sensor-placement instance
            or its constant is not the total pipe weight.
    """
    if instance.get("family") != "wdn_sensor_placement" or instance.get("sense") != "minimize":
        raise ValueError("Not a minimizing sensor-placement instance")
    num_nodes = len(instance["values"])
    terms = instance.get("quadratic_values", [])
    edges = np.array([term["items"] for term in terms], dtype=int).reshape(-1, 2)
    weights = np.array([term["value"] for term in terms], dtype=float)
    if not np.isclose(instance.get("constant", 0.0), weights.sum(), rtol=1e-12, atol=1e-12):
        raise ValueError("The constant is not the total pipe weight")
    objectives = SensorObjectives(
        network=instance.get("network", ""),
        items=tuple(instance.get("items", [str(i) for i in range(num_nodes)])),
        costs=np.zeros(num_nodes),
        edges=np.sort(edges, axis=1),
        weights=weights,
    )
    costs = np.asarray(instance["values"], dtype=float) + objectives.incident_weights()
    return SensorObjectives(
        network=objectives.network,
        items=objectives.items,
        costs=costs,
        edges=objectives.edges,
        weights=weights,
    )


def weighted_qubo(
    objectives: SensorObjectives, weighting: tuple[float, float, float]
) -> tuple[np.ndarray, np.ndarray, float]:
    """Return the QUBO of ``l1 f1 + l2 f2 + l3 f3`` for ``weighting = (l1, l2, l3)``.

    Since ``(1 - x_i)(1 - x_j) = 1 - x_i - x_j + x_i x_j``, the weighted sum is
    ``l2 sum w + sum_i (l1 c_i - l2 W_i + l3) x_i + sum_(i,j) l2 w_ij x_i x_j``.

    Args:
        objectives: The network's objectives.
        weighting: The weights ``(l1, l2, l3)``.

    Returns:
        The coefficient of each ``x_i``, the coefficient of ``x_i x_j`` for each
        pipe in ``objectives.edges`` order, and the constant.
    """
    l1, l2, l3 = (float(value) for value in weighting)
    linear = l1 * objectives.costs - l2 * objectives.incident_weights() + l3
    return linear, l2 * objectives.weights, l2 * float(objectives.weights.sum())


def _rounded(values: np.ndarray) -> np.ndarray:
    return np.round(np.asarray(values, dtype=float), DECIMALS)


def nondominated_mask(points: np.ndarray) -> np.ndarray:
    """Return which rows of ``points`` no other row dominates, one per objective vector.

    Rows are compared after rounding to ``DECIMALS`` decimals. Of several equal
    rows only the first is kept.

    Args:
        points: Objective vectors to minimize, shape ``(N, d)``.

    Returns:
        A boolean mask of shape ``(N,)``.
    """
    rounded = _rounded(points)
    if rounded.ndim == 2 and rounded.shape[1] == 3:
        return _nondominated_mask_3d(rounded)
    return _nondominated_mask_pairwise(rounded)


def _nondominated_mask_pairwise(rounded: np.ndarray) -> np.ndarray:
    """``nondominated_mask`` by comparing every row with every other, in ``O(N^2)``."""
    keep = np.zeros(len(rounded), dtype=bool)
    if not len(rounded):
        return keep
    _, first = np.unique(rounded, axis=0, return_index=True)
    keep[first] = True
    for i in np.flatnonzero(keep):
        no_worse = np.all(rounded <= rounded[i], axis=1)
        better = np.any(rounded < rounded[i], axis=1)
        if np.any(no_worse & better):
            keep[i] = False
    return keep


def _nondominated_mask_3d(rounded: np.ndarray) -> np.ndarray:
    """``nondominated_mask`` for three objectives in ``O(N log N)``.

    After a stable lexicographic sort on ``(f1, f2, f3)``, a row is dominated or
    repeats an earlier equal row exactly when some earlier row is no worse in
    ``f2`` and ``f3``. A Fenwick tree over the ranks of ``f3`` keeps the least
    ``f2`` of the rows seen so far at or below each rank. Large fronts, such as
    Modena's, need this, because the pairwise filter is quadratic.
    """
    keep = np.zeros(len(rounded), dtype=bool)
    order = np.lexsort((rounded[:, 2], rounded[:, 1], rounded[:, 0]))
    levels = np.unique(rounded[:, 2])
    ranks = np.searchsorted(levels, rounded[:, 2])
    tree = [np.inf] * (len(levels) + 1)
    for i in order:
        f2, rank = rounded[i, 1], int(ranks[i]) + 1
        least, j = np.inf, rank
        while j > 0:
            least = min(least, tree[j])
            j -= j & -j
        keep[i] = least > f2
        while rank < len(tree):
            if f2 < tree[rank]:
                tree[rank] = f2
            rank += rank & -rank
    return keep


def _sorted_front(points: np.ndarray, placements: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    order = np.lexsort((points[:, 1], points[:, 0], points[:, 2]))
    return points[order], placements[order].astype(np.int8)


def brute_force_front(
    objectives: SensorObjectives, max_nodes: int = BRUTE_FORCE_MAX_NODES
) -> tuple[np.ndarray, np.ndarray]:
    """Return the Pareto front by enumerating every placement.

    Each block of placements is reduced to its two-objective front for every
    sensor count before the final filter, so memory stays small.

    Args:
        objectives: The network's objectives.
        max_nodes: Largest network to enumerate.

    Returns:
        The front's objective vectors, shape ``(P, 3)``, and one placement for
        each, shape ``(P, n)``, sorted by sensor count, then ``f1``.

    Raises:
        ValueError: If the network has more than ``max_nodes`` junctions.
    """
    n = objectives.num_nodes
    if n > max_nodes:
        raise ValueError(f"{n} junctions is more than the limit of {max_nodes}")
    costs, incident = objectives.costs, objectives.incident_weights()
    total_weight = float(objectives.weights.sum())
    bits = np.arange(n, dtype=np.int64)
    block = 1 << min(n, 17)
    kept_points, kept_codes = [], []
    for start in range(0, 1 << n, block):
        codes = np.arange(start, min(start + block, 1 << n), dtype=np.int64)
        placed = ((codes[:, None] >> bits) & 1).astype(np.int8)
        f1 = placed @ costs
        f2 = total_weight - placed @ incident
        for (i, j), weight in zip(objectives.edges, objectives.weights):
            f2 = f2 + weight * (placed[:, i] & placed[:, j])
        f3 = placed.sum(axis=1)
        r1, r2 = _rounded(f1), _rounded(f2)
        for k in np.unique(f3):
            index = np.flatnonzero(f3 == k)
            order = index[np.lexsort((r2[index], r1[index]))]
            best_so_far = np.minimum.accumulate(r2[order])
            keep = np.ones(len(order), dtype=bool)
            keep[1:] = r2[order][1:] < best_so_far[:-1]
            chosen = order[keep]
            kept_points.append(np.column_stack([f1[chosen], f2[chosen], f3[chosen]]))
            kept_codes.append(codes[chosen])
    points = np.vstack(kept_points)
    codes = np.concatenate(kept_codes)
    mask = nondominated_mask(points)
    placements = (codes[mask][:, None] >> bits) & 1
    return _sorted_front(points[mask], placements)


def exact_pareto_front(
    objectives: SensorObjectives,
    delta: float = DEFAULT_DELTA,
    threads: int = 1,
    bound: str = "f2",
) -> tuple[np.ndarray, np.ndarray, int]:
    """Return the exact Pareto front from the epsilon-constraint method and Gurobi.

    ``f2`` is linearized with ``y_ij >= 1 - x_i - x_j`` and ``0 <= y_ij <= 1``,
    which is exact for 0/1 ``x`` because ``y_ij`` only enters bounds and
    objectives that it pushes down. With ``bound="f2"``, for each sensor count
    ``k`` the model minimizes ``f1``, then ``f2`` with ``f1`` held at its minimum,
    records the placement, sets the bound ``f2 <= eps`` to its ``f2`` minus
    ``delta`` and repeats until it is infeasible. ``bound="f1"`` swaps the roles
    of ``f1`` and ``f2``, which reaches the same front along a different path.

    Every recorded placement is checked against its bounds with the exact
    objectives. Gurobi's tolerances let ``y`` sit slightly below its bound, so a
    ``delta`` far below the default can let a placement through that only
    tolerance admits. That raises an error instead of being recorded.

    Args:
        objectives: The network's objectives.
        delta: How far below the last point the bounded objective must be.
        threads: Gurobi threads.
        bound: The objective held by ``eps``, ``"f2"`` or ``"f1"``.

    Returns:
        The front's objective vectors, shape ``(P, 3)``, one placement for each,
        shape ``(P, n)``, sorted by sensor count, then ``f1``, and the number of
        MIP solves.

    Raises:
        ValueError: If ``delta`` is not positive or ``bound`` is unknown.
        RuntimeError: If Gurobi stops without proving a solve optimal or
            infeasible on the first try and on each of ``SOLVE_RETRIES``
            retries, or returns a placement outside its bounds. Each retry
            gives a ``RuntimeWarning`` and counts as a MIP solve.
    """
    points, placements, solves = [], [], 0
    for _, count_points, count_placements, count_solves, _ in count_fronts(
        objectives, range(objectives.num_nodes + 1), delta, threads, bound
    ):
        points.extend(count_points)
        placements.extend(count_placements)
        solves += count_solves
    points_array, placements_array = np.array(points), np.array(placements)
    mask = nondominated_mask(points_array)
    front, chosen = _sorted_front(points_array[mask], placements_array[mask])
    return front, chosen, solves


def _check_solve_arguments(delta: float, bound: str) -> None:
    """Raise a ValueError for a ``delta`` or ``bound`` that ``count_fronts`` cannot use."""
    if not delta > 0:
        raise ValueError("delta must be positive")
    if bound not in ("f1", "f2"):
        raise ValueError(f"Unknown bound {bound!r}")


def _count_path(folder: Path, k: int) -> Path:
    return folder / f"count_{k:04d}.npz"


def _count_settings(objectives: SensorObjectives, delta: float, bound: str) -> dict[str, np.ndarray]:
    """Return what every saved count records about its run, the solve settings and the network."""
    return {
        "settings": np.array([objectives.num_nodes, delta, 1.0 if bound == "f2" else 2.0]),
        "fingerprint": np.array(objectives.fingerprint()),
    }


def _check_saved_count(saved: Any, path: Path, expected: dict[str, np.ndarray]) -> None:
    """Raise a ValueError unless the saved count in ``path`` comes from the run ``expected`` describes."""
    if not np.array_equal(saved["settings"], expected["settings"]):
        raise ValueError(f"{path} was solved with other settings")
    if "fingerprint" not in saved or str(saved["fingerprint"]) != str(expected["fingerprint"]):
        raise ValueError(f"{path} was solved for another network, or does not say which")


def _solve_count(
    objectives: SensorObjectives, k: int, delta: float, threads: int, bound: str, folder: Path
) -> dict[str, Any]:
    """Solve one sensor count and save it to ``folder``, for ``parallel_pareto_front``."""
    start = time.perf_counter()
    [(_, points, placements, solves, retries)] = list(
        count_fronts(objectives, [k], delta, threads, bound)
    )
    seconds = time.perf_counter() - start
    path = _count_path(folder, k)
    unfinished = path.with_suffix(".partial")
    with unfinished.open("wb") as handle:
        np.savez_compressed(
            handle,
            points=points,
            placements=placements,
            solves=solves,
            retries=retries,
            seconds=seconds,
            **_count_settings(objectives, delta, bound),
        )
    # Renaming only a finished file means a stopped run never leaves half a count.
    os.replace(unfinished, path)
    return {"count": k, "points": len(points), "solves": solves, "retries": retries, "seconds": seconds}


def _solve_counts(
    objectives: SensorObjectives,
    counts: list[int],
    delta: float,
    threads: int,
    bound: str,
    folder: Path,
    workers: int,
) -> Iterator[tuple[int, Callable[[], dict[str, Any]]]]:
    """Yield each count with a call that returns its ``_solve_count`` record or raises its error."""
    if workers == 1:
        for k in counts:
            yield k, partial(_solve_count, objectives, k, delta, threads, bound, folder)
        return
    if not counts:
        return
    from concurrent.futures import ProcessPoolExecutor, as_completed
    from multiprocessing import get_context

    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
        futures = {
            pool.submit(_solve_count, objectives, k, delta, threads, bound, folder): k for k in counts
        }
        for future in as_completed(futures):
            yield futures[future], future.result


def parallel_pareto_front(
    objectives: SensorObjectives,
    folder: Path,
    workers: int = 1,
    delta: float = DEFAULT_DELTA,
    threads: int = 1,
    bound: str = "f2",
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Return ``exact_pareto_front`` solved one sensor count per process, resuming from saved counts.

    Each count is solved on its own Gurobi model in one of ``workers`` processes,
    or in this process when ``workers`` is 1, and saved to ``folder`` as soon as
    it is done. A later call with the same folder solves only the counts that are
    missing, so a stopped run loses at most the counts in progress. Each saved
    count records its settings and a fingerprint of the network, and all of them
    are checked before anything is solved. The fronts are the same as from
    ``exact_pareto_front``, though a point with ties can come with a different
    placement.

    Args:
        objectives: The network's objectives.
        folder: Where each count is saved.
        workers: Processes to solve counts in.
        delta: How far below the last point the bounded objective must be.
        threads: Gurobi threads in each process.
        bound: The objective held by ``eps``, ``"f2"`` or ``"f1"``.

    Returns:
        The front and its placements as from ``exact_pareto_front`` and a record
        of the solves, retries and seconds, summed over the counts, and the
        counts solved by this call.

    Raises:
        ValueError: If ``delta``, ``bound`` or ``workers`` is invalid, or a saved
            count was solved with other settings or for another network. Nothing
            is solved or written then.
        RuntimeError: If any count fails. The counts that finished stay saved.
    """
    _check_solve_arguments(delta, bound)
    if workers < 1:
        raise ValueError("workers must be at least 1")
    n = objectives.num_nodes
    expected = _count_settings(objectives, delta, bound)
    folder.mkdir(parents=True, exist_ok=True)
    # Check every saved count first, so a folder from another run is refused before
    # new counts are solved and mixed into it.
    for path in sorted(folder.glob("count_*.npz")):
        with np.load(path) as saved:
            _check_saved_count(saved, path, expected)
    missing = [k for k in range(n + 1) if not _count_path(folder, k).exists()]
    # The middle counts have the longest fronts, so they start first.
    missing.sort(key=lambda k: abs(k - n // 3))
    failures = {}
    solved = _solve_counts(objectives, missing, delta, threads, bound, folder, workers)
    for done, (k, result) in enumerate(solved, 1):
        try:
            info = result()
        except Exception as error:  # noqa: BLE001 - reported together below
            failures[k] = repr(error)
            print(f"[{done}/{len(missing)}] {k} sensors failed: {error!r}", flush=True)
            continue
        print(
            f"[{done}/{len(missing)}] {k} sensors: {info['points']} points, "
            f"{info['solves']} solves, {info['retries']} retries, {info['seconds']:.1f} s",
            flush=True,
        )
    if failures:
        raise RuntimeError(f"Counts {sorted(failures)} failed: {failures}")
    points, placements, record = [], [], {"mip_solves": 0, "solve_retries": 0, "seconds": 0.0}
    for k in range(n + 1):
        path = _count_path(folder, k)
        with np.load(path) as saved:
            _check_saved_count(saved, path, expected)
            points.append(saved["points"])
            placements.append(saved["placements"])
            record["mip_solves"] += int(saved["solves"])
            record["solve_retries"] += int(saved["retries"])
            record["seconds"] += float(saved["seconds"])
    record["counts_solved_now"] = len(missing)
    points_array, placements_array = np.concatenate(points), np.concatenate(placements)
    mask = nondominated_mask(points_array)
    front, chosen = _sorted_front(points_array[mask], placements_array[mask])
    return front, chosen, record


def hypervolume_2d(points: np.ndarray, reference: np.ndarray) -> float:
    """Return the area that ``points`` dominate inside the box below ``reference``."""
    inside = points[np.all(points < reference, axis=1)]
    area, lowest = 0.0, float(reference[1])
    for f1, f2 in inside[np.lexsort((inside[:, 1], inside[:, 0]))]:
        if f2 < lowest:
            area += (reference[0] - f1) * (lowest - f2)
            lowest = f2
    return float(area)


def hypervolume(points: np.ndarray, reference: np.ndarray) -> float:
    """Return the volume that three-objective ``points`` dominate below ``reference``.

    The volume is swept along the third objective. Between two consecutive
    third-objective values it is a prism whose base is the two-objective area of
    the points at or below the lower value.

    Args:
        points: Objective vectors to minimize, shape ``(N, 3)``.
        reference: Reference point, shape ``(3,)``. Points not strictly below it
            in every objective add nothing.

    Returns:
        The hypervolume.
    """
    points = np.asarray(points, dtype=float).reshape(-1, 3)
    reference = np.asarray(reference, dtype=float)
    inside = points[np.all(points < reference, axis=1)]
    if not len(inside):
        return 0.0
    levels = np.unique(inside[:, 2])
    tops = np.append(levels[1:], reference[2])
    return float(
        sum(
            (top - level) * hypervolume_2d(inside[inside[:, 2] <= level][:, :2], reference[:2])
            for level, top in zip(levels, tops)
        )
    )


def supported_mask(
    points: np.ndarray,
    reference: np.ndarray,
    ideal: np.ndarray | None = None,
    workers: int = 1,
) -> np.ndarray:
    """Return which front points minimize some weighted sum with every weight positive.

    For each point ``p`` a linear program maximizes ``t`` over weights ``l`` with
    ``l >= t``, ``sum(l) = 1`` and ``l . (p - q) <= 0`` for every front point
    ``q``, with each objective scaled to ``[0, 1]`` between ``ideal`` and
    ``reference``. The point is supported when the best ``t`` exceeds
    ``SUPPORT_TOL``. These are the points a weighted-sum method can find, the
    convex-hull points of the front.

    A linear function is smallest over the front at a vertex of its convex hull,
    so each program only compares ``p`` with the hull's vertices. That keeps the
    programs small on fronts with hundreds of thousands of points. Each point the
    small program flags is then checked against every front point with the
    weights it found, and solved against every point when that check fails. A
    program with fewer rows has an optimum at least as large, so a point it does
    not flag is not supported either.

    Args:
        points: The front's objective vectors, shape ``(P, 3)``.
        reference: The individual maxima, shape ``(3,)``.
        ideal: The individual minima, shape ``(3,)``. Zero when not given.
        workers: Processes to split the points over. Each point's program is
            the same either way, so the mask is too.

    Returns:
        A boolean mask of shape ``(P,)``.
    """
    reference = np.asarray(reference, dtype=float)
    ideal = np.zeros_like(reference) if ideal is None else np.asarray(ideal, dtype=float)
    span = reference - ideal
    # An objective with a zero range is the same at every point, so any positive scale leaves it at 0.
    scaled = (np.asarray(points, dtype=float) - ideal) / np.where(span > 0, span, 1.0)
    against = scaled[_hull_vertices(scaled)]
    rows = np.arange(len(scaled))
    if workers == 1 or len(scaled) < 2:
        supported, weights = _supported_rows(against, scaled[rows])
    else:
        from concurrent.futures import ProcessPoolExecutor
        from multiprocessing import get_context

        chunks = np.array_split(rows, 4 * workers)
        with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
            parts = list(pool.map(_supported_rows, [against] * len(chunks), [scaled[c] for c in chunks]))
        supported = np.concatenate([part[0] for part in parts])
        weights = np.vstack([part[1] for part in parts])
    for i in np.flatnonzero(supported):
        if np.max((scaled[i] - scaled) @ weights[i]) > SUPPORT_LP_TOL:
            supported[i] = _supported_rows(scaled, scaled[i : i + 1])[0][0]
    return supported


def _hull_vertices(scaled: np.ndarray) -> np.ndarray:
    """Indices of the convex-hull vertices of ``scaled``, or of every point when the hull is flat."""
    if len(scaled) <= scaled.shape[1] + 1:
        return np.arange(len(scaled))
    from scipy.spatial import ConvexHull, QhullError

    try:
        return np.sort(ConvexHull(scaled).vertices)
    except QhullError:
        # Fewer than three dimensions' worth of spread, such as one sensor count.
        return np.arange(len(scaled))


def _supported_rows(against: np.ndarray, targets: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``supported_mask`` of the scaled points ``targets``, each compared with every row of ``against``.

    Returns the mask and, for each target, the weights its program found.
    """
    from scipy.optimize import linprog

    dims = against.shape[1]
    cost = np.zeros(dims + 1)
    cost[-1] = -1.0
    floor = np.hstack([-np.eye(dims), np.ones((dims, 1))])
    total = np.append(np.ones(dims), 0.0)[None, :]
    bounds = [(0.0, 1.0)] * dims + [(None, 1.0)]
    supported = np.zeros(len(targets), dtype=bool)
    weights = np.zeros((len(targets), dims))
    for i, point in enumerate(targets):
        gaps = np.hstack([point - against, np.zeros((len(against), 1))])
        result = linprog(
            cost,
            A_ub=np.vstack([gaps, floor]),
            b_ub=np.zeros(len(against) + dims),
            A_eq=total,
            b_eq=[1.0],
            bounds=bounds,
            method="highs",
            # The default 1e-7 tolerances are as large as SUPPORT_TOL and can flag a
            # point that lies on the hull of its neighbours as supported.
            options={"primal_feasibility_tolerance": SUPPORT_LP_TOL, "dual_feasibility_tolerance": SUPPORT_LP_TOL},
        )
        if result.status not in (0, 2):  # 2 is infeasible, an unsupported point; others are failures
            raise RuntimeError(f"the supported-point program stopped with status {result.status}: {result.message}")
        supported[i] = result.status == 0 and -result.fun > SUPPORT_TOL
        if result.status == 0:
            weights[i] = result.x[:dims]
    return supported, weights


def count_fronts(
    objectives: SensorObjectives,
    counts: Iterable[int],
    delta: float = DEFAULT_DELTA,
    threads: int = 1,
    bound: str = "f2",
) -> Iterator[tuple[int, np.ndarray, np.ndarray, int, int]]:
    """Yield the epsilon-constraint points of each sensor count in ``counts``.

    This is the loop of ``exact_pareto_front`` for chosen counts, on one Gurobi
    model. The points of one count are nondominated among themselves in ``f1``
    and ``f2``, but a point with fewer sensors can still dominate them.

    Args:
        objectives: The network's objectives.
        counts: The sensor counts to solve.
        delta: How far below the last point the bounded objective must be.
        threads: Gurobi threads.
        bound: The objective held by ``eps``, ``"f2"`` or ``"f1"``.

    Yields:
        The count, its points, shape ``(P, 3)``, one placement for each, shape
        ``(P, n)``, its MIP solves and how many of them were retries.

    Raises:
        ValueError, RuntimeError: As ``exact_pareto_front``, once the first
            count is asked for.
    """
    _check_solve_arguments(delta, bound)
    import gurobipy as gp
    from gurobipy import GRB

    n, edges = objectives.num_nodes, objectives.edges
    with gp.Env(params={"OutputFlag": 0}) as env, gp.Model(env=env) as model:
        model.Params.Threads = threads
        model.Params.MIPGap = 0.0
        model.Params.FeasibilityTol = 1e-9
        model.Params.IntFeasTol = 1e-9
        model.Params.OptimalityTol = 1e-9
        # With FeasibilityTol at 1e-9 Gurobi can prove a wrong optimum on ZJ for a
        # step of 1e-7. The careful numerics avoid it.
        model.Params.NumericFocus = 3
        x = model.addVars(n, vtype=GRB.BINARY)
        y = model.addVars(len(edges), lb=0.0, ub=1.0)
        for e, (i, j) in enumerate(edges):
            model.addLConstr(y[e] + x[int(i)] + x[int(j)], GRB.GREATER_EQUAL, 1.0)
        f1 = gp.LinExpr(objectives.costs.tolist(), [x[i] for i in range(n)])
        f2 = gp.LinExpr(objectives.weights.tolist(), [y[e] for e in range(len(edges))])
        first, second = (f1, f2) if bound == "f2" else (f2, f1)
        first_index, second_index = (0, 1) if bound == "f2" else (1, 0)
        count = model.addLConstr(gp.quicksum(x.values()), GRB.EQUAL, 0.0)
        eps = model.addLConstr(second, GRB.LESS_EQUAL, GRB.INFINITY)
        hold = model.addLConstr(first, GRB.LESS_EQUAL, GRB.INFINITY)

        def solve(objective: gp.LinExpr, k: int) -> bool:
            nonlocal solves, retries
            model.setObjective(objective, GRB.MINIMIZE)
            for attempt in range(SOLVE_RETRIES + 1):
                if attempt:
                    # Start again from scratch on a new path through the search.
                    model.reset()
                    model.Params.Seed = attempt
                model.optimize()
                solves += 1
                status = model.Status
                if attempt:
                    model.Params.Seed = 0
                # Every variable is bounded, so INF_OR_UNBD means infeasible.
                if status in (GRB.INFEASIBLE, GRB.INF_OR_UNBD):
                    return False
                if status == GRB.OPTIMAL:
                    return True
                if attempt < SOLVE_RETRIES:
                    retries += 1
                    warnings.warn(
                        f"Gurobi stopped with status {status} at {k} sensors, retrying",
                        RuntimeWarning,
                        stacklevel=2,
                    )
            raise RuntimeError(
                f"Gurobi stopped with status {status} at {k} sensors after "
                f"{SOLVE_RETRIES} retries"
            )

        def above(value: float, limit: float, tol: float) -> bool:
            return value > limit + tol * (1.0 + abs(limit))

        for k in counts:
            count.RHS = k
            eps.RHS = GRB.INFINITY
            points, placements, solves, retries = [], [], 0, 0
            while True:
                hold.RHS = GRB.INFINITY
                if not solve(first, k):
                    break
                hold.RHS = model.ObjVal + 1e-9 * max(1.0, abs(model.ObjVal))
                if not solve(second, k):
                    raise RuntimeError("The second lexicographic solve was infeasible")
                placed = np.array([round(x[i].X) for i in range(n)], dtype=np.int8)
                point = objectives.evaluate(placed)
                if above(point[second_index], eps.RHS, 1e-12) or above(
                    point[first_index], hold.RHS, 1e-9
                ):
                    raise RuntimeError(
                        "Gurobi returned a placement outside its bounds, so delta is "
                        "too small for its tolerances"
                    )
                points.append(point)
                placements.append(placed)
                bound_next = point[second_index] - delta
                if not above(point[second_index], bound_next, 1e-12):
                    # The check above would let this placement through again, forever.
                    raise RuntimeError("delta is too small to move the bound past the last point")
                eps.RHS = bound_next
            yield (
                k,
                np.array(points, dtype=float).reshape(-1, 3),
                np.array(placements, dtype=np.int8).reshape(-1, n),
                solves,
                retries,
            )


def front_record(
    objectives: SensorObjectives,
    instance_file: str,
    points: np.ndarray,
    placements: np.ndarray,
    solver: dict[str, Any] | None = None,
    workers: int = 1,
) -> dict[str, Any]:
    """Return a JSON-serializable record of a front with its hypervolume.

    Args:
        objectives: The network's objectives.
        instance_file: Name of the instance file the objectives came from.
        points: The front's objective vectors.
        placements: One placement for each point.
        solver: Solver settings and counts to store with the front.
        workers: Processes for ``supported_mask``.

    Returns:
        The record written to ``qkp/results/pareto_fronts``. Its normalized
        hypervolume is None when an objective has a zero range, since the box
        between the individual minima and maxima then has no volume.
    """
    reference, ideal = objectives.reference_point(), objectives.ideal_point()
    supported = supported_mask(points, reference, ideal, workers)
    volume = hypervolume(points, reference)
    supported_volume = hypervolume(points[supported], reference)
    box = float(np.prod(reference - ideal))
    return {
        "network": objectives.network,
        "instance_file": instance_file,
        "num_nodes": objectives.num_nodes,
        "num_pipes": len(objectives.edges),
        "objectives": list(OBJECTIVE_NAMES),
        "negative_cost_nodes": int((objectives.costs < 0).sum()),
        "ideal_point": ideal.tolist(),
        "reference_point": reference.tolist(),
        "num_points": len(points),
        "num_supported": int(supported.sum()),
        "hypervolume": volume,
        "normalized_hypervolume": volume / box if box > 0 else None,
        "supported_hypervolume_fraction": supported_volume / volume if volume else 1.0,
        **({"solver": solver} if solver else {}),
        "points": [
            {
                "objectives": point.tolist(),
                "sensors": np.flatnonzero(placed).tolist(),
                "supported": bool(flag),
            }
            for point, placed, flag in zip(points, placements, supported)
        ],
    }


def network_instances(min_nodes: int, max_nodes: int) -> list[Path]:
    """Return one ``wdn_*`` instance file per network with ``min_nodes`` to ``max_nodes`` junctions."""
    chosen: dict[str, Path] = {}
    for path in sorted(INSTANCE_DIR.glob("wdn_*.json")):
        match = re.fullmatch(r"wdn_(.+)_(\d+)nodes_\d+cap", path.stem)
        if match and min_nodes <= int(match.group(2)) <= max_nodes:
            chosen.setdefault(f"{match.group(1)}_{match.group(2)}nodes", path)
    return [chosen[name] for name in sorted(chosen, key=lambda name: (int(name.split("_")[-1][:-5]), name))]


def front_name(instance_path: Path) -> str:
    """Return the results file stem of a network, such as ``apulia_24nodes``."""
    return re.sub(r"^wdn_|_\d+cap$", "", instance_path.stem)


def write_points_json(path: Path, record: dict[str, Any]) -> None:
    """Write a record as indented JSON with each entry of ``record["points"]`` on one line, so a diff stays readable."""
    head = {key: value for key, value in record.items() if key != "points"}
    lines = [json.dumps(point, separators=(",", ":")) for point in record["points"]]
    opening = json.dumps(head, indent=1)[:-2] + ",\n" if head else "{\n"
    text = opening + ' "points": [\n' + ",\n".join(lines) + "\n ]\n}\n"
    path.write_text(text, encoding="utf-8")


def main(argv: list[str] | None = None) -> None:
    """Compute and write the exact fronts from the command line."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--min-nodes", type=int, default=12)
    parser.add_argument("--max-nodes", type=int, default=45)
    parser.add_argument("--networks", nargs="*", help="Front names such as apulia_24nodes")
    parser.add_argument("--delta", type=float, default=DEFAULT_DELTA)
    parser.add_argument(
        "--bound", choices=("f2", "f1"), default="f2", help="Objective bounded at each step. Both give the same front"
    )
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--out", type=Path, default=RESULTS_DIR)
    parser.add_argument(
        "--checkpoints",
        type=Path,
        help="Save each sensor count to this folder and solve only the missing ones",
    )
    parser.add_argument("--workers", type=int, default=1, help="Processes, with --checkpoints")
    args = parser.parse_args(argv)
    if args.workers != 1 and args.checkpoints is None:
        parser.error("--workers needs --checkpoints")

    paths = network_instances(args.min_nodes, args.max_nodes)
    if args.networks:
        paths = [path for path in network_instances(1, 10**6) if front_name(path) in args.networks]
        unknown = sorted(set(args.networks) - {front_name(path) for path in paths})
        if unknown:
            parser.error(f"unknown networks {unknown}")
    args.out.mkdir(parents=True, exist_ok=True)
    summary_path = args.out / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
    for path in paths:
        objectives = sensor_objectives(json.loads(path.read_text(encoding="utf-8")))
        name = front_name(path)
        start = time.perf_counter()
        if args.checkpoints is None:
            points, placements, solves = exact_pareto_front(objectives, args.delta, args.threads, args.bound)
            seconds = time.perf_counter() - start
            counts = {"mip_solves": solves, "seconds": round(seconds, 2)}
        else:
            points, placements, counts = parallel_pareto_front(
                objectives, args.checkpoints / name, args.workers, args.delta, args.threads, args.bound
            )
            solves, seconds = counts["mip_solves"], counts["seconds"]
            counts = {
                **counts,
                "seconds": round(seconds, 2),
                "workers": args.workers,
                "wall_seconds": round(time.perf_counter() - start, 2),
            }
        solver = {
            "name": "gurobi",
            "version": version("gurobipy"),
            "threads": args.threads,
            "delta": args.delta,
            "bound": args.bound,
            **counts,
        }
        record = front_record(objectives, path.name, points, placements, solver, args.workers)
        write_points_json(args.out / f"{name}.json", record)
        summary[name] = {key: value for key, value in record.items() if key != "points"}
        volume = record["normalized_hypervolume"]  # None when an objective has a zero range
        print(
            f"{name}: {record['num_points']} points, {record['num_supported']} supported, "
            f"normalized HV {'n/a' if volume is None else format(volume, '.4f')}, {solves} solves, {seconds:.1f} s"
        )
    ordered = dict(sorted(summary.items(), key=lambda item: (item[1]["num_nodes"], item[0])))
    summary_path.write_text(json.dumps(ordered, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
