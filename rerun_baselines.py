"""Rerun the annealing baselines of issue #13 at the unconstrained and the binding budget.

For each network this script finds s*, the number of sensors Gurobi places with no budget, and solves the
placement problem with Gurobi at s* and at the binding budget floor(s*/2) (when it is at least 1), with
the equality and the inequality budget. It then samples the QUBO of every (budget, budget type, penalty)
with simulated annealing (dwave-neal), tabu search (dwave-tabu) and simulated quantum annealing (OpenJij
SQASampler), at two penalties: rho = 2, which the penalty note proves exact for every budget on these
networks, and the notebook's rule rho_nb = sum_i |c_i| + 1.

Every run writes one JSON file to the output folder (default logs/reruns), and the script writes
logs/reruns/gurobi.json with the optima and logs/reruns/summary.csv with one row per run, and logs/reruns/run_settings.json records the package
versions. A run records its seed and solver settings, the wall-clock time of the sample call, the fraction of feasible reads, the
best feasible objective and its gap to Gurobi, the distribution of the number of sensors, and TTS99 in
seconds for an optimal and for a feasible read.

A read is feasible when its node variables place exactly s sensors (equality budget) or at most s
(inequality budget); the slack bits of the inequality QUBO do not count. A read is optimal when it is
feasible and its objective f, computed from the node variables, is within OPT_TOL of the Gurobi optimum
of the same budget and budget type. TTS99 uses the time of one read, t = run time / number of reads.

Gurobi solves every budget twice (issue #34). The constrained model, with the budget as a constraint,
gives f*. Gurobi then minimizes the QUBO of every penalty under the time limit. A MIPSOL callback logs
every incumbent with Gurobi's runtime and the objective f computed from its node variables. Each solve
reports two times. The time to optimum is the first incumbent that meets the budget with f within OPT_TOL
of f*, which is the number to compare with the samplers' TTS. The time to proof is Gurobi's runtime when
it proves optimality, and None when the time limit stops it first, in which case the final MIP gap is
kept.

Every solver gets the same resources: one thread and the same time limit per run (--time-limit, 600 s by
default). Gurobi gets it as its time limit on the QUBO, and each sampler samples in chunks until it has
used the limit, so a fast sampler makes more reads. --num-reads caps the reads of a sampler run, for quick
checks. Run three at a time (--workers 3) on an otherwise idle machine, as the stored results were.

Usage:
    python rerun_baselines.py --gurobi-only --workers 3          # only gurobi.json, three QUBO solves at a time
    python rerun_baselines.py --reuse-gurobi --workers 3 --force # the samplers, against the stored gurobi.json
    python rerun_baselines.py --networks Apulia --solvers SimulatedAnnealing --num-reads 100 --time-limit 10 --out logs/try

A folder that already holds run files is refused, so a partial run cannot overwrite the committed
summary. --force first removes every run file in --out and then writes the new runs.

Needs gurobipy (with a license) for the optima and openjij for simulated quantum annealing.
"""

from __future__ import annotations

import argparse
import csv
import importlib.metadata
import json
import math
import os
import platform
import time
import zlib
from datetime import datetime, timezone
from multiprocessing import get_context
from pathlib import Path

# Every solver gets one thread. BLAS and OpenMP read these variables once, when NumPy is first imported,
# so set them before importing NumPy, and start the workers fresh (spawn) so that their NumPy reads them too.
ONE_THREAD = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
for _name in ONE_THREAD:
    os.environ[_name] = "1"

import numpy as np  # noqa: E402

from src.analysis import tts_99  # noqa: E402
from src.formulations import EQUALITY, INEQUALITY, build_Q_matrix, QUBO_dimod, slack_coefficients  # noqa: E402
from src.network import Construct_Graph, WDN_network_data, centrality  # noqa: E402

NETWORKS = ("Apulia", "Fossolo", "ZJ", "Modena", "Kentucky")
SOLVERS = ("SimulatedAnnealing", "TabuSearch", "SimulatedQuantumAnnealing")
BUDGET_TYPES = (EQUALITY, INEQUALITY)
PENALTIES = ("2", "nb")
OPT_TOL = 1e-6
CLOCK_ATTEMPTS = 3  # a QUBO solve that a clock jump spoils is run again, at most this many times in all
PACKAGES = ("numpy", "networkx", "dimod", "dwave-samplers", "dwave-neal", "dwave-tabu", "openjij", "gurobipy")


def load_network(city):
    """Return (G, nodes, c, edge_index, w) for a network: the graph, its node labels in the order of
    G.nodes() (the QUBO variable order), the node costs c and, for every pipe, the pair of node indices
    and the weight w, all as NumPy arrays."""
    coords, edges, water_consumption = WDN_network_data(city)
    G = Construct_Graph(city, coords, edges)
    VC, EB = centrality(G, water_consumption)
    nodes = list(G.nodes())
    index = {node: k for k, node in enumerate(nodes)}
    c = np.array([VC[node] for node in nodes], dtype=float)
    pairs = list(EB)
    edge_index = np.array([(index[i], index[j]) for i, j in pairs], dtype=int).reshape(-1, 2)
    w = np.array([EB[pair] for pair in pairs], dtype=float)
    return G, nodes, c, edge_index, w, VC, EB


def objective(X, c, edge_index, w):
    """Return f(x) = sum_i c_i x_i + sum_{ij} w_ij (1 - x_i)(1 - x_j) for every row x of the 0/1 matrix X."""
    X = np.asarray(X, dtype=float)
    unmonitored = (1 - X[:, edge_index[:, 0]]) * (1 - X[:, edge_index[:, 1]])
    return X @ c + unmonitored @ w


def penalty_value(label, c):
    """Return the penalty for a label: '2' gives 2.0, 'nb' the notebook rule sum_i |c_i| + 1."""
    if label == "2":
        return 2.0
    if label == "nb":
        return float(np.sum(np.abs(c)) + 1)
    raise ValueError(f"unknown penalty label {label!r}")


def summarize_reads(X, occurrences, n, s, budget, c, edge_index, w, f_star, run_time):
    """Summarize the reads of one run.

    X holds one read per row, with the node variables in columns 0 to n - 1 (slack bits after them are
    ignored), and occurrences how many times each row was read. f_star is the Gurobi optimum of the same
    budget and budget type, and run_time the wall-clock time of all reads, in seconds.
    """
    X = np.asarray(X)[:, :n]
    occurrences = np.asarray(occurrences, dtype=float)
    reads = occurrences.sum()
    sensors = X.sum(axis=1)
    feasible = sensors == s if budget == EQUALITY else sensors <= s
    f = objective(X, c, edge_index, w)
    optimal = feasible & (f <= f_star + OPT_TOL)
    p_fea = float(occurrences[feasible].sum() / reads)
    p_opt = float(occurrences[optimal].sum() / reads)
    best = float(f[feasible].min()) if feasible.any() else None
    single_read = run_time / reads
    counts = {}
    for k, m in zip(sensors.tolist(), occurrences.tolist()):
        counts[int(k)] = counts.get(int(k), 0) + int(m)
    return {
        "num_reads": int(reads),
        "feasible_fraction": p_fea,
        "optimal_fraction": p_opt,
        "best_feasible_objective": best,
        "gap_percent": None if best is None else (0.0 if best <= f_star + OPT_TOL else 100 * (best - f_star) / f_star),
        "time_per_read_seconds": single_read,
        "tts99_optimal_seconds": tts_99(single_read, p_opt),
        "tts99_feasible_seconds": tts_99(single_read, p_fea),
        "sensor_count_distribution": dict(sorted(counts.items())),
    }


def time_to_optimum(incumbents, f_star, tol=OPT_TOL):
    """Return the time of the first feasible incumbent whose objective f is within tol of f_star.

    incumbents is the log of _optimize_logged, in the order Gurobi found them. The answer is the time at
    which Gurobi first held an optimal placement, so a later incumbent, better or worse in f, never moves
    it. Returns None when no incumbent reached f_star."""
    for entry in incumbents:
        if entry["feasible"] and entry["f"] <= f_star + tol:
            return entry["time_seconds"]
    return None


class ClockJumpError(RuntimeError):
    """Gurobi's runtime and the monotonic clock disagree, as when the machine sleeps during a solve."""


def check_clock(runtime, monotonic_seconds):
    """Raise ClockJumpError when Gurobi's runtime and the monotonic clock differ by more than 1 s plus 5%.

    A laptop that sleeps or a virtual machine that pauses during a solve can move one clock and not the
    other, which would corrupt the solve's times and cut its time limit short."""
    if abs(runtime - monotonic_seconds) > 1.0 + 0.05 * monotonic_seconds:
        raise ClockJumpError(f"Gurobi ran {runtime:.1f} s but the monotonic clock moved {monotonic_seconds:.1f} s")


def incumbent_entry(node_values, runtime, energy, c, edge_index, w, s, budget):
    """Return the log entry of one incumbent: the Gurobi runtime and model objective (the energy, which for
    a QUBO includes the penalty), the objective f computed from the node values, the number of sensors and
    whether the placement meets the budget (s = None imposes no budget)."""
    x = np.asarray(node_values, dtype=float) > 0.5
    count = int(x.sum())
    return {
        "time_seconds": float(runtime),
        "energy": float(energy),
        "f": float(objective(x[None, :], c, edge_index, w)[0]),
        "sensors": count,
        "feasible": bool(s is None or (count == s if budget == EQUALITY else count <= s)),
    }


def _optimize_logged(model, variables, n, c, edge_index, w, s, budget):
    """Optimize a Gurobi model and return the log of its incumbents.

    variables are the model's binary variables with the n node variables first (slack bits after them are
    ignored). A MIPSOL callback records, for every new incumbent, the Gurobi runtime in seconds, the
    objective f computed from the node variables (not the penalized QUBO energy), the number of sensors
    and whether the placement meets the budget (s = None imposes no budget).

    Gurobi ignores errors raised in a callback, so the callback stops the solve at its first error, which
    is raised again after optimize(). Raises RuntimeError also when Gurobi ends with a solution that is
    not in the log."""
    import gurobipy as gp

    incumbents = []
    errors = []

    def log_incumbent(m, where):
        if where == gp.GRB.Callback.MIPSOL:
            try:
                incumbents.append(incumbent_entry(m.cbGetSolution(variables[:n]), m.cbGet(gp.GRB.Callback.RUNTIME),
                                                  m.cbGet(gp.GRB.Callback.MIPSOL_OBJ), c, edge_index, w, s, budget))
            except Exception as error:  # noqa: BLE001, raised again below
                errors.append(error)
                m.terminate()

    start = time.monotonic()
    model.optimize(log_incumbent)
    if errors:
        raise RuntimeError("logging an incumbent failed, so the solve was stopped") from errors[0]
    check_clock(model.Runtime, time.monotonic() - start)
    if model.SolCount > 0:
        final = float(model.ObjVal)
        if not any(abs(entry["energy"] - final) <= 1e-6 * max(1.0, abs(final)) for entry in incumbents):
            raise RuntimeError("Gurobi's final solution is missing from the incumbent log")
    return incumbents


def _solve_record(model, variables, n, c, edge_index, w, s, budget, incumbents):
    """Summarize a finished Gurobi solve: the placement it ended with, its objective f, whether it meets
    the budget, the status, the final MIP gap, the run time, and the time to proof (the run time when
    Gurobi proved optimality, else None).

    A solve that the time limit stopped before its first incumbent gets f None, no sensors and feasible
    False. Any other solve without a solution raises RuntimeError."""
    import gurobipy as gp

    if model.SolCount == 0:
        if model.Status != gp.GRB.TIME_LIMIT:
            raise RuntimeError(f"Gurobi found no solution, status {model.Status}")
        return {"f": None, "sensors": [], "feasible": False, "status": "time_limit", "mip_gap": None,
                "runtime_seconds": float(model.Runtime), "time_to_proof_seconds": None, "incumbents": incumbents}
    x = np.array([v.X for v in variables[:n]]) > 0.5
    count = int(x.sum())
    proved = model.Status == gp.GRB.OPTIMAL
    return {
        "f": float(objective(x[None, :], c, edge_index, w)[0]),
        "sensors": [int(i) for i in np.flatnonzero(x)],
        "feasible": bool(s is None or (count == s if budget == EQUALITY else count <= s)),
        "status": {gp.GRB.OPTIMAL: "optimal", gp.GRB.TIME_LIMIT: "time_limit"}.get(model.Status, str(model.Status)),
        "mip_gap": float(model.MIPGap) if model.IsMIP else 0.0,
        "runtime_seconds": float(model.Runtime),
        "time_to_proof_seconds": float(model.Runtime) if proved else None,
        "incumbents": incumbents,
    }


def gurobi_solve(c, edge_index, w, s=None, budget=EQUALITY, time_limit=None):
    """Solve min f subject to the budget with Gurobi and log its incumbents.

    s = None imposes no budget. Uses one thread and a zero optimality gap. Returns the record of
    _solve_record, with time_to_optimum_seconds measured against the optimum Gurobi proved (None when the
    time limit stopped it first)."""
    import gurobipy as gp

    n = len(c)
    with gp.Env(params={"OutputFlag": 0, "Threads": 1, "MIPGap": 0.0}) as env, gp.Model(env=env) as model:
        x = model.addVars(n, vtype=gp.GRB.BINARY)
        model.setObjective(
            gp.quicksum(float(c[i]) * x[i] for i in range(n))
            + gp.quicksum(float(w[k]) * (1 - x[int(i)]) * (1 - x[int(j)]) for k, (i, j) in enumerate(edge_index)),
            gp.GRB.MINIMIZE,
        )
        if s is not None:
            total = gp.quicksum(x[i] for i in range(n))
            model.addConstr(total == s if budget == EQUALITY else total <= s)
        if time_limit is not None:
            model.Params.TimeLimit = time_limit
        variables = [x[i] for i in range(n)]
        incumbents = _optimize_logged(model, variables, n, c, edge_index, w, s, budget)
        record = _solve_record(model, variables, n, c, edge_index, w, s, budget, incumbents)
    proved = record["time_to_proof_seconds"] is not None
    record["time_to_optimum_seconds"] = time_to_optimum(incumbents, record["f"]) if proved else None
    return record


def gurobi_qubo_solve(Q, cQ, n, c, edge_index, w, s, budget, f_star, time_limit):
    """Minimize the QUBO z^T Q z + cQ with Gurobi under a time limit and log its incumbents.

    The first n variables of z are the nodes and the rest are slack bits. Uses one thread and a zero
    optimality gap. Returns the record of _solve_record plus the time limit, the energy and bound Gurobi
    ended with, the gap in percent of the final f to f_star (the optimum of the constrained problem,
    None when the final placement breaks the budget), the best f of any incumbent that meets the budget
    and its gap (None when none did), and time_to_optimum_seconds, the time of the first incumbent that
    meets the budget with f within OPT_TOL of f_star (None when none did)."""
    import gurobipy as gp

    Q = np.asarray(Q, dtype=float)
    with gp.Env(params={"OutputFlag": 0, "Threads": 1, "MIPGap": 0.0}) as env, gp.Model(env=env) as model:
        z = model.addMVar(Q.shape[0], vtype=gp.GRB.BINARY)
        model.setObjective(z @ Q @ z + float(np.ravel(cQ)[0]), gp.GRB.MINIMIZE)
        model.Params.TimeLimit = time_limit
        variables = z.tolist()
        incumbents = _optimize_logged(model, variables, n, c, edge_index, w, s, budget)
        record = _solve_record(model, variables, n, c, edge_index, w, s, budget, incumbents)
        record.update({"time_limit_seconds": float(time_limit),
                       "energy": float(model.ObjVal) if model.SolCount else None, "bound": float(model.ObjBound)})
    record["gap_percent"] = gap_percent(record["f"] if record["feasible"] else None, f_star)
    record["best_feasible_f"] = best_feasible_f(incumbents)
    record["best_feasible_gap_percent"] = gap_percent(record["best_feasible_f"], f_star)
    record["time_to_optimum_seconds"] = time_to_optimum(incumbents, f_star)
    return record


def gap_percent(f, f_star):
    """Return the gap of f to f_star in percent, 0 within OPT_TOL, and None when f is None."""
    if f is None:
        return None
    return 0.0 if f <= f_star + OPT_TOL else 100 * (f - f_star) / f_star


def best_feasible_f(incumbents):
    """Return the lowest f of the incumbents that meet the budget, or None when none does."""
    feasible = [entry["f"] for entry in incumbents if entry["feasible"]]
    return min(feasible) if feasible else None


def retry_clock_jumps(solve, *args, **kwargs):
    """Call solve(*args, **kwargs) again when a clock jump spoils it, at most CLOCK_ATTEMPTS times in all.

    Returns (result, attempts)."""
    for attempt in range(1, CLOCK_ATTEMPTS + 1):
        try:
            return solve(*args, **kwargs), attempt
        except ClockJumpError:
            if attempt == CLOCK_ATTEMPTS:
                raise
    raise AssertionError("unreachable")


def gurobi_optima(city):
    """Return the Gurobi optima of a network: s*, and f* for every budget and budget type, each solve with
    its time to optimum, its time to proof and its incumbent log. Raises RuntimeError when a solve ends
    without a proof of optimality, since s* and f* are the references every other solver is scored on."""
    _, nodes, c, edge_index, w, _, _ = load_network(city)

    def proved(solve, what):
        if solve["time_to_proof_seconds"] is None:
            raise RuntimeError(f"Gurobi did not prove the {what} optimum of {city} (status {solve['status']})")
        return solve

    unconstrained = proved(retry_clock_jumps(gurobi_solve, c, edge_index, w)[0], "unconstrained")
    s_star = len(unconstrained["sensors"])
    budgets = [s_star] + ([s_star // 2] if s_star // 2 >= 1 else [])
    record = {"n": len(nodes), "pipes": len(w), "s_star": s_star, "f_unconstrained": unconstrained["f"],
              "unconstrained_time_seconds": unconstrained["time_to_proof_seconds"],
              "unconstrained_time_to_optimum_seconds": unconstrained["time_to_optimum_seconds"], "budgets": {}}
    for s in budgets:
        for budget in BUDGET_TYPES:
            mip = proved(retry_clock_jumps(gurobi_solve, c, edge_index, w, s, budget)[0], f"s = {s} {budget}")
            record["budgets"][f"{s}_{budget}"] = {
                "s": s, "budget": budget, "f_star": mip["f"], "sensors": [str(nodes[k]) for k in mip["sensors"]],
                "time_seconds": mip["time_to_proof_seconds"],
                "time_to_optimum_seconds": mip["time_to_optimum_seconds"],
                "time_to_proof_seconds": mip["time_to_proof_seconds"],
                "incumbents": mip["incumbents"],
            }
    return record


def run_qubo(task):
    """Minimize the QUBO of one (network, budget, budget type, penalty) with Gurobi under a time limit.

    Returns (city, budget key, penalty label, record), where the record is that of gurobi_qubo_solve with
    the penalty, the number of QUBO variables and the sensors as node labels."""
    city, s, budget, penalty, f_star, time_limit = task
    G, nodes, c, edge_index, w, VC, EB = load_network(city)
    rho = penalty_value(penalty, c)
    Q, cQ = build_Q_matrix(G, VC, EB, s, rho, budget=budget)
    solve, attempt = retry_clock_jumps(gurobi_qubo_solve, Q, cQ, len(nodes), c, edge_index, w, s, budget, f_star,
                                       time_limit)
    solve["attempts"] = attempt
    solve["sensors"] = [str(nodes[k]) for k in solve["sensors"]]
    return city, f"{s}_{budget}", penalty, {"rho": rho, "num_variables": int(Q.shape[0]), **solve}


def run_name(city, s, budget, penalty, solver):
    return f"{city}_s{s}_{budget}_rho{penalty}_{solver}"


PILOT_READS = 10  # reads of the first sampler call, which measures the time of one read
MAX_CHUNK = 50_000  # most reads of one sampler call, so the time of one read is measured again
FILL_FRACTION = 0.9  # share of the time left that the next call is sized to fill


def _sample_call(solver, bqm, num_reads, seed):
    """Make one call to a sampler and return (sampleset, monotonic seconds of the call, solver settings)."""
    if solver == "SimulatedAnnealing":
        import neal

        settings = {"num_sweeps": 1000, "beta_schedule_type": "geometric"}
        start = time.perf_counter()
        result = neal.SimulatedAnnealingSampler().sample(bqm, num_reads=num_reads, seed=seed)
        elapsed = time.perf_counter() - start
        settings["beta_range"] = [float(b) for b in result.info.get("beta_range", [])]
    elif solver == "TabuSearch":
        import tabu

        settings = {"timeout_ms": 20, "tenure": "default"}
        start = time.perf_counter()
        result = tabu.TabuSampler().sample(bqm, num_reads=num_reads, seed=seed, timeout=20)
        elapsed = time.perf_counter() - start
    elif solver == "SimulatedQuantumAnnealing":
        import openjij as oj

        settings = {"num_sweeps": 1000, "trotter": 8, "schedule": "geometric_sqa_schedule", "num_threads": 1}
        start = time.perf_counter()
        result = oj.SQASampler().sample(bqm, num_reads=num_reads, num_sweeps=1000, trotter=8, seed=seed,
                                        num_threads=1)
        elapsed = time.perf_counter() - start
    else:
        raise ValueError(f"unknown solver {solver!r}")
    return result, elapsed, settings


def sample(solver, bqm, num_reads, seed, time_limit=None):
    """Sample a BQM with one solver on one thread and return (sampleset, seconds, solver settings).

    With a time limit the sampler keeps sampling until the limit is used. A first call of PILOT_READS reads
    gives the time of one read. Each further call is sized to fill FILL_FRACTION of what is left of the
    limit, at most MAX_CHUNK reads, with the slower of the mean and the last call's time per read, and the
    seed increased by one per call. So the time left shrinks geometrically and the run usually stops within
    about one read of the limit. A call whose reads run slower than measured can pass it, and the committed
    600 s runs took 599.4 s to 605.6 s. num_reads, when given, caps
    the reads in all; None means no cap. So every solver gets the same time, and a slow one makes fewer
    reads instead of running longer. The seconds are the monotonic time of the sampler calls only."""
    import dimod

    if num_reads is not None and num_reads < 1:
        raise ValueError(f"num_reads must be at least 1, not {num_reads}")
    if time_limit is None:
        if num_reads is None:
            raise ValueError("give num_reads, a time limit or both")
        result, elapsed, settings = _sample_call(solver, bqm, num_reads, seed)
        settings.update({"num_reads_requested": num_reads, "time_limit_seconds": None, "stopped_by": "reads",
                         "sampler_calls": 1})
        return result, elapsed, settings
    cap = math.inf if num_reads is None else num_reads
    reads = int(min(PILOT_READS, cap))
    result, elapsed, settings = _sample_call(solver, bqm, reads, seed)
    results = [result]
    per_read = elapsed / reads
    while reads < cap:
        more = int(min(cap - reads, MAX_CHUNK, FILL_FRACTION * max(0.0, time_limit - elapsed) // per_read))
        if more <= 0:
            break
        result, seconds, _ = _sample_call(solver, bqm, more, (seed + len(results)) % (2**31))
        results.append(result)
        elapsed += seconds
        reads += more
        per_read = max(elapsed / reads, seconds / more)
    settings.update({"num_reads_requested": num_reads, "time_limit_seconds": time_limit,
                     "stopped_by": "reads" if reads >= cap else "time_limit", "sampler_calls": len(results)})
    return (dimod.concatenate(results) if len(results) > 1 else results[0]), elapsed, settings


def reads_matrix(sampleset, num_variables):
    """Return the reads of a sampleset as a 0/1 matrix with columns 0 to num_variables - 1, and their
    occurrences."""
    labels = [int(v) for v in sampleset.variables]
    order = np.argsort(labels)
    if [labels[k] for k in order] != list(range(num_variables)):
        raise ValueError("the sampleset does not hold the variables 0 to num_variables - 1")
    record = sampleset.record
    X = np.asarray(record.sample)[:, order]
    occurrences = getattr(record, "num_occurrences", np.ones(len(X), dtype=int))
    return X, np.asarray(occurrences)


def run_one(task):
    """Run one (network, budget, budget type, penalty, solver) and write its JSON file."""
    city, s, budget, penalty, solver, f_star, num_reads, out_dir, time_limit = task
    G, nodes, c, edge_index, w, VC, EB = load_network(city)
    rho = penalty_value(penalty, c)
    Q, cQ = build_Q_matrix(G, VC, EB, s, rho, budget=budget)
    bqm = QUBO_dimod(Q, float(np.ravel(cQ)[0]))
    name = run_name(city, s, budget, penalty, solver)
    seed = zlib.crc32(name.encode()) % (2**31)
    result, elapsed, settings = sample(solver, bqm, num_reads, seed, time_limit)
    X, occurrences = reads_matrix(result, Q.shape[0])
    summary = summarize_reads(X, occurrences, len(nodes), s, budget, c, edge_index, w, f_star, elapsed)
    feasible_rows = X[:, : len(nodes)]
    f = objective(feasible_rows, c, edge_index, w)
    sensors = feasible_rows.sum(axis=1)
    ok = sensors == s if budget == EQUALITY else sensors <= s
    best_sensors = None
    if ok.any():
        k = int(np.argmin(np.where(ok, f, np.inf)))
        best_sensors = [str(nodes[i]) for i in np.flatnonzero(feasible_rows[k])]
    record = {
        "run": name, "city": city, "s": s, "budget": budget, "penalty": penalty, "rho": rho, "solver": solver,
        "seed": seed, "settings": settings, "num_variables": int(Q.shape[0]),
        "slack_coefficients": slack_coefficients(s) if budget == INEQUALITY else [],
        "f_star": f_star, "run_time_seconds": elapsed, "best_energy": float(np.min(result.record.energy)),
        "best_feasible_sensors": best_sensors, **summary,
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    (Path(out_dir) / f"{name}.json").write_text(json.dumps(record, indent=1, default=_json_default) + "\n")
    return record


def _json_default(value):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    raise TypeError(type(value))


def versions():
    found = {"python": platform.python_version()}
    for package in PACKAGES:
        try:
            found[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            found[package] = None
    return found


def expected_cost(task):
    """A rough cost for ordering the runs, longest first: SQA > SA > tabu, times the number of couplings."""
    city, s, budget, penalty, solver = task[:5]
    size = {"Apulia": 24, "Fossolo": 37, "ZJ": 114, "Modena": 272, "Kentucky": 859}.get(city, 100)
    return {"SimulatedQuantumAnnealing": 4, "SimulatedAnnealing": 1, "TabuSearch": 0.1}[solver] * size**2


def write_summary(records, path):
    columns = ["city", "s", "budget", "penalty", "rho", "solver", "num_reads", "run_time_seconds",
               "feasible_fraction", "optimal_fraction", "f_star", "best_feasible_objective", "gap_percent",
               "tts99_optimal_seconds", "tts99_feasible_seconds", "seed"]
    order = {name: k for k, name in enumerate(NETWORKS)}
    records = sorted(records, key=lambda r: (order.get(r["city"], 99), -r["s"], r["budget"], r["penalty"], r["solver"]))
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        for record in records:
            writer.writerow({k: ("inf" if isinstance(record[k], float) and math.isinf(record[k]) else record[k])
                             for k in columns})


def run_gurobi(args, out_dir):
    """Solve every network with Gurobi, minimize every QUBO under args.time_limit unless args.skip_qubo,
    write gurobi.json with the settings and return the optima."""
    settings = {"threads": 1, "mip_gap": 0.0, "qubo_time_limit_seconds": None if args.skip_qubo else args.time_limit,
                "workers": args.workers, "load_average_at_start": list(os.getloadavg())}
    optima = {city: gurobi_optima(city) for city in args.networks}
    if not args.skip_qubo:
        qubo_tasks = [(city, entry["s"], entry["budget"], penalty, entry["f_star"], args.time_limit)
                      for city, record in optima.items() for entry in record["budgets"].values()
                      for penalty in args.penalties]
        qubo_tasks.sort(key=lambda task: optima[task[0]]["n"], reverse=True)
        if args.workers > 1:
            with get_context("spawn").Pool(args.workers) as pool:
                solved = pool.map(run_qubo, qubo_tasks, chunksize=1)
        else:
            solved = [run_qubo(task) for task in qubo_tasks]
        for city, key, penalty, record in solved:
            optima[city]["budgets"][key].setdefault("qubo", {})[penalty] = record
    (out_dir / "gurobi.json").write_text(
        json.dumps({"versions": versions(), "settings": settings, "networks": optima}, indent=1) + "\n")
    return optima


def check_stored_optima(city, record):
    """Raise SystemExit when the stored optima of a network no longer fit its current data: the number of
    nodes or pipes changed, or a stored placement no longer scores its stored f_star."""
    _, nodes, c, edge_index, w, _, _ = load_network(city)
    if (record["n"], record["pipes"]) != (len(nodes), len(w)):
        raise SystemExit(f"gurobi.json has {city} with {record['n']} nodes and {record['pipes']} pipes, "
                         f"but it now has {len(nodes)} and {len(w)}")
    index = {str(node): k for k, node in enumerate(nodes)}
    for key, entry in record["budgets"].items():
        x = np.zeros(len(nodes), dtype=bool)
        x[[index[label] for label in entry["sensors"]]] = True
        f = float(objective(x[None, :], c, edge_index, w)[0])
        if abs(f - entry["f_star"]) > OPT_TOL:
            raise SystemExit(f"the stored {city} {key} placement now scores {f}, not its f_star {entry['f_star']}")


def run_files(out_dir):
    """Return the run files in out_dir, every JSON file but gurobi.json and run_settings.json."""
    return [path for path in sorted(Path(out_dir).glob("*.json"))
            if path.name not in ("gurobi.json", "run_settings.json")]


def refresh_tts(out_dir):
    """Recompute the TTS99 fields of every run file in out_dir from its stored time per read and
    fractions, and rewrite summary.csv. Nothing is sampled again. Returns the updated records."""
    out_dir = Path(out_dir)
    records = []
    for path in run_files(out_dir):
        record = json.loads(path.read_text())
        t = record["time_per_read_seconds"]
        record["tts99_optimal_seconds"] = tts_99(t, record["optimal_fraction"])
        record["tts99_feasible_seconds"] = tts_99(t, record["feasible_fraction"])
        path.write_text(json.dumps(record, indent=1, default=_json_default) + "\n")
        records.append(record)
    write_summary(records, out_dir / "summary.csv")
    return records


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--networks", nargs="+", default=list(NETWORKS))
    parser.add_argument("--solvers", nargs="+", default=list(SOLVERS), choices=SOLVERS)
    parser.add_argument("--penalties", nargs="+", default=list(PENALTIES), choices=PENALTIES)
    parser.add_argument("--num-reads", type=int, default=None,
                        help="cap on the reads of a sampler run; by default none, so it samples until the time limit")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--time-limit", type=float, default=600.0,
                        help="seconds every solver gets per run: each Gurobi QUBO solve and each sampler run")
    parser.add_argument("--skip-qubo", action="store_true", help="skip the Gurobi QUBO solves")
    parser.add_argument("--gurobi-only", action="store_true", help="write gurobi.json and skip the samplers")
    parser.add_argument("--reuse-gurobi", action="store_true",
                        help="read gurobi.json from --out instead of solving again, and run only the samplers")
    parser.add_argument("--out", default="logs/reruns")
    parser.add_argument("--refresh-tts", action="store_true",
                        help="only recompute the TTS99 fields of the run files in --out, without sampling")
    parser.add_argument("--force", action="store_true",
                        help="remove every run file in --out before writing the new runs")
    args = parser.parse_args(argv)

    if args.num_reads is not None and args.num_reads < 1:
        parser.error("--num-reads must be at least 1")
    out_dir = Path(args.out)
    if args.refresh_tts:
        print(f"{len(refresh_tts(out_dir))} run files refreshed in {out_dir}")
        return
    # --gurobi-only writes no run files, so only a sampler run checks the folder, before any solve.
    existing = [] if args.gurobi_only else run_files(out_dir)
    if existing and not args.force:
        parser.error(f"{out_dir} already holds {len(existing)} run files. Pass --force to replace them all, "
                     "or choose another --out")
    if args.gurobi_only and (out_dir / "gurobi.json").exists() and not args.force:
        parser.error(f"{out_dir / 'gurobi.json'} exists. Pass --force to replace it, or choose another --out")
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.reuse_gurobi:
        stored = json.loads((out_dir / "gurobi.json").read_text())
        limit = stored.get("settings", {}).get("qubo_time_limit_seconds")
        if limit is None:
            raise SystemExit("gurobi.json holds no QUBO solves, so it sets no time limit for the samplers to share")
        if limit != args.time_limit:
            raise SystemExit(f"gurobi.json used a {limit} s limit, so the samplers must use it too, not {args.time_limit} s")
        missing = sorted(set(args.networks) - set(stored["networks"]))
        if missing:
            raise SystemExit(f"gurobi.json has no optima of {missing}")
        optima = {city: stored["networks"][city] for city in args.networks}
        for city, record in optima.items():
            check_stored_optima(city, record)
    else:
        optima = run_gurobi(args, out_dir)
        if args.gurobi_only:
            print(f"Gurobi optima of {len(optima)} networks written to {out_dir / 'gurobi.json'}")
            return

    for path in existing:
        path.unlink()
    tasks = []
    for city, record in optima.items():
        for entry in record["budgets"].values():
            for penalty in args.penalties:
                for solver in args.solvers:
                    tasks.append((city, entry["s"], entry["budget"], penalty, solver, entry["f_star"],
                                  args.num_reads, str(out_dir), args.time_limit))
    load_average = list(os.getloadavg())
    tasks.sort(key=expected_cost, reverse=True)
    if args.workers > 1:
        with get_context("spawn").Pool(args.workers) as pool:
            records = pool.map(run_one, tasks, chunksize=1)
    else:
        records = [run_one(task) for task in tasks]
    meta = {"versions": versions(), "num_reads": args.num_reads, "opt_tol": OPT_TOL, "threads": 1,
            "time_limit_seconds": args.time_limit, "workers": args.workers, "load_average_at_start": load_average}
    (out_dir / "run_settings.json").write_text(json.dumps(meta, indent=1) + "\n")
    write_summary(records, out_dir / "summary.csv")
    print(f"{len(records)} runs written to {out_dir}")


if __name__ == "__main__":
    main()
