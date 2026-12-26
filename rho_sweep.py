"""Sweep the penalty rho and record the gap, the feasible fraction and TTS99 of every solver (issue #35).

For every network, budget and budget type of rerun_baselines.py, this script builds the QUBO at each rho of a
grid that brackets the exact thresholds of the penalty note, samples it with simulated annealing, tabu search
and simulated quantum annealing, and minimizes it with Gurobi. Every solver gets the same resources: one thread
and the same time limit per run (--time-limit, 30 s by default). Each sampler samples until it has used the
limit, as in rerun_baselines.sample, and --num-reads caps its reads for quick checks.

Each run records the fraction of feasible reads, the best feasible objective f and its gap to the Gurobi optimum
f*, and TTS99 to reach f* and to reach within 1% of f*. For Gurobi the time to a target is the time of its first
incumbent that meets the budget and reaches the target. A run that never reaches a target gets the penalized
time PAR10, ten times the time limit, instead of being dropped, and the record says it was not reached.

Below the thresholds the minimum of the QUBO can break the budget, so the feasible fraction always goes with
the gap. rho is also stored as a multiple of the threshold of its budget type (Corollary 6 for the equality
budget and Corollary 10 for the inequality budget of the penalty note), so all networks share one axis.

Usage:
    python rho_sweep.py --workers 3                         # every network, budget, rho and solver
    python rho_sweep.py --networks Apulia --solvers SimulatedAnnealing --rhos 0 2 nb
    python rho_sweep.py --plot                              # rebuild the figures from logs/rho_sweep alone

Reads the optima from logs/reruns/gurobi.json, which rerun_baselines.py --gurobi-only writes.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import zlib
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import rerun_baselines as rb
from src.analysis import tts_99
from src.formulations import EQUALITY, build_Q_matrix, QUBO_dimod

GRID = tuple(round(0.1 * k, 1) for k in range(13)) + (1.5, 2.0, 3.0, 5.0, 10.0, 20.0)
SOLVERS = rb.SOLVERS + ("Gurobi",)
DEFAULT_TIME_LIMIT = 30.0
DEFAULT_READS = None  # no cap: every sampler uses its whole time limit
PAR_FACTOR = 10
WITHIN = 0.01  # the second target: within 1% of f*
OUT_DIR = Path("logs/rho_sweep")
COLUMNS = ["city", "s", "budget", "rho_label", "rho", "threshold", "rho_over_threshold", "solver", "num_reads",
           "run_time_seconds", "time_limit_seconds", "feasible_fraction", "optimal_fraction", "within_fraction",
           "f_star", "best_feasible_objective", "gap_percent", "tts99_optimal_seconds", "tts99_within_seconds",
           "optimal_reached", "within_reached", "tts99_optimal_par_seconds", "tts99_within_par_seconds"]


def incident_weight(edge_index, w, n):
    """Return W_i, the summed weight of the pipes at each junction."""
    W = np.zeros(n)
    np.add.at(W, edge_index[:, 0], w)
    np.add.at(W, edge_index[:, 1], w)
    return W


def threshold(c, W, s, budget):
    """Return the exact threshold of the penalty note for budget s: Corollary 6, max(0, a_[s+1], c_[n-s+1]),
    for the equality budget, and Corollary 10, max(0, a_[s+1]), for the inequality budget, where a = W - c
    and x_[k] is the k-th largest entry."""
    n = len(c)
    a_sorted = np.sort(W - c)[::-1]
    terms = [0.0]
    if s < n:
        terms.append(float(a_sorted[s]))
    if budget == EQUALITY and s > 0:
        terms.append(float(np.sort(c)[::-1][n - s]))
    return float(max(terms))


def rho_value(label, c):
    """Return rho for a grid label: a number, or 'nb' for the notebook rule sum_i |c_i| + 1."""
    return rb.penalty_value("nb", c) if label == "nb" else float(label)


def par(tts, time_limit):
    """Return (time, reached): TTS99 when it is finite, else PAR10, ten times the time limit."""
    if tts is None or math.isinf(tts):
        return PAR_FACTOR * time_limit, False
    return float(tts), True


def run_name(city, s, budget, label, solver):
    return f"{city}_s{s}_{budget}_rho{label}_{solver}"


def sampler_run(task):
    """Sample the QUBO of one (network, budget, budget type, rho) with one sampler and return its record."""
    city, s, budget, label, solver, f_star, num_reads, time_limit = task
    G, nodes, c, edge_index, w, VC, EB = rb.load_network(city)
    rho = rho_value(label, c)
    Q, cQ = build_Q_matrix(G, VC, EB, s, rho, budget=budget)
    bqm = QUBO_dimod(Q, float(np.ravel(cQ)[0]))
    name = run_name(city, s, budget, label, solver)
    seed = zlib.crc32(name.encode()) % (2**31)
    result, elapsed, settings = rb.sample(solver, bqm, num_reads, seed, time_limit)
    X, occurrences = rb.reads_matrix(result, Q.shape[0])
    summary = rb.summarize_reads(X, occurrences, len(nodes), s, budget, c, edge_index, w, f_star, elapsed)
    X = X[:, : len(nodes)]
    sensors = X.sum(axis=1)
    feasible = sensors == s if budget == EQUALITY else sensors <= s
    within = feasible & (rb.objective(X, c, edge_index, w) <= f_star * (1 + WITHIN) + rb.OPT_TOL)
    p_within = float(np.asarray(occurrences, dtype=float)[within].sum() / summary["num_reads"])
    record = {"run": name, "city": city, "s": s, "budget": budget, "rho_label": label, "rho": rho,
              "solver": solver, "seed": seed, "settings": settings, "f_star": f_star,
              "run_time_seconds": elapsed, "time_limit_seconds": time_limit, **summary,
              "within_fraction": p_within,
              "tts99_within_seconds": tts_99(summary["time_per_read_seconds"], p_within)}
    return record


def gurobi_run(task):
    """Minimize the QUBO of one (network, budget, budget type, rho) with Gurobi under the time limit."""
    city, s, budget, label, solver, f_star, num_reads, time_limit = task
    G, nodes, c, edge_index, w, VC, EB = rb.load_network(city)
    rho = rho_value(label, c)
    Q, cQ = build_Q_matrix(G, VC, EB, s, rho, budget=budget)
    for attempt in range(1, rb.CLOCK_ATTEMPTS + 1):
        try:
            solve = rb.gurobi_qubo_solve(Q, cQ, len(nodes), c, edge_index, w, s, budget, f_star, time_limit)
            break
        except rb.ClockJumpError:
            if attempt == rb.CLOCK_ATTEMPTS:
                raise
    within_time = rb.time_to_optimum(solve["incumbents"], f_star * (1 + WITHIN))
    return {"run": run_name(city, s, budget, label, solver), "city": city, "s": s, "budget": budget,
            "rho_label": label, "rho": rho, "solver": solver, "settings": {"threads": 1, "mip_gap": 0.0},
            "f_star": f_star, "run_time_seconds": solve["runtime_seconds"], "time_limit_seconds": time_limit,
            "num_reads": 1, "feasible_fraction": float(solve["feasible"]),
            "optimal_fraction": float(solve["time_to_optimum_seconds"] is not None),
            "within_fraction": float(within_time is not None),
            "best_feasible_objective": solve["f"] if solve["feasible"] else None, "gap_percent": solve["gap_percent"],
            "tts99_optimal_seconds": solve["time_to_optimum_seconds"] if solve["time_to_optimum_seconds"] is not None
            else math.inf,
            "tts99_within_seconds": within_time if within_time is not None else math.inf,
            "gurobi": {key: solve[key] for key in ("status", "mip_gap", "time_to_proof_seconds", "energy", "bound")},
            "attempts": attempt, "incumbents": solve["incumbents"]}


def run_task(task):
    """Run one task, add its threshold and PAR times, write its JSON file and return the record."""
    city, s, budget, label, solver = task[:5]
    out_dir = Path(task[-1])
    record = (gurobi_run if solver == "Gurobi" else sampler_run)(task[:-1])
    _, _, c, edge_index, w, _, _ = rb.load_network(city)
    limit = record["time_limit_seconds"]
    record["threshold"] = threshold(c, incident_weight(edge_index, w, len(c)), s, budget)
    record["rho_over_threshold"] = record["rho"] / record["threshold"] if record["threshold"] > 0 else None
    for target in ("optimal", "within"):
        record[f"tts99_{target}_par_seconds"], record[f"{target}_reached"] = par(record[f"tts99_{target}_seconds"], limit)
    (out_dir / f"{record['run']}.json").write_text(json.dumps(record, indent=1, default=rb._json_default) + "\n")
    return record


def tasks_for(optima, networks, labels, solvers, num_reads, time_limit, out_dir):
    tasks = []
    for city in networks:
        for entry in optima[city]["budgets"].values():
            for label in labels:
                for solver in solvers:
                    tasks.append((city, entry["s"], entry["budget"], label, solver, entry["f_star"], num_reads,
                                  time_limit, str(out_dir)))
    size = {city: optima[city]["n"] for city in networks}
    tasks.sort(key=lambda task: size[task[0]], reverse=True)
    return tasks


def write_summary(records, path):
    order = {name: k for k, name in enumerate(rb.NETWORKS)}
    records = sorted(records, key=lambda r: (order.get(r["city"], 99), -r["s"], r["budget"], r["rho"], r["solver"]))
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        for record in records:
            writer.writerow({k: ("inf" if isinstance(record.get(k), float) and math.isinf(record[k]) else record.get(k))
                             for k in COLUMNS})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--networks", nargs="+", default=list(rb.NETWORKS))
    parser.add_argument("--solvers", nargs="+", default=list(SOLVERS), choices=SOLVERS)
    parser.add_argument("--rhos", nargs="+", default=[str(value) for value in GRID] + ["nb"])
    parser.add_argument("--num-reads", type=int, default=DEFAULT_READS, help="cap on reads; none by default")
    parser.add_argument("--time-limit", type=float, default=DEFAULT_TIME_LIMIT,
                        help="seconds every solver gets per run, on one thread")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--gurobi", type=Path, default=Path("logs/reruns/gurobi.json"))
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    parser.add_argument("--plot", action="store_true", help="rebuild the figures from --out alone")
    args = parser.parse_args(argv)

    if args.plot:
        from rho_sweep_figures import make_figures

        make_figures(args.out)
        return
    args.out.mkdir(parents=True, exist_ok=True)
    optima = json.loads(args.gurobi.read_text())["networks"]
    tasks = tasks_for(optima, args.networks, args.rhos, args.solvers, args.num_reads, args.time_limit, args.out)
    settings = {"versions": rb.versions(), "threads": 1, "time_limit_seconds": args.time_limit,
                "num_reads": args.num_reads, "workers": args.workers, "grid": args.rhos, "par_factor": PAR_FACTOR,
                "within": WITHIN, "opt_tol": rb.OPT_TOL, "load_average_at_start": list(os.getloadavg())}
    (args.out / "run_settings.json").write_text(json.dumps(settings, indent=1) + "\n")
    if args.workers > 1:
        with Pool(args.workers) as pool:
            records = pool.map(run_task, tasks, chunksize=1)
    else:
        records = [run_task(task) for task in tasks]
    write_summary(records, args.out / "summary.csv")
    print(f"{len(records)} runs written to {args.out}")


if __name__ == "__main__":
    main()
