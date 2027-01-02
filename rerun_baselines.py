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

Usage:
    python rerun_baselines.py                       # every network, solver, budget and penalty
    python rerun_baselines.py --networks Apulia --solvers SimulatedAnnealing --num-reads 100 --out logs/try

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
import platform
import time
import zlib
from datetime import datetime, timezone
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from src.analysis import tts_99
from src.formulations import EQUALITY, INEQUALITY, build_Q_matrix, QUBO_dimod, slack_coefficients
from src.network import Construct_Graph, WDN_network_data, centrality

NETWORKS = ("Apulia", "Fossolo", "ZJ", "Modena", "Kentucky")
SOLVERS = ("SimulatedAnnealing", "TabuSearch", "SimulatedQuantumAnnealing")
BUDGET_TYPES = (EQUALITY, INEQUALITY)
PENALTIES = ("2", "nb")
OPT_TOL = 1e-6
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


def gurobi_solve(c, edge_index, w, s=None, budget=EQUALITY):
    """Solve min f with Gurobi and return (f*, sorted indices of the sensors, run time in seconds).

    s = None imposes no budget. Uses one thread and a zero optimality gap."""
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
        model.optimize()
        if model.Status != gp.GRB.OPTIMAL:
            raise RuntimeError(f"Gurobi status {model.Status}")
        sensors = [i for i in range(n) if x[i].X > 0.5]
        return float(model.ObjVal), sensors, float(model.Runtime)


def gurobi_optima(city):
    """Return the Gurobi optima of a network: s*, and f* for every budget and budget type."""
    _, nodes, c, edge_index, w, _, _ = load_network(city)
    f0, sensors0, t0 = gurobi_solve(c, edge_index, w)
    s_star = len(sensors0)
    budgets = [s_star] + ([s_star // 2] if s_star // 2 >= 1 else [])
    record = {"n": len(nodes), "pipes": len(w), "s_star": s_star, "f_unconstrained": f0,
              "unconstrained_time_seconds": t0, "budgets": {}}
    for s in budgets:
        for budget in BUDGET_TYPES:
            f, sensors, t = gurobi_solve(c, edge_index, w, s, budget)
            record["budgets"][f"{s}_{budget}"] = {
                "s": s, "budget": budget, "f_star": f, "sensors": [str(nodes[k]) for k in sensors],
                "time_seconds": t,
            }
    return record


def run_name(city, s, budget, penalty, solver):
    return f"{city}_s{s}_{budget}_rho{penalty}_{solver}"


def sample(solver, bqm, num_reads, seed):
    """Sample a BQM with one solver and return (sampleset, wall-clock seconds, solver settings)."""
    if solver == "SimulatedAnnealing":
        import neal

        settings = {"num_reads": num_reads, "num_sweeps": 1000, "beta_schedule_type": "geometric"}
        start = time.time()
        result = neal.SimulatedAnnealingSampler().sample(bqm, num_reads=num_reads, seed=seed)
        elapsed = time.time() - start
        settings["beta_range"] = [float(b) for b in result.info.get("beta_range", [])]
    elif solver == "TabuSearch":
        import tabu

        settings = {"num_reads": num_reads, "timeout_ms": 20, "tenure": "default"}
        start = time.time()
        result = tabu.TabuSampler().sample(bqm, num_reads=num_reads, seed=seed, timeout=20)
        elapsed = time.time() - start
    elif solver == "SimulatedQuantumAnnealing":
        import openjij as oj

        settings = {"num_reads": num_reads, "num_sweeps": 1000, "trotter": 8, "schedule": "geometric_sqa_schedule",
                    "num_threads": 1}
        start = time.time()
        result = oj.SQASampler().sample(bqm, num_reads=num_reads, num_sweeps=1000, trotter=8, seed=seed,
                                        num_threads=1)
        elapsed = time.time() - start
    else:
        raise ValueError(f"unknown solver {solver!r}")
    return result, elapsed, settings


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
    city, s, budget, penalty, solver, f_star, num_reads, out_dir = task
    G, nodes, c, edge_index, w, VC, EB = load_network(city)
    rho = penalty_value(penalty, c)
    Q, cQ = build_Q_matrix(G, VC, EB, s, rho, budget=budget)
    bqm = QUBO_dimod(Q, float(np.ravel(cQ)[0]))
    name = run_name(city, s, budget, penalty, solver)
    seed = zlib.crc32(name.encode()) % (2**31)
    result, elapsed, settings = sample(solver, bqm, num_reads, seed)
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
    parser.add_argument("--num-reads", type=int, default=1000)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--out", default="logs/reruns")
    parser.add_argument("--refresh-tts", action="store_true",
                        help="only recompute the TTS99 fields of the run files in --out, without sampling")
    parser.add_argument("--force", action="store_true",
                        help="remove every run file in --out before writing the new runs")
    args = parser.parse_args(argv)

    out_dir = Path(args.out)
    if args.refresh_tts:
        print(f"{len(refresh_tts(out_dir))} run files refreshed in {out_dir}")
        return
    existing = run_files(out_dir)
    if existing and not args.force:
        parser.error(f"{out_dir} already holds {len(existing)} run files. Pass --force to replace them all, "
                     "or choose another --out")
    for path in existing:
        path.unlink()
    out_dir.mkdir(parents=True, exist_ok=True)
    optima = {city: gurobi_optima(city) for city in args.networks}
    (out_dir / "gurobi.json").write_text(json.dumps({"versions": versions(), "networks": optima}, indent=1) + "\n")

    tasks = []
    for city, record in optima.items():
        for entry in record["budgets"].values():
            for penalty in args.penalties:
                for solver in args.solvers:
                    tasks.append((city, entry["s"], entry["budget"], penalty, solver, entry["f_star"],
                                  args.num_reads, str(out_dir)))
    tasks.sort(key=expected_cost, reverse=True)
    if args.workers > 1:
        with Pool(args.workers) as pool:
            records = pool.map(run_one, tasks, chunksize=1)
    else:
        records = [run_one(task) for task in tasks]
    meta = {"versions": versions(), "num_reads": args.num_reads, "opt_tol": OPT_TOL}
    (out_dir / "run_settings.json").write_text(json.dumps(meta, indent=1) + "\n")
    write_summary(records, out_dir / "summary.csv")
    print(f"{len(records)} runs written to {out_dir}")


if __name__ == "__main__":
    main()
