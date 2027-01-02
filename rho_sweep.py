"""Sweep the penalty rho and record the gap, the feasible fraction and TTS99 of every solver (issue #35).

For every network, budget and budget type of rerun_baselines.py, this script builds the QUBO at each rho of a
grid that brackets the critical penalties of the penalty note, samples it with simulated annealing, tabu search
and simulated quantum annealing, and minimizes it with Gurobi. Every solver gets the same resources: one thread
and the same time limit per run (--time-limit, 30 s by default). Each sampler samples until it has used the
limit, as in rerun_baselines.sample, and --num-reads caps its reads for quick checks.

Each run records the fraction of feasible reads, the best feasible objective f and its gap to the Gurobi optimum
f*, and TTS99 to reach f* and to reach within 1% of f*. For Gurobi the time to a target is the time of its first
incumbent that meets the budget and reaches the target. A run that never reaches a target gets the penalized
time PAR10, ten times the time limit, instead of being dropped, and the record says it was not reached.

Below the critical penalty rho* the minimum of the QUBO can break the budget, so the feasible fraction always
goes with the gap. Each record holds rho* of its budget (Proposition 15 of the penalty note, from the coverage
curve that --refresh computes with Gurobi and keeps in critical_rho.json) and rho / rho*. It also holds the
sufficient bound of Corollary 6 (equality budget) or Corollary 10 (inequality budget). Any rho above that bound
is exact, but rho* can be much lower. For Gurobi the best feasible answer is the best feasible incumbent, as
the best feasible read is for a sampler.

Usage:
    python rho_sweep.py --workers 3 --force                 # every network, budget, rho and solver
    python rho_sweep.py --networks Apulia --solvers SimulatedAnnealing --rhos 0 2 nb --out logs/try
    python rho_sweep.py --refresh                           # recompute rho*, TTS99 and the summary, no sampling
    python rho_sweep.py --plot                              # rebuild the figures from logs/rho_sweep alone

Reads the optima from logs/reruns/gurobi.json, which rerun_baselines.py --gurobi-only writes.
A folder that already holds run files is refused. --force first removes them all.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import zlib
from multiprocessing import get_context
from pathlib import Path

# First, because it limits NumPy to one thread, which only works before NumPy is imported.
import rerun_baselines as rb

import numpy as np

from src.analysis import tts_99
from src.formulations import EQUALITY, build_Q_matrix, QUBO_dimod

GRID = tuple(round(0.1 * k, 1) for k in range(13)) + (1.5, 2.0, 3.0, 5.0, 10.0, 20.0)
SOLVERS = rb.SOLVERS + ("Gurobi",)
DEFAULT_TIME_LIMIT = 30.0
DEFAULT_READS = None  # no cap: every sampler uses its whole time limit
PAR_FACTOR = 10
WITHIN = 0.01  # the second target: within 1% of f*
OUT_DIR = Path("logs/rho_sweep")
CRITICAL_FILE = "critical_rho.json"
COLUMNS = ["city", "s", "budget", "rho_label", "rho", "critical_rho", "rho_over_critical", "sufficient_bound",
           "solver", "num_reads",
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
    """Return the sufficient bound of the penalty note for budget s: Corollary 6, max(0, a_[s+1], c_[n-s+1]),
    for the equality budget, and Corollary 10, max(0, a_[s+1]), for the inequality budget, where a = W - c
    and x_[k] is the k-th largest entry. Every rho above it is exact. The critical penalty rho* of
    critical_rho() is never above it and can be much lower."""
    n = len(c)
    a_sorted = np.sort(W - c)[::-1]
    terms = [0.0]
    if s < n:
        terms.append(float(a_sorted[s]))
    if budget == EQUALITY and s > 0:
        terms.append(float(np.sort(c)[::-1][n - s]))
    return float(max(terms))


def coverage_curves(c, edge_index, w):
    """Return (m, M) for k = 0..n. m[k] is the least objective f with exactly k sensors, from Gurobi with one
    thread and a zero gap, and M[k] = min(m[0..k]) is the least with at most k sensors."""
    import gurobipy as gp

    n = len(c)
    m = np.empty(n + 1)
    with gp.Env(params={"OutputFlag": 0, "Threads": 1, "MIPGap": 0.0}) as env, gp.Model(env=env) as model:
        x = model.addVars(n, vtype=gp.GRB.BINARY)
        model.setObjective(
            gp.quicksum(float(c[i]) * x[i] for i in range(n))
            + gp.quicksum(float(w[k]) * (1 - x[int(i)]) * (1 - x[int(j)]) for k, (i, j) in enumerate(edge_index)),
            gp.GRB.MINIMIZE)
        count = model.addConstr(gp.quicksum(x[i] for i in range(n)) == 0)
        for k in range(n + 1):
            count.RHS = k
            model.optimize()
            if model.Status != gp.GRB.OPTIMAL:
                raise RuntimeError(f"Gurobi stopped with status {model.Status} at {k} sensors")
            chosen = np.array([[x[i].X > 0.5 for i in range(n)]], dtype=float)
            m[k] = float(rb.objective(chosen, c, edge_index, w)[0])
    return m, np.minimum.accumulate(m)


def critical_rho(m, M, s, budget):
    """Return the critical penalty rho* of Proposition 15 of the penalty note for budget s.

    Equality budget: max(0, max over k != s of (m_s - m_k) / (k - s)^2). Inequality budget: max(0, max over
    k > s of (M_s - M_k) / (k - s)^2). Every rho > rho* is exact, and at rho = rho* > 0 an infeasible
    minimizer ties with the optimum."""
    n = len(m) - 1
    if budget == EQUALITY:
        terms = [(m[s] - m[k]) / (k - s) ** 2 for k in range(n + 1) if k != s]
    else:
        terms = [(M[s] - M[k]) / (k - s) ** 2 for k in range(s + 1, n + 1)]
    return float(max([0.0] + terms))


def write_critical(optima, networks, out_dir):
    """Compute rho* for every budget of the networks, merge it into out_dir/critical_rho.json and return all
    of it. Checks that the coverage curve gives back the stored optimum f* of every budget."""
    path = Path(out_dir) / CRITICAL_FILE
    found = json.loads(path.read_text()) if path.exists() else {}
    for city in networks:
        _, _, c, edge_index, w, _, _ = rb.load_network(city)
        m, M = coverage_curves(c, edge_index, w)
        budgets = {}
        for key, entry in optima[city]["budgets"].items():
            s, budget = entry["s"], entry["budget"]
            best = m[s] if budget == EQUALITY else M[s]
            if abs(best - entry["f_star"]) > 1e-9:
                raise RuntimeError(f"{city} {key}: coverage curve gives {best}, gurobi.json has {entry['f_star']}")
            budgets[key] = {"s": s, "budget": budget, "critical_rho": critical_rho(m, M, s, budget)}
        found[city] = {"m": m.tolist(), "budgets": budgets}
    path.write_text(json.dumps(found, indent=1) + "\n")
    return found


def best_feasible(incumbents, final=None):
    """Return the least f over the feasible incumbents and the final feasible answer, or None if none."""
    values = [entry["f"] for entry in incumbents if entry["feasible"]]
    if final is not None:
        values.append(final)
    return min(values) if values else None


def gap_percent(best, f_star):
    """Return the gap of the best feasible f to f_star in percent, 0 within OPT_TOL, None without an answer.

    The gap is relative to f_star, so f_star must be positive, as it is on every WDN network."""
    if f_star <= 0:
        raise ValueError(f"the gap in percent needs a positive optimum, got f_star = {f_star}")
    if best is None:
        return None
    return 0.0 if best <= f_star + rb.OPT_TOL else 100 * (best - f_star) / f_star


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
    best = best_feasible(solve["incumbents"], solve["f"] if solve["feasible"] else None)
    return {"run": run_name(city, s, budget, label, solver), "city": city, "s": s, "budget": budget,
            "rho_label": label, "rho": rho, "solver": solver, "settings": {"threads": 1, "mip_gap": 0.0},
            "f_star": f_star, "run_time_seconds": solve["runtime_seconds"], "time_limit_seconds": time_limit,
            "num_reads": 1, "feasible_fraction": float(final_feasible(solve["incumbents"])),
            "any_feasible_incumbent": best is not None,
            "optimal_fraction": float(solve["time_to_optimum_seconds"] is not None),
            "within_fraction": float(within_time is not None),
            "best_feasible_objective": best, "gap_percent": gap_percent(best, f_star),
            "tts99_optimal_seconds": solve["time_to_optimum_seconds"] if solve["time_to_optimum_seconds"] is not None
            else math.inf,
            "tts99_within_seconds": within_time if within_time is not None else math.inf,
            "gurobi": {key: solve[key] for key in ("status", "mip_gap", "time_to_proof_seconds", "energy", "bound")},
            "attempts": attempt, "incumbents": solve["incumbents"]}


def final_feasible(incumbents):
    """Return whether Gurobi's final answer, its last incumbent, meets the budget (False without an incumbent).

    This is Gurobi's feasible fraction: its one answer is the final incumbent, the QUBO minimum when Gurobi
    proves optimality. An earlier feasible incumbent, such as the empty placement that branch and bound often
    visits first, does not make a final answer below the critical penalty feasible."""
    return bool(incumbents) and bool(incumbents[-1]["feasible"])


def run_task(task):
    """Run one task, add its sufficient bound and PAR times, write its JSON file and return the record.
    refresh() adds rho* afterwards."""
    city, s, budget, label, solver = task[:5]
    out_dir = Path(task[-1])
    record = (gurobi_run if solver == "Gurobi" else sampler_run)(task[:-1])
    _, _, c, edge_index, w, _, _ = rb.load_network(city)
    limit = record["time_limit_seconds"]
    record["sufficient_bound"] = threshold(c, incident_weight(edge_index, w, len(c)), s, budget)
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


def run_files(out_dir):
    """Return the run files in out_dir, every JSON file but run_settings.json and the critical penalties."""
    return sorted(path for path in Path(out_dir).glob("*.json") if path.name not in ("run_settings.json", CRITICAL_FILE))


def refresh(out_dir, optima=None):
    """Recompute, without sampling, every derived field of the run files in out_dir and rewrite summary.csv.

    Adds rho* and rho / rho* from critical_rho.json, computing the missing networks with Gurobi from optima.
    Recomputes a sampler's TTS99 from its time per read and fractions, Gurobi's feasible fraction from its final
    incumbent and its best feasible answer from all its incumbents, and the PAR times. Renames the old threshold field to sufficient_bound. Returns the records."""
    out_dir = Path(out_dir)
    paths = run_files(out_dir)
    runs = [(path, json.loads(path.read_text())) for path in paths]
    critical_path = out_dir / CRITICAL_FILE
    stored = json.loads(critical_path.read_text()) if critical_path.exists() else {}
    missing = sorted({run["city"] for _, run in runs} - set(stored))
    if missing:
        stored = write_critical(optima, missing, out_dir)
    records = []
    for path, run in runs:
        key = f"{run['s']}_{run['budget']}"
        crit = stored[run["city"]]["budgets"][key]["critical_rho"]
        if run["solver"] == "Gurobi":
            best = best_feasible(run["incumbents"])
            run["feasible_fraction"] = float(final_feasible(run["incumbents"]))
            run["any_feasible_incumbent"] = best is not None
            run["best_feasible_objective"] = best
            run["gap_percent"] = gap_percent(best, run["f_star"])
        else:
            t = run["time_per_read_seconds"]
            for target in ("optimal", "feasible", "within"):
                run[f"tts99_{target}_seconds"] = tts_99(t, run[f"{target}_fraction"])
        for target in ("optimal", "within"):
            run[f"tts99_{target}_par_seconds"], run[f"{target}_reached"] = par(
                run[f"tts99_{target}_seconds"], run["time_limit_seconds"])
        record = {}
        for name, value in run.items():
            if name == "threshold":
                record["sufficient_bound"] = value
            elif name not in ("rho_over_threshold", "critical_rho", "rho_over_critical"):
                record[name] = value
        record["critical_rho"] = crit
        record["rho_over_critical"] = record["rho"] / crit if crit > 0 else None
        path.write_text(json.dumps(record, indent=1, default=rb._json_default) + "\n")
        records.append(record)
    write_summary(records, out_dir / "summary.csv")
    return records


def write_summary(records, path):
    order = {name: k for k, name in enumerate(rb.NETWORKS)}
    records = sorted(records, key=lambda r: (order.get(r["city"], 99), -r["s"], r["budget"], r["rho"], r["solver"]))
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        for record in records:
            writer.writerow({k: ("inf" if isinstance(record.get(k), float) and math.isinf(record[k]) else record.get(k))
                             for k in COLUMNS})


def _distinct_rhos(labels):
    """Return the positions of the first label of each distinct rho value, so "2" and "2.0" run once."""
    seen, keep = set(), []
    for k, label in enumerate(labels):
        key = label if label == "nb" else float(label)
        if key not in seen:
            seen.add(key)
            keep.append(k)
    return keep


def _is_penalty(label):
    """Return whether label is a finite number of at least 0."""
    try:
        value = float(label)
    except ValueError:
        return False
    return math.isfinite(value) and value >= 0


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
    parser.add_argument("--refresh", action="store_true",
                        help="recompute rho*, TTS99, Gurobi's best feasible answer and the summary, without sampling")
    parser.add_argument("--force", action="store_true",
                        help="remove every run file in --out before writing the new runs")
    args = parser.parse_args(argv)

    if args.refresh:
        records = refresh(args.out, json.loads(args.gurobi.read_text())["networks"])
        print(f"{len(records)} run files refreshed in {args.out}")
        return

    if args.plot:
        from rho_sweep_figures import make_figures

        make_figures(args.out)
        return
    # A folder with run files is refused, so a partial run cannot mix its settings with the committed sweep.
    existing = run_files(args.out)
    if existing and not args.force:
        parser.error(f"{args.out} already holds {len(existing)} run files. Pass --force to replace them all, "
                     "or choose another --out")
    # Check every argument and the optima, and build the tasks, before deleting anything, so a mistake leaves the
    # old runs intact.
    if args.num_reads is not None and args.num_reads < 1:
        parser.error("--num-reads must be at least 1")
    if not (math.isfinite(args.time_limit) and args.time_limit > 0):
        parser.error("--time-limit must be a positive number of seconds")
    if args.workers < 1:
        parser.error("--workers must be at least 1")
    for label in args.rhos:
        if label != "nb" and not _is_penalty(label):
            parser.error(f"--rhos takes finite numbers of at least 0 and nb, not {label}")
    args.rhos = [args.rhos[k] for k in _distinct_rhos(args.rhos)]
    optima = json.loads(args.gurobi.read_text())["networks"]
    missing = sorted(set(args.networks) - set(optima))
    if missing:
        parser.error(f"{args.gurobi} has no optima for {', '.join(missing)}")
    for city in args.networks:
        rb.check_stored_optima(city, optima[city])
    tasks = tasks_for(optima, args.networks, args.rhos, args.solvers, args.num_reads, args.time_limit, args.out)
    for path in existing:
        path.unlink()
    # The critical penalties come from the same optima, so rebuild them rather than keep stale ones.
    (args.out / CRITICAL_FILE).unlink(missing_ok=True)
    args.out.mkdir(parents=True, exist_ok=True)
    settings = {"versions": rb.versions(), "threads": 1, "time_limit_seconds": args.time_limit,
                "num_reads": args.num_reads, "workers": args.workers, "grid": args.rhos, "par_factor": PAR_FACTOR,
                "within": WITHIN, "opt_tol": rb.OPT_TOL, "load_average_at_start": list(os.getloadavg())}
    (args.out / "run_settings.json").write_text(json.dumps(settings, indent=1) + "\n")
    if args.workers > 1:
        with get_context("spawn").Pool(args.workers) as pool:
            records = pool.map(run_task, tasks, chunksize=1)
    else:
        records = [run_task(task) for task in tasks]
    records = refresh(args.out, optima)
    print(f"{len(records)} runs written to {args.out}")


if __name__ == "__main__":
    main()
