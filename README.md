# Sensor Placement in Water Distribution Networks (WDN)

This repository consists of notebooks using which, we formulate an optimization problem to identify the optimal placement of pressure sensors in a Water Distribution Network (WDN). The WDN is represented on a constrained graph `G(V,E)`, where `V` is the set of vertices and `E` is the set of edges.

The solution to this graph problem is explored using different reformulations of the problem.

First, we formulate the graph optimization problem as a Mixed Integer Program (MIP) (Speziali et al. (2021)):

```
min_{x} sum_{i in V} c_{i}x_{i} + sum_{(i, j) in E} w_{ij}(1 - x_{j} - x_{i} + x_{i}x_{j})
s.t. sum_{i in V} x_{i} = s
x_{i} in {0,1}^{n}
```

Here, `c_{i}` represents the cost of the `i`-th node, `w_{ij}` represents the weight corresponding to the edge between nodes `i` and `j`, and `x_{i} in {0, 1}^{n}` is a binary decision variable that indicates whether a sensor is placed at the `i`-th node. `s` is the predefined total number of sensors.

Next, the Quadratic Unconstrained Binary Optimization (QUBO) formulation of the graph problem is explored. Consider the MIP model from before:

```
min_{x} sum_{i in V} c_{i}x_{i} + sum_{(i, j) in E} w_{ij}(1 - x_{j} - x_{i} + x_{i}x_{j})
s.t. sum_{i in V} x_{i} = s
x_{i} in {0,1}^{n}
```

To implement the problem as a QUBO, the constraint should be lifted up into the objective function such that the problem becomes unconstrained. This is performed as follows:

```
min_{x} sum_{i in V} c_{i}x_{i} + sum_{(i, j) in E} (w_{ij}(1 - x_{j} - x_{i} + x_{i}x_{j})) + rho(sum_{i in V} x_{i} - s)^2
```

where `rho` is a scalar penalty term. Further simplification leads to

```
min_{x} sum_{i in V} c_{i}x_{i} + sum_{(i, j) in E} w_{ij} - sum_{(i, j) in E} w_{ij}x_{j} - sum_{(i, j) in E} w_{ij}x_{i} + sum_{(i, j) in E} w_{ij}x_{i}x_{j} + rho sum_{i in V} x_{i}^2 - 2rho sum_{i in V} x_{i}s + rho s^2
```

Since `x_{i}` is a binary variable, we can write `x_{i}` as `x_{i}^2`. Taking this into account, the problem now becomes:

```
min_{x} sum_{i in V} c_{i}x_{i}^2 + sum_{(i, j) in E}w_{ij} - sum_{(i, j) in E} w_{ij}x_{j}^2 - sum_{(i, j) in E} w_{ij}x_{i}^2 + sum_{(i, j) in E} w_{ij}x_{i}x_{j} + rho sum_{i in V} x_{i}^2 - 2rho sum_{i in V} x_{i}^2s + rho s^2
```

Performing some algebraic manipulations, we have our QUBO problem:

```
min_{x} ( sum_{i in V} (c_i + rho - 2rho s - w_{ij})x_i^2 + sum_{(i,j) in E} w_{ij}x_i x_j + rho s^2 + sum_{(i,j) in E} w_{ij} )
```

where `s` is the total number of sensors that is predefined.

The optimal sensor placement problem is solved using five different solvers: Gurobi, dwave-tabu Tabu Search Sampler, dwave-neal Simulated Annealing Sampler, D-Wave Leap Hybrid Quantum-Classical solver and D-Wave Advantage 4.1 Quantum Annealer.
Additionally, we leverage **[Networkx](https://networkx.github.io/)** for network models and graphs.

## Rerunning the annealing baselines

`rerun_baselines.py` reruns simulated annealing (dwave-neal), tabu search (dwave-tabu) and simulated quantum
annealing (OpenJij) on Apulia, Fossolo, ZJ, Modena and Kentucky (issue #13). For each network it takes the
unconstrained optimum `s*` from Gurobi and the binding budget `floor(s*/2)`, with the equality and the
inequality budget, at `rho = 2` and at the notebook's `rho = sum_i |c_i| + 1`. It needs `gurobipy` with a
license and `openjij`.

```
python rerun_baselines.py --gurobi-only --workers 3 --time-limit 600 --force   # gurobi.json, about 1 h 20 min
python rerun_baselines.py --reuse-gurobi --workers 3 --time-limit 600 --force   # the samplers, about 6 h
```

`--force` is needed because `logs/reruns` already holds the committed runs and `gurobi.json`. Without it the
script refuses to write over them, so a partial run cannot replace the committed results. `--reuse-gurobi`
also refuses a `gurobi.json` without QUBO solves, or one whose networks or optima no longer match the
current network files. Each worker starts fresh with one BLAS and OpenMP thread.

The results are in `logs/reruns` (see its README). TTS99 there uses the time of one read.

`rho_sweep.py` runs the same four solvers over a grid of penalties `rho` for every budget, and plots the
feasible fraction, the gap and TTS99 against `rho`. The runs, figures and results are in `logs/rho_sweep` (see its
README).
