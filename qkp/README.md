# Quadratic knapsack instances from sensor placement

This folder turns the sensor-placement problem from the notebooks into quadratic knapsack (QKP) benchmark instances, for testing classical and quantum constraint-handling methods on a realistic constrained problem with known optima.

The objective is the one in `WDN_Sensor_Placement.ipynb`, but the budget is an inequality, so a solution may use fewer than `s` sensors.

```text
min  sum_i c_i x_i + sum_(i,j) w_ij (1 - x_i)(1 - x_j)
s.t. sum_i x_i <= s,   x in {0, 1}^n
```

`c_i` is the junction's demand divided by the largest demand (by 1 when every demand is 0), plus its degree divided by `n - 1` (networkx's degree centrality), and `w_ij` is the pipe's edge betweenness. Before #9 the degree term was divided by `n - 1` twice, as `WDN_Sensor_Placement_Latest.ipynb` still does, which left it at most `1 / (n - 1)`.

## Instances

The 89 `wdn_*` files in `instances/` cover 45 networks in `Data/WDN_Data` with 12 to 964 nodes. One budget is the sensor count of the unbudgeted optimum, so it does not bind, and the other is half of that, so it does. Fossolo's unbudgeted optimum places a single sensor, so it has only that budget. Each file stores the problem in a generic QKP form with linear `values`, pairwise `quadratic_values`, a `constant`, a `sense`, integer `weights` and a `capacity`, plus the junction names in `items` and its Gurobi 13.0.2 optimum in `optimal_objective` and `optimal_solution`.

Every network except Test comes from the [Water Distribution System Research Database](https://uknowledge.uky.edu/wdsrd/), which releases its networks under CC BY-NC 4.0. Each of those instance files records the network's recommended citation in `network_source`, so reuse should credit it and stay non-commercial.

## Regenerating

Run this from the repository root. It needs `networkx`, and `--solve` also needs `gurobipy`.

```bash
python -m qkp.qkp_generation --solve
```

It rewrites `qkp/instances` from `Data/WDN_Data` in about 15 seconds and reproduces the committed files byte for byte. The generator also knows 13 larger networks, with 1,167 to 14,999 nodes, whose instances are not committed. Add `--max-nodes 20000 --out <folder>` to write them too. The three largest take 10 to 15 minutes each, almost all of it computing edge betweenness.

`read_epanet_network` reads a network from its EPANET `.inp` file, keeping every junction, reservoir and tank as a node and every pipe, pump and valve as an edge. Apart from Test and the five networks converted by hand (Apulia, Fossolo, ZJ, Modena and Kentucky), the networks in `Data/WDN_Data` were converted from their EPANET files with this rule.

## Synthetic networks

`synthetic_wdn_generation.py` builds the same sensor-placement problem on random networks of any size. Junctions are placed at random in the unit square and joined by their Euclidean minimum spanning tree, and random Delaunay edges then close loops. The networks are planar with an average degree of about 2.6, close to the real ones, and demands are lognormal with a similar spread. `instances/` has 98 of them, from 50 networks with 10 to 100 junctions in steps of 10 and five seeds per size. Budgets and recorded optima follow the same rules as the real instances, except that a network whose unbudgeted optimum places one sensor gets only that budget, as two of the 10-junction networks do. A network whose unbudgeted optimum places no sensor is rejected with an error, as 10 junctions with seed 5 are. Each file keeps the generator arguments that rebuild it. The command below writes other sizes or seeds, and it needs `gurobipy` to find the unbudgeted optimum.

```bash
python -m qkp.synthetic_wdn_generation --sizes 120 150 --seeds 5 6
```

## Random instances with integer weights

All of the sensor-placement instances have unit weights, so their constraint only counts items. `random_qkp_generation.py` draws instances with general integer weights from the generator of Gallo, Hammer and Simeone (1980), which most of the QKP literature uses. Each profit is nonzero with the given density and then a uniform integer in [1, 100], weights are uniform in [1, 50], and the capacity is uniform between 50 and the total weight. `instances/` has 60 of them, with 10 to 50 items, densities of 25%, 50%, 75% and 100%, and three seeds, each with its Gurobi-proven optimum. With 100 items and a density of 50% or more, Gurobi did not prove optimality within two minutes, so `--solve` is optional.

```bash
python -m qkp.random_qkp_generation --sizes 60 80 --densities 25 --seeds 0 1 --solve
```

Rerunning `python -m qkp.synthetic_wdn_generation` and `python -m qkp.random_qkp_generation --solve` with Gurobi 13.0.2 reproduces the committed files byte for byte.

## Hard instances from the Jooken knapsack recipe

Gurobi proves every optimum above within seconds. `multigroup_qkp_generation.py` builds harder instances from the 0-1 knapsack generator of Jooken, Leyman and De Causmaecker (2022) and adds a bonus for pairs of items.

Most items come in size groups. An item in group 1 weighs a little over half the capacity, an item in group 2 a little over a quarter, and so on, halving each time. Every item is worth about what it weighs. The last fifth of the items are small, with a weight and a value from 1 to 300. Since value tracks weight, almost every full knapsack scores close to the best one, so a solver has little it can rule out.

Each pair of items gets a bonus with probability `density / 100`. The bonus is a random whole number up to `pair_strength` times the smaller of the two item values, so no bonus is worth more than `pair_strength` times either item alone and a small item never becomes worth much more than it weighs. With `pair_strength = 0` the instance is Jooken's knapsack instance unchanged.

`instances/` has 12 of them. All have 150 items, a capacity of 1,000,000, 10 groups and a density of 100%, and six use a pair strength of 0.01 and six use 0.001, with seeds 0 to 5. Pairs whose bonus rounds down to zero are left out, which leaves 5,516 to 8,052 bonuses out of 11,175 pairs. These two settings were the hardest in a sweep over 50 to 150 items, capacities of 1 million and 10 billion, 10 or 14 groups, pair strengths from 0 to 1 and densities of 25% and 100%. Larger bonuses made the instances easier.

Gurobi 13.0.2 on one thread did not prove any of the 12 optimal within 30 minutes. Each file records its best solution in `best_known_objective` and `best_known_solution`, with `proven_optimal` set to false. The `gurobi` entry holds the upper bound, the relative gap and every improved solution Gurobi found, with the time it found it, so another method's result can be scored by how long Gurobi took to match it.

| Pair strength | Gap after 30 minutes | Gurobi finds its final answer |
|---|---|---|
| 0.01 | 0.84% to 1.14% | 2.4 s to 20 minutes |
| 0.001 | 0.05% to 0.09% | 0.2 to 56 s |

The gap is how far the upper bound sits above Gurobi's answer, so the optimum may be higher by up to that much. The times depend on the machine.

The command below rebuilds the 12 files with fresh Gurobi results in about six hours. Without `--solve` it writes the instances without the `gurobi` entries, and `--out` writes them somewhere other than `qkp/instances`.

```bash
python -m qkp.multigroup_qkp_generation --solve 1800
```

## Do the hard instances fit on quantum hardware?

`quantum_hardware_fit.py` checks this for the instance with pair strength 0.01 and seed 0, without using any quantum hardware time. The report in `reports/quantum_hardware_fit.pdf` explains the results, and `results/quantum_hardware_fit.json` holds the numbers.

It writes the instance as a QUBO in two ways. The slack penalty needs 20 extra binary variables to hold the unused capacity, 170 in all. The unbalanced penalty of Montanez-Barrera et al. (2022) needs none, but it does not guarantee a feasible minimum. Both couple every pair of variables.

For IBM it builds a one-layer QAOA circuit from the unbalanced QUBO and maps it onto the working couplers of the 156-qubit Heron r2 layout of `FakeMarrakesh`, leaving out the 13 couplers the snapshot marks as dead. Qiskit maps the 150-item circuit to 63,183 two-qubit gates, so with each gate failing at its own coupler's error a run almost never finishes without a gate error. Even with no routing, a CNOT and phase circuit needs at least one CNOT per coupled pair, 11,175 in all. The same recipe with 20 items maps to 693 gates, and Gurobi proves that instance optimal in a few hundredths of a second.

For D-Wave it embeds fully connected problems on the Advantage and Advantage2 layouts. The `busclique` embedder of `minorminer` gives 180 and 184 variables with every qubit working, but those are the largest cliques of its own construction, not the largest problems that embed. Adding variables greedily in the unused qubits, 150 variables embed on both layouts with about 2% of the qubits removed at random, with chains of at most 17 qubits. With about 5.6% removed the search reaches 143 and 151, and with about 8% removed, close to the share missing on Advantage2, it stops at 125 and 137. The embeddings are in `results/clique_embeddings`, and the tests check each one from scratch. So size is borderline on Advantage2, and precision rules the instance out. Its item values run from 8 to 500,301, and 59 of the 150 items are worth less than 1% of the largest, which is finer than the roughly 1% precision an annealer sets its coefficients to.

The command below rewrites the results and the embeddings in a few minutes. It needs `qiskit`, `qiskit-ibm-runtime`, `dwave-networkx` and `minorminer`, and `--gurobi` also needs `gurobipy`. Adding `--annealer-only` recomputes only the D-Wave rows and the embeddings, which needs only `dwave-networkx` and `minorminer`. Adding `--gate-only` recomputes only the IBM rows and keeps the stored Gurobi times.

```bash
python -m qkp.quantum_hardware_fit --gurobi 120
```

## How simple heuristics compare

`classical_baselines.py` runs three classical methods on each of the 12 hard instances and compares them with Gurobi's 30-minute answer. A swap search works on the constrained problem. It adds the best item or swaps one packed item for one unpacked item until neither helps, then drops one to three random items, refills the knapsack and climbs again, for 60 seconds. Simulated annealing and tabu search from `dwave-samplers` sample the slack and unbalanced QUBOs that `quantum_hardware_fit.py` builds, with both unbalanced strengths set to 1 as in the hardware check. Each answer keeps only the items and counts only if it fits. `results/classical_baselines.json` keeps every answer with its items and the time Gurobi took to match it.

| Method | Time per instance | Below Gurobi, pair strength 0.01 | Below Gurobi, pair strength 0.001 | Samples that fit |
| --- | --- | --- | --- | --- |
| Swap search | best found after 1.6 to 45 s of 60 s | 0.19% to 0.32% | 0.08% to 0.17% | |
| Simulated annealing, slack QUBO | 24 to 26 s | 3.1% to 5.1% | 0.80% to 1.2% | all 100 |
| Tabu search, slack QUBO | 30 s | 25.7% to 25.9% | 23.6% to 23.8% | all 10 |
| Simulated annealing, unbalanced QUBO | 18 to 26 s | 3.1% to 3.8% | 0.49% to 0.65% | 30 to 50 of 100 |
| Tabu search, unbalanced QUBO | 30 s | 2.5% to 3.5% | 0.47% to 0.70% | 2 to 8 of 10 |

No method reached Gurobi's 30-minute answer on any instance, and Gurobi had matched every answer they found within 1.3 seconds. These instances are hard for simple heuristics too, not only for Gurobi's proof of optimality.

The slack penalty has to outweigh the whole objective, so the slack QUBO's coefficients reach about 1e19, where neighbouring float64 numbers are 2,048 apart. Every sample fits, but the objective is lost in the rounding. On the instance with pair strength 0.001 and seed 0 the samplers report a lowest energy of -4,980,736, although no packing scores more than its upper bound of 1,011,008. Tabu search stalls even on a 12-item instance with 22 QUBO variables, at 626 against an optimum of 1,136.

The unbalanced penalty `-h + h**2` is small only when the load is within a few units of the capacity, on either side, so the samples land just under or just over it. On the two seed 0 instances, simulated annealing's samples ended between 20 units under and 19 units over the capacity of 1,000,000. Half or more of them do not fit, and the lowest-energy sample fits on only 4 of the 12 instances for simulated annealing and 5 of 12 for tabu search. Other strengths would change this, which is not explored here.

The command below rewrites the results in about six minutes with six worker processes. It needs `numpy` and `dwave-samplers`. The swap search and tabu search stop on the clock, so their answers can change from run to run.

```bash
python -m qkp.classical_baselines
```

## Pareto fronts with three objectives

`multiobjective.py` treats the two terms of the objective and the number of sensors as three objectives, following Kotil et al., "Quantum approximate multi-objective optimization", Nat. Comput. Sci. 5, 1168-1177 (2025). They are the node cost `f1 = sum_i c_i x_i`, the betweenness `f2 = sum_(i,j) w_ij (1 - x_i)(1 - x_j)` of the pipes with no sensor at either end, and the sensor count `f3 = sum_i x_i`. Each is a QUBO on the same variables, so every weighted sum is a QUBO whose couplings sit on the pipes, and the budget needs no penalty. The objectives are read from the `wdn_*` instances, where `w_ij` is the quadratic value and `c_i = values_i + W_i`, with `W_i` the summed weight of the pipes at junction `i`.

The exact front comes from the epsilon-constraint method with Gurobi. For each sensor count `k` it minimizes `f1`, then `f2` with `f1` held at its minimum, and then asks for an `f2` at least 1e-6 lower, until no placement with `k` sensors is left. Removing the points that a placement with fewer sensors dominates leaves the front. `results/pareto_fronts/` holds the front of every network with 12 to 45 nodes and of ZJ (114 nodes), with one placement per point, whether each point is supported, the hypervolume, and a `summary.json`. A supported point is optimal for some weighted sum with every weight positive, so it is a point that a weighted-sum method can reach. The reference point of the hypervolume is the individual maxima, the sum of the positive costs, the total pipe weight and `n`. The normalized hypervolume divides by the volume of the box between the individual minima and maxima.

| Network | Nodes | Pipes | Front points | Supported | Normalized HV | HV share of supported points | MIP solves | Seconds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Fourteen_Pipe | 12 | 14 | 19 | 9 | 0.651 | 98.3% | 135 | 0.2 |
| Modified_Nineteen_Pipe * | 14 | 21 | 43 | 28 | 0.700 | 99.5% | 131 | 0.2 |
| Nineteen_Pipe * | 14 | 21 | 20 | 15 | 0.727 | 99.9% | 105 | 0.1 |
| Test | 18 | 18 | 21 | 10 | 0.658 | 99.8% | 153 | 0.1 |
| New_York_Tunnel | 20 | 21 | 54 | 27 | 0.698 | 99.6% | 345 | 0.7 |
| Anytown | 22 | 41 | 288 | 60 | 0.706 | 98.9% | 1009 | 6.8 |
| Apulia | 24 | 34 | 120 | 28 | 0.674 | 99.1% | 1111 | 4.0 |
| Jilin | 28 | 34 | 138 | 31 | 0.748 | 99.3% | 1651 | 7.0 |
| VA1 | 31 | 35 | 205 | 56 | 0.764 | 99.6% | 1068 | 2.4 |
| Hanoi | 32 | 34 | 349 | 78 | 0.728 | 99.5% | 1367 | 3.6 |
| EPANET_Net_2 * | 36 | 40 | 442 | 102 | 0.809 | 99.8% | 2135 | 6.2 |
| Fossolo | 37 | 58 | 282 | 77 | 0.680 | 99.7% | 2880 | 23.4 |
| FOWM | 45 | 49 | 148 | 61 | 0.767 | 99.7% | 2254 | 13.0 |
| ZJ | 114 | 164 | 3199 | 423 | 0.818 | 99.9% | 62251 | 1043.2 |

The networks marked * have junctions with a negative demand, an inflow in EPANET, so their costs go negative. Modified_Nineteen_Pipe and EPANET_Net_2 have one such junction and Nineteen_Pipe has two. On every network the supported points alone reach 98.3% to 99.9% of the hypervolume, measured from the individual maxima. The fronts match brute-force enumeration on every network with up to 24 nodes. On the six networks with 28 to 45 nodes, computing each front a second way, with the bound on `f1` instead of `f2` (`bound="f1"`), gives the same front. ZJ is too large for either check. The method would miss a point within 1e-6 in `f2` of another point with the same `k`, so its fronts are exact only when no two such points are that close. The second solve of each step also holds `f1` within 1e-9 of its minimum, relative once `f1` exceeds 1. On ZJ, where `f1` reaches 13.3, that allowance can exceed the 1e-8 to which the points are rounded. The times are for one Gurobi 13.0.2 thread on a laptop and vary between machines, but the fronts do not.

The command below writes them in one to two minutes. It needs `numpy`, `scipy` and `gurobipy`. `--networks apulia_24nodes` recomputes one network, and `--max-nodes` takes in larger ones. ZJ alone (`--networks zj_114nodes`) takes about 17 minutes.

```bash
python -m qkp.multiobjective
```

Larger networks run one sensor count per process. With `--checkpoints DIR`, each count is saved to `DIR/<network>/` as soon as it finishes, and a second run with the same folder solves only the missing counts. A Gurobi solve that stops without proving optimality or infeasibility is retried from scratch with a new seed, up to three times. The `seconds` stored for such a run add up the counts, and `wall_seconds` is the time on the clock.

```bash
python -m qkp.multiobjective --networks modena_272nodes --checkpoints checkpoints --workers 8
```

## Weighted-sum sampling of the three objectives

`multiobjective_sampling.py` follows the weighted-sum approach of Kotil et al. It draws random positive weightings of the three objectives, scales each objective by its range, and minimizes each weighted sum with simulated annealing (`dwave-samplers`), tabu search (`dwave-samplers`), simulated quantum annealing (OpenJij) or Gurobi. Every sample enters one archive of nondominated points per network and solver. Each run gets 600 s of solver time on one thread, with 100 reads per weighting for the samplers and one exact solve per weighting for Gurobi. Only the solver calls count toward the 600 s. The runs went three at a time on AC power. Each run file records the package versions and the number of runs at a time, and the Gurobi files also record the load average when the run started. `results/weighted_sampling/` holds one file per network and solver, with the archive, its placements and a trace of the hypervolume at log-spaced times, and a `summary.json`.

| Network | Nodes | Gurobi | Simulated annealing | Tabu | Simulated quantum annealing | Exact front |
|---|---:|---:|---:|---:|---:|---:|
| Apulia | 24 | 0.6678 | 0.6692 | 0.6531 | 0.6653 | 0.6736 |
| Fossolo | 37 | 0.6775 | 0.6789 | 0.6719 | 0.6765 | 0.6800 |
| ZJ | 114 | 0.8166 | 0.8168 | 0.8148 | 0.8151 | 0.8177 |
| Modena | 272 | 0.8075 | 0.8065 | 0.7980 | 0.7926 | |
| Kentucky | 859 | 0.8859 | 0.8834 | 0.8753 | 0.8599 | |

The table gives the normalized hypervolume after 600 s. The reference point and normalization are defined as for the exact fronts above. Gurobi solves each weighted sum with a zero MIP gap and an optimality tolerance of 1e-9, after multiplying the scaled sum by 1000, so each answer is the optimum of its weighted sum and a supported point. A solve stopped by the time cap returns nothing, because its incumbent is not proven optimal. Only one solve hit its time cap, the last one on Fossolo. Every point in the five Gurobi archives is supported within its archive, including all 9,559 on Kentucky. On the three networks with an exact front Gurobi finds most supported points (27 of 28, 75 of 77 and 407 of 423) and no unsupported ones. Simulated annealing finds 38, 154 and 942 exact front points on these three networks, of which 10, 77 and 567 are unsupported, and leads on all three. Gurobi leads on Modena and Kentucky.

```bash
python -m qkp.multiobjective_sampling --workers 3
```

## Tests

```bash
python -m pytest tests/test_qkp_generation.py tests/test_synthetic_wdn_generation.py \
    tests/test_random_qkp_generation.py tests/test_multigroup_qkp_generation.py \
    tests/test_quantum_hardware_fit.py tests/test_qkp_classical_baselines.py \
    tests/test_multiobjective.py tests/test_multiobjective_sampling.py
```

The tests check the cost terms on a hand-worked graph, the EPANET reader, every committed optimum against its stored solution, and that every committed instance rebuilds from `Data/WDN_Data` or from its generator arguments. The 10-item and 10-junction optima are also checked by brute force. For the Jooken-style instances they check the size groups on a hand-worked example, that every recorded best solution fits and matches its objective and Gurobi log, and that the Gurobi logging finds the brute-force optimum of a 12-item instance. For the hardware check they compare the slack QUBO minimum with the brute-force optimum, check the unbalanced QUBO and its spin form against their formulas on every assignment, check `busclique` against its known clique sizes on small Pegasus and Zephyr layouts, check that the greedy extension keeps every embedding valid, and check every committed embedding from scratch. For the baselines they check that the swap search and simulated annealing reach the brute-force optimum of a 12-item instance, that sampled answers fit and are scored correctly, that simulated annealing reaches the brute-force lowest energy of a small unbalanced QUBO from the hardware check, and that every stored answer fits and recomputes to its stored objective and Gurobi time. For the Pareto fronts they check the three objectives on a hand-worked graph, the weighted QUBO on every assignment, the hypervolume against hand-worked values and a count of unit cubes, the supported points on a hand-worked set, and the Gurobi front, with the bound on either objective, against brute force on small graphs where many placements tie. They check the fast filter for three objectives against the definition of dominance on points with many ties, that the front solved one count per process matches the one from a single model and resumes from its saved counts, and that the supported points come out the same when split over processes. They check that every step records a nondominated point, and that a step far below Gurobi's tolerances raises an error instead of recording a placement that only the tolerance admits. They also check that every committed point is a nondominated placement whose objectives, supported flag and hypervolume recompute, and the committed fronts with up to 20 nodes against brute force. For the weighted-sum sampling they check that the weightings are reproducible and shared by every solver, the weighted QUBO and its binary quadratic model on every assignment, that the archive keeps one placement per nondominated point however the points arrive, and that Gurobi returns a brute-force minimizer of each weighting. They check that sampling never beats the exact front of a small graph and reaches every supported point, that each run stops near its time limit, that each Gurobi solve gets only the time left in the run, and that every committed run recomputes from its placements. They check that Gurobi's answer to one Kentucky weighting is no worse than any committed placement, which fails without the factor of 1000, and that a solve stopped with an unproven incumbent returns nothing. For every committed run they check the stored fields, that the trace never decreases, that the found exact and supported points recount, that no mix of other points in a Gurobi archive beats one of its points, and that `summary.json` matches the run file. The tests that need `qiskit`, `dwave-networkx`, `dwave-samplers`, `openjij` or `gurobipy` are skipped when it is missing.
