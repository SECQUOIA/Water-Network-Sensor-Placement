# Reruns of the annealing baselines with Gurobi times (issues #13 and #34)

Written by `rerun_baselines.py`. The networks use the costs of #9 and the network files corrected in #29.

- `gurobi.json` has, for each network, `n`, the number of pipes and `s*`, the number of sensors Gurobi
  places with no budget. For each budget it has the Gurobi optimum `f*` of the constrained model, with the
  sensors placed, the time to the optimum and the time to the proof. It also has Gurobi's answer to the
  QUBO with each penalty, with the same two times, the answer it ended with, its bound, every incumbent,
  and the best incumbent that meets the budget with its gap to `f*`. In every committed QUBO solve that
  best incumbent is the final answer.
- `<network>_s<s>_<budget>_rho<penalty>_<solver>.json` is one sampler run. `penalty` is `2` for `rho = 2`
  or `nb` for the notebook's `rho = sum_i |c_i| + 1`. The file holds the seed, the solver settings, the
  time of the sampler calls, the fraction of feasible and of optimal reads, the best feasible objective and
  its gap to `f*`, the sensors of that read, the number of reads with each number of sensors, and TTS99.
- `summary.csv` has one row per sampler run.
- `run_settings.json` has the package versions and the run settings.

The budgets are `s*` and `floor(s*/2)` when that is at least 1, each as an equality and as an inequality.
Fossolo has `s* = 1`, so it has one budget. A read is feasible when its node variables place exactly `s`
sensors (equality) or at most `s` (inequality). The slack bits of the inequality QUBO are not counted. A
read is optimal when it is feasible and its objective, computed from the node variables, is within 1e-6 of
`f*` for the same budget. TTS99 is `t max(1, log(0.01) / log(1 - p))`, with `t` the run time divided by
the number of reads and `p` the fraction of optimal reads. It is never less than one read, and it is `inf`
when no read was optimal. `python rerun_baselines.py --refresh-tts` recomputes it from the run files.

## Equal resources

Every QUBO solve and sampler run had one thread and the same 600 s. The 23 reference MIP solves ran one at a
time before them, with no limit, and each proved its optimum in at most 49 ms. The samplers have no read cap. Each sampler keeps calling
until it has used its 600 s, sizing each call to 90% of the time left from the measured time per read.
The runs took 599.4 s to 605.6 s, and 97 of the 108 ended below 600.3 s. The longest is simulated
annealing on Modena at `s = 82`, 0.9% over, where the one long call after the 10 pilot reads ran slower
per read than they did. Gurobi solves the QUBO with a 600 s limit. The time to the
optimum is the time of the first incumbent within 1e-6 of `f*`, read in a MIPSOL callback. The time to the
proof is Gurobi's run time when it proves optimality.

The runs went three at a time on one laptop (Intel Core i7-1365U) on AC power, with every other job
paused. The CPU mixes performance and efficiency cores. A fixed workload took 0.64 s to 0.74 s with three
copies running and 0.50 s to 0.53 s alone, so the three concurrent runs get similar speed, but the absolute
times hold for this setup only. A clock check reruns a Gurobi solve when the machine sleeps, and no solve
needed it.

Simulated annealing uses dwave-neal's default geometric schedule with 1000 sweeps, tabu search 20 ms per
read, and simulated quantum annealing OpenJij's `SQASampler` with 1000 sweeps, 8 Trotter slices and its
default schedule.

## Results

Each sampler cell covers its 8 runs (4 on Fossolo), both penalties and both budget types. It gives TTS99
where the optimum was reached and the gap of the best feasible read to `f*` otherwise.

| Network | n | Simulated annealing | Tabu search | Simulated quantum annealing |
|---|---:|---|---|---|
| Apulia | 24 | TTS99 1.2 to 461 s | TTS99 0.021 to 0.031 s | TTS99 2.3 to 692 s |
| Fossolo | 37 | TTS99 0.071 to 0.17 s | TTS99 0.021 s | TTS99 0.25 to 1.1 s |
| ZJ | 114 | gap 1.3% to 27% | TTS99 0.021 to 0.18 s | optimum in 2 of 8 (TTS99 1,380 to 2,760 s), gap up to 27% |
| Modena | 272 | gap 24% to 77% | optimum in 6 of 8 (TTS99 2.5 to 79 s), gap up to 0.036% | gap 17% to 78% |
| Kentucky | 859 | gap 71% to 154% | gap 0.45% to 0.79% | gap 50% to 148% |

At least 99.5% of the reads were feasible in every run, with either penalty.

| Network | MIP, time to optimum and to proof | QUBO, time to optimum | QUBO, proved within 600 s |
|---|---|---|---|
| Apulia | at most 5.1 ms | at most 1.5 ms | 8 of 8, in 2.4 to 139 s |
| Fossolo | at most 11 ms | at most 1.3 ms | 4 of 4, in at most 6 ms |
| ZJ | at most 18 ms | at most 42 ms | 1 of 8 |
| Modena | at most 38 ms | 0.25 to 1.3 s | 0 of 8 |
| Kentucky | at most 49 ms | 213 to 241 s in 3 of 8, the other 5 end 0.002% to 0.21% above `f*` | 0 of 8 |
