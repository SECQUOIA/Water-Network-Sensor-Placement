# Reruns of the annealing baselines (issue #13)

Written by `rerun_baselines.py` with 1000 reads per run. The networks use the costs of #9 and the network
files corrected in #29.

- `gurobi.json` has, for each network, `n`, the number of pipes, `s*` (the number of sensors Gurobi places
  with no budget) and the Gurobi optimum `f*` at `s*` and at `floor(s*/2)`, for the equality and the
  inequality budget, with the sensors placed and the solve time. Gurobi ran on one thread with a zero
  optimality gap.
- `<network>_s<s>_<budget>_rho<penalty>_<solver>.json` is one run. `penalty` is `2` for `rho = 2` or `nb`
  for the notebook's `rho = sum_i |c_i| + 1`. The file holds the seed, the solver settings, the wall-clock
  time of the sample call, the fraction of feasible and of optimal reads, the best feasible objective and
  its gap to Gurobi, the sensors of that read, the number of reads with each number of sensors, and TTS99.
- `summary.csv` has one row per run.
- `run_settings.json` has the package versions and the number of reads.

A read is feasible when its node variables place exactly `s` sensors (equality budget) or at most `s`
(inequality budget). The slack bits of the inequality QUBO are not counted. A read is optimal when it is
feasible and its objective, computed from the node variables, is within 1e-6 of `f*` for the same budget
and budget type. TTS99 is `t max(1, log(0.01) / log(1 - p))` with `t` the run time divided by the number of reads
and `p` the fraction of optimal (or feasible) reads. It is never less than one read, and it is `inf`
when no read succeeded. `python rerun_baselines.py --refresh-tts` recomputes it from the run files.

Simulated annealing uses dwave-neal's default geometric schedule with 1000 sweeps, tabu search 20 ms per
read, and simulated quantum annealing OpenJij's `SQASampler` with 1000 sweeps, 8 Trotter slices and its
default schedule, which it scales to the energy range of the problem.

The 108 runs ran ten at a time on one laptop CPU (Intel Core i7-1365U, 6 cores and 12 threads) and took
1 h 30 min. Sharing the CPU slows each run, so the run times, and the TTS99 values computed from them, are
upper bounds. Simulated annealing on Kentucky at `s = 151` and `rho = 2` took 1.20 s per read (equality)
and 1.82 s (inequality) here, and 0.30 s and 0.43 s when run alone, about four times faster. The feasible
and optimal fractions and the gaps do not depend on the timing.
