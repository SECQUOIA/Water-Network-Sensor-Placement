# Penalty sweep (issue #35)

Written by `rho_sweep.py`. For every budget of `logs/reruns/gurobi.json` it builds the QUBO at each penalty `rho` of
the grid and minimizes it with simulated annealing, tabu search, simulated quantum annealing and Gurobi. The grid
is 0 to 1.2 in steps of 0.1, then 1.5, 2, 3, 5, 10 and 20, and the notebook's `rho = sum_i |c_i| + 1` (`nb`). With
the 18 budgets of the five networks that makes 1,440 runs.

- `<network>_s<s>_<budget>_rho<label>_<solver>.json` is one run. It holds the fractions of feasible reads, of
  optimal reads and of reads within 1% of `f*`, the best feasible objective and its gap to `f*`, TTS99 to `f*` and
  to within 1%, the PAR10 times, the exact threshold of the penalty note for that budget, and `rho` over it.
  Gurobi runs also hold their incumbents and their time to the proof.
- `summary.csv` has one row per run, and `run_settings.json` the package versions and the run settings.
- `figures/` has, for each budget type and for the binding budget `floor(s*/2)` and the unbudgeted count `s*`,
  the feasible fraction and the gap (`rho_quality_*`) and TTS99 (`rho_tts_*`) against `rho`, one column per
  network. The dashed line marks the exact threshold and the dotted line `rho = 2`.

Reads, feasibility, optimality and TTS99 are defined as in `logs/reruns/README.md`. A run that never reaches the
target is charged PAR10, ten times the time limit, so 300 s. The exact threshold is Corollary 6 of the penalty
note for the equality budget and Corollary 10 for the inequality budget. Above it every minimizer of the QUBO is
feasible, so the QUBO minimum is the constrained optimum.

## Resources

Every run had 30 s on one thread, three runs at a time on one laptop on AC power, with every other job paused.
The samplers use the fill to the limit of `rerun_baselines.py`, with no read cap. They took 27.9 s to 33.2 s. The
extremes are simulated quantum annealing on Kentucky, where one read takes about 2 s, so the run stops within
about two reads of the limit. TTS99 uses the measured time, so it does not depend on where a run stopped.
Gurobi solves each QUBO with a 30 s limit, and its TTS99 is its time to `f*`, read in a MIPSOL callback.

## Results

When the budget does not bind (`s = s*`), the unconstrained optimum already places `s` sensors, so the QUBO
at `rho = 0` has `f*` as its minimum. Simulated annealing and simulated quantum annealing reach `f*` fastest
there. The one exception is simulated quantum annealing on Fossolo with the
inequality budget, whose best `rho` is 0.1. At `rho = 2` they are 42 to about 370,000 times slower on Apulia and
Fossolo, and on ZJ, Modena and Kentucky they never reach `f*` in 30 s.

When the budget binds (`s = floor(s*/2)`), both reach `f*` fastest at `rho = 0.2` on Apulia and ZJ. That is 1.06
times the exact threshold on Apulia and 0.56 times on ZJ, so below the threshold the samplers still find the
constrained optimum among their feasible reads. At `rho = 2` they are 115 to 156 times slower on Apulia and never
reach `f*` on ZJ. On Modena and Kentucky neither reaches `f*` at any `rho`. On Modena both come within 1% of `f*`
only at `rho = 0.1`, 1.3 times the threshold, and simulated quantum annealing also at 0.2 with the equality
budget. On Kentucky only simulated quantum annealing does, with the inequality budget at `rho = 0.1`.

Tabu search depends much less on `rho`. Of the 13 cases where it reaches `f*`, `rho = 2` is within a factor of 1.7
of its best `rho` in 10, and 4 to 10 times slower in the other three, all on ZJ.

Gurobi on the QUBO at `rho = 2` is within a factor of 4 of its best `rho` on Apulia, Fossolo and ZJ, and on Modena
at `s = 41`. On Modena at `s* = 82` it is 69 to 103 times slower, and on Kentucky it never reaches `f*` at
`rho = 2`.

So `rho = 2` is exact for every budget here, but for the annealing samplers a `rho` near the instance's exact
threshold is far faster.

```bash
python rho_sweep.py --workers 3 --time-limit 30   # the runs, about 3 h 50 min
python rho_sweep.py --plot                        # the figures from these files alone
```
