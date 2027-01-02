# Lean proofs of the penalty thresholds

A Lean 4 and Mathlib formalization of the note `../penalty_thresholds.tex`, "Penalty
Thresholds for the Sensor Placement QUBO, Equality and Inequality Sensor Budgets" (Sections 1
to 5, everything before the coverage-curve material that starts with Proposition 15).

Every result is proved from first definitions. The objective, the penalized QUBOs, the slack
encoding, the sorted values, the critical penalties, the repository costs and the normalized
edge betweenness (through counts of shortest walks) are all defined in Lean. No result of the
note enters any proof as a hypothesis. In particular Lemma 3 is proved from the definition of
the betweenness weights, and Corollary 13 uses that Lean proof.

The project contains no `sorry`, no `admit`, no `native_decide` and no `axiom`. Every main
theorem depends only on `propext`, `Classical.choice` and `Quot.sound`.

## Building

```
lake exe cache get        # download the compiled Mathlib, do not build it from source
lake build                # builds all proofs (about 35 s once Mathlib is cached)
lake build PenaltyLean.Axioms   # prints the axioms of every main theorem
```

The toolchain is `leanprover/lean4:v4.36.0` (pinned in `lean-toolchain`) and Mathlib is the
release tag `v4.36.0` (commit `fc4f59e577feb1a4956671bc04ac18aaaf8cd842`, pinned in
`lake-manifest.json`). Lake prints a warning that Mathlib is designed for the module system.
It is harmless.

The workflow `.github/workflows/lean.yml` builds the project on every push and pull request
that touches this folder, and runs `axiom-audit`, which fails if any declaration of the
library depends on an axiom other than these three. That covers `sorry`, `admit` and
`native_decide` as well.

## Files

| File | Contents |
|---|---|
| `PenaltyLean/Setup.lean` | All definitions of Section 1, the strict exactness predicates, the critical penalties, the thresholds, the sorted values |
| `PenaltyLean/Flip.lean` | Lemma 2 |
| `PenaltyLean/OrderStat.lean` | Sorted values `g_[k]` and the counting characterization |
| `PenaltyLean/Equality.lean` | Theorem 4, Theorem 5, Corollary 6 |
| `PenaltyLean/Inequality.lean` | Theorem 8, Theorem 9, Corollary 10, Remark 12 |
| `PenaltyLean/Slack.lean` | The bounded binary slack encoding and its range |
| `PenaltyLean/Betweenness.lean` | Shortest-walk counts, edge betweenness, Lemma 3 |
| `PenaltyLean/WDN.lean` | Repository costs, notebook rule, Corollary 13 |
| `PenaltyLean/Sharpness.lean` | Propositions 7 and 11, the pipe and isolated-vertex instances |
| `PenaltyLean/Remarks.lean` | Eq. (3), Remark 1, Remark 14 |
| `PenaltyLean/Weighted.lean` | Corollary 13 for the weighted objective `λ₁ f₁ + λ₂ f₂` (the note's paragraph after Remark 14) |
| `PenaltyLean/AllGraphs.lean` | Corollary 13 on every graph, unweighted and weighted, and the two instances that show its limits are needed |
| `PenaltyLean/Axioms.lean` | `#print axioms` for every main theorem |

## How the note's objects are encoded

| Note | Lean | Remarks |
|---|---|---|
| graph `G = (V, E)`, `n = \|V\|` | `G` a `SimpleGraph V` with `[Fintype V] [DecidableEq V] [DecidableRel G.Adj]`, `n = Fintype.card V` | a `SimpleGraph` has no loops and no repeated edges |
| `c_i`, `w_ij` | `c` a real function on `V`, `w` a real function on `Sym2 V` (unordered pairs) | only the values of `w` on edges matter |
| `x ∈ {0,1}^n` | `S` a `Finset V`, the support `S(x)` | `R_i^+` is `insert i S`, `R_i^-` is `S.erase i` |
| `y ∈ {0,1}^K` | `Y` a `Finset (Fin K)` | |
| `W_i`, `a_i` | `W G w i`, `a G c w i` | |
| `f(x)` | `f G c w S` | sensor costs plus the weights of the edges in `unmonitored G S` (edges with both ends outside `S`) |
| `F_ρ(x)` | `F G c w ρ s S` | |
| `m_s`, `M_s` | `mEq G c w s`, `MLe G c w s` | infima over the finite feasible sets |
| slack `(K, β)` with range containing `0, …, s` | `Slack s` | fields `K`, `β`, `covers` |
| `G_ρ(x, y)`, `d(x, y)` | `Gle G c w enc ρ S Y`, `residual enc S Y` | |
| `ρ̄_=`, `ρ̄_≤` | `rhoBarEq`, `rhoBarLe` | |
| `a_[k]`, `c_[k]` (with `-∞` for `k = n+1`) | `orderStat g k` in `WithBot ℝ` | the `k`-th entry of the values sorted in nonincreasing order, `⊥` past the end |
| `ρ̄_=(s)`, `ρ̄_≤(s)` | `rhoBarEqS`, `rhoBarLeS` | |
| `ρ*_=(s)`, `ρ*_≤(s)` | `rhoStarEq`, `rhoStarLe` | `sInf` of the set of `ρ > 0` for which every minimizer is feasible |
| strict exactness | `StrictlyExactEq`, `StrictlyExactLe` | structures listing every conclusion of Theorems 4 and 8 |
| `σ_uv`, `σ_uv(e)` | `sigma G u v`, `sigmaEdge G u v e` | number of walks of length `G.dist u v`, and those whose edge list contains `e` |
| normalized edge betweenness | `edgeBetweenness G e` | `1/(n(n-1))` times the sum over ordered pairs `u ≠ v` of `σ_uv(e)/σ_uv` |
| `c_i = q_i/max_j q_j + deg(i)/(n-1)` | `repoCost G q i` | |
| `ρ_nb = ∑ \|c_i\| + 1` | `rhoNotebook G q` | |

The betweenness is defined over ordered pairs, which is exactly how `networkx` computes it
(for `normalized=True` the function `_rescale` in `networkx/algorithms/centrality/betweenness.py`
of networkx 3.7 multiplies the sum over ordered source and target pairs by `1/(n(n-1))`). The
theorem `edgeBetweenness_eq_unordered` proves that it equals the note's formula
`2/(n(n-1))` times the sum over unordered pairs, using `sigma_comm` and `sigmaEdge_comm`
(reversing a walk). If `v` is unreachable from `u ≠ v` there is no walk of length
`G.dist u v = 0`, so `σ_uv = σ_uv(e) = 0` and the pair contributes `0/0 = 0` in Lean, as in the
note (`sigma_eq_zero_of_not_reachable`). Shortest walks are paths by Mathlib's
`Walk.isPath_of_length_eq_dist`.

## Results

| Note | Claim | Lean theorem(s) | File |
|---|---|---|---|
| Eq. (3) | `M_k = min_{j ≤ k} m_j` | `eq3_MLe_eq_min` | `Remarks.lean` |
| Slack paragraph | the bounded binary encoding has range exactly `{0, …, s}`, `K = ⌊log₂ s⌋ + 1`, `K = 0` for `s = 0`, positive coefficients | `slack_binary_range`, `binaryK_spec`, `binaryBeta_pos`, `binarySlack` | `Slack.lean` |
| Remark 1 | spin units, `ρ_z = ρ/4` | `remark1_spin_units` | `Remarks.lean` |
| Lemma 2 | one-flip identities | `lemma2_flip_add`, `lemma2_flip_remove` | `Flip.lean` |
| Lemma 2 | intervals `[c_i - W_i, c_i]` and `[-c_i, a_i]` | `lemma2_flip_add_mem`, `lemma2_flip_remove_mem` | `Flip.lean` |
| Lemma 3 | `W_i ≤ 2(n-1)/n < 2` | `lemma3_W_le` | `Betweenness.lean` |
| Lemma 3 | equality at the center of a star | `lemma3_star_eq` | `Betweenness.lean` |
| Lemma 3 | the betweenness formula over unordered pairs | `edgeBetweenness_eq_unordered` | `Betweenness.lean` |
| Theorem 4 | strict exactness for `ρ > ρ̄_=` (argmin equality, minimizers feasible, `F_ρ > m_s` off the budget, `min F_ρ = m_s`) | `theorem4_strict_exact_eq` | `Equality.lean` |
| Theorem 4 | `ρ̄_= ≥ max_i W_i/2 ≥ 0` | `theorem4_rhoBarEq_ge` | `Equality.lean` |
| Theorem 5 | repairs are nonworsening, reach a feasible `x⁰` with `F(x⁰) ≤ F(x̃)` and `f(x⁰) = m_s`, `min F_{ρ̄_=} = m_s` | `theorem5_boundary_eq` | `Equality.lean` |
| Theorem 5 | infeasible optimal ties may occur | `prop7b_tie` | `Sharpness.lean` |
| Corollary 6 | conclusions of Theorem 4 for `ρ > ρ̄_=(s)` | `corollary6_budget_threshold` | `Equality.lean` |
| Corollary 6 | counting form and its equivalence with the sorted-value threshold | `corollary6_counting`, `corollary6_threshold_iff`, `orderStat_lt_iff` | `Equality.lean`, `OrderStat.lean` |
| Corollary 6 | `ρ̄_=(s) ≤ ρ̄_=` | `corollary6_rhoBarEqS_le` | `Equality.lean` |
| Proposition 7(a) | `ρ*_=(0) = max{0, max_i a_i}`, `ρ*_=(n) = max{0, max_i c_i}` | `prop7a_rhoStarEq_zero`, `prop7a_rhoStarEq_n` | `Sharpness.lean` |
| Proposition 7(a) | `ρ̄_= = max_{0 ≤ s ≤ n} ρ*_=(s)` | `prop7a_rhoBarEq_eq_max` (with `prop7a_rhoStarEq_le`) | `Sharpness.lean` |
| Proposition 7(a) | no budget-independent penalty below `ρ̄_=` is exact for every budget | `prop7a_no_uniform_below` | `Sharpness.lean` |
| Proposition 7(a) | Corollary 6 is attained at `s ∈ {0, n}` | `prop7a_cor6_attained` | `Sharpness.lean` |
| Proposition 7(b) | `s + 1` pipes, `n = 2s + 2`, `ρ̄_= = w`, `m_s = w`, every minimizer infeasible for `ρ < w` | `prop7b_pipes` | `Sharpness.lean` |
| Proposition 7(b) | infeasible optimal ties at `ρ = w` | `prop7b_tie` | `Sharpness.lean` |
| Proposition 7(c) | isolated vertices, `ρ̄_=(s) = ρ̄_= = c`, every minimizer infeasible for `ρ < c` | `prop7c_isolated` | `Sharpness.lean` |
| Theorem 8 | strict exactness for `ρ > ρ̄_≤` (residual `0`, at most `s` sensors, `min G_ρ = M_s`, `x`-parts are the constrained minimizers, `G_ρ > M_s` when `d ≠ 0`) | `theorem8_strict_exact_le` | `Inequality.lean` |
| Theorem 9 | `min G_{ρ̄_≤} = M_s` | `theorem9_boundary_le`, `theorem9_boundary_le_as_stated` | `Inequality.lean` |
| Theorem 9 | infeasible optimal ties may occur | `prop11b_tie` | `Sharpness.lean` |
| Corollary 10 | conclusions of Theorem 8 for `ρ > ρ̄_≤(s)` | `corollary10_budget_threshold` | `Inequality.lean` |
| Corollary 10 | counting form and its equivalence with the sorted-value threshold | `corollary10_counting`, `corollary10_threshold_iff` | `Inequality.lean` |
| Corollary 10 | `ρ̄_≤(s) ≤ ρ̄_≤` | `corollary10_rhoBarLeS_le` | `Inequality.lean` |
| Proposition 11(a) | `ρ*_≤(0) = ρ̄_≤` and `ρ̄_≤ = max_{s ≥ 0} ρ*_≤(s)` | `prop11a_rhoStarLe_zero`, `prop11a_rhoStarLe_le`, `prop11a_rhoBarLe_eq_max` | `Sharpness.lean` |
| Proposition 11(b) | pipes, `ρ̄_≤ = w`, `M_s = w`, every minimizer places more than `s` sensors for `ρ < w` | `prop11b_pipes` | `Sharpness.lean` |
| Remark 12 | `min_y G_ρ(x, y) = f(x) + ρ max{0, ∑ x_i - s}^2` | `remark12_min_slack` | `Inequality.lean` |
| Corollary 13 | `Δ ≤ n - 1` for a simple graph | `corollary13_maxDegree_le` | `WDN.lean` |
| Corollary 13 | `0 ≤ c_i ≤ 1 + Δ/(n-1)` | `corollary13_cost_bounds` | `WDN.lean` |
| Corollary 13 | `W_i ≤ 2(n-1)/n` | `corollary13_W_le` | `WDN.lean` |
| Corollary 13 | `ρ̄_= ≤ max{1 + Δ/(n-1), 2(n-1)/n} ≤ 2` | `corollary13_rhoBarEq_le` | `WDN.lean` |
| Corollary 13 | `ρ̄_≤ ≤ 2(n-1)/n` | `corollary13_rhoBarLe_le` | `WDN.lean` |
| Corollary 13 | every `ρ > 2` is exact, both budgets, every `s` | `corollary13_exact_of_gt_two` | `WDN.lean` |
| Corollary 13 | `ρ = 2` is strictly exact if `Δ ≤ n - 2`, both budgets, every `s` | `corollary13_rho_two_exact`, `corollary13_rho_two_exact_as_stated` | `WDN.lean` |
| Corollary 13 | `ρ_nb ≥ 2`, `ρ_nb > max_i c_i`, `ρ_nb ≥ 1 + ∑ q_i / max_j q_j`, `ρ_nb` exact | `corollary13_notebook` | `WDN.lean` |
| Remark 14 | with the old costs `deg(i)/(n-1)^2` the degree term is at most `1/(n-1)` and `ρ = 2` is exact for every `n ≥ 3` | `remark14_old_degree_term_le`, `remark14_old_rho_two_exact` | `Remarks.lean` |
| Weighted objectives (after Remark 14) | the objective with costs `λ₁ c` and weights `λ₂ w` is `λ₁ f₁ + λ₂ f₂` | `f_weighted`, `f_eq_f1_add_f2` | `Weighted.lean` |
| Weighted objectives (after Remark 14) | for `λ₁, λ₂ ∈ [0, 1]` and `Δ ≤ n - 2`, `ρ = 2` is strictly exact for `λ₁ f₁ + λ₂ f₂`, both budgets, every `s` | `corollary13_weighted_rho_two_exact` | `Weighted.lean` |
| Weighted objectives (after Remark 14) | for `λ₁, λ₂ ∈ [0, 1]`, every `ρ > 2` is exact for `λ₁ f₁ + λ₂ f₂`, both budgets, every `s`, no condition on `Δ` | `corollary13_weighted_exact_of_gt_two` | `Weighted.lean` |
| Corollary 13, proof | every pipe has positive normalized betweenness | `edgeBetweenness_pos_of_adj` | `AllGraphs.lean` |
| Corollary 13, proof | every `c_i ≤ 2`, and a vertex with `c_i ≥ 2` is adjacent to all others | `repoCost_le_two`, `adj_of_two_le_repoCost` | `AllGraphs.lean` |
| Corollary 13, proof | the descent of Theorem 4 with the exact change (8) for an added sensor | `F_insert_le_gain`, `infeasible_gt_of_repairable_gain`, `strictlyExactEq_of_repairable_gain` | `AllGraphs.lean` |
| Corollary 13 | `ρ = 2` is strictly exact on every graph, for every equality budget `s ≤ n - 1` and every inequality budget | `corollary13_rho_two_exact_all_graphs` | `AllGraphs.lean` |
| Corollary 13 | at `s = n`, `ρ = 2` is not strictly exact when a vertex of largest demand is adjacent to all others (and `ρ ≤ c_i` breaks `s = n` for any costs) | `corollary13_rho_two_not_exact_n`, `not_strictlyExactEq_n_of_le_cost` | `AllGraphs.lean` |
| Weighted objectives (after Remark 14) | for `λ₁, λ₂ ∈ [0, 1]` with `λ₁ < 1` or `λ₂ > 0`, `ρ = 2` is strictly exact on every graph, for every equality budget `s ≤ n - 1` and every inequality budget | `corollary13_weighted_rho_two_exact_all_graphs`, `weighted_gain_lt_two` | `AllGraphs.lean` |
| Weighted objectives (after Remark 14) | for `λ₁, λ₂ ∈ [0, 1]`, including `λ = (1, 0)`, `ρ = 2` is strictly exact on every graph for every inequality budget | `corollary13_weighted_rho_two_exact_le_all_graphs` | `AllGraphs.lean` |
| Weighted objectives (after Remark 14) | for `λ = (1, 0)`, the complete graph with equal demands ties at every equality budget `1 ≤ s ≤ n` (and with zero weights, costs `c_i ≥ ρ` break strict exactness for every equality budget `1 ≤ s ≤ n`, with a strictly better infeasible point when `c_i > ρ`) | `corollary13_weighted_rho_two_not_exact_cost_only`, `not_strictlyExactEq_of_zero_weights` | `AllGraphs.lean` |

The weighted rows cover the note's paragraph on weighted objectives after Remark 14, which
says `ρ = 2` stays exact when `f` is replaced by `λ₁ f₁ + λ₂ f₂` with `λ₁, λ₂ ∈ [0, 1]`. Here
`f₁(S) = ∑_{i ∈ S} c_i` is the sensor-cost part and `f₂(S)` the weight of the unmonitored
pipes. Since `λ` is a reserved word in Lean, the factors are named `l₁` and `l₂` in the code.
The proof bounds both weighted thresholds by the bounds of Corollary 13, using
`0 ≤ λ₁ c_i ≤ c_i ≤ 1 + Δ/(n-1)` and `λ₂ W_i ≤ W_i ≤ 2(n-1)/n`. (The weighted thresholds can
exceed the unweighted ones, since a smaller `λ₁` raises `λ₂ W_i - λ₁ c_i`.) The hypothesis `λ₂ ≥ 0` keeps the weights nonnegative, which Theorems 4 and 8
need.

The `AllGraphs.lean` rows drop the condition `Δ ≤ n - 2` for every equality budget `s ≤ n - 1`.
Bounding `ρ̄_=` by the largest cost cannot do this, because a vertex of largest demand adjacent
to all others has `c_i = 2`. The proof instead repeats the descent of Theorem 4 with the exact
change of eq. (8) for an added sensor. When a set has fewer than `s ≤ n - 1` sensors, two
vertices `i ≠ j` lack one. If `c_i = 2` then `i` is adjacent to `j`, and adding a sensor at `i`
also monitors the pipe `{i, j}`, whose betweenness is positive, so the step lowers `F_2`
strictly. In the weighted case the same holds when `λ₂ > 0`, and when `λ₁ < 1` every weighted
cost is below `2`. For the inequality budget no exception is needed, because `ρ̄_≤` is at most
`2(n-1)/n < 2` for every weighting. The cost-only rows show that both remaining exceptions of
the equality budget, `s = n` and `λ = (1, 0)`, are needed.

"Exact" for a penalty means the corresponding strict exactness structure. For the equality
budget the Lean statements cover every `s ≤ n`, and for the inequality budget every `s` and
every slack encoding whose range contains `0, …, s`.

## Assumptions the Lean statements make explicit

1. The vertex type is nonempty (`[Nonempty V]`) wherever `ρ̄_=` or `ρ̄_≤` appears, since both
   are maxima over the vertices. Lemma 3 gets `n ≥ 1` from the vertex `i` it is stated for.
2. The weights are nonnegative on edges (`∀ e ∈ G.edgeSet, 0 ≤ w e`) in Lemma 2's intervals
   and in Theorems 4, 5, 8, 9, Corollaries 6 and 10 and Propositions 7(a) and 11(a). The
   one-flip identities of Lemma 2 and Remark 12 do not need it.
3. The equality budget satisfies `s ≤ n` in Theorems 4 and 5 and in Corollary 6 (the
   threshold equivalence `corollary6_threshold_iff` holds for every `s`).
4. Corollary 13 and Remark 14 assume `n ≥ 2`, so that the cost `deg(i)/(n-1)` is defined.
   They also assume `q_i ≥ 0` and `max_j q_j > 0`, as the note does.
5. The star of Lemma 3 is given by the hypothesis that `u` and `v` are adjacent exactly when
   `u ≠ v` and one of them is the center.
6. The slack coefficients are natural numbers, so `B(y) ≥ 0`. The note's requirement that they
   be positive is never used, so it is not assumed (the binary encoding still satisfies it,
   `binaryBeta_pos`).
7. No conclusion depends on a convention for division by zero or for empty infima that
   differs from the note. The value `m_s` for `s > n` is never used (every statement about
   `m_s` assumes `s ≤ n`). An unreachable pair contributes `0/0 = 0` to the betweenness,
   which is the note's convention. For `n = 1` the normalization `1/(n(n-1))` is `0` in Lean,
   and the graph has no edges, so every `W_i` is an empty sum anyway.

## Discrepancies and strengthenings

No statement of the note was found to be false. The formalization changed the note in the
places below. Items 1 to 3 and 8 describe an earlier version of the note, which now states the
stronger form.

1. Theorem 9 assumed `ρ̄_≤ > 0`. The hypothesis is not needed. If `ρ̄_≤ = 0` then every
   `a_i ≤ 0`, removing sensors never increases `f`, and `min G_0 = min f = f(∅) = M_s`.
   `theorem9_boundary_le` is proved without it, and `theorem9_boundary_le_as_stated` keeps the
   earlier form.
2. Corollary 13 assumed `n ≥ 3` for `ρ = 2`. Given `Δ ≤ n - 2`, the case `n = 2` (a graph
   without edges) also works, so `corollary13_rho_two_exact` only needs `n ≥ 2`, which the cost
   formula needs anyway. `corollary13_rho_two_exact_as_stated` keeps the earlier hypotheses.
3. Proposition 11(b) claims the conclusion for every `ρ < w`, and the statement is true, but
   the note's earlier proof covered only `ρ ≥ 0`. For `ρ < 0` the value `min_y G_ρ(x•, y)` is not `ρ`
   (the penalty is then maximized by large slack values), and the bound
   `G_ρ ≥ f ≥ M_s` used for points with at most `s` sensors fails. The Lean proof handles
   `ρ < 0` separately, comparing with the point that sets every sensor and every slack bit.
   A concrete case is `s = 1`, `K = 1`, `β = 1`, `w = 1`, `ρ = -1`, where
   `G(x•, y = 1) = -(2 + 1 - 1)^2 = -4 < -1 = G(x•, y = 0)`.
4. Remark 12 is stated for `ρ > 0`. It holds for `ρ ≥ 0` (`remark12_min_slack`).
5. Proposition 11(a) uses the empty encoding at `s = 0`. `prop11a_rhoStarLe_zero` proves
   `ρ*_≤(0) = ρ̄_≤` for every slack encoding of the budget `0`.
6. Proposition 7(a) says no penalty below `ρ̄_=` is exact for every budget.
   `prop7a_no_uniform_below` proves it for every real `ρ < ρ̄_=`, including `ρ ≤ 0`.
7. Theorem 5's proof only follows one repair sequence. `theorem5_boundary_eq` shows that every
   sequence of the allowed repairs is nonworsening.
8. Corollary 13 assumed `Δ ≤ n - 2` for `ρ = 2`. That condition is sufficient but not
   needed for any equality budget `s ≤ n - 1` or any inequality budget
   (`corollary13_rho_two_exact_all_graphs`), and the note now states the corollary that way.
   At `s = n` it is sufficient but still not needed. What breaks `s = n` is a vertex of largest
   demand adjacent to all others, which has cost `2` (`corollary13_rho_two_not_exact_n`). A star
   on `n ≥ 3` vertices whose center has smaller demand than its leaves has `Δ = n - 1` and is
   still strictly exact at `s = n`.

Some statements of the note are not formalized, because they are not claims about the
optimization problems. These are the statements about code (`build_Q_matrix`, `coverage`,
`Construct_Graph`), the table of network data, the remark that the QUBO of Remark 12 is a
complete graph on `n + K` variables, and the remark in Remark 14 that a self-loop adds `2` to a
degree (a `SimpleGraph` has no loops). The note's proof of Proposition 11(b) has since been
extended to `ρ < 0` along the lines of the Lean proof.

## Axioms

`lake build PenaltyLean.Axioms` prints, for each theorem listed in `PenaltyLean/Axioms.lean`, a
line of the form

```
'Penalty.theorem4_strict_exact_eq' depends on axioms: [propext, Classical.choice, Quot.sound]
```
