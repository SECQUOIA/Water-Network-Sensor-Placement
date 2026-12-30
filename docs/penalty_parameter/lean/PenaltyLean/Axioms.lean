import PenaltyLean

/-!
# Axiom check

`#print axioms` for every main theorem.  Each must depend only on `propext`,
`Classical.choice` and `Quot.sound` (no `sorryAx`, no new axioms).
-/

open Penalty

-- Lemma 2
#print axioms lemma2_flip_add
#print axioms lemma2_flip_remove
#print axioms lemma2_flip_add_mem
#print axioms lemma2_flip_remove_mem
-- Lemma 3
#print axioms lemma3_W_le
#print axioms lemma3_star_eq
#print axioms edgeBetweenness_eq_unordered
#print axioms edgeBetweenness_nonneg
#print axioms sigma_eq_zero_of_not_reachable
-- Theorem 4
#print axioms theorem4_strict_exact_eq
#print axioms theorem4_rhoBarEq_ge
-- Theorem 5
#print axioms theorem5_boundary_eq
-- Corollary 6
#print axioms corollary6_counting
#print axioms corollary6_threshold_iff
#print axioms corollary6_budget_threshold
#print axioms corollary6_rhoBarEqS_le
-- Proposition 7
#print axioms prop7a_rhoStarEq_zero
#print axioms prop7a_rhoStarEq_n
#print axioms prop7a_rhoStarEq_le
#print axioms prop7a_rhoBarEq_eq_max
#print axioms prop7a_no_uniform_below
#print axioms prop7a_cor6_attained
#print axioms prop7b_pipes
#print axioms prop7b_tie
#print axioms prop7c_isolated
-- Theorem 8
#print axioms theorem8_strict_exact_le
-- Theorem 9
#print axioms theorem9_boundary_le
#print axioms theorem9_boundary_le_as_stated
-- Corollary 10
#print axioms corollary10_counting
#print axioms corollary10_threshold_iff
#print axioms corollary10_budget_threshold
#print axioms corollary10_rhoBarLeS_le
-- Proposition 11
#print axioms prop11a_rhoStarLe_zero
#print axioms prop11a_rhoStarLe_le
#print axioms prop11a_rhoBarLe_eq_max
#print axioms prop11b_pipes
#print axioms prop11b_tie
-- Remark 12
#print axioms remark12_min_slack
-- Bounded binary slack encoding
#print axioms slack_binary_range
#print axioms binaryK_spec
#print axioms binaryBeta_pos
-- Sorted values
#print axioms orderStat_lt_iff
-- Corollary 13
#print axioms corollary13_maxDegree_le
#print axioms corollary13_cost_bounds
#print axioms corollary13_W_le
#print axioms corollary13_rhoBarEq_le
#print axioms corollary13_rhoBarLe_le
#print axioms corollary13_exact_of_gt_two
#print axioms corollary13_rho_two_exact
#print axioms corollary13_rho_two_exact_as_stated
#print axioms corollary13_notebook
-- Eq. (3), Remark 1, Remark 14
#print axioms eq3_MLe_eq_min
#print axioms remark1_spin_units
#print axioms remark14_old_degree_term_le
#print axioms remark14_old_rho_two_exact
-- Corollary 13, weighted sum (the note's paragraph after Remark 14)
#print axioms f_weighted
#print axioms f_eq_f1_add_f2
#print axioms corollary13_weighted_rho_two_exact
#print axioms corollary13_weighted_exact_of_gt_two
-- Corollary 13 on every graph
#print axioms repoCost_le_two
#print axioms corollary13_weighted_rho_two_exact_le_all_graphs
#print axioms F_insert_le_gain
#print axioms infeasible_gt_of_repairable_gain
#print axioms strictlyExactEq_of_repairable_gain
#print axioms not_strictlyExactEq_n_of_le_cost
#print axioms not_strictlyExactEq_of_zero_weights
#print axioms edgeBetweenness_pos_of_adj
#print axioms adj_of_two_le_repoCost
#print axioms weighted_gain_lt_two
#print axioms corollary13_weighted_rho_two_exact_all_graphs
#print axioms corollary13_rho_two_exact_all_graphs
#print axioms corollary13_rho_two_not_exact_n
#print axioms corollary13_weighted_rho_two_not_exact_cost_only
