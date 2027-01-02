import PenaltyLean.WDN

/-!
# The remaining claims of Sections 1 to 5

* eq. (3): `M_k = min_{j ≤ k} m_j` (over the budgets `j ≤ n` for which `m_j` is a minimum
  over a nonempty set);
* Remark 1 (spin units);
* Remark 14 (the degree term before issue #9): with the old costs
  `c_i = q_i / max_j q_j + deg(i)/(n - 1)^2`, `ρ = 2` is exact for every `n ≥ 3` without any
  condition on `Δ`.
-/

open Finset

set_option linter.unusedSectionVars false

namespace Penalty

noncomputable section

variable {V : Type*} [Fintype V] [DecidableEq V]
variable {G : SimpleGraph V} [DecidableRel G.Adj] {c : V → ℝ} {w : Sym2 V → ℝ}

/-- **Eq. (3).**  `M_k = min_{j ≤ k} m_j`, the minimum running over the budgets `j ≤ k` with
`j ≤ n` (for `j > n` the set `{x : ∑ x_i = j}` is empty and `m_j = +∞` in the note). -/
theorem eq3_MLe_eq_min (k : ℕ) :
    IsLeast {r | ∃ j ≤ k, j ≤ Fintype.card V ∧ mEq G c w j = r} (MLe G c w k) := by
  obtain ⟨S, hS, hfS⟩ := exists_eq_MLe (G := G) (c := c) (w := w) k
  refine ⟨⟨S.card, hS, Finset.card_le_univ S, le_antisymm (hfS ▸ mEq_le rfl) ?_⟩, ?_⟩
  · obtain ⟨T, hT, hfT⟩ := exists_eq_mEq (G := G) (c := c) (w := w) (Finset.card_le_univ S)
    rw [← hfT]
    exact MLe_le (hT ▸ hS)
  · rintro _ ⟨j, hj, hjn, rfl⟩
    obtain ⟨T, hT, hfT⟩ := exists_eq_mEq (G := G) (c := c) (w := w) hjn
    rw [← hfT]
    exact MLe_le (by omega)

/-- **Remark 1 (spin units).**  With `x_i = (z_i + 1)/2`, `∑ z_i = 2 ∑ x_i - n` and
`ρ (∑ x_i - s)^2 = ρ_z (∑ z_i - 2s + n)^2` with `ρ_z = ρ/4`. -/
theorem remark1_spin_units (z : V → ℝ) (ρ : ℝ) (s : ℕ) :
    ∑ i, z i = 2 * ∑ i, (z i + 1) / 2 - Fintype.card V ∧
      ρ * (∑ i, (z i + 1) / 2 - s) ^ 2 =
        (ρ / 4) * (∑ i, z i - 2 * s + Fintype.card V) ^ 2 := by
  have h : ∑ i, (z i + 1) / 2 = (∑ i, z i + Fintype.card V) / 2 := by
    rw [← Finset.sum_div, Finset.sum_add_distrib]
    simp
  rw [h]
  constructor <;> ring

variable (G) in
/-- The costs before issue #9: `c_i = q_i / max_j q_j + deg(i)/(n - 1)^2`. -/
def repoCostOld [Nonempty V] (q : V → ℝ) (i : V) : ℝ :=
  q i / Finset.univ.sup' Finset.univ_nonempty q +
    (G.degree i : ℝ) / ((Fintype.card V : ℝ) - 1) ^ 2

/-- **Remark 14.**  With the old costs the degree term is at most `1/(n - 1)`. -/
theorem remark14_old_degree_term_le [Nonempty V] (hn : 2 ≤ Fintype.card V) (i : V) :
    (G.degree i : ℝ) / ((Fintype.card V : ℝ) - 1) ^ 2 ≤ 1 / ((Fintype.card V : ℝ) - 1) := by
  have hn1 : (0 : ℝ) < (Fintype.card V : ℝ) - 1 := by
    have : (2 : ℝ) ≤ Fintype.card V := by exact_mod_cast hn
    linarith
  have hdeg : (G.degree i : ℝ) ≤ (Fintype.card V : ℝ) - 1 :=
    le_trans (by exact_mod_cast G.degree_le_maxDegree i) corollary13_maxDegree_le
  rw [div_le_div_iff₀ (by positivity) hn1]
  nlinarith

/-- **Remark 14.**  With the old costs (and `q ≥ 0`, `max q > 0`), `ρ = 2` is strictly exact
for every `n ≥ 3`, every budget and both budget types, with no condition on `Δ`. -/
theorem remark14_old_rho_two_exact [Nonempty V] (h3 : 3 ≤ Fintype.card V) {q : V → ℝ}
    (hq : ∀ i, 0 ≤ q i) (hqmax : 0 < Finset.univ.sup' Finset.univ_nonempty q) :
    (∀ s ≤ Fintype.card V, StrictlyExactEq G (repoCostOld G q) (edgeBetweenness G) 2 s) ∧
      (∀ (s : ℕ) (enc : Slack s),
        StrictlyExactLe G (repoCostOld G q) (edgeBetweenness G) enc 2) := by
  have hn3 : (3 : ℝ) ≤ Fintype.card V := by exact_mod_cast h3
  have hn1 : (0 : ℝ) < (Fintype.card V : ℝ) - 1 := by linarith
  have hc : ∀ i, 0 ≤ repoCostOld G q i ∧ repoCostOld G q i < 2 := by
    intro i
    have hqi : q i ≤ Finset.univ.sup' Finset.univ_nonempty q :=
      Finset.le_sup' q (Finset.mem_univ i)
    have h1 : 0 ≤ q i / Finset.univ.sup' Finset.univ_nonempty q := div_nonneg (hq i) hqmax.le
    have h2 : q i / Finset.univ.sup' Finset.univ_nonempty q ≤ 1 := (div_le_one hqmax).2 hqi
    have h3' : 0 ≤ (G.degree i : ℝ) / ((Fintype.card V : ℝ) - 1) ^ 2 :=
      div_nonneg (Nat.cast_nonneg _) (by positivity)
    have h4 := remark14_old_degree_term_le (G := G) (by omega) i
    have h5 : 1 / ((Fintype.card V : ℝ) - 1) ≤ 1 / 2 :=
      one_div_le_one_div_of_le (by norm_num) (by linarith)
    unfold repoCostOld
    constructor <;> linarith
  have hW := two_mul_pred_div_lt_two (V := V)
  have hEq : rhoBarEq G (repoCostOld G q) (edgeBetweenness G) < 2 := by
    refine (Finset.sup'_lt_iff _).2 (fun i _ => max_lt (hc i).2 ?_)
    have := corollary13_W_le (G := G) i
    unfold a
    linarith [(hc i).1]
  have hLe : rhoBarLe G (repoCostOld G q) (edgeBetweenness G) < 2 := by
    refine max_lt (by norm_num) ((Finset.sup'_lt_iff _).2 (fun i _ => ?_))
    have := corollary13_W_le (G := G) i
    unfold a
    linarith [(hc i).1]
  exact ⟨fun _ hs => theorem4_strict_exact_eq edgeBetweenness_nonneg_on_edges hs hEq,
    fun _ enc => theorem8_strict_exact_le edgeBetweenness_nonneg_on_edges enc hLe⟩

end

end Penalty
