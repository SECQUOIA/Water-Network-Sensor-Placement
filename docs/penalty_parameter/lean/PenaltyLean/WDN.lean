import PenaltyLean.Inequality
import PenaltyLean.Betweenness

/-!
# Corollary 13 (a size-independent exact penalty)

`cor:wdn` in the note, for the repository's costs
`c_i = q_i / max_j q_j + deg(i)/(n - 1)` (demand term plus degree centrality) and the
normalized edge betweenness weights of `Betweenness.lean`.  Everything is derived from
the definitions; Lemma 3 is used through its Lean proof `lemma3_W_le`.
-/

open Finset

set_option linter.unusedSectionVars false

namespace Penalty

noncomputable section

variable {V : Type*} [Fintype V] [DecidableEq V] (G : SimpleGraph V) [DecidableRel G.Adj]

/-- The repository's vertex costs, `c_i = q_i / max_j q_j + deg(i)/(n - 1)`. -/
def repoCost [Nonempty V] (q : V → ℝ) (i : V) : ℝ :=
  q i / Finset.univ.sup' Finset.univ_nonempty q +
    (G.degree i : ℝ) / ((Fintype.card V : ℝ) - 1)

/-- The notebook's rule `ρ_nb = ∑_i |c_i| + 1`. -/
def rhoNotebook [Nonempty V] (q : V → ℝ) : ℝ := ∑ i, |repoCost G q i| + 1

variable {G}

lemma edgeBetweenness_nonneg_on_edges : ∀ e ∈ G.edgeSet, 0 ≤ edgeBetweenness G e :=
  fun e _ => edgeBetweenness_nonneg e

/-- `Δ ≤ n - 1`, because `G` is simple. -/
theorem corollary13_maxDegree_le [Nonempty V] :
    (G.maxDegree : ℝ) ≤ (Fintype.card V : ℝ) - 1 := by
  have := G.maxDegree_lt_card_verts
  have h : (G.maxDegree : ℝ) + 1 ≤ Fintype.card V := by exact_mod_cast this
  linarith

/-- **Corollary 13, cost bounds.**  If `q_i ≥ 0` for all `i` and `max_j q_j > 0`, then
`0 ≤ c_i ≤ 1 + Δ/(n - 1)`. -/
theorem corollary13_cost_bounds [Nonempty V] (hn : 2 ≤ Fintype.card V) {q : V → ℝ}
    (hq : ∀ i, 0 ≤ q i) (hqmax : 0 < Finset.univ.sup' Finset.univ_nonempty q) (i : V) :
    0 ≤ repoCost G q i ∧
      repoCost G q i ≤ 1 + (G.maxDegree : ℝ) / ((Fintype.card V : ℝ) - 1) := by
  have hn1 : (0 : ℝ) < (Fintype.card V : ℝ) - 1 := by
    have : (2 : ℝ) ≤ Fintype.card V := by exact_mod_cast hn
    linarith
  have hqi : q i ≤ Finset.univ.sup' Finset.univ_nonempty q :=
    Finset.le_sup' q (Finset.mem_univ i)
  have h1 : 0 ≤ q i / Finset.univ.sup' Finset.univ_nonempty q := div_nonneg (hq i) hqmax.le
  have h2 : q i / Finset.univ.sup' Finset.univ_nonempty q ≤ 1 := (div_le_one hqmax).2 hqi
  have h3 : 0 ≤ (G.degree i : ℝ) / ((Fintype.card V : ℝ) - 1) :=
    div_nonneg (Nat.cast_nonneg _) hn1.le
  have h4 : (G.degree i : ℝ) / ((Fintype.card V : ℝ) - 1) ≤
      (G.maxDegree : ℝ) / ((Fintype.card V : ℝ) - 1) :=
    div_le_div_of_nonneg_right (by exact_mod_cast G.degree_le_maxDegree i) hn1.le
  unfold repoCost
  constructor <;> linarith

/-- **Corollary 13, pipe weights.**  `W_i ≤ 2(n - 1)/n` (Lemma 3). -/
theorem corollary13_W_le (i : V) :
    W G (edgeBetweenness G) i ≤ 2 * ((Fintype.card V : ℝ) - 1) / Fintype.card V :=
  (lemma3_W_le i).1

lemma two_mul_pred_div_lt_two [Nonempty V] :
    2 * ((Fintype.card V : ℝ) - 1) / Fintype.card V < 2 := by
  have : (1 : ℝ) ≤ Fintype.card V := by exact_mod_cast Fintype.card_pos
  rw [div_lt_iff₀ (by linarith)]
  linarith

lemma two_mul_pred_div_nonneg [Nonempty V] :
    0 ≤ 2 * ((Fintype.card V : ℝ) - 1) / Fintype.card V := by
  have : (1 : ℝ) ≤ Fintype.card V := by exact_mod_cast Fintype.card_pos
  positivity

/-- **Corollary 13, equality threshold.**
`ρ̄_= ≤ max {1 + Δ/(n - 1), 2(n - 1)/n} ≤ 2`. -/
theorem corollary13_rhoBarEq_le [Nonempty V] (hn : 2 ≤ Fintype.card V) {q : V → ℝ}
    (hq : ∀ i, 0 ≤ q i) (hqmax : 0 < Finset.univ.sup' Finset.univ_nonempty q) :
    rhoBarEq G (repoCost G q) (edgeBetweenness G) ≤
        max (1 + (G.maxDegree : ℝ) / ((Fintype.card V : ℝ) - 1))
          (2 * ((Fintype.card V : ℝ) - 1) / Fintype.card V) ∧
      max (1 + (G.maxDegree : ℝ) / ((Fintype.card V : ℝ) - 1))
          (2 * ((Fintype.card V : ℝ) - 1) / Fintype.card V) ≤ 2 := by
  constructor
  · refine Finset.sup'_le _ _ (fun i _ => max_le_max ?_ ?_)
    · exact (corollary13_cost_bounds hn hq hqmax i).2
    · have := (corollary13_cost_bounds (G := G) hn hq hqmax i).1
      have := corollary13_W_le (G := G) i
      unfold a
      linarith
  · refine max_le ?_ (two_mul_pred_div_lt_two (V := V)).le
    have hn1 : (0 : ℝ) < (Fintype.card V : ℝ) - 1 := by
      have : (2 : ℝ) ≤ Fintype.card V := by exact_mod_cast hn
      linarith
    have := (div_le_one hn1).2 (corollary13_maxDegree_le (G := G))
    linarith

/-- **Corollary 13, inequality threshold.**  `ρ̄_≤ ≤ 2(n - 1)/n`. -/
theorem corollary13_rhoBarLe_le [Nonempty V] (hn : 2 ≤ Fintype.card V) {q : V → ℝ}
    (hq : ∀ i, 0 ≤ q i) (hqmax : 0 < Finset.univ.sup' Finset.univ_nonempty q) :
    rhoBarLe G (repoCost G q) (edgeBetweenness G) ≤
      2 * ((Fintype.card V : ℝ) - 1) / Fintype.card V := by
  refine max_le two_mul_pred_div_nonneg (Finset.sup'_le _ _ (fun i _ => ?_))
  have := (corollary13_cost_bounds (G := G) hn hq hqmax i).1
  have := corollary13_W_le (G := G) i
  unfold a
  linarith

/-- Exactness for both budgets from `ρ > ρ̄_=` and `ρ > ρ̄_≤`. -/
lemma exact_both [Nonempty V] {q : V → ℝ} {ρ : ℝ}
    (h1 : rhoBarEq G (repoCost G q) (edgeBetweenness G) < ρ)
    (h2 : rhoBarLe G (repoCost G q) (edgeBetweenness G) < ρ) :
    (∀ s ≤ Fintype.card V, StrictlyExactEq G (repoCost G q) (edgeBetweenness G) ρ s) ∧
      (∀ (s : ℕ) (enc : Slack s), StrictlyExactLe G (repoCost G q) (edgeBetweenness G) enc ρ) :=
  ⟨fun _ hs => theorem4_strict_exact_eq edgeBetweenness_nonneg_on_edges hs h1,
    fun _ enc => theorem8_strict_exact_le edgeBetweenness_nonneg_on_edges enc h2⟩

/-- **Corollary 13.**  Every `ρ > 2` is (strictly) exact, for every budget `s` and for both
the equality budget (`s ≤ n`) and the inequality budget (any slack encoding). -/
theorem corollary13_exact_of_gt_two [Nonempty V] (hn : 2 ≤ Fintype.card V) {q : V → ℝ}
    (hq : ∀ i, 0 ≤ q i) (hqmax : 0 < Finset.univ.sup' Finset.univ_nonempty q) {ρ : ℝ}
    (hρ : 2 < ρ) :
    (∀ s ≤ Fintype.card V, StrictlyExactEq G (repoCost G q) (edgeBetweenness G) ρ s) ∧
      (∀ (s : ℕ) (enc : Slack s), StrictlyExactLe G (repoCost G q) (edgeBetweenness G) enc ρ) := by
  obtain ⟨h1, h2⟩ := corollary13_rhoBarEq_le (G := G) hn hq hqmax
  have h3 := corollary13_rhoBarLe_le (G := G) hn hq hqmax
  have h4 := two_mul_pred_div_lt_two (V := V)
  exact exact_both (by linarith) (by linarith)

/-- **Corollary 13, `ρ = 2`.**  If no vertex is adjacent to all others (`Δ ≤ n - 2`), the
penalty `ρ = 2` is strictly exact for every budget `s`, for both the equality and the
inequality budget.  (An earlier version of the note also assumed `n ≥ 3`, which is not needed.
`corollary13_rho_two_exact_as_stated` keeps that form.) -/
theorem corollary13_rho_two_exact [Nonempty V] (hn : 2 ≤ Fintype.card V) {q : V → ℝ}
    (hq : ∀ i, 0 ≤ q i) (hqmax : 0 < Finset.univ.sup' Finset.univ_nonempty q)
    (hΔ : G.maxDegree ≤ Fintype.card V - 2) :
    (∀ s ≤ Fintype.card V, StrictlyExactEq G (repoCost G q) (edgeBetweenness G) 2 s) ∧
      (∀ (s : ℕ) (enc : Slack s), StrictlyExactLe G (repoCost G q) (edgeBetweenness G) enc 2) := by
  have hn1 : (0 : ℝ) < (Fintype.card V : ℝ) - 1 := by
    have : (2 : ℝ) ≤ Fintype.card V := by exact_mod_cast hn
    linarith
  have hΔR : (G.maxDegree : ℝ) ≤ (Fintype.card V : ℝ) - 2 := by
    have : G.maxDegree + 2 ≤ Fintype.card V := by omega
    have : (G.maxDegree : ℝ) + 2 ≤ Fintype.card V := by exact_mod_cast this
    linarith
  have hdeg : 1 + (G.maxDegree : ℝ) / ((Fintype.card V : ℝ) - 1) < 2 := by
    have : (G.maxDegree : ℝ) / ((Fintype.card V : ℝ) - 1) < 1 := by
      rw [div_lt_one hn1]; linarith
    linarith
  have h1 := (corollary13_rhoBarEq_le (G := G) hn hq hqmax).1
  have h2 := corollary13_rhoBarLe_le (G := G) hn hq hqmax
  have h4 := two_mul_pred_div_lt_two (V := V)
  refine exact_both (lt_of_le_of_lt h1 (max_lt hdeg h4)) (by linarith)

/-- **Corollary 13, `ρ = 2`, with the earlier note's hypotheses** (`n ≥ 3` and `Δ ≤ n - 2`). -/
theorem corollary13_rho_two_exact_as_stated [Nonempty V] (h3 : 3 ≤ Fintype.card V)
    {q : V → ℝ} (hq : ∀ i, 0 ≤ q i) (hqmax : 0 < Finset.univ.sup' Finset.univ_nonempty q)
    (hΔ : G.maxDegree ≤ Fintype.card V - 2) :
    (∀ s ≤ Fintype.card V, StrictlyExactEq G (repoCost G q) (edgeBetweenness G) 2 s) ∧
      (∀ (s : ℕ) (enc : Slack s), StrictlyExactLe G (repoCost G q) (edgeBetweenness G) enc 2) :=
  corollary13_rho_two_exact (by omega) hq hqmax hΔ

/-- **Corollary 13, the notebook rule.**  `ρ_nb = ∑_i |c_i| + 1` satisfies `ρ_nb ≥ 2`,
`ρ_nb > max_i c_i`, `ρ_nb ≥ 1 + ∑_i q_i / max_j q_j`, and is exact for every budget and
both budget types. -/
theorem corollary13_notebook [Nonempty V] (hn : 2 ≤ Fintype.card V) {q : V → ℝ}
    (hq : ∀ i, 0 ≤ q i) (hqmax : 0 < Finset.univ.sup' Finset.univ_nonempty q) :
    2 ≤ rhoNotebook G q ∧ (∀ i, repoCost G q i < rhoNotebook G q) ∧
      1 + (∑ i, q i) / Finset.univ.sup' Finset.univ_nonempty q ≤ rhoNotebook G q ∧
      (∀ s ≤ Fintype.card V,
        StrictlyExactEq G (repoCost G q) (edgeBetweenness G) (rhoNotebook G q) s) ∧
      (∀ (s : ℕ) (enc : Slack s),
        StrictlyExactLe G (repoCost G q) (edgeBetweenness G) enc (rhoNotebook G q)) := by
  set M := Finset.univ.sup' Finset.univ_nonempty q
  have hc0 : ∀ i, 0 ≤ repoCost G q i := fun i => (corollary13_cost_bounds hn hq hqmax i).1
  have habs : ∀ i, |repoCost G q i| = repoCost G q i := fun i => abs_of_nonneg (hc0 i)
  have hnb : rhoNotebook G q = ∑ i, repoCost G q i + 1 := by
    unfold rhoNotebook; simp only [habs]
  have hn1 : (0 : ℝ) < (Fintype.card V : ℝ) - 1 := by
    have : (2 : ℝ) ≤ Fintype.card V := by exact_mod_cast hn
    linarith
  -- the vertex of largest demand has cost at least 1
  obtain ⟨istar, -, hstar⟩ := Finset.exists_mem_eq_sup' Finset.univ_nonempty q
  have hcstar : 1 ≤ repoCost G q istar := by
    unfold repoCost
    rw [← hstar, div_self hqmax.ne']
    have : 0 ≤ (G.degree istar : ℝ) / ((Fintype.card V : ℝ) - 1) :=
      div_nonneg (Nat.cast_nonneg _) hn1.le
    linarith
  have hsingle : ∀ i, repoCost G q i ≤ ∑ j, repoCost G q j :=
    fun i => Finset.single_le_sum (fun j _ => hc0 j) (Finset.mem_univ i)
  have hge2 : 2 ≤ rhoNotebook G q := by
    rw [hnb]; linarith [hsingle istar]
  have hgtc : ∀ i, repoCost G q i < rhoNotebook G q := by
    intro i; rw [hnb]; linarith [hsingle i]
  have hdem : 1 + (∑ i, q i) / M ≤ rhoNotebook G q := by
    rw [hnb, Finset.sum_div]
    have : ∑ i, q i / M ≤ ∑ i, repoCost G q i := by
      refine Finset.sum_le_sum (fun i _ => ?_)
      unfold repoCost
      have : 0 ≤ (G.degree i : ℝ) / ((Fintype.card V : ℝ) - 1) :=
        div_nonneg (Nat.cast_nonneg _) hn1.le
      linarith
    linarith
  have h4 := two_mul_pred_div_lt_two (V := V)
  have hEq : rhoBarEq G (repoCost G q) (edgeBetweenness G) < rhoNotebook G q := by
    refine (Finset.sup'_lt_iff _).2 (fun i _ => max_lt (hgtc i) ?_)
    have := corollary13_W_le (G := G) i
    unfold a
    linarith [hc0 i]
  have hLe := corollary13_rhoBarLe_le (G := G) hn hq hqmax
  exact ⟨hge2, hgtc, hdem, exact_both hEq (by linarith)⟩

end

end Penalty
