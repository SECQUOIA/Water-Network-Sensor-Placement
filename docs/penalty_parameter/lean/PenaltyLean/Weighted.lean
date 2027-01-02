import PenaltyLean.WDN

/-!
# Corollary 13 for the weighted objective `λ₁ f₁ + λ₂ f₂`

The note's paragraph on weighted objectives, after Remark 14, extends Corollary 13: the
penalty stays exact when `f` is replaced by `λ₁ f₁ + λ₂ f₂` with `λ₁, λ₂ ∈ [0, 1]`, where
`f₁(S) = ∑_{i ∈ S} c_i` is the sensor-cost part and `f₂(S)` is the total weight of the
unmonitored pipes.

`λ` is a reserved word in Lean, so the two factors are written `l₁` and `l₂`.  The weighted
objective is the objective `f` of `Setup.lean` with costs `l₁ • c` and weights `l₂ • w`
(`f_weighted`), so every result of the note applies to it directly.
-/

open Finset

set_option linter.unusedSectionVars false

namespace Penalty

noncomputable section

variable {V : Type*} [Fintype V] [DecidableEq V] (G : SimpleGraph V) [DecidableRel G.Adj]

/-- The sensor-cost part of the objective, `f₁(S) = ∑_{i ∈ S} c_i`. -/
def f1 (c : V → ℝ) (S : Finset V) : ℝ := ∑ i ∈ S, c i

/-- The pipe part of the objective, `f₂(S) = ∑_{e unmonitored by S} w_e`. -/
def f2 (w : Sym2 V → ℝ) (S : Finset V) : ℝ := ∑ e ∈ unmonitored G S, w e

/-- The objective is the sum of its two parts, `f = f₁ + f₂`. -/
theorem f_eq_f1_add_f2 (c : V → ℝ) (w : Sym2 V → ℝ) (S : Finset V) :
    f G c w S = f1 c S + f2 G w S := rfl

/-- **Weighted objective.**  The objective with costs `λ₁ c` and weights `λ₂ w` is
`λ₁ f₁ + λ₂ f₂`. -/
theorem f_weighted (c : V → ℝ) (w : Sym2 V → ℝ) (l₁ l₂ : ℝ) (S : Finset V) :
    f G (fun i => l₁ * c i) (fun e => l₂ * w e) S = l₁ * f1 c S + l₂ * f2 G w S := by
  simp only [f, f1, f2, Finset.mul_sum]

variable {G}

lemma W_weighted (w : Sym2 V → ℝ) (l₂ : ℝ) (i : V) :
    W G (fun e => l₂ * w e) i = l₂ * W G w i := by
  simp only [W, Finset.mul_sum]

/-- Bounds on the weighted instance: `0 ≤ λ₁ c_i ≤ 1 + Δ/(n - 1)` and
`λ₂ W_i - λ₁ c_i ≤ 2(n - 1)/n`. -/
lemma weighted_bounds [Nonempty V] (hn : 2 ≤ Fintype.card V) {q : V → ℝ}
    (hq : ∀ i, 0 ≤ q i) (hqmax : 0 < Finset.univ.sup' Finset.univ_nonempty q)
    {l₁ l₂ : ℝ} (h₁0 : 0 ≤ l₁) (h₁1 : l₁ ≤ 1) (h₂1 : l₂ ≤ 1) (i : V) :
    0 ≤ l₁ * repoCost G q i ∧
      l₁ * repoCost G q i ≤ 1 + (G.maxDegree : ℝ) / ((Fintype.card V : ℝ) - 1) ∧
      a G (fun i => l₁ * repoCost G q i) (fun e => l₂ * edgeBetweenness G e) i ≤
        2 * ((Fintype.card V : ℝ) - 1) / Fintype.card V := by
  obtain ⟨hc0, hc1⟩ := corollary13_cost_bounds (G := G) hn hq hqmax i
  have hW0 : 0 ≤ W G (edgeBetweenness G) i := W_nonneg edgeBetweenness_nonneg_on_edges i
  have hW1 := corollary13_W_le (G := G) i
  have hlc : l₁ * repoCost G q i ≤ repoCost G q i := by nlinarith
  have hlW : l₂ * W G (edgeBetweenness G) i ≤ W G (edgeBetweenness G) i := by nlinarith
  have hlc0 : 0 ≤ l₁ * repoCost G q i := mul_nonneg h₁0 hc0
  refine ⟨hlc0, by linarith, ?_⟩
  unfold a
  rw [W_weighted]
  linarith

lemma weighted_rhoBarEq_le [Nonempty V] (hn : 2 ≤ Fintype.card V) {q : V → ℝ}
    (hq : ∀ i, 0 ≤ q i) (hqmax : 0 < Finset.univ.sup' Finset.univ_nonempty q)
    {l₁ l₂ : ℝ} (h₁0 : 0 ≤ l₁) (h₁1 : l₁ ≤ 1) (h₂1 : l₂ ≤ 1) :
    rhoBarEq G (fun i => l₁ * repoCost G q i) (fun e => l₂ * edgeBetweenness G e) ≤
      max (1 + (G.maxDegree : ℝ) / ((Fintype.card V : ℝ) - 1))
        (2 * ((Fintype.card V : ℝ) - 1) / Fintype.card V) := by
  refine Finset.sup'_le _ _ (fun i _ => max_le_max ?_ ?_)
  · exact (weighted_bounds hn hq hqmax h₁0 h₁1 h₂1 i).2.1
  · exact (weighted_bounds hn hq hqmax h₁0 h₁1 h₂1 i).2.2

lemma weighted_rhoBarLe_le [Nonempty V] (hn : 2 ≤ Fintype.card V) {q : V → ℝ}
    (hq : ∀ i, 0 ≤ q i) (hqmax : 0 < Finset.univ.sup' Finset.univ_nonempty q)
    {l₁ l₂ : ℝ} (h₁0 : 0 ≤ l₁) (h₁1 : l₁ ≤ 1) (h₂1 : l₂ ≤ 1) :
    rhoBarLe G (fun i => l₁ * repoCost G q i) (fun e => l₂ * edgeBetweenness G e) ≤
      2 * ((Fintype.card V : ℝ) - 1) / Fintype.card V :=
  max_le two_mul_pred_div_nonneg (Finset.sup'_le _ _ (fun i _ =>
    (weighted_bounds hn hq hqmax h₁0 h₁1 h₂1 i).2.2))

/-- Exactness for both budgets from `ρ > ρ̄_=` and `ρ > ρ̄_≤` (weighted instance). -/
lemma weighted_exact_both [Nonempty V] {q : V → ℝ} {l₁ l₂ : ℝ} (h₂0 : 0 ≤ l₂) {ρ : ℝ}
    (h1 : rhoBarEq G (fun i => l₁ * repoCost G q i) (fun e => l₂ * edgeBetweenness G e) < ρ)
    (h2 : rhoBarLe G (fun i => l₁ * repoCost G q i) (fun e => l₂ * edgeBetweenness G e) < ρ) :
    (∀ s ≤ Fintype.card V, StrictlyExactEq G (fun i => l₁ * repoCost G q i)
        (fun e => l₂ * edgeBetweenness G e) ρ s) ∧
      (∀ (s : ℕ) (enc : Slack s), StrictlyExactLe G (fun i => l₁ * repoCost G q i)
        (fun e => l₂ * edgeBetweenness G e) enc ρ) := by
  have hw : ∀ e ∈ G.edgeSet, 0 ≤ (fun e => l₂ * edgeBetweenness G e) e :=
    fun e _ => mul_nonneg h₂0 (edgeBetweenness_nonneg e)
  exact ⟨fun _ hs => theorem4_strict_exact_eq hw hs h1,
    fun _ enc => theorem8_strict_exact_le hw enc h2⟩

/-- **Corollary 13, weighted sum, `ρ = 2`.**  Under the hypotheses of
`corollary13_rho_two_exact` (`n ≥ 2`, `q ≥ 0`, `max q > 0`, `Δ ≤ n - 2`) and for
`λ₁, λ₂ ∈ [0, 1]`, the penalty `ρ = 2` is strictly exact for the objective
`λ₁ f₁ + λ₂ f₂` (costs `λ₁ c`, weights `λ₂ w`), for every budget `s ≤ n` of the equality
budget and every budget `s` and slack encoding of the inequality budget. -/
theorem corollary13_weighted_rho_two_exact [Nonempty V] (hn : 2 ≤ Fintype.card V)
    {q : V → ℝ} (hq : ∀ i, 0 ≤ q i) (hqmax : 0 < Finset.univ.sup' Finset.univ_nonempty q)
    (hΔ : G.maxDegree ≤ Fintype.card V - 2)
    {l₁ l₂ : ℝ} (h₁0 : 0 ≤ l₁) (h₁1 : l₁ ≤ 1) (h₂0 : 0 ≤ l₂) (h₂1 : l₂ ≤ 1) :
    (∀ s ≤ Fintype.card V, StrictlyExactEq G (fun i => l₁ * repoCost G q i)
        (fun e => l₂ * edgeBetweenness G e) 2 s) ∧
      (∀ (s : ℕ) (enc : Slack s), StrictlyExactLe G (fun i => l₁ * repoCost G q i)
        (fun e => l₂ * edgeBetweenness G e) enc 2) := by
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
  have h4 := two_mul_pred_div_lt_two (V := V)
  have h1 := weighted_rhoBarEq_le (G := G) hn hq hqmax h₁0 h₁1 h₂1
  have h2 := weighted_rhoBarLe_le (G := G) hn hq hqmax h₁0 h₁1 h₂1
  exact weighted_exact_both h₂0 (lt_of_le_of_lt h1 (max_lt hdeg h4)) (by linarith)

/-- **Corollary 13, weighted sum, `ρ > 2`.**  For `n ≥ 2`, `q ≥ 0`, `max q > 0` and
`λ₁, λ₂ ∈ [0, 1]`, every `ρ > 2` is strictly exact for the objective `λ₁ f₁ + λ₂ f₂`, for
both budget types and every budget, with no condition on `Δ`. -/
theorem corollary13_weighted_exact_of_gt_two [Nonempty V] (hn : 2 ≤ Fintype.card V)
    {q : V → ℝ} (hq : ∀ i, 0 ≤ q i) (hqmax : 0 < Finset.univ.sup' Finset.univ_nonempty q)
    {l₁ l₂ : ℝ} (h₁0 : 0 ≤ l₁) (h₁1 : l₁ ≤ 1) (h₂0 : 0 ≤ l₂) (h₂1 : l₂ ≤ 1)
    {ρ : ℝ} (hρ : 2 < ρ) :
    (∀ s ≤ Fintype.card V, StrictlyExactEq G (fun i => l₁ * repoCost G q i)
        (fun e => l₂ * edgeBetweenness G e) ρ s) ∧
      (∀ (s : ℕ) (enc : Slack s), StrictlyExactLe G (fun i => l₁ * repoCost G q i)
        (fun e => l₂ * edgeBetweenness G e) enc ρ) := by
  have h1 := weighted_rhoBarEq_le (G := G) hn hq hqmax h₁0 h₁1 h₂1
  have h2 := weighted_rhoBarLe_le (G := G) hn hq hqmax h₁0 h₁1 h₂1
  have h3 := (corollary13_rhoBarEq_le (G := G) hn hq hqmax).2
  have h4 := two_mul_pred_div_lt_two (V := V)
  exact weighted_exact_both h₂0 (by linarith) (by linarith)

end

end Penalty
