import PenaltyLean.Weighted
import PenaltyLean.Sharpness

/-!
# Corollary 13 on every graph

`corollary13_rho_two_exact` bounds `ρ̄_=` by the largest cost. A cost reaches `2` when a
vertex of largest demand is adjacent to all others, so that proof assumes `Δ ≤ n - 2`.
A sharper repair step removes the assumption. Adding a sensor at `i` also monitors the
pipes from `i` to neighbors without a sensor (Lemma 2, eq. (8)), and a vertex adjacent to
all others has such a pipe as soon as two vertices lack a sensor, which happens whenever a
set has fewer than `s ≤ n - 1` sensors. Every pipe has positive betweenness, so that
repair costs strictly less than `2`.

Result: `ρ = 2` is strictly exact on every graph, for every equality budget `s ≤ n - 1`
and every inequality budget, for every weighting `λ₁ f₁ + λ₂ f₂` with `λ₁, λ₂ ∈ [0, 1]`
other than `λ = (1, 0)`. For the inequality budget it also holds at `λ = (1, 0)`. Both
exceptions, `s = n` and `λ = (1, 0)`, are needed for the equality budget. At `s = n` a
vertex of largest demand adjacent to all others has cost `2` and gives a tie, and with
`λ = (1, 0)` the complete graph with equal demands gives a tie for every budget
`1 ≤ s ≤ n`.
-/

open Finset

set_option linter.unusedSectionVars false

namespace Penalty

noncomputable section

variable {V : Type*} [Fintype V] [DecidableEq V]

section General

variable {G : SimpleGraph V} [DecidableRel G.Adj] {c : V → ℝ} {w : Sym2 V → ℝ}

/-! ### A sharper repair step -/

/-- Adding a sensor when `|S| < s`, with the exact change of Lemma 2, eq. (8):
`F_ρ(R_i^+(x)) - F_ρ(x) ≤ c_i - ∑_{j ∈ N(i), x_j = 0} w_ij - ρ` for `ρ ≥ 0`. -/
lemma F_insert_le_gain {ρ : ℝ} {s : ℕ} {S : Finset V} {i : V}
    (hi : i ∉ S) (hS : S.card < s) (hρ : 0 ≤ ρ) :
    F G c w ρ s (insert i S) ≤ F G c w ρ s S + (c i - emptyNbrWeight G w S i - ρ) := by
  have hf := lemma2_flip_add G c w (S := S) (i := i) hi
  have hc : ((insert i S).card : ℝ) = S.card + 1 := by
    rw [Finset.card_insert_of_notMem hi]; push_cast; ring
  have hs : (S.card : ℝ) + 1 ≤ s := by exact_mod_cast hS
  unfold F
  have key : ρ * (((insert i S).card : ℝ) - s) ^ 2 - ρ * ((S.card : ℝ) - s) ^ 2 =
      -2 * (ρ * ((s : ℝ) - S.card - 1)) - ρ := by
    rw [hc]; ring
  have : 0 ≤ ρ * ((s : ℝ) - S.card - 1) := mul_nonneg hρ (by linarith)
  linarith

/-- The descent argument of `infeasible_gt_of_repairable`, with the sharper repair step:
if every set with too many sensors contains a vertex with `a_i < ρ` and every set with too
few misses a vertex with `c_i - ∑_{j ∈ N(i) \ S} w_ij < ρ`, then `F_ρ(x) > m_s` for every
infeasible `x`. -/
theorem infeasible_gt_of_repairable_gain (hw : ∀ e ∈ G.edgeSet, 0 ≤ w e) {ρ : ℝ} {s : ℕ}
    (hρ : 0 ≤ ρ)
    (hA : ∀ S : Finset V, s < S.card → ∃ i ∈ S, a G c w i < ρ)
    (hC : ∀ S : Finset V, S.card < s → ∃ i ∉ S, c i - emptyNbrWeight G w S i < ρ) :
    ∀ S : Finset V, S.card ≠ s → mEq G c w s < F G c w ρ s S := by
  have hover : ∀ k : ℕ, ∀ S : Finset V, S.card = s + 1 + k →
      mEq G c w s < F G c w ρ s S := by
    intro k
    induction k with
    | zero =>
      intro S hS
      obtain ⟨i, hi, hai⟩ := hA S (by omega)
      have h1 := F_erase_le (c := c) (s := s) hw hi (by omega) hρ
      have hcard : (S.erase i).card = s := by rw [Finset.card_erase_of_mem hi]; omega
      have h2 : mEq G c w s ≤ F G c w ρ s (S.erase i) := by
        rw [F_of_card_eq hcard]; exact mEq_le hcard
      linarith
    | succ k ih =>
      intro S hS
      obtain ⟨i, hi, hai⟩ := hA S (by omega)
      have h1 := F_erase_le (c := c) (s := s) hw hi (by omega) hρ
      have h2 := ih (S.erase i) (by rw [Finset.card_erase_of_mem hi]; omega)
      linarith
  have hunder : ∀ k : ℕ, ∀ S : Finset V, S.card + 1 + k = s →
      mEq G c w s < F G c w ρ s S := by
    intro k
    induction k with
    | zero =>
      intro S hS
      obtain ⟨i, hi, hci⟩ := hC S (by omega)
      have h1 := F_insert_le_gain (G := G) (c := c) (w := w) hi (by omega : S.card < s) hρ
      have hcard : (insert i S).card = s := by rw [Finset.card_insert_of_notMem hi]; omega
      have h2 : mEq G c w s ≤ F G c w ρ s (insert i S) := by
        rw [F_of_card_eq hcard]; exact mEq_le hcard
      linarith
    | succ k ih =>
      intro S hS
      obtain ⟨i, hi, hci⟩ := hC S (by omega)
      have h1 := F_insert_le_gain (G := G) (c := c) (w := w) hi (by omega : S.card < s) hρ
      have h2 := ih (insert i S) (by rw [Finset.card_insert_of_notMem hi]; omega)
      linarith
  intro S hS
  rcases Nat.lt_or_gt_of_ne hS with h | h
  · exact hunder (s - S.card - 1) S (by omega)
  · exact hover (S.card - s - 1) S (by omega)

/-- Strict exactness from the sharper repair step. -/
theorem strictlyExactEq_of_repairable_gain (hw : ∀ e ∈ G.edgeSet, 0 ≤ w e) {ρ : ℝ} {s : ℕ}
    (hs : s ≤ Fintype.card V) (hρ : 0 ≤ ρ)
    (hA : ∀ S : Finset V, s < S.card → ∃ i ∈ S, a G c w i < ρ)
    (hC : ∀ S : Finset V, S.card < s → ∃ i ∉ S, c i - emptyNbrWeight G w S i < ρ) :
    StrictlyExactEq G c w ρ s :=
  strictlyExactEq_of_infeasible_gt hs (infeasible_gt_of_repairable_gain hw hρ hA hC)

/-! ### The two exceptions, for arbitrary costs and weights -/

/-- **`s = n` needs `ρ > max_i c_i`.** If some vertex has `c_i ≥ ρ`, removing it from the
full set gives an infeasible point with `F_ρ ≤ m_n`, so `F_ρ` is not strictly exact for the
budget `s = n`. -/
theorem not_strictlyExactEq_n_of_le_cost {ρ : ℝ} {i : V} (h : ρ ≤ c i) :
    ¬ StrictlyExactEq G c w ρ (Fintype.card V) := by
  intro hex
  have hpos : 0 < Fintype.card V := Fintype.card_pos_iff.2 ⟨i⟩
  have hcard : (Finset.univ.erase i).card ≠ Fintype.card V := by
    rw [Finset.card_erase_of_mem (Finset.mem_univ i), Finset.card_univ]; omega
  have h1 := hex.infeasible_gt _ hcard
  rw [F_n_erase] at h1
  obtain ⟨T, hT, hfT⟩ := exists_eq_mEq (G := G) (c := c) (w := w) (le_refl (Fintype.card V))
  rw [Finset.card_eq_iff_eq_univ] at hT
  rw [← hfT, hT] at h1
  linarith

/-- **Zero weights need `ρ > c_i`.** If every pipe weight is `0` and every cost is at least
`ρ`, then `F_ρ` is not strictly exact for any budget `1 ≤ s ≤ n`: removing a sensor from an
optimal placement gives an infeasible point with `F_ρ ≤ m_s`. -/
theorem not_strictlyExactEq_of_zero_weights (hw0 : ∀ e, w e = 0) {ρ : ℝ}
    (hc : ∀ i, ρ ≤ c i) {s : ℕ} (hs1 : 1 ≤ s) (hs : s ≤ Fintype.card V) :
    ¬ StrictlyExactEq G c w ρ s := by
  intro hex
  obtain ⟨T, hT, hfT⟩ := exists_eq_mEq (G := G) (c := c) (w := w) hs
  obtain ⟨i, hi⟩ : T.Nonempty := Finset.card_pos.1 (by omega)
  have hcard : (T.erase i).card ≠ s := by rw [Finset.card_erase_of_mem hi]; omega
  have h1 := hex.infeasible_gt _ hcard
  have hflip := lemma2_flip_add G c w (S := T.erase i) (i := i) (Finset.notMem_erase i T)
  rw [Finset.insert_erase hi] at hflip
  have hE : emptyNbrWeight G w (T.erase i) i = 0 := by
    unfold emptyNbrWeight
    exact Finset.sum_eq_zero (fun j _ => hw0 _)
  have hc1 : ((T.erase i).card : ℝ) + 1 = s := by
    rw [← hT]; exact_mod_cast Finset.card_erase_add_one hi
  have hF : F G c w ρ s (T.erase i) = f G c w (T.erase i) + ρ := by
    unfold F
    have : (((T.erase i).card : ℝ) - s) ^ 2 = 1 := by rw [← hc1]; ring
    rw [this, mul_one]
  rw [hF] at h1
  have := hc i
  linarith

end General

/-! ### The repository's costs and betweenness weights -/

variable {G : SimpleGraph V} [DecidableRel G.Adj]

/-- Every pipe has positive normalized betweenness: the edge `{u, v}` is the only shortest
`u`–`v` walk, so the pair `(u, v)` alone contributes `1/(n(n - 1))`. -/
lemma edgeBetweenness_pos_of_adj (hn : 2 ≤ Fintype.card V) {u v : V} (h : G.Adj u v) :
    0 < edgeBetweenness G s(u, v) := by
  have hn1 : (1 : ℝ) < Fintype.card V := by exact_mod_cast hn
  have hpre : 0 < 1 / ((Fintype.card V : ℝ) * ((Fintype.card V : ℝ) - 1)) := by
    apply div_pos one_pos
    apply mul_pos <;> linarith
  have hd : G.dist u v = 1 := SimpleGraph.dist_eq_one_iff_adj.2 h
  let p : G.Walk u v := SimpleGraph.Walk.cons h SimpleGraph.Walk.nil
  have hp : p ∈ shortestWalks G u v := mem_shortestWalks.2 (by simp [p, hd])
  have hσe : 0 < sigmaEdge G u v s(u, v) :=
    Finset.card_pos.2 ⟨p, Finset.mem_filter.2 ⟨hp, by simp [p]⟩⟩
  have hσ : 0 < sigma G u v := Finset.card_pos.2 ⟨p, hp⟩
  have hterm : 0 < (sigmaEdge G u v s(u, v) : ℝ) / (sigma G u v : ℝ) :=
    div_pos (by exact_mod_cast hσe) (by exact_mod_cast hσ)
  unfold edgeBetweenness
  refine mul_pos hpre ?_
  refine Finset.sum_pos' (fun u' _ => Finset.sum_nonneg fun v' _ =>
    div_nonneg (Nat.cast_nonneg _) (Nat.cast_nonneg _)) ⟨u, Finset.mem_univ u, ?_⟩
  exact Finset.sum_pos' (fun v' _ => div_nonneg (Nat.cast_nonneg _) (Nat.cast_nonneg _))
    ⟨v, Finset.mem_erase.2 ⟨h.ne.symm, Finset.mem_univ v⟩, hterm⟩

/-- A vertex adjacent to all others has degree `n - 1`. -/
lemma degree_eq_of_adj_all {i : V} (hadj : ∀ j, j ≠ i → G.Adj i j) :
    G.degree i = Fintype.card V - 1 := by
  have hN : G.neighborFinset i = Finset.univ.erase i := by
    ext k
    simp only [SimpleGraph.mem_neighborFinset, Finset.mem_erase, Finset.mem_univ, and_true]
    exact ⟨fun hk => (G.ne_of_adj hk).symm, hadj k⟩
  rw [← SimpleGraph.card_neighborFinset_eq_degree, hN,
    Finset.card_erase_of_mem (Finset.mem_univ i), Finset.card_univ]

/-- Every cost is at most `2`. -/
lemma repoCost_le_two [Nonempty V] (hn : 2 ≤ Fintype.card V) {q : V → ℝ}
    (hq : ∀ i, 0 ≤ q i) (hqmax : 0 < Finset.univ.sup' Finset.univ_nonempty q) (i : V) :
    repoCost G q i ≤ 2 := by
  have h1 := (corollary13_cost_bounds (G := G) hn hq hqmax i).2
  have hn1 : (0 : ℝ) < (Fintype.card V : ℝ) - 1 := by
    have : (2 : ℝ) ≤ Fintype.card V := by exact_mod_cast hn
    linarith
  have := (div_le_one hn1).2 (corollary13_maxDegree_le (G := G))
  linarith

/-- A vertex of cost at least `2` is adjacent to every other vertex: otherwise its degree
is at most `n - 2` and its cost is at most `1 + (n - 2)/(n - 1) < 2`. -/
lemma adj_of_two_le_repoCost [Nonempty V] (hn : 2 ≤ Fintype.card V) {q : V → ℝ}
    (hqmax : 0 < Finset.univ.sup' Finset.univ_nonempty q) {i : V}
    (h : 2 ≤ repoCost G q i) {j : V} (hj : j ≠ i) : G.Adj i j := by
  by_contra hadj
  have hsub : G.neighborFinset i ⊆ (Finset.univ.erase i).erase j := by
    intro k hk
    rw [SimpleGraph.mem_neighborFinset] at hk
    simp only [Finset.mem_erase, Finset.mem_univ, and_true]
    exact ⟨by rintro rfl; exact hadj hk, (G.ne_of_adj hk).symm⟩
  have hdeg : G.degree i + 2 ≤ Fintype.card V := by
    rw [← SimpleGraph.card_neighborFinset_eq_degree]
    have h1 := Finset.card_le_card hsub
    rw [Finset.card_erase_of_mem (Finset.mem_erase.2 ⟨hj, Finset.mem_univ j⟩),
      Finset.card_erase_of_mem (Finset.mem_univ i), Finset.card_univ] at h1
    omega
  have hn1 : (0 : ℝ) < (Fintype.card V : ℝ) - 1 := by
    have : (2 : ℝ) ≤ Fintype.card V := by exact_mod_cast hn
    linarith
  have hdegR : (G.degree i : ℝ) + 2 ≤ Fintype.card V := by exact_mod_cast hdeg
  have hd : (G.degree i : ℝ) / ((Fintype.card V : ℝ) - 1) < 1 := by
    rw [div_lt_one hn1]; linarith
  have hq1 : q i / Finset.univ.sup' Finset.univ_nonempty q ≤ 1 :=
    (div_le_one hqmax).2 (Finset.le_sup' q (Finset.mem_univ i))
  unfold repoCost at h
  linarith

/-- The sharper repair step for the weighted repository instance. If two vertices lack a
sensor, one of them, `i`, has `λ₁ c_i - λ₂ ∑_{j ∈ N(i) \ S} w_ij < 2`, provided
`λ₁ < 1` or `λ₂ > 0`. -/
lemma weighted_gain_lt_two [Nonempty V] (hn : 2 ≤ Fintype.card V) {q : V → ℝ}
    (hq : ∀ i, 0 ≤ q i) (hqmax : 0 < Finset.univ.sup' Finset.univ_nonempty q)
    {l₁ l₂ : ℝ} (h₁0 : 0 ≤ l₁) (h₁1 : l₁ ≤ 1) (h₂0 : 0 ≤ l₂) (hl : l₁ < 1 ∨ 0 < l₂)
    {S : Finset V} (hS : S.card + 2 ≤ Fintype.card V) :
    ∃ i ∉ S, l₁ * repoCost G q i -
      emptyNbrWeight G (fun e => l₂ * edgeBetweenness G e) S i < 2 := by
  have hcard : 1 < Sᶜ.card := by rw [Finset.card_compl]; omega
  obtain ⟨i, hi, j, hj, hij⟩ := Finset.one_lt_card.1 hcard
  rw [Finset.mem_compl] at hi hj
  refine ⟨i, hi, ?_⟩
  have hw : ∀ e ∈ G.edgeSet, 0 ≤ (fun e => l₂ * edgeBetweenness G e) e :=
    fun e _ => mul_nonneg h₂0 (edgeBetweenness_nonneg e)
  have hE0 := emptyNbrWeight_nonneg hw S i
  have hc0 := (corollary13_cost_bounds (G := G) hn hq hqmax i).1
  have hc2 := repoCost_le_two (G := G) hn hq hqmax i
  have hlc : l₁ * repoCost G q i ≤ repoCost G q i := by
    have := mul_nonneg (sub_nonneg.2 h₁1) hc0
    nlinarith
  by_cases hlt' : repoCost G q i < 2
  · linarith
  · have hlt := not_lt.1 hlt'
    rcases hl with hl | hl
    · have : l₁ * repoCost G q i ≤ l₁ * 2 := mul_le_mul_of_nonneg_left hc2 h₁0
      linarith
    · have hadj := adj_of_two_le_repoCost (G := G) hn hqmax hlt hij.symm
      have hpos : 0 < l₂ * edgeBetweenness G s(i, j) :=
        mul_pos hl (edgeBetweenness_pos_of_adj hn hadj)
      have hle : l₂ * edgeBetweenness G s(i, j) ≤
          emptyNbrWeight G (fun e => l₂ * edgeBetweenness G e) S i := by
        unfold emptyNbrWeight
        refine Finset.single_le_sum (f := fun k => l₂ * edgeBetweenness G s(i, k))
          (fun k _ => mul_nonneg h₂0 (edgeBetweenness_nonneg _)) ?_
        simp only [Finset.mem_filter, SimpleGraph.mem_neighborFinset]
        exact ⟨hadj, hj⟩
      linarith

/-- **Corollary 13 on every graph, weighted sum, `ρ = 2`.** For `n ≥ 2`, `q ≥ 0`,
`max q > 0` and `λ₁, λ₂ ∈ [0, 1]` with `λ₁ < 1` or `λ₂ > 0`, the penalty `ρ = 2` is strictly
exact for the objective `λ₁ f₁ + λ₂ f₂`, for every equality budget `s ≤ n - 1` and every
inequality budget and slack encoding. No condition on the degrees. -/
theorem corollary13_weighted_rho_two_exact_all_graphs [Nonempty V]
    (hn : 2 ≤ Fintype.card V) {q : V → ℝ} (hq : ∀ i, 0 ≤ q i)
    (hqmax : 0 < Finset.univ.sup' Finset.univ_nonempty q)
    {l₁ l₂ : ℝ} (h₁0 : 0 ≤ l₁) (h₁1 : l₁ ≤ 1) (h₂0 : 0 ≤ l₂) (h₂1 : l₂ ≤ 1)
    (hl : l₁ < 1 ∨ 0 < l₂) :
    (∀ s, s < Fintype.card V → StrictlyExactEq G (fun i => l₁ * repoCost G q i)
        (fun e => l₂ * edgeBetweenness G e) 2 s) ∧
      (∀ (s : ℕ) (enc : Slack s), StrictlyExactLe G (fun i => l₁ * repoCost G q i)
        (fun e => l₂ * edgeBetweenness G e) enc 2) := by
  have hw : ∀ e ∈ G.edgeSet, 0 ≤ (fun e => l₂ * edgeBetweenness G e) e :=
    fun e _ => mul_nonneg h₂0 (edgeBetweenness_nonneg e)
  have h4 := two_mul_pred_div_lt_two (V := V)
  refine ⟨fun s hs => ?_, fun s enc => ?_⟩
  · refine strictlyExactEq_of_repairable_gain hw hs.le (by norm_num) (fun S hS => ?_)
      (fun S hS => weighted_gain_lt_two hn hq hqmax h₁0 h₁1 h₂0 hl (by omega))
    obtain ⟨i, hi⟩ : S.Nonempty := Finset.card_pos.1 (by omega)
    exact ⟨i, hi, lt_of_le_of_lt (weighted_bounds hn hq hqmax h₁0 h₁1 h₂1 i).2.2 h4⟩
  · have h2 := weighted_rhoBarLe_le (G := G) hn hq hqmax h₁0 h₁1 h₂1
    exact theorem8_strict_exact_le hw enc (by linarith)

/-- **Corollary 13 on every graph, weighted sum, inequality budget, `ρ = 2`.** For `n ≥ 2`,
`q ≥ 0`, `max q > 0` and `λ₁, λ₂ ∈ [0, 1]`, including the cost part alone `λ = (1, 0)`, the
penalty `ρ = 2` is strictly exact for `λ₁ f₁ + λ₂ f₂`, every inequality budget and every slack
encoding. Only the equality budget needs `λ₁ < 1` or `λ₂ > 0`. -/
theorem corollary13_weighted_rho_two_exact_le_all_graphs [Nonempty V]
    (hn : 2 ≤ Fintype.card V) {q : V → ℝ} (hq : ∀ i, 0 ≤ q i)
    (hqmax : 0 < Finset.univ.sup' Finset.univ_nonempty q)
    {l₁ l₂ : ℝ} (h₁0 : 0 ≤ l₁) (h₁1 : l₁ ≤ 1) (h₂0 : 0 ≤ l₂) (h₂1 : l₂ ≤ 1)
    (s : ℕ) (enc : Slack s) :
    StrictlyExactLe G (fun i => l₁ * repoCost G q i) (fun e => l₂ * edgeBetweenness G e) enc 2 := by
  have hw : ∀ e ∈ G.edgeSet, 0 ≤ (fun e => l₂ * edgeBetweenness G e) e :=
    fun e _ => mul_nonneg h₂0 (edgeBetweenness_nonneg e)
  have h4 := two_mul_pred_div_lt_two (V := V)
  have h2 := weighted_rhoBarLe_le (G := G) hn hq hqmax h₁0 h₁1 h₂1
  exact theorem8_strict_exact_le hw enc (by linarith)

/-- **Corollary 13 on every graph, `ρ = 2`.** For `n ≥ 2`, `q ≥ 0` and `max q > 0`, the
penalty `ρ = 2` is strictly exact for every equality budget `s ≤ n - 1` and every
inequality budget and slack encoding, on every graph. -/
theorem corollary13_rho_two_exact_all_graphs [Nonempty V] (hn : 2 ≤ Fintype.card V)
    {q : V → ℝ} (hq : ∀ i, 0 ≤ q i) (hqmax : 0 < Finset.univ.sup' Finset.univ_nonempty q) :
    (∀ s, s < Fintype.card V →
        StrictlyExactEq G (repoCost G q) (edgeBetweenness G) 2 s) ∧
      (∀ (s : ℕ) (enc : Slack s),
        StrictlyExactLe G (repoCost G q) (edgeBetweenness G) enc 2) := by
  have h := corollary13_weighted_rho_two_exact_all_graphs (G := G) hn hq hqmax
    (l₁ := 1) (l₂ := 1) zero_le_one le_rfl zero_le_one le_rfl (Or.inr one_pos)
  simpa only [one_mul] using h

/-- **The budget `s = n` is needed.** If a vertex of largest demand is adjacent to all
others, its cost is `2` and `ρ = 2` is not strictly exact for the budget `s = n`. -/
theorem corollary13_rho_two_not_exact_n [Nonempty V] (hn : 2 ≤ Fintype.card V)
    {q : V → ℝ} (hqmax : 0 < Finset.univ.sup' Finset.univ_nonempty q) {i : V}
    (hqi : q i = Finset.univ.sup' Finset.univ_nonempty q) (hadj : ∀ j, j ≠ i → G.Adj i j) :
    ¬ StrictlyExactEq G (repoCost G q) (edgeBetweenness G) 2 (Fintype.card V) := by
  refine not_strictlyExactEq_n_of_le_cost (i := i) (ge_of_eq ?_)
  have hn1 : (0 : ℝ) < (Fintype.card V : ℝ) - 1 := by
    have : (2 : ℝ) ≤ Fintype.card V := by exact_mod_cast hn
    linarith
  have hdeg : (G.degree i : ℝ) = (Fintype.card V : ℝ) - 1 := by
    rw [degree_eq_of_adj_all hadj, Nat.cast_sub (by omega)]; push_cast; ring
  unfold repoCost
  rw [hqi, div_self hqmax.ne', hdeg, div_self hn1.ne']
  norm_num

/-- **The exception `λ = (1, 0)` is needed for the equality budget.** On the complete graph
with equal demands every cost is `2`, and for the objective `1 · f₁ + 0 · f₂` the penalty
`ρ = 2` is not strictly exact for any equality budget `1 ≤ s ≤ n`. -/
theorem corollary13_weighted_rho_two_not_exact_cost_only [Nonempty V]
    (hn : 2 ≤ Fintype.card V) {s : ℕ} (hs1 : 1 ≤ s) (hs : s ≤ Fintype.card V) :
    ¬ StrictlyExactEq (⊤ : SimpleGraph V)
      (fun i => 1 * repoCost (⊤ : SimpleGraph V) (fun _ => (1 : ℝ)) i)
      (fun e => 0 * edgeBetweenness (⊤ : SimpleGraph V) e) 2 s := by
  refine not_strictlyExactEq_of_zero_weights (fun e => zero_mul _) (fun i => ?_) hs1 hs
  have hn1 : (0 : ℝ) < (Fintype.card V : ℝ) - 1 := by
    have : (2 : ℝ) ≤ Fintype.card V := by exact_mod_cast hn
    linarith
  have hdeg : ((⊤ : SimpleGraph V).degree i : ℝ) = (Fintype.card V : ℝ) - 1 := by
    rw [degree_eq_of_adj_all (fun j hj => (SimpleGraph.top_adj i j).2 hj.symm),
      Nat.cast_sub (by omega)]
    push_cast; ring
  have hsup : Finset.univ.sup' Finset.univ_nonempty (fun _ : V => (1 : ℝ)) = 1 :=
    Finset.sup'_const _ _
  simp only [one_mul, repoCost, hsup, hdeg, div_self hn1.ne', div_one]
  norm_num

end

end Penalty
