import PenaltyLean.Equality

/-!
# Inequality budget: Theorem 8, Theorem 9, Corollary 10, Remark 12

`thm:le`, `thm:le-boundary`, `cor:le-budget` and `rem:onesided` in the note.
-/

open Finset

set_option linter.unusedSectionVars false

namespace Penalty

variable {V : Type*} [Fintype V] [DecidableEq V]
variable {G : SimpleGraph V} [DecidableRel G.Adj] {c : V → ℝ} {w : Sym2 V → ℝ}

/-! ### The constrained optimum `M_s` -/

lemma MLe_le {s : ℕ} {S : Finset V} (hS : S.card ≤ s) : MLe G c w s ≤ f G c w S :=
  Finite.ciInf_le (fun T : {T : Finset V // T.card ≤ s} => f G c w T.1) ⟨S, hS⟩

lemma exists_eq_MLe (s : ℕ) : ∃ S : Finset V, S.card ≤ s ∧ f G c w S = MLe G c w s := by
  have : Nonempty {S : Finset V // S.card ≤ s} := ⟨⟨∅, by simp⟩⟩
  obtain ⟨⟨S, hS⟩, h⟩ :=
    exists_eq_ciInf_of_finite (f := fun T : {T : Finset V // T.card ≤ s} => f G c w T.1)
  exact ⟨S, hS, h⟩

/-! ### The residual -/

lemma residual_cast {s : ℕ} (enc : Slack s) (S : Finset V) (Y : Finset (Fin enc.K)) :
    ((residual enc S Y : ℤ) : ℝ) = (S.card : ℝ) + (enc.B Y : ℝ) - s := by
  simp [residual]

lemma Gle_eq {s : ℕ} (enc : Slack s) (ρ : ℝ) (S : Finset V) (Y : Finset (Fin enc.K)) :
    Gle G c w enc ρ S Y = f G c w S + ρ * ((residual enc S Y : ℤ) : ℝ) ^ 2 := by
  rw [residual_cast]; rfl

lemma Gle_of_residual_eq_zero {s : ℕ} {enc : Slack s} {ρ : ℝ} {S : Finset V}
    {Y : Finset (Fin enc.K)} (h : residual enc S Y = 0) : Gle G c w enc ρ S Y = f G c w S := by
  rw [Gle_eq, h]; simp

lemma f_le_Gle {s : ℕ} (enc : Slack s) {ρ : ℝ} (hρ : 0 ≤ ρ) (S : Finset V)
    (Y : Finset (Fin enc.K)) : f G c w S ≤ Gle G c w enc ρ S Y := by
  rw [Gle_eq]
  have := mul_nonneg hρ (sq_nonneg ((residual enc S Y : ℤ) : ℝ))
  linarith

lemma f_lt_Gle {s : ℕ} (enc : Slack s) {ρ : ℝ} (hρ : 0 < ρ) {S : Finset V}
    {Y : Finset (Fin enc.K)} (h : residual enc S Y ≠ 0) : f G c w S < Gle G c w enc ρ S Y := by
  rw [Gle_eq]
  have hd : ((residual enc S Y : ℤ) : ℝ) ≠ 0 := by exact_mod_cast h
  have := mul_pos hρ (pow_pos_of_ne_zero hd)
  linarith
where
  pow_pos_of_ne_zero {x : ℝ} (hx : x ≠ 0) : 0 < x ^ 2 := by positivity

/-- For `|S| ≤ s` the slack can absorb the deficit: some `y` gives `d(x, y) = 0`. -/
lemma exists_residual_eq_zero {s : ℕ} (enc : Slack s) {S : Finset V} (hS : S.card ≤ s) :
    ∃ Y, residual enc S Y = 0 := by
  obtain ⟨Y, hY⟩ := enc.covers (s - S.card) (Nat.sub_le _ _)
  refine ⟨Y, ?_⟩
  have hB : enc.B Y = s - S.card := hY
  unfold residual
  rw [hB]
  omega

lemma card_le_of_residual_eq_zero {s : ℕ} {enc : Slack s} {S : Finset V}
    {Y : Finset (Fin enc.K)} (h : residual enc S Y = 0) : S.card ≤ s := by
  unfold residual at h
  omega

/-! ### One repair step -/

/-- Removing a sensor when `|S| > s`, keeping `y`: `G_ρ(R_i^-(x), y) - G_ρ(x, y) ≤ a_i - ρ`
(eq. (14) with `2d - 1 ≥ 1`). -/
lemma Gle_erase_le (hw : ∀ e ∈ G.edgeSet, 0 ≤ w e) {s : ℕ} (enc : Slack s) {ρ : ℝ}
    {S : Finset V} {i : V} (Y : Finset (Fin enc.K)) (hi : i ∈ S) (hS : s < S.card)
    (hρ : 0 ≤ ρ) :
    Gle G c w enc ρ (S.erase i) Y ≤ Gle G c w enc ρ S Y + (a G c w i - ρ) := by
  have hf := (lemma2_flip_remove_mem (c := c) hw hi).2
  have hc : ((S.erase i).card : ℝ) + 1 = S.card := by exact_mod_cast Finset.card_erase_add_one hi
  have hs : (s : ℝ) + 1 ≤ S.card := by exact_mod_cast hS
  have hB : (0 : ℝ) ≤ enc.B Y := Nat.cast_nonneg _
  unfold Gle
  have key : ρ * (((S.erase i).card : ℝ) + enc.B Y - s) ^ 2 -
      ρ * ((S.card : ℝ) + enc.B Y - s) ^ 2 =
      -2 * (ρ * (((S.erase i).card : ℝ) + enc.B Y - s)) - ρ := by
    rw [← hc]; ring
  have : 0 ≤ ρ * (((S.erase i).card : ℝ) + enc.B Y - s) := mul_nonneg hρ (by linarith)
  linarith

/-- Lower bound by descent: if every set with more than `s` sensors contains a vertex with
`a_i ≤ ρ` (resp. `< ρ`), then `G_ρ ≥ M_s` everywhere (resp. `> M_s` when `d ≠ 0`). -/
lemma Gle_lower_bound (hw : ∀ e ∈ G.edgeSet, 0 ≤ w e) {s : ℕ} (enc : Slack s) {ρ : ℝ}
    (hρ : 0 ≤ ρ) (strict : Prop) (hstrict : strict → 0 < ρ)
    (hA : ∀ S : Finset V, s < S.card → ∃ i ∈ S, a G c w i ≤ ρ ∧ (strict → a G c w i < ρ)) :
    ∀ S Y, MLe G c w s ≤ Gle G c w enc ρ S Y ∧
      (strict → residual enc S Y ≠ 0 → MLe G c w s < Gle G c w enc ρ S Y) := by
  have key : ∀ k : ℕ, ∀ S : Finset V, S.card ≤ s + k → ∀ Y, MLe G c w s ≤ Gle G c w enc ρ S Y ∧
      (strict → residual enc S Y ≠ 0 → MLe G c w s < Gle G c w enc ρ S Y) := by
    intro k
    induction k with
    | zero =>
      intro S hS Y
      have h1 := MLe_le (G := G) (c := c) (w := w) (by simpa using hS)
      refine ⟨le_trans h1 (f_le_Gle enc hρ S Y), fun hs hd => ?_⟩
      exact lt_of_le_of_lt h1 (f_lt_Gle enc (hstrict hs) hd)
    | succ k ih =>
      intro S hS Y
      by_cases hk : S.card ≤ s + k
      · exact ih S hk Y
      obtain ⟨i, hi, hai, hai'⟩ := hA S (by omega)
      have h1 := Gle_erase_le (c := c) hw enc Y hi (by omega) hρ
      have h2 := (ih (S.erase i) (by rw [Finset.card_erase_of_mem hi]; omega) Y).1
      refine ⟨by linarith, fun hs _ => ?_⟩
      have := hai' hs
      linarith
  intro S Y
  exact key (S.card - s) S (by omega) Y

/-! ### Strict exactness from repairable vertices -/

/-- The common core of Theorem 8 and Corollary 10. -/
theorem strictlyExactLe_of_repairable (hw : ∀ e ∈ G.edgeSet, 0 ≤ w e) {s : ℕ}
    (enc : Slack s) {ρ : ℝ} (hρ : 0 < ρ)
    (hA : ∀ S : Finset V, s < S.card → ∃ i ∈ S, a G c w i < ρ) :
    StrictlyExactLe G c w enc ρ := by
  have hlow := Gle_lower_bound (c := c) hw enc hρ.le True (fun _ => hρ) (fun S hS => by
    obtain ⟨i, hi, h⟩ := hA S hS
    exact ⟨i, hi, h.le, fun _ => h⟩)
  have hgt : ∀ S Y, residual enc S Y ≠ 0 → MLe G c w s < Gle G c w enc ρ S Y :=
    fun S Y hd => (hlow S Y).2 trivial hd
  obtain ⟨S0, hS0, hf0⟩ := exists_eq_MLe (G := G) (c := c) (w := w) s
  obtain ⟨Y0, hY0⟩ := exists_residual_eq_zero enc hS0
  have hval0 : Gle G c w enc ρ S0 Y0 = MLe G c w s := by
    rw [Gle_of_residual_eq_zero hY0, hf0]
  have hres : ∀ S Y, IsMinimizerLe G c w enc ρ S Y → residual enc S Y = 0 := by
    intro S Y hmin
    by_contra hd
    have h1 := hgt S Y hd
    have h2 := hmin S0 Y0
    linarith
  refine ⟨hres, fun S Y h => card_le_of_residual_eq_zero (hres S Y h),
    ⟨⟨(S0, Y0), hval0⟩, by rintro _ ⟨⟨S, Y⟩, rfl⟩; exact (hlow S Y).1⟩, ?_, hgt⟩
  intro S
  constructor
  · rintro ⟨Y, hmin⟩
    have hd := hres S Y hmin
    refine ⟨card_le_of_residual_eq_zero hd, fun T hT => ?_⟩
    obtain ⟨Z, hZ⟩ := exists_residual_eq_zero enc hT
    have := hmin T Z
    rwa [Gle_of_residual_eq_zero hd, Gle_of_residual_eq_zero hZ] at this
  · rintro ⟨hS, hST⟩
    obtain ⟨Y, hY⟩ := exists_residual_eq_zero enc hS
    refine ⟨Y, fun T Z => ?_⟩
    rw [Gle_of_residual_eq_zero hY]
    calc f G c w S ≤ f G c w S0 := hST S0 hS0
      _ = MLe G c w s := hf0
      _ ≤ Gle G c w enc ρ T Z := (hlow T Z).1

/-! ### Theorem 8 -/

lemma a_le_rhoBarLe [Nonempty V] (i : V) : a G c w i ≤ rhoBarLe G c w :=
  le_trans (Finset.le_sup' (a G c w) (Finset.mem_univ i)) (le_max_right _ _)

lemma rhoBarLe_nonneg [Nonempty V] : 0 ≤ rhoBarLe G c w := le_max_left _ _

/-- **Theorem 8 (strict exactness for `ρ > ρ̄_≤`).**  Let `s ≥ 0` and let the slack `B`
reach `0, 1, …, s`.  If `ρ > ρ̄_≤ = max {0, max_i (W_i - c_i)}`, then every minimizer
`(x̃, ỹ)` of `G_ρ` has `d(x̃, ỹ) = 0`, hence `∑ x̃_i ≤ s`; `min G_ρ = M_s`; the `x`-parts of
the minimizers of `G_ρ` are exactly the minimizers of `{f(x) : ∑ x_i ≤ s}`; and
`G_ρ(x, y) > M_s` whenever `d(x, y) ≠ 0`. -/
theorem theorem8_strict_exact_le [Nonempty V] (hw : ∀ e ∈ G.edgeSet, 0 ≤ w e) {s : ℕ}
    (enc : Slack s) {ρ : ℝ} (hρ : rhoBarLe G c w < ρ) : StrictlyExactLe G c w enc ρ := by
  have h0 := rhoBarLe_nonneg (G := G) (c := c) (w := w)
  refine strictlyExactLe_of_repairable hw enc (by linarith) ?_
  intro S hS
  obtain ⟨i, hi⟩ := Finset.card_pos.1 (by omega : 0 < S.card)
  exact ⟨i, hi, lt_of_le_of_lt (a_le_rhoBarLe i) hρ⟩

/-! ### Theorem 9 -/

/-- **Theorem 9 (boundary case `ρ = ρ̄_≤`), strengthened.**  `min G_{ρ̄_≤} = M_s`.
An earlier version of the note assumed `ρ̄_≤ > 0`. The statement holds without that
hypothesis, and the note now states it that way. -/
theorem theorem9_boundary_le [Nonempty V] (hw : ∀ e ∈ G.edgeSet, 0 ≤ w e) {s : ℕ}
    (enc : Slack s) :
    IsLeast (Set.range (fun p : Finset V × Finset (Fin enc.K) =>
      Gle G c w enc (rhoBarLe G c w) p.1 p.2)) (MLe G c w s) := by
  have h0 := rhoBarLe_nonneg (G := G) (c := c) (w := w)
  have hlow := Gle_lower_bound (c := c) hw enc h0 False (fun h => h.elim) (fun S hS => by
    obtain ⟨i, hi⟩ := Finset.card_pos.1 (by omega : 0 < S.card)
    exact ⟨i, hi, a_le_rhoBarLe i, fun h => h.elim⟩)
  obtain ⟨S0, hS0, hf0⟩ := exists_eq_MLe (G := G) (c := c) (w := w) s
  obtain ⟨Y0, hY0⟩ := exists_residual_eq_zero enc hS0
  refine ⟨⟨(S0, Y0), by simp only; rw [Gle_of_residual_eq_zero hY0, hf0]⟩, ?_⟩
  rintro _ ⟨⟨S, Y⟩, rfl⟩
  exact (hlow S Y).1

/-- **Theorem 9 (boundary case `ρ = ρ̄_≤`), as the note first stated it.**  If `ρ̄_≤ > 0`, then
`min G_{ρ̄_≤} = M_s`.  (That infeasible optimal ties may occur is `prop11b_tie`.) -/
theorem theorem9_boundary_le_as_stated [Nonempty V] (hw : ∀ e ∈ G.edgeSet, 0 ≤ w e) {s : ℕ}
    (enc : Slack s) (_h : 0 < rhoBarLe G c w) :
    IsLeast (Set.range (fun p : Finset V × Finset (Fin enc.K) =>
      Gle G c w enc (rhoBarLe G c w) p.1 p.2)) (MLe G c w s) :=
  theorem9_boundary_le hw enc

/-! ### Corollary 10 -/

/-- **Corollary 10, counting form.**  If `ρ > 0` and `#{i : a_i ≥ ρ} ≤ s`, the conclusions of
Theorem 8 hold. -/
theorem corollary10_counting (hw : ∀ e ∈ G.edgeSet, 0 ≤ w e) {s : ℕ} (enc : Slack s)
    {ρ : ℝ} (hρ : 0 < ρ) (hA : (Finset.univ.filter (fun i => ρ ≤ a G c w i)).card ≤ s) :
    StrictlyExactLe G c w enc ρ := by
  refine strictlyExactLe_of_repairable hw enc hρ ?_
  intro S hS
  obtain ⟨i, hi, hni⟩ := Finset.exists_mem_notMem_of_card_lt_card (lt_of_le_of_lt hA hS)
  simp only [Finset.mem_filter, Finset.mem_univ, true_and, not_le] at hni
  exact ⟨i, hi, hni⟩

/-- **Corollary 10, the sorted-value threshold equals the counting form.**
`ρ > ρ̄_≤(s) = max {0, a_[s+1]}` iff `ρ > 0` and `#{i : a_i ≥ ρ} ≤ s`. -/
theorem corollary10_threshold_iff (s : ℕ) (ρ : ℝ) :
    rhoBarLeS G c w s < (ρ : WithBot ℝ) ↔
      0 < ρ ∧ (Finset.univ.filter (fun i => ρ ≤ a G c w i)).card ≤ s := by
  unfold rhoBarLeS
  rw [max_lt_iff, orderStat_lt_iff _ (by omega), ← WithBot.coe_zero, WithBot.coe_lt_coe]
  simp only [Nat.lt_add_one_iff]

/-- **Corollary 10 (budget-dependent threshold).**  If `ρ > ρ̄_≤(s) = max {0, a_[s+1]}`,
the conclusions of Theorem 8 hold. -/
theorem corollary10_budget_threshold (hw : ∀ e ∈ G.edgeSet, 0 ≤ w e) {s : ℕ}
    (enc : Slack s) {ρ : ℝ} (hρ : rhoBarLeS G c w s < (ρ : WithBot ℝ)) :
    StrictlyExactLe G c w enc ρ := by
  obtain ⟨h0, hA⟩ := (corollary10_threshold_iff s ρ).1 hρ
  exact corollary10_counting hw enc h0 hA

/-- **Corollary 10.**  `ρ̄_≤(s) ≤ ρ̄_≤`. -/
theorem corollary10_rhoBarLeS_le [Nonempty V] (s : ℕ) :
    rhoBarLeS G c w s ≤ (rhoBarLe G c w : WithBot ℝ) := by
  unfold rhoBarLeS rhoBarLe
  refine max_le ?_ ?_
  · rw [← WithBot.coe_zero, WithBot.coe_le_coe]; exact le_max_left _ _
  · exact le_trans (orderStat_le_sup _ _) (WithBot.coe_le_coe.2 (le_max_right _ _))

/-! ### Remark 12 -/

/-- **Remark 12 (why the cost term disappears).**  For every `x` and every `ρ ≥ 0`
(the note states `ρ > 0`), `min_y G_ρ(x, y) = f(x) + ρ max {0, ∑ x_i - s}^2`. -/
theorem remark12_min_slack {s : ℕ} (enc : Slack s) {ρ : ℝ} (hρ : 0 ≤ ρ) (S : Finset V) :
    IsLeast (Set.range (fun Y => Gle G c w enc ρ S Y))
      (f G c w S + ρ * (max 0 ((S.card : ℝ) - s)) ^ 2) := by
  rcases le_or_gt S.card s with h | h
  · have hmax : max 0 ((S.card : ℝ) - s) = 0 := by
      apply max_eq_left
      have : (S.card : ℝ) ≤ s := by exact_mod_cast h
      linarith
    rw [hmax]
    obtain ⟨Y, hY⟩ := exists_residual_eq_zero enc h
    refine ⟨⟨Y, by simp only; rw [Gle_of_residual_eq_zero hY]; ring⟩, ?_⟩
    rintro _ ⟨Z, rfl⟩
    have := f_le_Gle (G := G) (c := c) (w := w) enc hρ S Z
    simp only [ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true, zero_pow, mul_zero, add_zero]
    exact this
  · have hs : (s : ℝ) < S.card := by exact_mod_cast h
    have hmax : max 0 ((S.card : ℝ) - s) = (S.card : ℝ) - s := max_eq_right (by linarith)
    rw [hmax]
    refine ⟨⟨∅, by simp [Gle, Slack.B]⟩, ?_⟩
    rintro _ ⟨Z, rfl⟩
    simp only [Gle]
    have hB : (0 : ℝ) ≤ enc.B Z := Nat.cast_nonneg _
    have h1 : ((S.card : ℝ) - s) ^ 2 ≤ ((S.card : ℝ) + enc.B Z - s) ^ 2 :=
      pow_le_pow_left₀ (by linarith) (by linarith) 2
    have := mul_le_mul_of_nonneg_left h1 hρ
    linarith

end Penalty
