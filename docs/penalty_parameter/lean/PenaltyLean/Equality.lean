import PenaltyLean.Flip
import PenaltyLean.OrderStat

/-!
# Equality budget: Theorem 4, Theorem 5, Corollary 6

`thm:eq`, `thm:eq-boundary` and `cor:eq-budget` in the note.
-/

open Finset

set_option linter.unusedSectionVars false

namespace Penalty

variable {V : Type*} [Fintype V] [DecidableEq V]
variable {G : SimpleGraph V} [DecidableRel G.Adj] {c : V → ℝ} {w : Sym2 V → ℝ}

/-! ### The constrained optimum `m_s` -/

lemma mEq_le {s : ℕ} {S : Finset V} (hS : S.card = s) : mEq G c w s ≤ f G c w S :=
  Finite.ciInf_le (fun T : {T : Finset V // T.card = s} => f G c w T.1) ⟨S, hS⟩

lemma exists_eq_mEq {s : ℕ} (hs : s ≤ Fintype.card V) :
    ∃ S : Finset V, S.card = s ∧ f G c w S = mEq G c w s := by
  obtain ⟨T, -, hT⟩ :=
    Finset.exists_subset_card_eq (s := (Finset.univ : Finset V)) (n := s) (by simpa using hs)
  have : Nonempty {S : Finset V // S.card = s} := ⟨⟨T, hT⟩⟩
  obtain ⟨⟨S, hS⟩, h⟩ :=
    exists_eq_ciInf_of_finite (f := fun T : {T : Finset V // T.card = s} => f G c w T.1)
  exact ⟨S, hS, h⟩

lemma F_of_card_eq {ρ : ℝ} {s : ℕ} {S : Finset V} (h : S.card = s) :
    F G c w ρ s S = f G c w S := by
  simp [F, h]

/-! ### One repair step -/

/-- Removing a sensor when `|S| > s`: `F_ρ(R_i^-(x)) - F_ρ(x) ≤ a_i - ρ` for `ρ ≥ 0`
(eq. (11) with `2r - 1 ≥ 1`). -/
lemma F_erase_le (hw : ∀ e ∈ G.edgeSet, 0 ≤ w e) {ρ : ℝ} {s : ℕ} {S : Finset V} {i : V}
    (hi : i ∈ S) (hS : s < S.card) (hρ : 0 ≤ ρ) :
    F G c w ρ s (S.erase i) ≤ F G c w ρ s S + (a G c w i - ρ) := by
  have hf := (lemma2_flip_remove_mem (c := c) hw hi).2
  have hc : ((S.erase i).card : ℝ) + 1 = S.card := by exact_mod_cast Finset.card_erase_add_one hi
  have hs : (s : ℝ) + 1 ≤ S.card := by exact_mod_cast hS
  unfold F
  have key : ρ * (((S.erase i).card : ℝ) - s) ^ 2 - ρ * ((S.card : ℝ) - s) ^ 2 =
      -2 * (ρ * (((S.erase i).card : ℝ) - s)) - ρ := by
    rw [← hc]; ring
  have : 0 ≤ ρ * (((S.erase i).card : ℝ) - s) := mul_nonneg hρ (by linarith)
  linarith

/-- Adding a sensor when `|S| < s`: `F_ρ(R_i^+(x)) - F_ρ(x) ≤ c_i - ρ` for `ρ ≥ 0`. -/
lemma F_insert_le (hw : ∀ e ∈ G.edgeSet, 0 ≤ w e) {ρ : ℝ} {s : ℕ} {S : Finset V} {i : V}
    (hi : i ∉ S) (hS : S.card < s) (hρ : 0 ≤ ρ) :
    F G c w ρ s (insert i S) ≤ F G c w ρ s S + (c i - ρ) := by
  have hf := (lemma2_flip_add_mem (c := c) hw hi).2
  have hc : ((insert i S).card : ℝ) = S.card + 1 := by
    rw [Finset.card_insert_of_notMem hi]; push_cast; ring
  have hs : (S.card : ℝ) + 1 ≤ s := by exact_mod_cast hS
  unfold F
  have key : ρ * (((insert i S).card : ℝ) - s) ^ 2 - ρ * ((S.card : ℝ) - s) ^ 2 =
      -2 * (ρ * ((s : ℝ) - S.card - 1)) - ρ := by
    rw [hc]; ring
  have : 0 ≤ ρ * ((s : ℝ) - S.card - 1) := mul_nonneg hρ (by linarith)
  linarith

/-! ### Strict exactness from repairable vertices -/

/-- The descent argument of Theorem 4 and Corollary 6: if every set with too many sensors
contains a vertex with `a_i < ρ` and every set with too few misses a vertex with `c_i < ρ`,
then `F_ρ(x) > m_s` for every infeasible `x`. -/
theorem infeasible_gt_of_repairable (hw : ∀ e ∈ G.edgeSet, 0 ≤ w e) {ρ : ℝ} {s : ℕ}
    (hρ : 0 ≤ ρ)
    (hA : ∀ S : Finset V, s < S.card → ∃ i ∈ S, a G c w i < ρ)
    (hC : ∀ S : Finset V, S.card < s → ∃ i ∉ S, c i < ρ) :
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
      have h1 := F_insert_le (c := c) (s := s) hw hi (by omega) hρ
      have hcard : (insert i S).card = s := by rw [Finset.card_insert_of_notMem hi]; omega
      have h2 : mEq G c w s ≤ F G c w ρ s (insert i S) := by
        rw [F_of_card_eq hcard]; exact mEq_le hcard
      linarith
    | succ k ih =>
      intro S hS
      obtain ⟨i, hi, hci⟩ := hC S (by omega)
      have h1 := F_insert_le (c := c) (s := s) hw hi (by omega) hρ
      have h2 := ih (insert i S) (by rw [Finset.card_insert_of_notMem hi]; omega)
      linarith
  intro S hS
  rcases Nat.lt_or_gt_of_ne hS with h | h
  · exact hunder (s - S.card - 1) S (by omega)
  · exact hover (S.card - s - 1) S (by omega)

/-- If `F_ρ(x) > m_s` for every infeasible `x` (and `s ≤ n`), all the conclusions of
Theorem 4 follow. -/
theorem strictlyExactEq_of_infeasible_gt {ρ : ℝ} {s : ℕ} (hs : s ≤ Fintype.card V)
    (hgt : ∀ S : Finset V, S.card ≠ s → mEq G c w s < F G c w ρ s S) :
    StrictlyExactEq G c w ρ s := by
  obtain ⟨S0, hS0, hf0⟩ := exists_eq_mEq (G := G) (c := c) (w := w) hs
  have hlow : ∀ S, mEq G c w s ≤ F G c w ρ s S := fun S => by
    by_cases h : S.card = s
    · rw [F_of_card_eq h]; exact mEq_le h
    · exact (hgt S h).le
  have hmin : IsLeast (Set.range (F G c w ρ s)) (mEq G c w s) :=
    ⟨⟨S0, by rw [F_of_card_eq hS0, hf0]⟩, by rintro _ ⟨S, rfl⟩; exact hlow S⟩
  have hfeas : ∀ S, IsMinimizer (F G c w ρ s) S → S.card = s := by
    intro S hS
    by_contra h
    have h1 := hgt S h
    have h2 := hS S0
    rw [F_of_card_eq hS0, hf0] at h2
    linarith
  refine ⟨?_, hfeas, hmin, hgt⟩
  intro S
  constructor
  · intro hS
    refine ⟨hfeas S hS, fun T hT => ?_⟩
    have := hS T
    rwa [F_of_card_eq (hfeas S hS), F_of_card_eq hT] at this
  · rintro ⟨hS, hST⟩ T
    rw [F_of_card_eq hS]
    calc f G c w S ≤ f G c w S0 := hST S0 hS0
      _ = mEq G c w s := hf0
      _ ≤ F G c w ρ s T := hlow T

/-- Strict exactness from repairable vertices (the common core of Theorem 4 and
Corollary 6). -/
theorem strictlyExactEq_of_repairable (hw : ∀ e ∈ G.edgeSet, 0 ≤ w e) {ρ : ℝ} {s : ℕ}
    (hs : s ≤ Fintype.card V) (hρ : 0 ≤ ρ)
    (hA : ∀ S : Finset V, s < S.card → ∃ i ∈ S, a G c w i < ρ)
    (hC : ∀ S : Finset V, S.card < s → ∃ i ∉ S, c i < ρ) :
    StrictlyExactEq G c w ρ s :=
  strictlyExactEq_of_infeasible_gt hs (infeasible_gt_of_repairable hw hρ hA hC)

/-! ### Theorem 4 -/

lemma le_rhoBarEq [Nonempty V] (i : V) :
    c i ≤ rhoBarEq G c w ∧ a G c w i ≤ rhoBarEq G c w := by
  have h := Finset.le_sup' (fun i => max (c i) (a G c w i)) (Finset.mem_univ i)
  exact ⟨le_trans (le_max_left _ _) h, le_trans (le_max_right _ _) h⟩

/-- **Theorem 4, final remark.**  `ρ̄_= ≥ max_i W_i / 2 ≥ 0` (for `w ≥ 0` on edges). -/
theorem theorem4_rhoBarEq_ge [Nonempty V] (hw : ∀ e ∈ G.edgeSet, 0 ≤ w e) :
    (∀ i, W G w i / 2 ≤ rhoBarEq G c w) ∧ 0 ≤ rhoBarEq G c w := by
  have h1 : ∀ i, W G w i / 2 ≤ rhoBarEq G c w := by
    intro i
    obtain ⟨hc, ha⟩ := le_rhoBarEq (G := G) (c := c) (w := w) i
    unfold a at ha
    linarith
  refine ⟨h1, ?_⟩
  obtain ⟨i⟩ := ‹Nonempty V›
  have := h1 i
  have := W_nonneg hw i
  linarith

/-- **Theorem 4 (strict exactness for `ρ > ρ̄_=`).**  Let `0 ≤ s ≤ n`.  If `ρ > ρ̄_=`, then
`argmin F_ρ = argmin { f(x) : ∑ x_i = s }`; in particular every minimizer of `F_ρ` is
feasible and `F_ρ(x) > m_s` for every infeasible `x` (and `min F_ρ = m_s`). -/
theorem theorem4_strict_exact_eq [Nonempty V] (hw : ∀ e ∈ G.edgeSet, 0 ≤ w e) {s : ℕ}
    (hs : s ≤ Fintype.card V) {ρ : ℝ} (hρ : rhoBarEq G c w < ρ) :
    StrictlyExactEq G c w ρ s := by
  have h0 := (theorem4_rhoBarEq_ge (c := c) hw).2
  refine strictlyExactEq_of_repairable hw hs (by linarith) ?_ ?_
  · intro S hS
    obtain ⟨i, hi⟩ := Finset.card_pos.1 (by omega : 0 < S.card)
    exact ⟨i, hi, lt_of_le_of_lt (le_rhoBarEq i).2 hρ⟩
  · intro S hS
    obtain ⟨i, -, hi⟩ := Finset.exists_mem_notMem_of_card_lt_card
      (s := S) (t := Finset.univ) (by rw [Finset.card_univ]; omega)
    exact ⟨i, hi, lt_of_le_of_lt (le_rhoBarEq i).1 hρ⟩

/-! ### Theorem 5 -/

/-- One-bit repairs of Theorem 5: `R_i^-` while `∑ x_i > s`, `R_i^+` while `∑ x_i < s`. -/
inductive RepairStep (s : ℕ) : Finset V → Finset V → Prop
  | remove {S : Finset V} {i : V} : s < S.card → i ∈ S → RepairStep s S (S.erase i)
  | add {S : Finset V} {i : V} : S.card < s → i ∉ S → RepairStep s S (insert i S)

/-- Repairs reach a feasible point from every starting point (for `s ≤ n`). -/
lemma exists_repair_seq {s : ℕ} (hs : s ≤ Fintype.card V) (S : Finset V) :
    ∃ S0, Relation.ReflTransGen (RepairStep s) S S0 ∧ S0.card = s := by
  have hover : ∀ k : ℕ, ∀ S : Finset V, S.card = s + k →
      ∃ S0, Relation.ReflTransGen (RepairStep s) S S0 ∧ S0.card = s := by
    intro k
    induction k with
    | zero => intro S hS; exact ⟨S, Relation.ReflTransGen.refl, hS⟩
    | succ k ih =>
      intro S hS
      obtain ⟨i, hi⟩ := Finset.card_pos.1 (by omega : 0 < S.card)
      obtain ⟨S0, h1, h2⟩ := ih (S.erase i) (by rw [Finset.card_erase_of_mem hi]; omega)
      exact ⟨S0, Relation.ReflTransGen.head (RepairStep.remove (by omega) hi) h1, h2⟩
  have hunder : ∀ k : ℕ, ∀ S : Finset V, S.card + k = s →
      ∃ S0, Relation.ReflTransGen (RepairStep s) S S0 ∧ S0.card = s := by
    intro k
    induction k with
    | zero => intro S hS; exact ⟨S, Relation.ReflTransGen.refl, by omega⟩
    | succ k ih =>
      intro S hS
      obtain ⟨i, -, hi⟩ := Finset.exists_mem_notMem_of_card_lt_card
        (s := S) (t := Finset.univ) (by rw [Finset.card_univ]; omega)
      obtain ⟨S0, h1, h2⟩ := ih (insert i S) (by rw [Finset.card_insert_of_notMem hi]; omega)
      exact ⟨S0, Relation.ReflTransGen.head (RepairStep.add (by omega) hi) h1, h2⟩
  rcases le_total S.card s with h | h
  · exact hunder (s - S.card) S (by omega)
  · exact hover (S.card - s) S (by omega)

/-- Every repair sequence is nonworsening when every `a_i ≤ ρ` and every `c_i ≤ ρ`. -/
lemma F_le_of_repair (hw : ∀ e ∈ G.edgeSet, 0 ≤ w e) {ρ : ℝ} {s : ℕ} (hρ : 0 ≤ ρ)
    (hA : ∀ i, a G c w i ≤ ρ) (hC : ∀ i, c i ≤ ρ) {S S' : Finset V}
    (h : Relation.ReflTransGen (RepairStep s) S S') : F G c w ρ s S' ≤ F G c w ρ s S := by
  induction h with
  | refl => exact le_rfl
  | tail _ hstep ih =>
    refine le_trans ?_ ih
    cases hstep with
    | remove h1 h2 =>
      have := F_erase_le (c := c) (s := s) hw h2 h1 hρ
      linarith [hA ‹_›]
    | add h1 h2 =>
      have := F_insert_le (c := c) (s := s) hw h2 h1 hρ
      linarith [hC ‹_›]

/-- **Theorem 5 (boundary case `ρ = ρ̄_=`).**  Let `s ≤ n`.  At `ρ = ρ̄_=`:
(i) every sequence of one-bit repairs (`R_i^-` while `∑ x_i > s`, `R_i^+` while `∑ x_i < s`)
is nonworsening; (ii) from every minimizer `x̃` of `F_{ρ̄_=}` such a sequence reaches a
feasible `x⁰` with `F(x⁰) ≤ F(x̃)` and `f(x⁰) = m_s`; (iii) hence `min F_{ρ̄_=} = m_s`.
(That infeasible optimal ties may occur is shown by `prop7b_tie`.) -/
theorem theorem5_boundary_eq [Nonempty V] (hw : ∀ e ∈ G.edgeSet, 0 ≤ w e) {s : ℕ}
    (hs : s ≤ Fintype.card V) :
    (∀ S S', Relation.ReflTransGen (RepairStep s) S S' →
        F G c w (rhoBarEq G c w) s S' ≤ F G c w (rhoBarEq G c w) s S) ∧
    (∀ S, IsMinimizer (F G c w (rhoBarEq G c w) s) S →
        ∃ S0, Relation.ReflTransGen (RepairStep s) S S0 ∧ S0.card = s ∧
          F G c w (rhoBarEq G c w) s S0 ≤ F G c w (rhoBarEq G c w) s S ∧
          f G c w S0 = mEq G c w s) ∧
    IsLeast (Set.range (F G c w (rhoBarEq G c w) s)) (mEq G c w s) := by
  set ρ := rhoBarEq G c w
  have h0 : 0 ≤ ρ := (theorem4_rhoBarEq_ge (c := c) hw).2
  have hmono : ∀ S S', Relation.ReflTransGen (RepairStep s) S S' →
      F G c w ρ s S' ≤ F G c w ρ s S :=
    fun S S' h => F_le_of_repair hw h0 (fun i => (le_rhoBarEq i).2) (fun i => (le_rhoBarEq i).1) h
  have hlow : ∀ S, mEq G c w s ≤ F G c w ρ s S := by
    intro S
    obtain ⟨S0, h1, h2⟩ := exists_repair_seq hs S
    calc mEq G c w s ≤ f G c w S0 := mEq_le h2
      _ = F G c w ρ s S0 := (F_of_card_eq h2).symm
      _ ≤ F G c w ρ s S := hmono S S0 h1
  obtain ⟨T0, hT0, hfT0⟩ := exists_eq_mEq (G := G) (c := c) (w := w) hs
  refine ⟨hmono, ?_, ⟨⟨T0, by rw [F_of_card_eq hT0, hfT0]⟩, by rintro _ ⟨S, rfl⟩; exact hlow S⟩⟩
  intro S hS
  obtain ⟨S0, h1, h2⟩ := exists_repair_seq hs S
  refine ⟨S0, h1, h2, hmono S S0 h1, ?_⟩
  have e1 := hmono S S0 h1
  have e2 := hS T0
  rw [F_of_card_eq hT0, hfT0] at e2
  rw [F_of_card_eq h2] at e1
  have e3 := mEq_le (G := G) (c := c) (w := w) h2
  linarith

/-! ### Corollary 6 -/

/-- **Corollary 6, counting form.**  Let `s ≤ n`, `ρ > 0`, `#{i : a_i ≥ ρ} ≤ s` and
`#{i : c_i ≥ ρ} ≤ n - s`.  Then the conclusions of Theorem 4 hold. -/
theorem corollary6_counting (hw : ∀ e ∈ G.edgeSet, 0 ≤ w e) {s : ℕ}
    (hs : s ≤ Fintype.card V) {ρ : ℝ} (hρ : 0 < ρ)
    (hA : (Finset.univ.filter (fun i => ρ ≤ a G c w i)).card ≤ s)
    (hC : (Finset.univ.filter (fun i => ρ ≤ c i)).card ≤ Fintype.card V - s) :
    StrictlyExactEq G c w ρ s := by
  refine strictlyExactEq_of_repairable hw hs hρ.le ?_ ?_
  · intro S hS
    obtain ⟨i, hi, hni⟩ := Finset.exists_mem_notMem_of_card_lt_card (lt_of_le_of_lt hA hS)
    simp only [Finset.mem_filter, Finset.mem_univ, true_and, not_le] at hni
    exact ⟨i, hi, hni⟩
  · intro S hS
    have hcard : (Sᶜ).card = Fintype.card V - S.card := Finset.card_compl S
    obtain ⟨i, hi, hni⟩ := Finset.exists_mem_notMem_of_card_lt_card
      (s := Finset.univ.filter (fun i => ρ ≤ c i)) (t := Sᶜ) (by
        have := Finset.card_le_univ S
        omega)
    simp only [Finset.mem_filter, Finset.mem_univ, true_and, not_le] at hni
    exact ⟨i, Finset.mem_compl.1 hi, hni⟩

/-- **Corollary 6, the sorted-value threshold equals the counting form.**  For every `s`,
`ρ > ρ̄_=(s) = max {0, a_[s+1], c_[n-s+1]}` iff `ρ > 0`, `#{i : a_i ≥ ρ} ≤ s` and
`#{i : c_i ≥ ρ} ≤ n - s`. -/
theorem corollary6_threshold_iff (s : ℕ) (ρ : ℝ) :
    rhoBarEqS G c w s < (ρ : WithBot ℝ) ↔
      0 < ρ ∧ (Finset.univ.filter (fun i => ρ ≤ a G c w i)).card ≤ s ∧
        (Finset.univ.filter (fun i => ρ ≤ c i)).card ≤ Fintype.card V - s := by
  unfold rhoBarEqS
  rw [max_lt_iff, max_lt_iff, orderStat_lt_iff _ (by omega), orderStat_lt_iff _ (by omega),
    ← WithBot.coe_zero, WithBot.coe_lt_coe]
  simp only [Nat.lt_add_one_iff, and_assoc]

/-- **Corollary 6 (budget-dependent threshold).**  Let `s ≤ n`.  If
`ρ > ρ̄_=(s) = max {0, a_[s+1], c_[n-s+1]}`, the conclusions of Theorem 4 hold. -/
theorem corollary6_budget_threshold (hw : ∀ e ∈ G.edgeSet, 0 ≤ w e) {s : ℕ}
    (hs : s ≤ Fintype.card V) {ρ : ℝ} (hρ : rhoBarEqS G c w s < (ρ : WithBot ℝ)) :
    StrictlyExactEq G c w ρ s := by
  obtain ⟨h0, hA, hC⟩ := (corollary6_threshold_iff s ρ).1 hρ
  exact corollary6_counting hw hs h0 hA hC

lemma sup'_a_le_rhoBarEq [Nonempty V] :
    Finset.univ.sup' Finset.univ_nonempty (a G c w) ≤ rhoBarEq G c w :=
  Finset.sup'_le _ _ (fun i _ => (le_rhoBarEq i).2)

lemma sup'_c_le_rhoBarEq [Nonempty V] :
    Finset.univ.sup' Finset.univ_nonempty c ≤ rhoBarEq G c w :=
  Finset.sup'_le _ _ (fun i _ => (le_rhoBarEq i).1)

/-- **Corollary 6, eq. (12).**  `ρ̄_=(s) ≤ ρ̄_=`. -/
theorem corollary6_rhoBarEqS_le [Nonempty V] (hw : ∀ e ∈ G.edgeSet, 0 ≤ w e) (s : ℕ) :
    rhoBarEqS G c w s ≤ (rhoBarEq G c w : WithBot ℝ) := by
  have h0 := (theorem4_rhoBarEq_ge (c := c) hw).2
  unfold rhoBarEqS
  refine max_le (max_le ?_ ?_) ?_
  · rw [← WithBot.coe_zero, WithBot.coe_le_coe]; exact h0
  · exact le_trans (orderStat_le_sup _ _) (WithBot.coe_le_coe.2 sup'_a_le_rhoBarEq)
  · exact le_trans (orderStat_le_sup _ _) (WithBot.coe_le_coe.2 sup'_c_le_rhoBarEq)

end Penalty
