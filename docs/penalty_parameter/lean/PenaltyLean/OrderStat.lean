import PenaltyLean.Setup

/-!
# Sorted values `g_[1] ≥ … ≥ g_[n]`

Corollaries 6 and 10 of the note are stated with the sorted values `a_[s+1]` and
`c_[n-s+1]` (with `g_[n+1] = -∞`).  The key fact proved here is the counting
characterization

`g_[k] < ρ  ↔  #{i : g_i ≥ ρ} < k`     (for `k ≥ 1`),

which turns the sorted-value thresholds into the counting form used in the proofs.
-/

open Finset

set_option linter.unusedSectionVars false

namespace Penalty

variable {V : Type*} [Fintype V] [DecidableEq V]

/-- In a nonincreasing list, the `k`-th entry (0-indexed) is below `ρ` iff at most `k`
entries are `≥ ρ`. -/
lemma getElem_lt_iff_countP_le :
    ∀ (l : List ℝ), l.Pairwise (· ≥ ·) → ∀ (k : ℕ) (hk : k < l.length) (ρ : ℝ),
      l[k] < ρ ↔ l.countP (fun x => decide (ρ ≤ x)) ≤ k
  | [], _, k, hk, _ => absurd hk (by simp)
  | x :: t, hl, k, hk, ρ => by
    rw [List.pairwise_cons] at hl
    obtain ⟨hx, ht⟩ := hl
    rw [List.countP_cons]
    have hzero : ρ > x → t.countP (fun y => decide (ρ ≤ y)) = 0 := by
      intro hxρ
      rw [List.countP_eq_zero]
      intro y hy
      have := hx y hy
      simp only [decide_eq_true_eq, not_le]
      linarith
    cases k with
    | zero =>
      simp only [List.getElem_cons_zero]
      constructor
      · intro hxρ
        rw [hzero hxρ]
        simp only [decide_eq_true_eq, zero_add, nonpos_iff_eq_zero, ite_eq_right_iff,
          one_ne_zero, imp_false, not_le]
        exact hxρ
      · intro h
        by_contra hxρ
        simp [not_lt.mp hxρ] at h
    | succ k =>
      simp only [List.getElem_cons_succ]
      have hk' : k < t.length := by simpa using hk
      have ih := getElem_lt_iff_countP_le t ht k hk' ρ
      by_cases hxρ : ρ ≤ x
      · simp only [hxρ, decide_true, ↓reduceIte, add_le_add_iff_right]
        exact ih
      · replace hxρ := not_le.mp hxρ
        have h1 : t[k] < ρ := lt_of_le_of_lt (hx _ (List.getElem_mem hk')) hxρ
        simp only [hzero hxρ, h1, true_iff]
        split_ifs <;> omega

lemma pairwise_sortedDesc (g : V → ℝ) : (sortedDesc g).Pairwise (· ≥ ·) :=
  Multiset.pairwise_sort _ _

lemma length_sortedDesc (g : V → ℝ) : (sortedDesc g).length = Fintype.card V := by
  simp [sortedDesc, Multiset.length_sort, Finset.card_univ]

lemma mem_sortedDesc {g : V → ℝ} {x : ℝ} : x ∈ sortedDesc g ↔ ∃ i, g i = x := by
  simp [sortedDesc, Multiset.mem_sort]

lemma countP_sortedDesc (g : V → ℝ) (ρ : ℝ) :
    (sortedDesc g).countP (fun x => decide (ρ ≤ x)) =
      (Finset.univ.filter (fun i => ρ ≤ g i)).card := by
  have h1 : (sortedDesc g).countP (fun x => decide (ρ ≤ x)) =
      Multiset.countP (fun x => ρ ≤ x) (sortedDesc g : Multiset ℝ) := by
    rw [Multiset.coe_countP]
  rw [h1, sortedDesc, Multiset.sort_eq, Multiset.countP_map, Finset.card_def,
    Finset.filter_val]

/-- **Sorted values versus counts.**  For `k ≥ 1`, `g_[k] < ρ ↔ #{i : ρ ≤ g_i} < k`
(including `k > n`, where `g_[k] = -∞`). -/
theorem orderStat_lt_iff (g : V → ℝ) {k : ℕ} (hk : 1 ≤ k) (ρ : ℝ) :
    orderStat g k < (ρ : WithBot ℝ) ↔ (Finset.univ.filter (fun i => ρ ≤ g i)).card < k := by
  unfold orderStat
  split_ifs with h
  · rw [WithBot.coe_lt_coe, getElem_lt_iff_countP_le _ (pairwise_sortedDesc g) _ h,
      countP_sortedDesc]
    omega
  · simp only [WithBot.bot_lt_coe, true_iff]
    rw [length_sortedDesc] at h
    have := Finset.card_le_univ (Finset.univ.filter (fun i => ρ ≤ g i))
    omega

lemma orderStat_eq_bot (g : V → ℝ) {k : ℕ} (hk : Fintype.card V < k) : orderStat g k = ⊥ := by
  unfold orderStat
  split_ifs with h
  · rw [length_sortedDesc] at h
    omega
  · rfl

lemma orderStat_le_sup [Nonempty V] (g : V → ℝ) (k : ℕ) :
    orderStat g k ≤ ((Finset.univ.sup' Finset.univ_nonempty g : ℝ) : WithBot ℝ) := by
  unfold orderStat
  split_ifs with h
  · rw [WithBot.coe_le_coe]
    obtain ⟨i, hi⟩ := mem_sortedDesc.1 (List.getElem_mem h)
    rw [← hi]
    exact Finset.le_sup' g (Finset.mem_univ i)
  · exact bot_le

/-- The first sorted value is the maximum, `g_[1] = max_i g_i`. -/
lemma orderStat_one [Nonempty V] (g : V → ℝ) :
    orderStat g 1 = ((Finset.univ.sup' Finset.univ_nonempty g : ℝ) : WithBot ℝ) := by
  refine le_antisymm (orderStat_le_sup g 1) ?_
  obtain ⟨i, -, hi⟩ := Finset.exists_mem_eq_sup' Finset.univ_nonempty g
  rw [hi]
  have hmem : g i ∈ sortedDesc g := mem_sortedDesc.2 ⟨i, rfl⟩
  have hlen : 0 < (sortedDesc g).length := List.length_pos_of_mem hmem
  unfold orderStat
  split_ifs with h
  swap
  · exact absurd (by simpa using hlen) h
  rw [WithBot.coe_le_coe]
  have hp := pairwise_sortedDesc g
  revert h
  generalize sortedDesc g = l at hmem hlen hp
  intro h
  cases l with
  | nil => simp at hmem
  | cons x t =>
    simp only [Nat.sub_self, List.getElem_cons_zero]
    rcases List.mem_cons.1 hmem with h | h
    · rw [h]
    · exact (List.pairwise_cons.1 hp).1 _ h

end Penalty
