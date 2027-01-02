import PenaltyLean.Setup

/-!
# The bounded binary slack encoding

Paragraph "Inequality budget" of the note (after eq. (5)): with `K = ⌊log₂ s⌋ + 1`,
`β_ℓ = 2^(ℓ-1)` for `ℓ < K` and `β_K = s - 2^(K-1) + 1` (and `K = 0` for `s = 0`),
the range of `B(y) = ∑ β_ℓ y_ℓ` over `y ∈ {0,1}^K` is exactly `{0, …, s}`.

Positions are 0-indexed in Lean: position `ℓ : Fin K` carries the note's `β_{ℓ+1}`.
-/

open Finset

namespace Penalty

/-- Coefficients of the bounded binary encoding with `K` bits for the budget `s`
(0-indexed): `2^ℓ` at positions `ℓ < K - 1`, and `s - 2^(K-1) + 1` at the last position. -/
def binaryBetaGen (K s : ℕ) (ℓ : Fin K) : ℕ :=
  if (ℓ : ℕ) + 1 < K then 2 ^ (ℓ : ℕ) else s - 2 ^ (K - 1) + 1

/-- `K = ⌊log₂ s⌋ + 1` for `s ≥ 1` (`Nat.log 2 s` is `⌊log₂ s⌋`), and `K = 0` for `s = 0`. -/
def binaryK (s : ℕ) : ℕ := if s = 0 then 0 else Nat.log 2 s + 1

/-- The note's coefficients `β_1, …, β_K` for the budget `s`. -/
def binaryBeta (s : ℕ) : Fin (binaryK s) → ℕ := binaryBetaGen (binaryK s) s

/-- `K = ⌊log₂ s⌋ + 1` is characterized by `2^(K-1) ≤ s < 2^K`. -/
theorem binaryK_spec {s : ℕ} (hs : s ≠ 0) :
    2 ^ (binaryK s - 1) ≤ s ∧ s < 2 ^ binaryK s := by
  simp only [binaryK, hs, ite_false, Nat.add_sub_cancel]
  exact ⟨Nat.pow_log_le_self 2 hs, Nat.lt_pow_succ_log_self (by norm_num) s⟩

/-- Every coefficient is a positive integer. -/
theorem binaryBeta_pos (s : ℕ) (ℓ : Fin (binaryK s)) : 0 < binaryBeta s ℓ := by
  unfold binaryBeta binaryBetaGen
  split_ifs
  · positivity
  · omega

/-- Binary digits: every `t < 2^L` is a sum of distinct powers `2^ℓ`, `ℓ < L`. -/
lemma binary_digits : ∀ (L t : ℕ), t < 2 ^ L → ∃ T : Finset (Fin L), ∑ ℓ ∈ T, 2 ^ (ℓ : ℕ) = t
  | 0, t, ht => ⟨∅, by simp at ht; simp [ht]⟩
  | L + 1, t, ht => by
    have hp : 2 ^ (L + 1) = 2 ^ L * 2 := pow_succ 2 L
    by_cases h : t < 2 ^ L
    · obtain ⟨T, hT⟩ := binary_digits L t h
      exact ⟨T.map Fin.castSuccEmb, by simp [Finset.sum_map, hT]⟩
    · obtain ⟨T, hT⟩ := binary_digits L (t - 2 ^ L) (by omega)
      refine ⟨insert (Fin.last L) (T.map Fin.castSuccEmb), ?_⟩
      rw [Finset.sum_insert (by simp [Fin.castSucc_ne_last]), Finset.sum_map]
      simp only [Fin.castSuccEmb_apply, Fin.val_castSucc, Fin.val_last, hT]
      omega

lemma sum_pow_two_fin (L : ℕ) : ∑ ℓ : Fin L, 2 ^ (ℓ : ℕ) + 1 = 2 ^ L := by
  induction L with
  | zero => simp
  | succ L ih =>
    rw [Fin.sum_univ_castSucc]
    simp only [Fin.val_castSucc, Fin.val_last, pow_succ]
    omega

lemma range_binaryBetaGen (L s : ℕ) (h1 : 2 ^ L ≤ s) (h2 : s < 2 ^ (L + 1)) :
    Set.range (fun Y : Finset (Fin (L + 1)) => ∑ ℓ ∈ Y, binaryBetaGen (L + 1) s ℓ) =
      Set.Iic s := by
  have hp : 2 ^ (L + 1) = 2 ^ L * 2 := pow_succ 2 L
  have hcast : ∀ ℓ : Fin L, binaryBetaGen (L + 1) s ℓ.castSucc = 2 ^ (ℓ : ℕ) := by
    intro ℓ
    simp [binaryBetaGen, ℓ.isLt]
  have hlast : binaryBetaGen (L + 1) s (Fin.last L) = s - 2 ^ L + 1 := by
    simp [binaryBetaGen]
  have htot : ∑ ℓ : Fin (L + 1), binaryBetaGen (L + 1) s ℓ = s := by
    rw [Fin.sum_univ_castSucc, hlast]
    simp only [hcast]
    have := sum_pow_two_fin L
    omega
  ext t
  simp only [Set.mem_range, Set.mem_Iic]
  constructor
  · rintro ⟨Y, rfl⟩
    exact le_trans (Finset.sum_le_sum_of_subset (f := fun ℓ => binaryBetaGen (L + 1) s ℓ)
      (Finset.subset_univ Y)) htot.le
  · intro ht
    by_cases h : t < 2 ^ L
    · obtain ⟨T, hT⟩ := binary_digits L t h
      refine ⟨T.map Fin.castSuccEmb, ?_⟩
      rw [Finset.sum_map]
      simp only [Fin.castSuccEmb_apply, hcast]
      exact hT
    · obtain ⟨T, hT⟩ := binary_digits L (t - (s - 2 ^ L + 1)) (by omega)
      refine ⟨insert (Fin.last L) (T.map Fin.castSuccEmb), ?_⟩
      rw [Finset.sum_insert (by simp [Fin.castSucc_ne_last]), Finset.sum_map, hlast]
      simp only [Fin.castSuccEmb_apply, hcast, hT]
      omega

/-- **Bounded binary slack encoding.**  For every `s ≥ 0`, the range of
`B(y) = ∑_ℓ β_ℓ y_ℓ` over `y ∈ {0,1}^K`, with `K = ⌊log₂ s⌋ + 1`, `β_ℓ = 2^(ℓ-1)` for `ℓ < K`,
`β_K = s - 2^(K-1) + 1` (and `K = 0` for `s = 0`), is exactly `{0, 1, …, s}`. -/
theorem slack_binary_range (s : ℕ) :
    Set.range (fun Y : Finset (Fin (binaryK s)) => ∑ ℓ ∈ Y, binaryBeta s ℓ) = Set.Iic s := by
  unfold binaryBeta
  by_cases hs : s = 0
  · subst hs
    have hK : binaryK 0 = 0 := by simp [binaryK]
    rw [hK]
    ext t
    simp only [Set.mem_range, Set.mem_Iic, nonpos_iff_eq_zero]
    constructor
    · rintro ⟨Y, rfl⟩
      simp [Finset.eq_empty_of_isEmpty Y]
    · rintro rfl
      exact ⟨∅, by simp⟩
  · have hK : binaryK s = Nat.log 2 s + 1 := by simp [binaryK, hs]
    rw [hK]
    exact range_binaryBetaGen _ s (Nat.pow_log_le_self 2 hs)
      (Nat.lt_pow_succ_log_self (by norm_num) s)

/-- The bounded binary encoding as a `Slack s`. -/
def binarySlack (s : ℕ) : Slack s where
  K := binaryK s
  β := binaryBeta s
  covers := fun t ht => by
    have : t ∈ Set.range (fun Y : Finset (Fin (binaryK s)) => ∑ ℓ ∈ Y, binaryBeta s ℓ) := by
      rw [slack_binary_range]; exact ht
    exact this

end Penalty
