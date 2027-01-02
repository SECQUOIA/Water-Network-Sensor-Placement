import PenaltyLean.Setup

/-!
# Lemma 2 (one-flip changes)

`lem:flip` in the note.  Adding a sensor at `i ∉ S` changes `f` by
`c_i - ∑_{j ∈ N(i), j ∉ S} w_ij ∈ [c_i - W_i, c_i]`; removing the sensor at `i ∈ S`
changes it by `-c_i + ∑_{j ∈ N(i), j ∉ S} w_ij ∈ [-c_i, a_i]`.
-/

open Finset

set_option linter.unusedSectionVars false

namespace Penalty

variable {V : Type*} [Fintype V] [DecidableEq V]
variable (G : SimpleGraph V) [DecidableRel G.Adj] (c : V → ℝ) (w : Sym2 V → ℝ)

lemma mem_unmonitored {S : Finset V} {e : Sym2 V} :
    e ∈ unmonitored G S ↔ e ∈ G.edgeSet ∧ ∀ x ∈ e, x ∉ S := by
  simp [unmonitored, Finset.mem_sym2_iff]

/-- Adding `i` to `S` monitors exactly the unmonitored pipes at `i`. -/
lemma unmonitored_insert {S : Finset V} {i : V} :
    unmonitored G (insert i S) = (unmonitored G S).filter (fun e => i ∉ e) := by
  ext e
  simp only [Finset.mem_filter, mem_unmonitored, Finset.mem_insert, not_or]
  constructor
  · rintro ⟨he, h⟩
    exact ⟨⟨he, fun x hx => (h x hx).2⟩, fun hi => (h i hi).1 rfl⟩
  · rintro ⟨⟨he, h⟩, hi⟩
    exact ⟨he, fun x hx => ⟨fun hxi => hi (hxi ▸ hx), h x hx⟩⟩

/-- The unmonitored pipes at `i ∉ S` correspond to the neighbors of `i` outside `S`. -/
lemma sum_unmonitored_at {S : Finset V} {i : V} (hi : i ∉ S) :
    ∑ e ∈ (unmonitored G S).filter (fun e => i ∈ e), w e = emptyNbrWeight G w S i := by
  symm
  unfold emptyNbrWeight
  apply Finset.sum_nbij (fun j => s(i, j))
  · intro j hj
    simp only [Finset.mem_filter, SimpleGraph.mem_neighborFinset] at hj
    simp only [Finset.mem_filter, mem_unmonitored]
    refine ⟨⟨(SimpleGraph.mem_edgeSet G).2 hj.1, ?_⟩, Sym2.mem_mk_left _ _⟩
    intro x hx
    rcases Sym2.mem_iff.1 hx with rfl | rfl
    · exact hi
    · exact hj.2
  · intro j _ k _ hjk
    exact Sym2.congr_right.1 hjk
  · intro e he
    simp only [Finset.mem_coe, Finset.mem_filter, mem_unmonitored] at he
    obtain ⟨⟨he, hS⟩, hie⟩ := he
    obtain ⟨j, rfl⟩ := Sym2.mem_iff_exists.1 hie
    refine ⟨j, ?_, rfl⟩
    simp only [Finset.mem_coe, Finset.mem_filter, SimpleGraph.mem_neighborFinset]
    exact ⟨(SimpleGraph.mem_edgeSet G).1 he, hS j (Sym2.mem_mk_right _ _)⟩
  · intro j _
    rfl

/-- **Lemma 2, eq. (8).**  For `x_i = 0`,
`f(R_i^+(x)) - f(x) = c_i - ∑_{j ∈ N(i) : x_j = 0} w_ij`. -/
theorem lemma2_flip_add {S : Finset V} {i : V} (hi : i ∉ S) :
    f G c w (insert i S) - f G c w S = c i - emptyNbrWeight G w S i := by
  unfold f
  rw [Finset.sum_insert hi, unmonitored_insert, ← sum_unmonitored_at G w hi,
    ← Finset.sum_filter_add_sum_filter_not (unmonitored G S) (fun e => i ∉ e)]
  simp only [not_not]
  ring

lemma emptyNbrWeight_erase {S : Finset V} {i : V} :
    emptyNbrWeight G w (S.erase i) i = emptyNbrWeight G w S i := by
  unfold emptyNbrWeight
  congr 1
  ext j
  simp only [Finset.mem_filter, SimpleGraph.mem_neighborFinset, Finset.mem_erase, not_and,
    and_congr_right_iff]
  intro hij
  have : j ≠ i := (G.ne_of_adj hij).symm
  tauto

/-- **Lemma 2, eq. (9).**  For `x_i = 1`,
`f(R_i^-(x)) - f(x) = -c_i + ∑_{j ∈ N(i) : x_j = 0} w_ij`. -/
theorem lemma2_flip_remove {S : Finset V} {i : V} (hi : i ∈ S) :
    f G c w (S.erase i) - f G c w S = -c i + emptyNbrWeight G w S i := by
  have h := lemma2_flip_add G c w (S := S.erase i) (i := i) (Finset.notMem_erase i S)
  rw [Finset.insert_erase hi, emptyNbrWeight_erase] at h
  linarith

variable {G c w}

lemma emptyNbrWeight_nonneg (hw : ∀ e ∈ G.edgeSet, 0 ≤ w e) (S : Finset V) (i : V) :
    0 ≤ emptyNbrWeight G w S i := by
  unfold emptyNbrWeight
  refine Finset.sum_nonneg (fun j hj => hw _ ?_)
  simp only [Finset.mem_filter, SimpleGraph.mem_neighborFinset] at hj
  exact (SimpleGraph.mem_edgeSet G).2 hj.1

lemma emptyNbrWeight_le_W (hw : ∀ e ∈ G.edgeSet, 0 ≤ w e) (S : Finset V) (i : V) :
    emptyNbrWeight G w S i ≤ W G w i := by
  unfold emptyNbrWeight W
  refine Finset.sum_le_sum_of_subset_of_nonneg (Finset.filter_subset _ _) ?_
  intro j hj _
  exact hw _ ((SimpleGraph.mem_edgeSet G).2 ((SimpleGraph.mem_neighborFinset G i j).1 hj))

lemma W_nonneg (hw : ∀ e ∈ G.edgeSet, 0 ≤ w e) (i : V) : 0 ≤ W G w i := by
  unfold W
  refine Finset.sum_nonneg (fun j hj => hw _ ?_)
  exact (SimpleGraph.mem_edgeSet G).2 ((SimpleGraph.mem_neighborFinset G i j).1 hj)

lemma emptyNbrWeight_empty (i : V) : emptyNbrWeight G w ∅ i = W G w i := by
  simp [emptyNbrWeight, W]

lemma emptyNbrWeight_univ (i : V) : emptyNbrWeight G w Finset.univ i = 0 := by
  simp [emptyNbrWeight]

/-- **Lemma 2, interval in (flip-add).**  For `x_i = 0` and `w ≥ 0` on edges,
`f(R_i^+(x)) - f(x) ∈ [c_i - W_i, c_i]`. -/
theorem lemma2_flip_add_mem (hw : ∀ e ∈ G.edgeSet, 0 ≤ w e) {S : Finset V} {i : V}
    (hi : i ∉ S) :
    c i - W G w i ≤ f G c w (insert i S) - f G c w S ∧
      f G c w (insert i S) - f G c w S ≤ c i := by
  rw [lemma2_flip_add G c w hi]
  have h1 := emptyNbrWeight_nonneg hw S i
  have h2 := emptyNbrWeight_le_W hw S i
  constructor <;> linarith

/-- **Lemma 2, interval in (flip-remove).**  For `x_i = 1` and `w ≥ 0` on edges,
`f(R_i^-(x)) - f(x) ∈ [-c_i, a_i]`. -/
theorem lemma2_flip_remove_mem (hw : ∀ e ∈ G.edgeSet, 0 ≤ w e) {S : Finset V} {i : V}
    (hi : i ∈ S) :
    -c i ≤ f G c w (S.erase i) - f G c w S ∧ f G c w (S.erase i) - f G c w S ≤ a G c w i := by
  rw [lemma2_flip_remove G c w hi]
  have h1 := emptyNbrWeight_nonneg hw S i
  have h2 := emptyNbrWeight_le_W hw S i
  unfold a
  constructor <;> linarith

end Penalty
