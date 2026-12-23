import PenaltyLean.Inequality

/-!
# Propositions 7 and 11 (sharpness of the thresholds)

`prop:eq-sharp` and `prop:le-sharp` in the note, with the critical penalties
`ρ*_=(s) = inf {ρ > 0 : every minimizer of F_ρ is feasible}` and
`ρ*_≤(s) = inf {ρ > 0 : every minimizer of G_ρ has d = 0}` defined in `Setup.lean`.
-/

open Finset

set_option linter.unusedSectionVars false

namespace Penalty

/-! ### Infima squeezed between `(t, ∞)` and `[t, ∞)` -/

lemma sInf_eq_of_squeeze {A : Set ℝ} {t : ℝ} (h1 : ∀ ρ, t < ρ → ρ ∈ A)
    (h2 : ∀ ρ ∈ A, t ≤ ρ) : sInf A = t := by
  have hne : A.Nonempty := ⟨t + 1, h1 _ (by linarith)⟩
  have hbdd : BddBelow A := ⟨t, fun ρ hρ => h2 ρ hρ⟩
  apply le_antisymm
  · by_contra h
    have h' : t < sInf A := lt_of_not_ge h
    have hm := h1 ((t + sInf A) / 2) (by linarith)
    have := csInf_le hbdd hm
    linarith
  · exact le_csInf hne h2

lemma sInf_le_of_forall_gt {A : Set ℝ} {t : ℝ} (h1 : ∀ ρ, t < ρ → ρ ∈ A)
    (hbdd : BddBelow A) : sInf A ≤ t := by
  by_contra h
  have h' : t < sInf A := lt_of_not_ge h
  have hm := h1 ((t + sInf A) / 2) (by linarith)
  have := csInf_le hbdd hm
  linarith

lemma exists_minimizer {α : Type*} [Fintype α] [Nonempty α] (φ : α → ℝ) :
    ∃ x, IsMinimizer φ x := by
  obtain ⟨x, -, hx⟩ := Finset.exists_min_image Finset.univ φ Finset.univ_nonempty
  exact ⟨x, fun y => hx y (Finset.mem_univ y)⟩

section General

variable {V : Type*} [Fintype V] [DecidableEq V]
variable {G : SimpleGraph V} [DecidableRel G.Adj] {c : V → ℝ} {w : Sym2 V → ℝ}

/-! ### Proposition 7(a) -/

lemma F_zero_empty (ρ : ℝ) : F G c w ρ 0 ∅ = f G c w ∅ := by simp [F]

lemma F_zero_single (ρ : ℝ) (i : V) : F G c w ρ 0 {i} = f G c w ∅ - a G c w i + ρ := by
  have h := lemma2_flip_add G c w (S := ∅) (i := i) (Finset.notMem_empty i)
  rw [Finset.insert_empty, emptyNbrWeight_empty] at h
  simp only [F, Finset.card_singleton, Nat.cast_one, CharP.cast_eq_zero, sub_zero, one_pow,
    mul_one, a]
  linarith

lemma F_n_univ (ρ : ℝ) : F G c w ρ (Fintype.card V) Finset.univ = f G c w Finset.univ := by
  simp [F]

lemma F_n_erase (ρ : ℝ) (i : V) :
    F G c w ρ (Fintype.card V) (Finset.univ.erase i) = f G c w Finset.univ - c i + ρ := by
  have h := lemma2_flip_remove G c w (S := Finset.univ) (i := i) (Finset.mem_univ i)
  rw [emptyNbrWeight_univ] at h
  have hc : ((Finset.univ.erase i).card : ℝ) + 1 = Fintype.card V := by
    exact_mod_cast Finset.card_erase_add_one (Finset.mem_univ i)
  simp only [F]
  have : (((Finset.univ.erase i).card : ℝ) - Fintype.card V) ^ 2 = 1 := by
    rw [← hc]; ring
  rw [this]
  linarith

/-- For `s = 0` and `ρ < a_i`, some minimizer of `F_ρ` is infeasible. -/
lemma exists_infeasible_minimizer_zero {ρ : ℝ} {i : V} (hρ : ρ < a G c w i) :
    ∃ S, IsMinimizer (F G c w ρ 0) S ∧ S.card ≠ 0 := by
  obtain ⟨S, hS⟩ := exists_minimizer (F G c w ρ 0)
  refine ⟨S, hS, fun h0 => ?_⟩
  rw [Finset.card_eq_zero] at h0
  subst h0
  have := hS {i}
  rw [F_zero_empty, F_zero_single] at this
  linarith

/-- For `s = n` and `ρ < c_i`, some minimizer of `F_ρ` is infeasible. -/
lemma exists_infeasible_minimizer_n {ρ : ℝ} {i : V} (hρ : ρ < c i) :
    ∃ S, IsMinimizer (F G c w ρ (Fintype.card V)) S ∧ S.card ≠ Fintype.card V := by
  have : Nonempty V := ⟨i⟩
  obtain ⟨S, hS⟩ := exists_minimizer (F G c w ρ (Fintype.card V))
  refine ⟨S, hS, fun hn => ?_⟩
  rw [Finset.card_eq_iff_eq_univ] at hn
  subst hn
  have := hS (Finset.univ.erase i)
  rw [F_n_univ, F_n_erase] at this
  linarith

lemma rhoStarEq_bddBelow (s : ℕ) :
    BddBelow {ρ : ℝ | 0 < ρ ∧ ∀ S, IsMinimizer (F G c w ρ s) S → S.card = s} :=
  ⟨0, fun _ h => h.1.le⟩

/-- **Proposition 7(a), `s = 0`.**  `ρ*_=(0) = max {0, max_i a_i}`. -/
theorem prop7a_rhoStarEq_zero [Nonempty V] (hw : ∀ e ∈ G.edgeSet, 0 ≤ w e) :
    rhoStarEq G c w 0 = max 0 (Finset.univ.sup' Finset.univ_nonempty (a G c w)) := by
  apply sInf_eq_of_squeeze
  · intro ρ hρ
    have h0 : 0 < ρ := lt_of_le_of_lt (le_max_left _ _) hρ
    have hA : (Finset.univ.filter (fun i => ρ ≤ a G c w i)).card ≤ 0 := by
      rw [Nat.le_zero, Finset.card_eq_zero, Finset.filter_eq_empty_iff]
      intro i _
      have := Finset.le_sup' (a G c w) (Finset.mem_univ i)
      have := lt_of_le_of_lt (le_max_right _ _) hρ
      linarith
    exact ⟨h0, (corollary6_counting hw (Nat.zero_le _) h0 hA
      (by simpa using Finset.card_le_univ _)).minimizer_feasible⟩
  · rintro ρ ⟨h0, hfeas⟩
    refine max_le h0.le (Finset.sup'_le _ _ (fun i _ => ?_))
    by_contra h
    obtain ⟨S, hS, hcard⟩ := exists_infeasible_minimizer_zero (G := G) (c := c) (w := w)
      (lt_of_not_ge h)
    exact hcard (hfeas S hS)

/-- **Proposition 7(a), `s = n`.**  `ρ*_=(n) = max {0, max_i c_i}`. -/
theorem prop7a_rhoStarEq_n [Nonempty V] (hw : ∀ e ∈ G.edgeSet, 0 ≤ w e) :
    rhoStarEq G c w (Fintype.card V) = max 0 (Finset.univ.sup' Finset.univ_nonempty c) := by
  apply sInf_eq_of_squeeze
  · intro ρ hρ
    have h0 : 0 < ρ := lt_of_le_of_lt (le_max_left _ _) hρ
    have hC : (Finset.univ.filter (fun i => ρ ≤ c i)).card ≤ Fintype.card V - Fintype.card V := by
      rw [Nat.sub_self, Nat.le_zero, Finset.card_eq_zero, Finset.filter_eq_empty_iff]
      intro i _
      have := Finset.le_sup' c (Finset.mem_univ i)
      have := lt_of_le_of_lt (le_max_right _ _) hρ
      linarith
    exact ⟨h0, (corollary6_counting hw le_rfl h0 (Finset.card_le_univ _) hC).minimizer_feasible⟩
  · rintro ρ ⟨h0, hfeas⟩
    refine max_le h0.le (Finset.sup'_le _ _ (fun i _ => ?_))
    by_contra h
    obtain ⟨S, hS, hcard⟩ := exists_infeasible_minimizer_n (G := G) (w := w) (lt_of_not_ge h)
    exact hcard (hfeas S hS)

/-- **Proposition 7(a), upper bound** (from Theorem 4).  `ρ*_=(s) ≤ ρ̄_=` for `s ≤ n`. -/
theorem prop7a_rhoStarEq_le [Nonempty V] (hw : ∀ e ∈ G.edgeSet, 0 ≤ w e) {s : ℕ}
    (hs : s ≤ Fintype.card V) : rhoStarEq G c w s ≤ rhoBarEq G c w := by
  have h0 := (theorem4_rhoBarEq_ge (c := c) hw).2
  refine sInf_le_of_forall_gt (fun ρ hρ => ⟨by linarith, ?_⟩) (rhoStarEq_bddBelow s)
  exact (theorem4_strict_exact_eq hw hs hρ).minimizer_feasible

lemma rhoBarEq_eq_max [Nonempty V] (hw : ∀ e ∈ G.edgeSet, 0 ≤ w e) :
    rhoBarEq G c w = max (max 0 (Finset.univ.sup' Finset.univ_nonempty (a G c w)))
      (max 0 (Finset.univ.sup' Finset.univ_nonempty c)) := by
  have h0 := (theorem4_rhoBarEq_ge (c := c) hw).2
  apply le_antisymm
  · refine Finset.sup'_le _ _ (fun i _ => max_le ?_ ?_)
    · exact le_trans (Finset.le_sup' c (Finset.mem_univ i))
        (le_trans (le_max_right _ _) (le_max_right _ _))
    · exact le_trans (Finset.le_sup' (a G c w) (Finset.mem_univ i))
        (le_trans (le_max_right _ _) (le_max_left _ _))
  · exact max_le (max_le h0 sup'_a_le_rhoBarEq) (max_le h0 sup'_c_le_rhoBarEq)

/-- **Proposition 7(a), every instance attains `ρ̄_=`.**
`ρ̄_= = max_{0 ≤ s ≤ n} ρ*_=(s)`. -/
theorem prop7a_rhoBarEq_eq_max [Nonempty V] (hw : ∀ e ∈ G.edgeSet, 0 ≤ w e) :
    IsGreatest {r | ∃ s ≤ Fintype.card V, rhoStarEq G c w s = r} (rhoBarEq G c w) := by
  refine ⟨?_, ?_⟩
  · rw [rhoBarEq_eq_max hw, ← prop7a_rhoStarEq_zero hw, ← prop7a_rhoStarEq_n hw]
    rcases max_choice (rhoStarEq G c w 0) (rhoStarEq G c w (Fintype.card V)) with h | h
    · exact ⟨0, Nat.zero_le _, h.symm⟩
    · exact ⟨Fintype.card V, le_rfl, h.symm⟩
  · rintro _ ⟨s, hs, rfl⟩
    exact prop7a_rhoStarEq_le hw hs

/-- **Proposition 7(a), consequence.**  No budget-independent penalty below `ρ̄_=` is exact
for every budget: for every `ρ < ρ̄_=` some budget `s ≤ n` has an infeasible minimizer. -/
theorem prop7a_no_uniform_below [Nonempty V] {ρ : ℝ} (hρ : ρ < rhoBarEq G c w) :
    ∃ s ≤ Fintype.card V, ∃ S, IsMinimizer (F G c w ρ s) S ∧ S.card ≠ s := by
  obtain ⟨i, -, hi⟩ := Finset.exists_mem_eq_sup' Finset.univ_nonempty
    (fun i => max (c i) (a G c w i))
  have : ρ < max (c i) (a G c w i) := by rw [← hi]; exact hρ
  rcases lt_max_iff.1 this with h | h
  · exact ⟨_, le_rfl, exists_infeasible_minimizer_n h⟩
  · exact ⟨0, Nat.zero_le _, exists_infeasible_minimizer_zero h⟩

/-- **Proposition 7(a), Corollary 6 is attained at `s ∈ {0, n}`.**
`ρ̄_=(0) = ρ*_=(0)` and `ρ̄_=(n) = ρ*_=(n)`. -/
theorem prop7a_cor6_attained [Nonempty V] (hw : ∀ e ∈ G.edgeSet, 0 ≤ w e) :
    rhoBarEqS G c w 0 = (rhoStarEq G c w 0 : WithBot ℝ) ∧
      rhoBarEqS G c w (Fintype.card V) = (rhoStarEq G c w (Fintype.card V) : WithBot ℝ) := by
  rw [prop7a_rhoStarEq_zero hw, prop7a_rhoStarEq_n hw]
  unfold rhoBarEqS
  simp only [Nat.sub_zero, Nat.sub_self, zero_add]
  constructor
  · rw [orderStat_eq_bot c (by omega), orderStat_one, max_bot_right,
      ← WithBot.coe_zero, WithBot.coe_max]
  · rw [orderStat_eq_bot (a G c w) (by omega), orderStat_one,
      max_bot_right, ← WithBot.coe_zero, WithBot.coe_max]

/-! ### Proposition 11(a) -/

lemma Gle_zero_single {enc : Slack 0} (ρ : ℝ) (i : V) :
    Gle G c w enc ρ {i} ∅ = f G c w ∅ - a G c w i + ρ := by
  have h := lemma2_flip_add G c w (S := ∅) (i := i) (Finset.notMem_empty i)
  rw [Finset.insert_empty, emptyNbrWeight_empty] at h
  simp only [Gle, Slack.B, Finset.sum_empty, Finset.card_singleton, Nat.cast_one,
    CharP.cast_eq_zero, add_zero, sub_zero, one_pow, mul_one, a]
  linarith

/-- For `s = 0` and `ρ < a_i`, some minimizer of `G_ρ` has `d ≠ 0` (any slack encoding). -/
lemma exists_bad_minimizer_le_zero (enc : Slack 0) {ρ : ℝ} {i : V} (hρ : ρ < a G c w i) :
    ∃ S Y, IsMinimizerLe G c w enc ρ S Y ∧ residual enc S Y ≠ 0 := by
  obtain ⟨⟨S, Y⟩, hSY⟩ := exists_minimizer
    (fun p : Finset V × Finset (Fin enc.K) => Gle G c w enc ρ p.1 p.2)
  refine ⟨S, Y, fun T Z => hSY (T, Z), fun hd => ?_⟩
  have hS : S = ∅ := by
    unfold residual at hd
    have : S.card = 0 := by omega
    exact Finset.card_eq_zero.1 this
  subst hS
  have h1 := hSY ({i}, ∅)
  simp only at h1
  rw [Gle_of_residual_eq_zero hd, Gle_zero_single] at h1
  linarith

/-- **Proposition 11(a), `s = 0`.**  `ρ*_≤(0) = ρ̄_≤`, for every slack encoding of the budget
`0` (in particular for the empty encoding `K = 0` used in the note). -/
theorem prop11a_rhoStarLe_zero [Nonempty V] (hw : ∀ e ∈ G.edgeSet, 0 ≤ w e)
    (enc : Slack 0) : rhoStarLe G c w enc = rhoBarLe G c w := by
  apply sInf_eq_of_squeeze
  · intro ρ hρ
    exact ⟨lt_of_le_of_lt rhoBarLe_nonneg hρ, (theorem8_strict_exact_le hw enc hρ).residual_zero⟩
  · rintro ρ ⟨h0, hres⟩
    refine max_le h0.le (Finset.sup'_le _ _ (fun i _ => ?_))
    by_contra h
    obtain ⟨S, Y, hmin, hd⟩ := exists_bad_minimizer_le_zero enc (lt_of_not_ge h)
    exact hd (hres S Y hmin)

/-- **Proposition 11(a), upper bound** (from Theorem 8).  `ρ*_≤(s) ≤ ρ̄_≤` for every `s`
and every slack encoding. -/
theorem prop11a_rhoStarLe_le [Nonempty V] (hw : ∀ e ∈ G.edgeSet, 0 ≤ w e) {s : ℕ}
    (enc : Slack s) : rhoStarLe G c w enc ≤ rhoBarLe G c w := by
  refine sInf_le_of_forall_gt (fun ρ hρ => ⟨lt_of_le_of_lt rhoBarLe_nonneg hρ, ?_⟩)
    ⟨0, fun _ h => h.1.le⟩
  exact (theorem8_strict_exact_le hw enc hρ).residual_zero

/-- **Proposition 11(a).**  `ρ̄_≤ = max_{s ≥ 0} ρ*_≤(s)`, for any choice of a slack encoding
`enc s` for each budget `s`. -/
theorem prop11a_rhoBarLe_eq_max [Nonempty V] (hw : ∀ e ∈ G.edgeSet, 0 ≤ w e)
    (enc : ∀ s, Slack s) :
    IsGreatest (Set.range (fun s => rhoStarLe G c w (enc s))) (rhoBarLe G c w) :=
  ⟨⟨0, prop11a_rhoStarLe_zero hw (enc 0)⟩, by
    rintro _ ⟨s, rfl⟩
    exact prop11a_rhoStarLe_le hw (enc s)⟩

end General

/-! ### The `s + 1` disjoint pipes (Propositions 7(b) and 11(b)) -/

section Pipes

/-- `m` disjoint pipes: vertices `(p, b)` with `p : Fin m` and `b : Bool`, and one edge
joining the two ends of every pipe. -/
def pipes (m : ℕ) : SimpleGraph (Fin m × Bool) where
  Adj x y := x.1 = y.1 ∧ x.2 ≠ y.2
  symm := ⟨fun _ _ h => ⟨h.1.symm, h.2.symm⟩⟩
  loopless := ⟨fun _ h => h.2 rfl⟩

instance (m : ℕ) : DecidableRel (pipes m).Adj := fun x y =>
  inferInstanceAs (Decidable (x.1 = y.1 ∧ x.2 ≠ y.2))

variable {m : ℕ}

lemma pipes_adj {x y : Fin m × Bool} : (pipes m).Adj x y ↔ x.1 = y.1 ∧ x.2 ≠ y.2 := Iff.rfl

lemma pipes_neighborFinset (x : Fin m × Bool) :
    (pipes m).neighborFinset x = {(x.1, !x.2)} := by
  ext y
  obtain ⟨p, b⟩ := x
  obtain ⟨q, b'⟩ := y
  simp only [SimpleGraph.mem_neighborFinset, pipes_adj, Finset.mem_singleton, Prod.mk.injEq]
  cases b <;> cases b' <;> simp [eq_comm]

/-- The point `x•` with one sensor on every pipe (at the end `true`). -/
def xbull (m : ℕ) : Finset (Fin m × Bool) := Finset.univ.image (fun p => (p, true))

lemma mem_xbull {x : Fin m × Bool} : x ∈ xbull m ↔ x.2 = true := by
  obtain ⟨p, b⟩ := x
  simp only [xbull, Finset.mem_image, Finset.mem_univ, true_and, Prod.mk.injEq]
  constructor
  · rintro ⟨q, -, h⟩; exact h.symm
  · rintro rfl; exact ⟨p, rfl, rfl⟩

lemma card_xbull (m : ℕ) : (xbull m).card = m := by
  rw [xbull, Finset.card_image_of_injective _ (fun p q h => by simpa using h)]
  simp

/-- A point with sensors on the first `m` of `m + 1` pipes. -/
def firstPipes (m : ℕ) : Finset (Fin (m + 1) × Bool) :=
  Finset.univ.image (fun p : Fin m => (Fin.castSucc p, true))

lemma card_firstPipes (m : ℕ) : (firstPipes m).card = m := by
  rw [firstPipes, Finset.card_image_of_injective _ (fun p q h => by simpa using h)]
  simp

lemma mem_firstPipes {x : Fin (m + 1) × Bool} :
    x ∈ firstPipes m ↔ x.1 ≠ Fin.last m ∧ x.2 = true := by
  obtain ⟨p, b⟩ := x
  simp only [firstPipes, Finset.mem_image, Finset.mem_univ, true_and, Prod.mk.injEq]
  rw [← Fin.exists_castSucc_eq]
  constructor
  · rintro ⟨j, rfl, rfl⟩; exact ⟨⟨j, rfl⟩, rfl⟩
  · rintro ⟨⟨j, rfl⟩, rfl⟩; exact ⟨j, rfl, rfl⟩

variable (wt : ℝ)

/-- The objective of Proposition 7(b): zero costs and weight `wt` on every pipe. -/
lemma f_pipes (S : Finset (Fin m × Bool)) :
    f (pipes m) (fun _ => 0) (fun _ => wt) S = ∑ _e ∈ unmonitored (pipes m) S, wt := by
  simp [f]

lemma pipe_edge_unmonitored {S : Finset (Fin m × Bool)} {p : Fin m} (h0 : (p, false) ∉ S)
    (h1 : (p, true) ∉ S) : s((p, false), (p, true)) ∈ unmonitored (pipes m) S := by
  rw [mem_unmonitored]
  refine ⟨by simp [pipes_adj], fun z hz => ?_⟩
  rcases Sym2.mem_iff.1 hz with rfl | rfl <;> assumption

lemma f_xbull : f (pipes m) (fun _ => 0) (fun _ => wt) (xbull m) = 0 := by
  rw [f_pipes]
  have : unmonitored (pipes m) (xbull m) = ∅ := by
    ext e
    simp only [mem_unmonitored, Finset.notMem_empty, iff_false, not_and, not_forall, not_not]
    revert e
    refine Sym2.ind (fun x y he => ?_)
    rw [SimpleGraph.mem_edgeSet, pipes_adj] at he
    by_cases hx : x.2 = true
    · exact ⟨x, Sym2.mem_mk_left _ _, mem_xbull.2 hx⟩
    · refine ⟨y, Sym2.mem_mk_right _ _, mem_xbull.2 ?_⟩
      cases hx' : x.2 <;> cases hy : y.2 <;> simp_all
  rw [this, Finset.sum_empty]

lemma f_univ_pipes : f (pipes m) (fun _ => 0) (fun _ => wt) Finset.univ = 0 := by
  rw [f_pipes]
  have : unmonitored (pipes m) Finset.univ = ∅ := by
    ext e
    simp only [mem_unmonitored, Finset.mem_univ, not_true_eq_false, imp_false,
      Finset.notMem_empty, iff_false, not_and]
    revert e
    exact Sym2.ind (fun x y _ h => h x (Sym2.mem_mk_left _ _))
  rw [this, Finset.sum_empty]

/-- With fewer sensors than pipes some pipe is unmonitored, so `f ≥ wt`. -/
lemma wt_le_f_pipes (hwt : 0 ≤ wt) {S : Finset (Fin m × Bool)} (hS : S.card < m) :
    wt ≤ f (pipes m) (fun _ => 0) (fun _ => wt) S := by
  have : (S.image Prod.fst).card < (Finset.univ : Finset (Fin m)).card := by
    calc (S.image Prod.fst).card ≤ S.card := Finset.card_image_le
      _ < m := hS
      _ = (Finset.univ : Finset (Fin m)).card := by simp
  obtain ⟨p, -, hp⟩ := Finset.exists_mem_notMem_of_card_lt_card this
  have h0 : (p, false) ∉ S := fun h => hp (Finset.mem_image.2 ⟨_, h, rfl⟩)
  have h1 : (p, true) ∉ S := fun h => hp (Finset.mem_image.2 ⟨_, h, rfl⟩)
  rw [f_pipes]
  exact Finset.single_le_sum (f := fun _ => wt) (fun _ _ => hwt) (pipe_edge_unmonitored h0 h1)

lemma f_firstPipes_le (hwt : 0 ≤ wt) :
    f (pipes (m + 1)) (fun _ => 0) (fun _ => wt) (firstPipes m) ≤ wt := by
  rw [f_pipes]
  have hsub : unmonitored (pipes (m + 1)) (firstPipes m) ⊆
      {s((Fin.last m, false), (Fin.last m, true))} := by
    intro e he
    rw [Finset.mem_singleton]
    rw [mem_unmonitored] at he
    obtain ⟨he, hS⟩ := he
    revert he hS
    refine Sym2.ind (fun x y he hS => ?_) e
    rw [SimpleGraph.mem_edgeSet, pipes_adj] at he
    obtain ⟨p, b⟩ := x
    obtain ⟨q, b'⟩ := y
    simp only at he
    obtain ⟨rfl, hb⟩ := he
    have hlast : p = Fin.last m := by
      by_contra hp
      cases b
      · exact hS (p, b') (Sym2.mem_mk_right _ _)
          (mem_firstPipes.2 ⟨hp, by cases b' <;> simp_all⟩)
      · exact hS (p, true) (Sym2.mem_mk_left _ _) (mem_firstPipes.2 ⟨hp, rfl⟩)
    subst hlast
    cases b <;> cases b' <;> simp_all [Sym2.eq_swap]
  calc ∑ _e ∈ unmonitored (pipes (m + 1)) (firstPipes m), wt
      ≤ ∑ e ∈ ({s((Fin.last m, false), (Fin.last m, true))} : Finset _), wt :=
        Finset.sum_le_sum_of_subset_of_nonneg hsub (fun _ _ _ => hwt)
    _ = wt := by simp

lemma W_pipes (x : Fin m × Bool) : W (pipes m) (fun _ => wt) x = wt := by
  simp [W, pipes_neighborFinset]

variable (s : ℕ)

lemma pipes_nonneg (hwt : 0 ≤ wt) : ∀ e ∈ (pipes (s + 1)).edgeSet, 0 ≤ (fun _ => wt) e :=
  fun _ _ => hwt

lemma rhoBarEq_pipes :
    rhoBarEq (pipes (s + 1)) (fun _ => 0) (fun _ => wt) = max 0 wt := by
  unfold rhoBarEq a
  simp only [W_pipes, sub_zero]
  exact Finset.sup'_const _ _

lemma card_pipes : Fintype.card (Fin (s + 1) × Bool) = 2 * s + 2 := by
  simp [Fintype.card_prod]; ring

lemma mEq_pipes (hwt : 0 ≤ wt) : mEq (pipes (s + 1)) (fun _ => 0) (fun _ => wt) s = wt := by
  apply le_antisymm
  · exact le_trans (mEq_le (card_firstPipes s)) (f_firstPipes_le wt hwt)
  · obtain ⟨T, hT, hfT⟩ := exists_eq_mEq (G := pipes (s + 1)) (c := fun _ => 0)
      (w := fun _ => wt) (s := s) (by rw [card_pipes]; omega)
    rw [← hfT]
    exact wt_le_f_pipes wt hwt (by omega)

lemma MLe_pipes (hwt : 0 ≤ wt) : MLe (pipes (s + 1)) (fun _ => 0) (fun _ => wt) s = wt := by
  apply le_antisymm
  · exact le_trans (MLe_le (card_firstPipes s).le) (f_firstPipes_le wt hwt)
  · obtain ⟨T, hT, hfT⟩ := exists_eq_MLe (G := pipes (s + 1)) (c := fun _ => 0)
      (w := fun _ => wt) s
    rw [← hfT]
    exact wt_le_f_pipes wt hwt (by omega)

lemma F_xbull (ρ : ℝ) :
    F (pipes (s + 1)) (fun _ => 0) (fun _ => wt) ρ s (xbull (s + 1)) = ρ := by
  unfold F
  rw [f_xbull, card_xbull]
  push_cast
  ring

lemma Gle_xbull (enc : Slack s) (ρ : ℝ) :
    Gle (pipes (s + 1)) (fun _ => 0) (fun _ => wt) enc ρ (xbull (s + 1)) ∅ = ρ := by
  unfold Gle
  rw [f_xbull, card_xbull]
  simp [Slack.B]

lemma rhoBarLe_pipes :
    rhoBarLe (pipes (s + 1)) (fun _ => 0) (fun _ => wt) = max 0 wt := by
  unfold rhoBarLe a
  simp only [W_pipes, sub_zero]
  rw [Finset.sup'_const]

/-- **Proposition 7(b) (pipe term, every budget).**  For `s ≥ 0` and `w > 0`, let `G`
consist of `s + 1` disjoint pipes of weight `w` with `c ≡ 0`.  Then `n = 2s + 2`,
`ρ̄_= = w`, `m_s = w`, and for every `ρ < w` every minimizer of `F_ρ` is infeasible. -/
theorem prop7b_pipes (s : ℕ) {wt : ℝ} (hwt : 0 < wt) :
    Fintype.card (Fin (s + 1) × Bool) = 2 * s + 2 ∧
      rhoBarEq (pipes (s + 1)) (fun _ => 0) (fun _ => wt) = wt ∧
      mEq (pipes (s + 1)) (fun _ => 0) (fun _ => wt) s = wt ∧
      ∀ ρ < wt, ∀ S, IsMinimizer (F (pipes (s + 1)) (fun _ => 0) (fun _ => wt) ρ s) S →
        S.card ≠ s := by
  refine ⟨card_pipes s, by rw [rhoBarEq_pipes, max_eq_right hwt.le], mEq_pipes wt s hwt.le, ?_⟩
  intro ρ hρ S hS hcard
  have h1 := hS (xbull (s + 1))
  rw [F_of_card_eq hcard, F_xbull] at h1
  have h3 := wt_le_f_pipes wt hwt.le (S := S) (by omega)
  linarith

/-- **Proposition 7(b), the boundary `ρ = w`: infeasible optimal ties occur.**  `x•` (one
sensor on every pipe, `s + 1` sensors) minimizes `F_w`, and so does a feasible point.
This is also the instance showing that the ties of Theorem 5 do occur. -/
theorem prop7b_tie (s : ℕ) {wt : ℝ} (hwt : 0 < wt) :
    (∃ S, IsMinimizer (F (pipes (s + 1)) (fun _ => 0) (fun _ => wt) wt s) S ∧ S.card ≠ s) ∧
      (∃ S, IsMinimizer (F (pipes (s + 1)) (fun _ => 0) (fun _ => wt) wt s) S ∧ S.card = s) := by
  have hρ : rhoBarEq (pipes (s + 1)) (fun _ => 0) (fun _ => wt) = wt := by
    rw [rhoBarEq_pipes, max_eq_right hwt.le]
  have h5 := (theorem5_boundary_eq (G := pipes (s + 1)) (c := fun _ => 0) (w := fun _ => wt)
    (pipes_nonneg wt s hwt.le) (s := s) (by rw [card_pipes]; omega)).2.2
  rw [hρ, mEq_pipes wt s hwt.le] at h5
  have hlow : ∀ T, wt ≤ F (pipes (s + 1)) (fun _ => 0) (fun _ => wt) wt s T :=
    fun T => h5.2 ⟨T, rfl⟩
  refine ⟨⟨xbull (s + 1), fun T => ?_, by rw [card_xbull]; omega⟩,
    ⟨firstPipes s, fun T => ?_, card_firstPipes s⟩⟩
  · rw [F_xbull]; exact hlow T
  · rw [F_of_card_eq (card_firstPipes s)]
    exact le_trans (f_firstPipes_le wt hwt.le) (hlow T)

/-- **Proposition 11(b).**  For the `s + 1` disjoint pipes of Proposition 7(b) and any slack
encoding, `ρ̄_≤ = w`, `M_s = w`, and for every `ρ < w` every minimizer of `G_ρ` places more
than `s` sensors.  (For `ρ < 0` the note's argument does not apply; the claim still holds,
by comparison with the point that sets every bit to `1`.) -/
theorem prop11b_pipes (s : ℕ) {wt : ℝ} (hwt : 0 < wt) (enc : Slack s) :
    rhoBarLe (pipes (s + 1)) (fun _ => 0) (fun _ => wt) = wt ∧
      MLe (pipes (s + 1)) (fun _ => 0) (fun _ => wt) s = wt ∧
      ∀ ρ < wt, ∀ S Y, IsMinimizerLe (pipes (s + 1)) (fun _ => 0) (fun _ => wt) enc ρ S Y →
        s < S.card := by
  refine ⟨by rw [rhoBarLe_pipes, max_eq_right hwt.le], MLe_pipes wt s hwt.le, ?_⟩
  intro ρ hρ S Y hmin
  by_contra hS
  push Not at hS
  have hf := wt_le_f_pipes wt hwt.le (S := S) (by omega)
  rcases le_or_gt 0 ρ with h0 | h0
  · have h1 := hmin (xbull (s + 1)) ∅
    rw [Gle_xbull] at h1
    have h2 := f_le_Gle (G := pipes (s + 1)) (c := fun _ => 0) (w := fun _ => wt) enc h0 S Y
    linarith
  · -- compare with all sensors and all slack bits set
    have h1 := hmin Finset.univ Finset.univ
    have hBY : enc.B Y ≤ enc.B Finset.univ :=
      Finset.sum_le_sum_of_subset (f := enc.β) (Finset.subset_univ Y)
    unfold Gle at h1
    rw [f_univ_pipes, Finset.card_univ, card_pipes] at h1
    set D : ℝ := ((2 * s + 2 : ℕ) : ℝ) + (enc.B Finset.univ : ℝ) - s
    set d : ℝ := (S.card : ℝ) + (enc.B Y : ℝ) - s
    have hS' : (S.card : ℝ) ≤ s := by exact_mod_cast hS
    have hBY' : (enc.B Y : ℝ) ≤ enc.B Finset.univ := by exact_mod_cast hBY
    have hc0 : (0 : ℝ) ≤ S.card := Nat.cast_nonneg _
    have hB0 : (0 : ℝ) ≤ enc.B Y := Nat.cast_nonneg _
    have hD : D = (s : ℝ) + 2 + enc.B Finset.univ := by simp only [D]; push_cast; ring
    have hpos1 : 0 < D - d := by simp only [d]; rw [hD]; linarith
    have hpos2 : 0 < D + d := by simp only [d]; rw [hD]; linarith
    have hsq : d ^ 2 < D ^ 2 := by nlinarith [mul_pos hpos1 hpos2]
    have : ρ * D ^ 2 < ρ * d ^ 2 := by nlinarith
    linarith

/-- **Theorem 9's remark: infeasible optimal ties occur at `ρ = ρ̄_≤`.**  For the pipes,
`(x•, 0)` has residual `1` and minimizes `G_w`. -/
theorem prop11b_tie (s : ℕ) {wt : ℝ} (hwt : 0 < wt) (enc : Slack s) :
    ∃ S Y, IsMinimizerLe (pipes (s + 1)) (fun _ => 0) (fun _ => wt) enc wt S Y ∧
      residual enc S Y ≠ 0 := by
  have hρ : rhoBarLe (pipes (s + 1)) (fun _ => 0) (fun _ => wt) = wt := by
    rw [rhoBarLe_pipes, max_eq_right hwt.le]
  have h9 := theorem9_boundary_le (G := pipes (s + 1)) (c := fun _ => 0) (w := fun _ => wt)
    (pipes_nonneg wt s hwt.le) enc
  rw [hρ, MLe_pipes wt s hwt.le] at h9
  refine ⟨xbull (s + 1), ∅, fun T Z => ?_, ?_⟩
  · rw [Gle_xbull]; exact h9.2 ⟨(T, Z), rfl⟩
  · simp [residual, card_xbull, Slack.B]

end Pipes

/-! ### Proposition 7(c): isolated vertices -/

section Isolated

lemma orderStat_const {V : Type*} [Fintype V] [DecidableEq V] (k : ℝ) {j : ℕ} (hj1 : 1 ≤ j)
    (hj : j ≤ Fintype.card V) : orderStat (fun _ : V => k) j = (k : WithBot ℝ) := by
  unfold orderStat
  split_ifs with h
  · rw [WithBot.coe_inj]
    obtain ⟨i, hi⟩ := mem_sortedDesc.1 (List.getElem_mem h)
    exact hi.symm
  · rw [length_sortedDesc] at h
    omega

variable (s : ℕ) {cc : ℝ} (w : Sym2 (Fin (s + 1)) → ℝ)

lemma W_bot (i : Fin (s + 1)) : W (⊥ : SimpleGraph (Fin (s + 1))) w i = 0 := by
  simp [W]

lemma a_bot : a (⊥ : SimpleGraph (Fin (s + 1))) (fun _ => cc) w = fun _ => -cc := by
  funext i
  simp [a, W_bot]

lemma f_bot (S : Finset (Fin (s + 1))) :
    f (⊥ : SimpleGraph (Fin (s + 1))) (fun _ => cc) w S = S.card * cc := by
  have : unmonitored (⊥ : SimpleGraph (Fin (s + 1))) S = ∅ := by
    ext e
    simp [mem_unmonitored]
  simp [f, this]

/-- **Proposition 7(c) (cost term, every budget).**  For `s ≥ 1` and `c > 0`, let `G` consist
of `n = s + 1` isolated vertices of cost `c`.  Then `ρ̄_=(s) = ρ̄_= = c`, and for every
`ρ < c` every minimizer of `F_ρ` is infeasible. -/
theorem prop7c_isolated (hs : 1 ≤ s) (hcc : 0 < cc) :
    rhoBarEqS (⊥ : SimpleGraph (Fin (s + 1))) (fun _ => cc) w s = (cc : WithBot ℝ) ∧
      rhoBarEq (⊥ : SimpleGraph (Fin (s + 1))) (fun _ => cc) w = cc ∧
      ∀ ρ < cc, ∀ S, IsMinimizer (F (⊥ : SimpleGraph (Fin (s + 1))) (fun _ => cc) w ρ s) S →
        S.card ≠ s := by
  refine ⟨?_, ?_, ?_⟩
  · unfold rhoBarEqS
    rw [a_bot, orderStat_const _ (by omega) (by simp), orderStat_const _ (by omega)
      (by simp; omega), ← WithBot.coe_zero, ← WithBot.coe_max, ← WithBot.coe_max,
      WithBot.coe_inj]
    rw [max_eq_left (by linarith : -cc ≤ 0), max_eq_right hcc.le]
  · unfold rhoBarEq
    rw [a_bot]
    simp only [max_eq_left (by linarith : -cc ≤ cc)]
    exact Finset.sup'_const _ _
  · intro ρ hρ S hS hcard
    obtain ⟨i, hi⟩ := Finset.card_pos.1 (by omega : 0 < S.card)
    have h1 := hS (S.erase i)
    have hc : ((S.erase i).card : ℝ) + 1 = S.card := by
      exact_mod_cast Finset.card_erase_add_one hi
    rw [F_of_card_eq hcard] at h1
    unfold F at h1
    rw [f_bot, f_bot] at h1
    have hcs : (S.card : ℝ) = s := by exact_mod_cast hcard
    have : (((S.erase i).card : ℝ) - s) ^ 2 = 1 := by rw [← hcs, ← hc]; ring
    rw [this] at h1
    have : ((S.erase i).card : ℝ) * cc = (S.card : ℝ) * cc - cc := by rw [← hc]; ring
    linarith

end Isolated

end Penalty
