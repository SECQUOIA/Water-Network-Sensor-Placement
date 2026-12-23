import PenaltyLean.Flip

/-!
# Lemma 3 (incident edge betweenness)

`lem:betweenness` in the note.  The normalized edge betweenness is defined here from
scratch through counts of shortest walks (Mathlib's `G.dist` and `G.finsetWalkLength`):

`w_e = 1/(n(n-1)) ∑_{(u,v), u ≠ v} σ_uv(e) / σ_uv`,

where `σ_uv` is the number of shortest `u`–`v` walks and `σ_uv(e)` the number of those
using the edge `e`.  If `v` is not reachable from `u ≠ v`, there is no walk of length
`dist u v = 0` from `u` to `v`, so `σ_uv = σ_uv(e) = 0` and the pair contributes `0/0 = 0`.
The sum over ordered pairs equals the note's `2/(n(n-1)) ∑` over unordered pairs.

The combinatorial core is `path_countP_add`: along a path, the number of edges at `i`
plus the number of endpoints equal to `i` is `2` if the path visits `i` and `0` otherwise.
In particular a path uses at most one edge at an endpoint and at most two at any other
vertex.
-/

open Finset

set_option linter.unusedSectionVars false
set_option linter.deprecated false

namespace Penalty

noncomputable section

variable {V : Type*} [Fintype V] [DecidableEq V]
variable (G : SimpleGraph V) [DecidableRel G.Adj]

/-! ### Shortest walks and the betweenness weights -/

/-- The shortest `u`–`v` walks, i.e. the walks of length `dist(u, v)`. -/
def shortestWalks (u v : V) : Finset (G.Walk u v) := G.finsetWalkLength (G.dist u v) u v

/-- `σ_uv`, the number of shortest `u`–`v` walks. -/
def sigma (u v : V) : ℕ := (shortestWalks G u v).card

/-- `σ_uv(e)`, the number of shortest `u`–`v` walks that use the edge `e`. -/
def sigmaEdge (u v : V) (e : Sym2 V) : ℕ :=
  ((shortestWalks G u v).filter (fun p => e ∈ p.edges)).card

/-- The normalized edge betweenness
`w_e = 1/(n(n-1)) ∑_{u} ∑_{v ≠ u} σ_uv(e) / σ_uv`. -/
def edgeBetweenness (e : Sym2 V) : ℝ :=
  1 / ((Fintype.card V : ℝ) * ((Fintype.card V : ℝ) - 1)) *
    ∑ u : V, ∑ v ∈ Finset.univ.erase u, (sigmaEdge G u v e : ℝ) / (sigma G u v : ℝ)

variable {G}

lemma mem_shortestWalks {u v : V} {p : G.Walk u v} :
    p ∈ shortestWalks G u v ↔ p.length = G.dist u v :=
  SimpleGraph.mem_finsetWalkLength_iff

/-- Shortest walks are paths. -/
lemma isPath_of_mem_shortestWalks {u v : V} {p : G.Walk u v} (hp : p ∈ shortestWalks G u v) :
    p.IsPath :=
  p.isPath_of_length_eq_dist (mem_shortestWalks.1 hp)

/-- Pairs in different components contribute `0`: there are no shortest walks. -/
lemma sigma_eq_zero_of_not_reachable {u v : V} (h : ¬ G.Reachable u v) : sigma G u v = 0 := by
  unfold sigma
  rw [Finset.card_eq_zero, Finset.eq_empty_iff_forall_notMem]
  intro p _
  exact h p.reachable

lemma sigma_pos_of_reachable {u v : V} (h : G.Reachable u v) : 0 < sigma G u v := by
  obtain ⟨p, hp⟩ := h.exists_walk_length_eq_dist
  exact Finset.card_pos.2 ⟨p, mem_shortestWalks.2 hp⟩

lemma edgeBetweenness_nonneg (e : Sym2 V) : 0 ≤ edgeBetweenness G e := by
  unfold edgeBetweenness
  refine mul_nonneg ?_ (Finset.sum_nonneg fun u _ => Finset.sum_nonneg fun v _ =>
    div_nonneg (Nat.cast_nonneg _) (Nat.cast_nonneg _))
  rcases Nat.eq_zero_or_pos (Fintype.card V) with h | h
  · simp [h]
  · have : (1 : ℝ) ≤ Fintype.card V := by exact_mod_cast h
    have : 0 ≤ (Fintype.card V : ℝ) * ((Fintype.card V : ℝ) - 1) :=
      mul_nonneg (by linarith) (by linarith)
    positivity

/-! ### Paths use at most two edges at a vertex -/

/-- Along a path from `u` to `v`, (number of edges containing `i`) + `[i = u]` + `[i = v]`
equals `2` if the path visits `i` and `0` otherwise. -/
lemma path_countP_add {u v : V} (p : G.Walk u v) (hp : p.IsPath) (i : V) :
    p.edges.countP (fun e => decide (i ∈ e)) + (if i = u then 1 else 0) +
        (if i = v then 1 else 0) = if i ∈ p.support then 2 else 0 := by
  induction p with
  | nil =>
    simp only [SimpleGraph.Walk.edges_nil, List.countP_nil, SimpleGraph.Walk.support_nil,
      List.mem_singleton, zero_add]
    split_ifs <;> rfl
  | @cons x y z h q ih =>
    rw [SimpleGraph.Walk.cons_isPath_iff] at hp
    obtain ⟨hq, hx⟩ := hp
    have ih := ih hq
    rw [SimpleGraph.Walk.edges_cons, List.countP_cons, SimpleGraph.Walk.support_cons]
    by_cases hix : i = x
    · subst hix
      have h0 : q.edges.countP (fun e => decide (i ∈ e)) = 0 := by
        rw [List.countP_eq_zero]
        intro e he hie
        simp only [decide_eq_true_eq] at hie
        obtain ⟨t, rfl⟩ := Sym2.mem_iff_exists.1 hie
        exact hx (q.fst_mem_support_of_mem_edges he)
      have hz : i ≠ z := fun hz => hx (hz ▸ q.end_mem_support)
      rw [if_pos (by simp)]
      simp [h0, hz]
    · have e1 : (if decide (i ∈ s(x, y)) = true then 1 else 0) = (if i = y then 1 else 0) := by
        simp [Sym2.mem_iff, hix]
      have hmem : (i ∈ x :: q.support) ↔ (i ∈ q.support) := by simp [hix]
      rw [e1, if_neg hix]
      by_cases hiq : i ∈ q.support
      · rw [if_pos (hmem.2 hiq)]
        rw [if_pos hiq] at ih
        linarith
      · rw [if_neg (fun h => hiq (hmem.1 h))]
        rw [if_neg hiq] at ih
        linarith

/-- Counting the neighbors `j` of `i` with `{i, j}` on a trail is counting the trail's
edges at `i`. -/
lemma card_nbr_filter_eq_countP {u v : V} (p : G.Walk u v) (hp : p.edges.Nodup) (i : V) :
    ((G.neighborFinset i).filter (fun j => s(i, j) ∈ p.edges)).card =
      p.edges.countP (fun e => decide (i ∈ e)) := by
  have hinj : Function.Injective (fun j : V => s(i, j)) := fun j k h => Sym2.congr_right.1 h
  rw [List.countP_eq_length_filter, ← List.toFinset_card_of_nodup (hp.filter _),
    ← Finset.card_image_of_injective _ hinj]
  congr 1
  ext e
  simp only [Finset.mem_image, Finset.mem_filter, SimpleGraph.mem_neighborFinset,
    List.mem_toFinset, List.mem_filter, decide_eq_true_eq]
  constructor
  · rintro ⟨j, ⟨_, hj⟩, rfl⟩
    exact ⟨hj, Sym2.mem_mk_left _ _⟩
  · rintro ⟨he, hie⟩
    obtain ⟨j, rfl⟩ := Sym2.mem_iff_exists.1 hie
    exact ⟨j, ⟨p.adj_of_mem_edges he, he⟩, rfl⟩

/-- `∑_{j ∈ N(i)} σ_uv(ij) + σ_uv ([i = u] + [i = v]) = ∑_P (2 if P visits i else 0)`. -/
lemma sum_sigmaEdge_nbr (u v i : V) :
    ∑ j ∈ G.neighborFinset i, sigmaEdge G u v s(i, j) +
        sigma G u v * ((if i = u then 1 else 0) + (if i = v then 1 else 0)) =
      ∑ p ∈ shortestWalks G u v, (if i ∈ p.support then 2 else 0) := by
  have h1 : ∑ j ∈ G.neighborFinset i, sigmaEdge G u v s(i, j) =
      ∑ p ∈ shortestWalks G u v, p.edges.countP (fun e => decide (i ∈ e)) := by
    unfold sigmaEdge
    simp_rw [Finset.card_filter]
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl (fun p hp => ?_)
    rw [← Finset.card_filter]
    exact card_nbr_filter_eq_countP p (isPath_of_mem_shortestWalks hp).isTrail.edges_nodup i
  rw [h1, sigma, ← smul_eq_mul, ← Finset.sum_const, ← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl (fun p hp => ?_)
  rw [← path_countP_add p (isPath_of_mem_shortestWalks hp) i]
  ring

/-- The bound `2 - [i = u] - [i = v]` on the share of the pair `(u, v)`. -/
def pairBound (i u v : V) : ℝ := 2 - (if i = u then 1 else 0) - (if i = v then 1 else 0)

/-- The share of the pair `(u, v)` in `W_i` is at most `2 - [i = u] - [i = v]`, with
equality when `u` and `v` are connected and every shortest `u`–`v` walk visits `i`. -/
lemma pair_share_le (i : V) {u v : V} (huv : u ≠ v) :
    (∑ j ∈ G.neighborFinset i, (sigmaEdge G u v s(i, j) : ℝ)) / (sigma G u v : ℝ) ≤
      pairBound i u v ∧
    ((G.Reachable u v ∧ ∀ p ∈ shortestWalks G u v, i ∈ p.support) →
      (∑ j ∈ G.neighborFinset i, (sigmaEdge G u v s(i, j) : ℝ)) / (sigma G u v : ℝ) =
        pairBound i u v) := by
  have key := sum_sigmaEdge_nbr (G := G) u v i
  have hle : ∑ p ∈ shortestWalks G u v, (if i ∈ p.support then 2 else 0) ≤
      2 * sigma G u v := by
    rw [sigma, mul_comm, ← smul_eq_mul, ← Finset.sum_const]
    exact Finset.sum_le_sum (fun p _ => by split_ifs <;> omega)
  have hbound : (0 : ℝ) ≤ pairBound i u v := by
    unfold pairBound
    by_cases h1 : i = u
    · have : i ≠ v := h1 ▸ huv
      simp [h1, huv]
    · split_ifs <;> norm_num
  have keyR : (∑ j ∈ G.neighborFinset i, (sigmaEdge G u v s(i, j) : ℝ)) =
      (∑ p ∈ shortestWalks G u v, (if i ∈ p.support then 2 else 0) : ℕ) -
        (sigma G u v : ℝ) * ((if i = u then 1 else 0) + (if i = v then 1 else 0)) := by
    rw [← key]
    push_cast
    split_ifs <;> ring
  have hpb : pairBound i u v = 2 - ((if i = u then (1 : ℝ) else 0) + (if i = v then 1 else 0)) := by
    unfold pairBound; ring
  constructor
  · rcases Nat.eq_zero_or_pos (sigma G u v) with h0 | hpos
    · rw [h0, Nat.cast_zero, div_zero]; exact hbound
    · have hposR : (0 : ℝ) < sigma G u v := by exact_mod_cast hpos
      rw [div_le_iff₀ hposR, keyR, hpb]
      have : ((∑ p ∈ shortestWalks G u v, (if i ∈ p.support then 2 else 0) : ℕ) : ℝ) ≤
          2 * (sigma G u v : ℝ) := by exact_mod_cast hle
      nlinarith
  · rintro ⟨hreach, hall⟩
    have hposR : (0 : ℝ) < sigma G u v := by exact_mod_cast sigma_pos_of_reachable hreach
    have heq : ∑ p ∈ shortestWalks G u v, (if i ∈ p.support then 2 else 0) = 2 * sigma G u v := by
      rw [sigma, mul_comm, ← smul_eq_mul, ← Finset.sum_const]
      exact Finset.sum_congr rfl (fun p hp => if_pos (hall p hp))
    rw [div_eq_iff hposR.ne', keyR, hpb, heq]
    push_cast
    ring

/-- `∑_u ∑_{v ≠ u} (2 - [i = u] - [i = v]) = 2 (n - 1)^2`: the `n - 1` pairs containing `i`
contribute `1` each, in each order, and the others `2`. -/
lemma sum_pairBound (i : V) :
    ∑ u : V, ∑ v ∈ Finset.univ.erase u, pairBound i u v =
      2 * ((Fintype.card V : ℝ) - 1) ^ 2 := by
  unfold pairBound
  simp only [Finset.sum_sub_distrib, Finset.sum_const, Finset.card_erase_of_mem
    (Finset.mem_univ _), Finset.card_univ, nsmul_eq_mul, Finset.sum_ite_eq, Finset.mem_erase,
    Finset.mem_univ, and_true]
  have hn : 1 ≤ Fintype.card V := Fintype.card_pos_iff.2 ⟨i⟩
  have h1 : ∑ u : V, (if i = u then ((Fintype.card V - 1 : ℕ) : ℝ) * 1 else 0) =
      ((Fintype.card V - 1 : ℕ) : ℝ) := by
    simp
  have h2 : ∑ u : V, (if i ≠ u then (1 : ℝ) else 0) = ((Fintype.card V - 1 : ℕ) : ℝ) := by
    have : ∑ u : V, (if i ≠ u then (1 : ℝ) else 0) =
        ∑ u : V, (1 - if i = u then (1 : ℝ) else 0) := by
      refine Finset.sum_congr rfl (fun u _ => ?_)
      split_ifs <;> simp_all
    rw [this, Finset.sum_sub_distrib]
    simp [Nat.cast_sub hn]
  have h1' : ∑ u : V, ((Fintype.card V - 1 : ℕ) : ℝ) * (if i = u then (1 : ℝ) else 0) =
      ((Fintype.card V - 1 : ℕ) : ℝ) := by
    simp
  simp only [mul_ite, mul_one, mul_zero] at *
  rw [h1, h2]
  push_cast [Nat.cast_sub hn]
  ring

/-- `W_i` for the betweenness weights, written as a sum of pair shares. -/
lemma W_edgeBetweenness (i : V) :
    W G (edgeBetweenness G) i =
      1 / ((Fintype.card V : ℝ) * ((Fintype.card V : ℝ) - 1)) *
        ∑ u : V, ∑ v ∈ Finset.univ.erase u,
          (∑ j ∈ G.neighborFinset i, (sigmaEdge G u v s(i, j) : ℝ)) / (sigma G u v : ℝ) := by
  unfold W edgeBetweenness
  rw [← Finset.mul_sum]
  congr 1
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl (fun u _ => ?_)
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl (fun v _ => ?_)
  rw [Finset.sum_div]

lemma normalize_eq (n : ℕ) (hn : 1 ≤ n) :
    1 / ((n : ℝ) * ((n : ℝ) - 1)) * (2 * ((n : ℝ) - 1) ^ 2) = 2 * ((n : ℝ) - 1) / n := by
  rcases Nat.eq_or_lt_of_le hn with h | h
  · subst h; norm_num
  · have h1 : (1 : ℝ) < n := by exact_mod_cast h
    have h2 : (n : ℝ) - 1 ≠ 0 := by linarith
    have h3 : (n : ℝ) ≠ 0 := by linarith
    field_simp

/-- **Lemma 3 (incident edge betweenness).**  For the normalized edge betweenness weights,
`W_i ≤ 2(n - 1)/n < 2` for every vertex `i`. -/
theorem lemma3_W_le (i : V) :
    W G (edgeBetweenness G) i ≤ 2 * ((Fintype.card V : ℝ) - 1) / Fintype.card V ∧
      2 * ((Fintype.card V : ℝ) - 1) / Fintype.card V < 2 := by
  have hn : 1 ≤ Fintype.card V := Fintype.card_pos_iff.2 ⟨i⟩
  have hnR : (1 : ℝ) ≤ Fintype.card V := by exact_mod_cast hn
  constructor
  · rw [W_edgeBetweenness, ← normalize_eq _ hn, ← sum_pairBound i]
    refine mul_le_mul_of_nonneg_left ?_ ?_
    · exact Finset.sum_le_sum fun u _ => Finset.sum_le_sum fun v hv =>
        (pair_share_le i (Finset.ne_of_mem_erase hv).symm).1
    · have : 0 ≤ (Fintype.card V : ℝ) * ((Fintype.card V : ℝ) - 1) :=
        mul_nonneg (by linarith) (by linarith)
      positivity
  · rw [div_lt_iff₀ (by linarith)]
    linarith

/-- **Lemma 3, equality case.**  If `G` is a star with center `c₀` (every edge contains
`c₀`, and `c₀` is adjacent to every other vertex), then `W_{c₀} = 2(n - 1)/n`. -/
theorem lemma3_star_eq (c₀ : V) (hstar : ∀ u v, G.Adj u v ↔ u ≠ v ∧ (u = c₀ ∨ v = c₀)) :
    W G (edgeBetweenness G) c₀ = 2 * ((Fintype.card V : ℝ) - 1) / Fintype.card V := by
  have hn : 1 ≤ Fintype.card V := Fintype.card_pos_iff.2 ⟨c₀⟩
  rw [W_edgeBetweenness, ← normalize_eq _ hn, ← sum_pairBound c₀]
  congr 1
  refine Finset.sum_congr rfl fun u _ => Finset.sum_congr rfl fun v hv => ?_
  have huv : u ≠ v := (Finset.ne_of_mem_erase hv).symm
  refine (pair_share_le c₀ huv).2 ⟨?_, ?_⟩
  · -- the star is connected
    by_cases hu : u = c₀
    · exact ((hstar u v).2 ⟨huv, Or.inl hu⟩).reachable
    by_cases hv' : v = c₀
    · exact ((hstar u v).2 ⟨huv, Or.inr hv'⟩).reachable
    exact ((hstar u c₀).2 ⟨hu, Or.inr rfl⟩).reachable.trans
      ((hstar c₀ v).2 ⟨fun h => hv' h.symm, Or.inl rfl⟩).reachable
  · -- every walk between distinct vertices visits the center
    intro p _
    by_cases hu : u = c₀
    · exact hu ▸ p.start_mem_support
    cases p with
    | nil => exact absurd rfl huv
    | cons h q =>
      have hx := ((hstar _ _).1 h).2
      rcases hx with hx | hx
      · exact absurd hx hu
      · rw [SimpleGraph.Walk.support_cons]
        exact List.mem_cons_of_mem _ (hx ▸ q.start_mem_support)


/-! ### Ordered versus unordered pairs

The note writes `w_ij = 2/(n(n-1)) ∑_{{u,v} ⊆ V} σ_uv(ij)/σ_uv` over unordered pairs.
Reversing walks shows `σ_uv = σ_vu` and `σ_uv(e) = σ_vu(e)`, so the share of a pair does not
depend on its order and the ordered sum is twice the unordered one. -/

lemma sigma_comm (u v : V) : sigma G u v = sigma G v u := by
  unfold sigma
  refine Finset.card_nbij' (fun p => p.reverse) (fun p => p.reverse) ?_ ?_ ?_ ?_
  · intro p hp
    simp only [Finset.mem_coe, mem_shortestWalks, SimpleGraph.Walk.length_reverse] at hp ⊢
    rw [hp, SimpleGraph.dist_comm]
  · intro p hp
    simp only [Finset.mem_coe, mem_shortestWalks, SimpleGraph.Walk.length_reverse] at hp ⊢
    rw [hp, SimpleGraph.dist_comm]
  · intro p _; simp
  · intro p _; simp

lemma sigmaEdge_comm (u v : V) (e : Sym2 V) : sigmaEdge G u v e = sigmaEdge G v u e := by
  unfold sigmaEdge
  refine Finset.card_nbij' (fun p => p.reverse) (fun p => p.reverse) ?_ ?_ ?_ ?_
  · intro p hp
    simp only [Finset.coe_filter, Set.mem_setOf_eq, mem_shortestWalks,
      SimpleGraph.Walk.length_reverse, SimpleGraph.Walk.edges_reverse, List.mem_reverse]
      at hp ⊢
    exact ⟨by rw [hp.1, SimpleGraph.dist_comm], hp.2⟩
  · intro p hp
    simp only [Finset.coe_filter, Set.mem_setOf_eq, mem_shortestWalks,
      SimpleGraph.Walk.length_reverse, SimpleGraph.Walk.edges_reverse, List.mem_reverse]
      at hp ⊢
    exact ⟨by rw [hp.1, SimpleGraph.dist_comm], hp.2⟩
  · intro p _; simp
  · intro p _; simp

variable (G) in
/-- The share `σ_uv(e)/σ_uv` of the unordered pair `{u, v}`. -/
def pairShare (e : Sym2 V) : Sym2 V → ℝ :=
  Sym2.lift ⟨fun u v => (sigmaEdge G u v e : ℝ) / (sigma G u v : ℝ),
    fun u v => by dsimp only; rw [sigmaEdge_comm, sigma_comm]⟩

/-- **The note's formula for the edge betweenness.**
`w_e = 2/(n(n-1)) ∑_{{u,v} ⊆ V, u ≠ v} σ_uv(e)/σ_uv`, a sum over unordered pairs. -/
theorem edgeBetweenness_eq_unordered (e : Sym2 V) :
    edgeBetweenness G e =
      2 / ((Fintype.card V : ℝ) * ((Fintype.card V : ℝ) - 1)) *
        ∑ z ∈ (Finset.univ : Finset (Sym2 V)).filter (fun z => ¬ z.IsDiag), pairShare G e z := by
  set g : V × V → ℝ := fun x => (sigmaEdge G x.1 x.2 e : ℝ) / (sigma G x.1 x.2 : ℝ)
  set D : Finset (V × V) := (Finset.univ : Finset (V × V)).filter (fun x => x.1 ≠ x.2)
  have h1 : ∑ u : V, ∑ v ∈ Finset.univ.erase u,
      (sigmaEdge G u v e : ℝ) / (sigma G u v : ℝ) = ∑ x ∈ D, g x := by
    rw [Finset.sum_filter, ← Finset.univ_product_univ, Finset.sum_product]
    refine Finset.sum_congr rfl (fun u _ => ?_)
    rw [← Finset.filter_ne', Finset.sum_filter]
    refine Finset.sum_congr rfl (fun v _ => ?_)
    by_cases h : u = v
    · simp [h]
    · simp [h, Ne.symm h, g]
  have hmaps : ∀ x ∈ D,
      s(x.1, x.2) ∈ (Finset.univ : Finset (Sym2 V)).filter (fun z => ¬ z.IsDiag) := by
    intro x hx
    simp only [D, Finset.mem_filter, Finset.mem_univ, true_and] at hx
    simpa [Sym2.mk_isDiag_iff] using hx
  have h2 : ∑ x ∈ D, g x =
      ∑ z ∈ (Finset.univ : Finset (Sym2 V)).filter (fun z => ¬ z.IsDiag), 2 * pairShare G e z := by
    rw [← Finset.sum_fiberwise_of_maps_to hmaps g]
    refine Finset.sum_congr rfl (fun z hz => ?_)
    rw [Finset.mem_filter] at hz
    obtain ⟨-, hz⟩ := hz
    revert hz
    refine Sym2.ind (fun a b hab => ?_) z
    rw [Sym2.mk_isDiag_iff] at hab
    have hfib : D.filter (fun x => s(x.1, x.2) = s(a, b)) = {(a, b), (b, a)} := by
      ext ⟨x, y⟩
      simp only [D, Finset.mem_filter, Finset.mem_univ, true_and,
        Finset.mem_insert, Finset.mem_singleton, Prod.mk.injEq]
      constructor
      · rintro ⟨-, h⟩
        exact Sym2.eq_iff.1 h
      · rintro (⟨rfl, rfl⟩ | ⟨rfl, rfl⟩)
        · exact ⟨hab, rfl⟩
        · exact ⟨Ne.symm hab, Sym2.eq_swap⟩
    rw [hfib, Finset.sum_pair (by simp [hab])]
    simp only [g, pairShare, Sym2.lift_mk]
    rw [sigmaEdge_comm (G := G) b a, sigma_comm (G := G) b a]
    ring
  unfold edgeBetweenness
  rw [h1, h2, ← Finset.mul_sum]
  ring

end

end Penalty
