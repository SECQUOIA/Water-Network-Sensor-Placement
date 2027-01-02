import Mathlib

/-!
# Setup: the sensor placement objective and its penalized QUBOs

Section 1 of the note ("Setup").  Everything here is a definition; no result of the
note is assumed anywhere in this project.

* `G : SimpleGraph V` is the network on the finite vertex type `V` (`n = Fintype.card V`).
  A `SimpleGraph` has no loops and no repeated edges, as the note requires.
* `c : V → ℝ` are the vertex costs (arbitrary sign), `w : Sym2 V → ℝ` the pipe weights.
  Only the values of `w` on edges of `G` matter; nonnegativity on edges is a hypothesis
  of the theorems that need it.
* A sensor set is a `Finset V` (the support `S(x)` of `x ∈ {0,1}^n`).
* Slack bits for the inequality budget are a `Finset (Fin K)` (the support of `y ∈ {0,1}^K`).
-/

open Finset

namespace Penalty

noncomputable section

variable {V : Type*} [Fintype V] [DecidableEq V]
variable (G : SimpleGraph V) [DecidableRel G.Adj] (c : V → ℝ) (w : Sym2 V → ℝ)

/-- `W_i = ∑_{j ∈ N(i)} w_{ij}`, the total weight of the pipes at `i` (eq. (1) of the note). -/
def W (i : V) : ℝ := ∑ j ∈ G.neighborFinset i, w s(i, j)

/-- `a_i = W_i - c_i` (eq. (1) of the note). -/
def a (i : V) : ℝ := W G w i - c i

/-- The edges left unmonitored by the sensor set `S`: both endpoints lie outside `S`. -/
def unmonitored (S : Finset V) : Finset (Sym2 V) :=
  G.edgeFinset.filter (fun e => e ∈ (Sᶜ).sym2)

/-- The objective (2) of the note,
`f(x) = ∑_i c_i x_i + ∑_{{i,j} ∈ E} w_ij (1 - x_i)(1 - x_j)`, written for `S = S(x)`:
sensor costs plus the weight of the pipes with no sensor at either end. -/
def f (S : Finset V) : ℝ := ∑ i ∈ S, c i + ∑ e ∈ unmonitored G S, w e

/-- Total weight of the pipes from `i` to neighbors outside `S`,
`∑_{j ∈ N(i), x_j = 0} w_ij` (Lemma 2). -/
def emptyNbrWeight (S : Finset V) (i : V) : ℝ :=
  ∑ j ∈ (G.neighborFinset i).filter (fun j => j ∉ S), w s(i, j)

/-! ### Minimizers and constrained optima -/

/-- `x` is a (global) minimizer of `φ`. -/
def IsMinimizer {α : Type*} (φ : α → ℝ) (x : α) : Prop := ∀ y, φ x ≤ φ y

/-- `m_s = min { f(x) : ∑ x_i = s }` (eq. (3)); meaningful for `s ≤ n`. -/
def mEq (s : ℕ) : ℝ := ⨅ S : {S : Finset V // S.card = s}, f G c w S.1

/-- `M_s = min { f(x) : ∑ x_i ≤ s }` (eq. (3)). -/
def MLe (s : ℕ) : ℝ := ⨅ S : {S : Finset V // S.card ≤ s}, f G c w S.1

/-- `S` minimizes `f` subject to the equality budget `|S| = s`. -/
def IsConstrMinEq (s : ℕ) (S : Finset V) : Prop :=
  S.card = s ∧ ∀ T : Finset V, T.card = s → f G c w S ≤ f G c w T

/-- `S` minimizes `f` subject to the inequality budget `|S| ≤ s`. -/
def IsConstrMinLe (s : ℕ) (S : Finset V) : Prop :=
  S.card ≤ s ∧ ∀ T : Finset V, T.card ≤ s → f G c w S ≤ f G c w T

/-! ### Equality budget -/

/-- The penalized QUBO (4) for the equality budget, `F_ρ(x) = f(x) + ρ (∑ x_i - s)^2`. -/
def F (ρ : ℝ) (s : ℕ) (S : Finset V) : ℝ := f G c w S + ρ * ((S.card : ℝ) - s) ^ 2

/-- Strict exactness of `F_ρ` for the budget `s` (Theorem 4 of the note):
the minimizers of `F_ρ` are exactly the constrained minimizers, every minimizer is
feasible, `min F_ρ = m_s`, and `F_ρ(x) > m_s` for every infeasible `x`. -/
structure StrictlyExactEq (ρ : ℝ) (s : ℕ) : Prop where
  argmin_eq : ∀ S, IsMinimizer (F G c w ρ s) S ↔ IsConstrMinEq G c w s S
  minimizer_feasible : ∀ S, IsMinimizer (F G c w ρ s) S → S.card = s
  min_eq : IsLeast (Set.range (F G c w ρ s)) (mEq G c w s)
  infeasible_gt : ∀ S : Finset V, S.card ≠ s → mEq G c w s < F G c w ρ s S

/-- The critical penalty `ρ*_=(s) = inf { ρ > 0 : every minimizer of F_ρ is feasible }` (eq. (7)). -/
def rhoStarEq (s : ℕ) : ℝ :=
  sInf {ρ : ℝ | 0 < ρ ∧ ∀ S, IsMinimizer (F G c w ρ s) S → S.card = s}

/-- `ρ̄_= = max_i max {c_i, W_i - c_i}` (eq. (10)).  Needs `n ≥ 1`. -/
def rhoBarEq [Nonempty V] : ℝ :=
  Finset.univ.sup' Finset.univ_nonempty (fun i => max (c i) (a G c w i))

/-! ### Inequality budget -/

/-- A binary slack encoding for the budget `s` (eq. (5) of the note): `K` slack bits with
coefficients `β_ℓ`, and `B(y) = ∑ β_ℓ y_ℓ` reaches every value `0, 1, …, s`.
The note asks for positive coefficients; positivity is never used, so it is not required. -/
structure Slack (s : ℕ) where
  K : ℕ
  β : Fin K → ℕ
  covers : ∀ t ≤ s, ∃ Y : Finset (Fin K), ∑ ℓ ∈ Y, β ℓ = t

/-- `B(y) = ∑_ℓ β_ℓ y_ℓ` for the slack bits `y` with support `Y`. -/
def Slack.B {s : ℕ} (enc : Slack s) (Y : Finset (Fin enc.K)) : ℕ := ∑ ℓ ∈ Y, enc.β ℓ

/-- The penalized QUBO (6) for the inequality budget,
`G_ρ(x, y) = f(x) + ρ (∑ x_i + B(y) - s)^2`. -/
def Gle {s : ℕ} (enc : Slack s) (ρ : ℝ) (S : Finset V) (Y : Finset (Fin enc.K)) : ℝ :=
  f G c w S + ρ * ((S.card : ℝ) + (enc.B Y : ℝ) - s) ^ 2

/-- The residual `d(x, y) = ∑ x_i + B(y) - s` of the slack equation. -/
def residual {s : ℕ} (enc : Slack s) (S : Finset V) (Y : Finset (Fin enc.K)) : ℤ :=
  (S.card : ℤ) + (enc.B Y : ℤ) - s

/-- `(S, Y)` is a global minimizer of `G_ρ`. -/
def IsMinimizerLe {s : ℕ} (enc : Slack s) (ρ : ℝ) (S : Finset V) (Y : Finset (Fin enc.K)) :
    Prop :=
  ∀ (T : Finset V) (Z : Finset (Fin enc.K)), Gle G c w enc ρ S Y ≤ Gle G c w enc ρ T Z

/-- Strict exactness of `G_ρ` (Theorem 8 of the note and the Goal paragraph): every minimizer
has residual `0` (hence at most `s` sensors), `min G_ρ = M_s`, the `x`-parts of the
minimizers are exactly the constrained minimizers, and `G_ρ(x, y) > M_s` whenever
`d(x, y) ≠ 0`. -/
structure StrictlyExactLe {s : ℕ} (enc : Slack s) (ρ : ℝ) : Prop where
  residual_zero : ∀ S Y, IsMinimizerLe G c w enc ρ S Y → residual enc S Y = 0
  card_le : ∀ S Y, IsMinimizerLe G c w enc ρ S Y → S.card ≤ s
  min_eq : IsLeast (Set.range (fun p : Finset V × Finset (Fin enc.K) =>
    Gle G c w enc ρ p.1 p.2)) (MLe G c w s)
  xpart_eq : ∀ S, (∃ Y, IsMinimizerLe G c w enc ρ S Y) ↔ IsConstrMinLe G c w s S
  infeasible_gt : ∀ S Y, residual enc S Y ≠ 0 → MLe G c w s < Gle G c w enc ρ S Y

/-- The critical penalty `ρ*_≤(s) = inf { ρ > 0 : every minimizer of G_ρ has d = 0 }` (eq. (7))
(it depends on the slack encoding `enc`). -/
def rhoStarLe {s : ℕ} (enc : Slack s) : ℝ :=
  sInf {ρ : ℝ | 0 < ρ ∧ ∀ S Y, IsMinimizerLe G c w enc ρ S Y → residual enc S Y = 0}

/-- `ρ̄_≤ = max {0, max_i (W_i - c_i)}` (eq. (13)).  Needs `n ≥ 1`. -/
def rhoBarLe [Nonempty V] : ℝ :=
  max 0 (Finset.univ.sup' Finset.univ_nonempty (a G c w))

/-! ### Sorted values (Corollaries 6 and 10) -/

/-- The values of `g` sorted in nonincreasing order, `g_[1] ≥ g_[2] ≥ … ≥ g_[n]`. -/
def sortedDesc (g : V → ℝ) : List ℝ := (Finset.univ.val.map g).sort (· ≥ ·)

/-- The `k`-th largest value `g_[k]` (1-indexed), with `g_[k] = -∞` (that is `⊥`) for
`k > n`, as in the note's convention `a_[n+1] = c_[n+1] = -∞`. -/
def orderStat (g : V → ℝ) (k : ℕ) : WithBot ℝ :=
  if h : k - 1 < (sortedDesc g).length then (((sortedDesc g)[k - 1] : ℝ) : WithBot ℝ) else ⊥

/-- Budget-dependent equality threshold (eq. (12)),
`ρ̄_=(s) = max {0, a_[s+1], c_[n-s+1]}`. -/
def rhoBarEqS (s : ℕ) : WithBot ℝ :=
  max (max 0 (orderStat (a G c w) (s + 1))) (orderStat c (Fintype.card V - s + 1))

/-- Budget-dependent inequality threshold (Corollary 10), `ρ̄_≤(s) = max {0, a_[s+1]}`. -/
def rhoBarLeS (s : ℕ) : WithBot ℝ := max 0 (orderStat (a G c w) (s + 1))

end

end Penalty
