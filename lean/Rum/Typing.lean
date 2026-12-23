import Rum.Syntax

namespace Rum

abbrev Ids := List Nat

abbrev Table := Nat → Option Ty

abbrev Use := Nat → Bool

def one (b : Nat) : Use := fun i => i == b

def plus (u v : Use) : Use := fun i => u i || v i

def hide (b : Nat) (u : Use) : Use := fun i => u i && !(i == b)

def empty : Use := fun _ => false

def rem (Γ : Ids) (u : Use) : Ids := Γ.filter (fun i => !(u i))

def take (Γ : Ids) (u : Use) : Ids := Γ.filter u

def fits (Γ : Ids) (u : Use) : Prop := ∀ i, u i = true → i ∈ Γ

/-- Independent recursion over syntax; no derivation or consumed context
input. -/
def use : Term → Use
  | Term.var i => one i
  | Term.app f a => plus (use f) (use a)
  | Term.cond p l r => plus (use p) (plus (use l) (use r))
  | Term.lam i b => hide i (use b)
  | Term.iter c z y s => plus (use c) (plus (use z) (hide y (use s)))
  | Term.truth | Term.falsity | Term.zero => empty
  | Term.succ n => use n

/-- The strict linear typing relation. A variable is typed from the table and
consumes itself. Application, conditional, abstraction and iteration split the
consumed context as in the source rules. The Boolean constants, zero and succ
consume nothing beyond their premises. -/
inductive Strict (T : Table) : Term → Ty → Ids → Ids → Type where
  | var : b ∈ Γ → T b = some t →
      Strict T (Term.var b) t Γ (rem Γ (one b))
  | app : Strict T f (Ty.arr a t) Γ δ → Strict T x a δ ρ →
      Strict T (Term.app f x) t Γ ρ
  | cond : Strict T p Ty.bool Γ δ → Strict T l t δ ρ → Strict T r t δ ρ →
      Strict T (Term.cond p l r) t Γ ρ
  | lam : b ∉ Γ → b ∉ ρ → T b = some a → Strict T body t (b :: Γ) ρ →
      Strict T (Term.lam b body) (Ty.arr a t) Γ ρ
  | iter : y ∉ Γ → T y = some t → Strict T c Ty.nat Γ δ → Strict T z t δ ρ →
      Strict T s t [y] [] → Strict T (Term.iter c z y s) t Γ ρ
  | truth : Strict T Term.truth Ty.bool Γ Γ
  | falsity : Strict T Term.falsity Ty.bool Γ Γ
  | zero : Strict T Term.zero Ty.nat Γ Γ
  | succ : Strict T n Ty.nat Γ ρ → Strict T (Term.succ n) Ty.nat Γ ρ

theorem rem_mem (Γ : Ids) (u : Use) (i : Nat) :
    i ∈ rem Γ u ↔ i ∈ Γ ∧ u i = false := by simp [rem]

theorem rem_plus (Γ : Ids) (u v : Use) :
    rem (rem Γ u) v = rem Γ (plus u v) := by
  induction Γ with
  | nil => rfl
  | cons i Γ ih =>
      cases eu : u i <;> cases ev : v i <;>
        simp [rem, plus, eu, ev] at ih ⊢ <;> rw [ih]

theorem rem_idem (Γ : Ids) (u : Use) : rem (rem Γ u) u = rem Γ u := by
  rw [rem_plus]
  have h : plus u u = u := by funext i; simp [plus]
  rw [h]

theorem rem_hide_fresh (Γ : Ids) (b : Nat) (u : Use) (hb : b ∉ Γ) :
    rem Γ (hide b u) = rem Γ u := by
  induction Γ with
  | nil => rfl
  | cons i Γ ih =>
      have hh : b ≠ i ∧ b ∉ Γ := by simpa using hb
      have ne : i ≠ b := Ne.symm hh.1
      have hx : hide b u i = u i := by simp [hide, ne]
      have ht := ih hh.2
      simp only [rem, List.filter_cons] at ht ⊢
      rw [hx, ht]

theorem hide_single (b : Nat) (u : Use) (h : fits [b] u) : hide b u = empty := by
  funext i
  cases e : u i
  · simp [hide, empty, e]
  · have eq : i = b := by simpa using h i e
    simp [hide, empty, eq]

theorem fits_plus (Γ : Ids) (u v : Use) (hu : fits Γ u) (hv : fits Γ v) :
    fits Γ (plus u v) := by
  intro i hi
  have hp : u i = true ∨ v i = true := by simpa [plus] using hi
  exact hp.elim (hu i) (hv i)

theorem fits_from_rem (Γ : Ids) (u v : Use) (h : fits (rem Γ u) v) :
    fits Γ v := by
  intro i hi
  exact ((rem_mem Γ u i).1 (h i hi)).1

theorem fits_empty (Γ : Ids) : fits Γ empty := by
  intro i h; simp [empty] at h

theorem plus_empty (u : Use) : plus u empty = u := by
  funext i; simp [plus, empty]

theorem rem_empty (Γ : Ids) : rem Γ empty = Γ := by
  induction Γ with
  | nil => rfl
  | cons i Γ ih =>
      change i :: rem Γ empty = i :: Γ
      rw [ih]

theorem lam_budget (Γ ρ : Ids) (b : Nat) (u : Use)
    (fresh : b ∉ Γ) (discharged : b ∉ ρ)
    (body : ρ = rem (b :: Γ) u ∧ fits (b :: Γ) u) :
    ρ = rem Γ (hide b u) ∧ fits Γ (hide b u) := by
  have spent : u b = true := by
    cases h : u b
    · exfalso
      apply discharged
      rw [body.1, rem_mem]
      simp [h]
    · rfl
  constructor
  · rw [body.1, rem_hide_fresh _ _ _ fresh]
    simp [rem, spent]
  · intro i hi
    have h : u i = true ∧ i ≠ b := by simpa [hide] using hi
    have m := body.2 i h.1
    simpa [h.2] using m

/-- Exact ordered residual and supported use for every structural derivation.
The residual of a derivation is exactly the residual of the ambient context
under the independent usage record, and the usage record only marks ids of the
ambient context. -/
theorem residual_and_support (d : Strict T e t Γ ρ) :
    ρ = rem Γ (use e) ∧ fits Γ (use e) := by
  induction d with
  | var hb _ =>
      refine ⟨rfl, ?_⟩
      intro i hi
      have eq := beq_iff_eq.1 hi
      simpa [eq] using hb
  | app _ _ ihf iha =>
      rw [ihf.1] at iha
      exact ⟨iha.1.trans (rem_plus _ _ _), fits_plus _ _ _ ihf.2 (fits_from_rem _ _ _ iha.2)⟩
  | cond _ _ _ ihp ihl ihr =>
      rw [ihp.1] at ihl ihr
      refine ⟨?_, fits_plus _ _ _ ihp.2
        (fits_plus _ _ _ (fits_from_rem _ _ _ ihl.2) (fits_from_rem _ _ _ ihr.2))⟩
      simp only [use]
      rw [← rem_plus, ← rem_plus, ← ihl.1, ihr.1, rem_idem]
  | lam hb hres _ _ ih =>
      exact lam_budget _ _ _ _ hb hres ih
  | iter _ _ _ _ _ ihc ihz ihs =>
      rw [ihc.1] at ihz
      simp only [use, hide_single _ _ ihs.2, plus_empty]
      exact ⟨ihz.1.trans (rem_plus _ _ _), fits_plus _ _ _ ihc.2 (fits_from_rem _ _ _ ihz.2)⟩
  | truth => exact ⟨(rem_empty _).symm, fits_empty _⟩
  | falsity => exact ⟨(rem_empty _).symm, fits_empty _⟩
  | zero => exact ⟨(rem_empty _).symm, fits_empty _⟩
  | succ _ ih => exact ih

/-- The paired typed projections use the same authoritative table. This does
not introduce an independent consumed annotation as a theorem premise. -/
def typed (T : Table) (ids : Ids) := ids.map (fun i => (i, T i))

theorem ordered_typed_residual (d : Strict T e t Γ ρ) :
    typed T ρ = typed T (rem Γ (use e)) ∧
    ∀ i, i ∈ take Γ (use e) ↔ i ∈ Γ ∧ i ∉ ρ := by
  have hr := (residual_and_support d).1
  refine ⟨congrArg (typed T) hr, ?_⟩
  intro i
  rw [hr, rem_mem]
  cases e : use _ i <;> simp [take, e]

theorem filter_congr_in (Γ : Ids) (u v : Use)
    (h : ∀ i ∈ Γ, u i = v i) : Γ.filter u = Γ.filter v := by
  induction Γ with
  | nil => rfl
  | cons i Γ ih =>
      simp only [List.filter_cons]
      rw [h i (by simp), ih (fun j hj => h j (by simp [hj]))]

/-- The consumed projection of the ambient context, typed, is the same as the
ambient context filtered to the ids the residual does not keep. This is the
exact ordered, leftover-free consumed context used by the linking statement. -/
theorem ordered_typed_consumed (d : Strict T e t Γ ρ) :
    typed T (take Γ (use e)) = typed T (Γ.filter (fun i => decide (i ∉ ρ))) := by
  apply congrArg (typed T)
  apply filter_congr_in
  intro i hi
  have hh := (ordered_typed_residual d).2 i
  cases hu : use e i
  · have mr : i ∈ ρ := by
      by_cases hn : i ∈ ρ
      · exact hn
      · have q : i ∈ take Γ (use e) := hh.2 ⟨hi, hn⟩
        simp [take, hu] at q
    simp [mr]
  · have mr : i ∉ ρ := (hh.1 (by simp [take, hi, hu])).2
    simp [mr]

end Rum
