import Rum.Syntax
import Rum.Typing
import Rum.Semantics
import Mathlib.Algebra.Module.Pi
import Mathlib.Data.Finsupp.SMul
import Mathlib.Algebra.Module.LinearMap.Defs
import Mathlib.Tactic

noncomputable section

namespace Rum

open LinearMap

/-- The declared type of a binder id (Bool for undeclared ids, which a
well-typed denotation never reads). -/
def tyOf (T : Table) (b : Nat) : Ty := (T b).getD Ty.bool

abbrev VEnv (T : Table) : Type := (b : Nat) → Sem (tyOf T b)

def vupd (T : Table) (env : VEnv T) (x : Nat) (w : Sem (tyOf T x)) : VEnv T :=
  Function.update env x w

theorem vupd_same (T : Table) (env : VEnv T) (x : Nat) (w : Sem (tyOf T x)) :
    vupd T env x w x = w := by
  show Function.update env x w x = w
  exact Function.update_self x w env

theorem vupd_noteq (T : Table) (env : VEnv T) (x b : Nat) (hb : b ≠ x)
    (w : Sem (tyOf T x)) :
    vupd T env x w b = env b := by
  show Function.update env x w b = env b
  exact Function.update_of_ne hb w env

theorem vupd_comm (T : Table) (env : VEnv T) (x y : Nat) (hxy : x ≠ y)
    (w : Sem (tyOf T x)) (v : Sem (tyOf T y)) :
    vupd T (vupd T env x w) y v = vupd T (vupd T env y v) x w := by
  show Function.update (Function.update env x w) y v
    = Function.update (Function.update env y v) x w
  exact Function.update_comm hxy w v env

theorem vupd_upd_same (T : Table) (env : VEnv T) (x : Nat)
    (w v : Sem (tyOf T x)) : vupd T (vupd T env x w) x v = vupd T env x v := by
  funext y
  by_cases hy : y = x
  · subst y
    exact (vupd_same T (vupd T env x w) x v).trans (vupd_same T env x v).symm
  · calc vupd T (vupd T env x w) x v y
        = vupd T env x w y := vupd_noteq T (vupd T env x w) x y hy v
      _ = env y := vupd_noteq T env x y hy w
      _ = vupd T env x v y := (vupd_noteq T env x y hy v).symm

def IsLinearIn (T : Table) (x : Nat) {M : Type} [AddCommMonoid M] [Module ℝ M]
    (f : VEnv T → M) : Prop :=
  (∀ (env : VEnv T) (u v : Sem (tyOf T x)),
    f (vupd T env x (u + v)) = f (vupd T env x u) + f (vupd T env x v)) ∧
  (∀ (env : VEnv T) (c : ℝ) (u : Sem (tyOf T x)),
    f (vupd T env x (c • u)) = c • f (vupd T env x u))

def consumedIds (e : Term) (Γ : Ids) : Ids := take Γ (use e)

/-- The bundled denotation: a function from vector environments to the semantic
domain, linear in every consumed binder, and invariant outside the consumed
context. -/
def Bundle (T : Table) (e : Term) (t : Ty) (Γ : Ids) : Type :=
  { f : VEnv T → Sem t //
    (∀ x ∈ consumedIds e Γ, IsLinearIn T x f) ∧
    (∀ y, y ∉ consumedIds e Γ → ∀ (env : VEnv T) (w : Sem (tyOf T y)),
      f (vupd T env y w) = f env) }

def bundleFun {T : Table} {e : Term} {t : Ty} {Γ : Ids} (b : Bundle T e t Γ) :
    VEnv T → Sem t := b.1

def bundleLin {T : Table} {e : Term} {t : Ty} {Γ : Ids} (b : Bundle T e t Γ) :
    ∀ x ∈ consumedIds e Γ, IsLinearIn T x (bundleFun b) := b.2.1

def bundleInv {T : Table} {e : Term} {t : Ty} {Γ : Ids} (b : Bundle T e t Γ) :
    ∀ y, y ∉ consumedIds e Γ → ∀ (env : VEnv T) (w : Sem (tyOf T y)),
      bundleFun b (vupd T env y w) = bundleFun b env := b.2.2

theorem tyOf_eq {T : Table} {b : Nat} {t : Ty} (h : T b = some t) : tyOf T b = t := by
  simp [tyOf, h]

lemma semCast_add {A B : Ty} (e : A = B) (u v : Sem A) :
    (e ▸ (u + v) : Sem B) = (e ▸ u : Sem B) + (e ▸ v : Sem B) := by
  cases e; rfl

lemma semCast_smul {A B : Ty} (e : A = B) (c : ℝ) (u : Sem A) :
    (e ▸ (c • u) : Sem B) = c • (e ▸ u : Sem B) := by
  cases e; rfl

variable {M : Type} [AddCommMonoid M] [Module ℝ M]

lemma smul_V (c d : ℝ) (v : M) : (c • d) • v = c • (d • v) := by
  rw [smul_eq_mul]
  exact (smul_smul c d v).symm

/-- Finsupp linear combination: a finitely supported coefficient sequence applied
to a family of vectors. This is a linear map in the coefficient sequence. -/
def linCombo (V : Nat → M) : Finsupp Nat ℝ →ₗ[ℝ] M where
  toFun := fun cf => cf.sum (fun n d => d • V n)
  map_add' cf1 cf2 :=
    Finsupp.sum_add_index
      (fun n _ => zero_smul ℝ (V n))
      (fun n _ d1 d2 => add_smul d1 d2 (V n))
  map_smul' c cf := by
    have hsupp : (c • cf).support ⊆ cf.support := by
      intro n hn
      rw [Finsupp.mem_support_iff] at hn ⊢
      by_contra hcf
      have : (c • cf) n = 0 := by rw [Finsupp.smul_apply, hcf, smul_zero]
      exact hn this
    calc (c • cf).sum (fun n d => d • V n)
        = ∑ n ∈ (c • cf).support, (c • cf) n • V n := rfl
      _ = ∑ n ∈ cf.support, (c • cf) n • V n := by
          refine Finset.sum_subset hsupp ?_
          intro n _ hnot
          rw [Finsupp.not_mem_support_iff] at hnot
          simp [hnot]
      _ = ∑ n ∈ cf.support, c • (cf n • V n) := by
          refine Finset.sum_congr rfl ?_
          intro n _
          rw [Finsupp.smul_apply]
          exact smul_V _ _ _
      _ = c • ∑ n ∈ cf.support, cf n • V n := by
          rw [← Finset.smul_sum]
      _ = c • cf.sum (fun n d => d • V n) := rfl

def genNatSucc : Sem Ty.nat → Sem Ty.nat := Finsupp.mapDomain (fun n => n + 1)

lemma genNatSucc_add (a b : Finsupp Nat ℝ) : genNatSucc (a + b) = genNatSucc a + genNatSucc b := by
  simp [genNatSucc, Finsupp.mapDomain_add]

lemma genNatSucc_smul (c : ℝ) (a : Finsupp Nat ℝ) : genNatSucc (c • a) = c • genNatSucc a := by
  simp [genNatSucc, Finsupp.mapDomain_smul]

/-- When the map factor is linear in a binder and the vector factor is invariant
in that binder, their pointwise application is linear in the binder. -/
lemma linIn_apply_left {T : Table} {y : Nat} {a t : Ty}
    {F : VEnv T → Sem a →ₗ[ℝ] Sem t} {G : VEnv T → Sem a}
    (hF : IsLinearIn T y F)
    (hG : ∀ (env : VEnv T) (w : Sem (tyOf T y)), G (vupd T env y w) = G env) :
    IsLinearIn T y (fun env => F env (G env)) := by
  constructor
  · intro env u v
    calc (fun env => F env (G env)) (vupd T env y (u + v))
        = F (vupd T env y (u + v)) (G (vupd T env y (u + v))) := rfl
      _ = F (vupd T env y (u + v)) (G env) := by rw [hG env (u + v)]
      _ = (F (vupd T env y u) + F (vupd T env y v)) (G env) := by rw [hF.1 env u v]
      _ = F (vupd T env y u) (G env) + F (vupd T env y v) (G env) := by
          rw [LinearMap.add_apply]
      _ = F (vupd T env y u) (G (vupd T env y u))
          + F (vupd T env y v) (G (vupd T env y v)) := by rw [hG env u, hG env v]
      _ = (fun env => F env (G env)) (vupd T env y u)
          + (fun env => F env (G env)) (vupd T env y v) := rfl
  · intro env c u
    calc (fun env => F env (G env)) (vupd T env y (c • u))
        = F (vupd T env y (c • u)) (G (vupd T env y (c • u))) := rfl
      _ = F (vupd T env y (c • u)) (G env) := by rw [hG env (c • u)]
      _ = (c • F (vupd T env y u)) (G env) := by rw [hF.2 env c u]
      _ = c • F (vupd T env y u) (G env) := by rw [LinearMap.smul_apply]
      _ = c • F (vupd T env y u) (G (vupd T env y u)) := by rw [hG env u]
      _ = c • (fun env => F env (G env)) (vupd T env y u) := rfl

/-- When the vector factor is linear in a binder and the map factor is invariant
in that binder, their pointwise application is linear in the binder. -/
lemma linIn_apply_right {T : Table} {y : Nat} {a t : Ty}
    {F : VEnv T → Sem a →ₗ[ℝ] Sem t} {G : VEnv T → Sem a}
    (hF : ∀ (env : VEnv T) (w : Sem (tyOf T y)), F (vupd T env y w) = F env)
    (hG : IsLinearIn T y G) :
    IsLinearIn T y (fun env => F env (G env)) := by
  constructor
  · intro env u v
    calc (fun env => F env (G env)) (vupd T env y (u + v))
        = F (vupd T env y (u + v)) (G (vupd T env y (u + v))) := rfl
      _ = F env (G (vupd T env y (u + v))) := by rw [hF env (u + v)]
      _ = F env (G (vupd T env y u) + G (vupd T env y v)) := by rw [hG.1 env u v]
      _ = F env (G (vupd T env y u)) + F env (G (vupd T env y v)) := by
          rw [LinearMap.map_add]
      _ = (fun env => F env (G env)) (vupd T env y u)
          + (fun env => F env (G env)) (vupd T env y v) := by
          simp [hF env u, hF env v]
  · intro env c u
    calc (fun env => F env (G env)) (vupd T env y (c • u))
        = F (vupd T env y (c • u)) (G (vupd T env y (c • u))) := rfl
      _ = F env (G (vupd T env y (c • u))) := by rw [hF env (c • u)]
      _ = F env (c • G (vupd T env y u)) := by rw [hG.2 env c u]
      _ = c • F env (G (vupd T env y u)) := by rw [LinearMap.map_smul]
      _ = c • (fun env => F env (G env)) (vupd T env y u) := by simp [hF env u]

def iterStepBundle {T : Table} {y : Nat} {t : Ty} (hTy : T y = some t)
    {s : Term} (b : Bundle T s t [y]) (hsconn : y ∈ consumedIds s [y]) :
    Sem t →ₗ[ℝ] Sem t := by
  let env0 : VEnv T := fun _ => 0
  have hslin : IsLinearIn T y (bundleFun b) := bundleLin b y hsconn
  exact
    { toFun := fun w => bundleFun b (vupd T env0 y ((tyOf_eq hTy).symm ▸ w))
      map_add' := by
        intro w1 w2
        rw [semCast_add (tyOf_eq hTy).symm w1 w2]
        exact hslin.1 env0 ((tyOf_eq hTy).symm ▸ w1) ((tyOf_eq hTy).symm ▸ w2)
      map_smul' := by
        intro a w
        rw [semCast_smul (tyOf_eq hTy).symm a w]
        exact hslin.2 env0 a ((tyOf_eq hTy).symm ▸ w) }

end Rum