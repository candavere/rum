import Mathlib.Data.Real.Basic
import Mathlib.Data.Finsupp.Basic
import Mathlib.Data.Finsupp.SMul
import Mathlib.Algebra.Module.Pi
import Mathlib.Algebra.Module.LinearMap.Defs
import Rum.Syntax

open LinearMap

noncomputable section

namespace Rum

/-- Carries the domain of a type together with its real module structure. -/
class SemDom (t : Ty) where
  carrier : Type
  instAdd : AddCommMonoid carrier
  instMod : Module ℝ carrier

export SemDom (carrier)

instance semDomAdd (t : Ty) [SemDom t] : AddCommMonoid (carrier t) := @SemDom.instAdd t ‹SemDom t›
instance semDomMod (t : Ty) [SemDom t] : Module ℝ (carrier t) := @SemDom.instMod t ‹SemDom t›

def semDomOf : (t : Ty) → SemDom t
  | .bool => ⟨Fin 2 → ℝ, inferInstanceAs (AddCommMonoid (Fin 2 → ℝ)), inferInstanceAs (Module ℝ (Fin 2 → ℝ))⟩
  | .nat => ⟨Finsupp Nat ℝ, inferInstanceAs (AddCommMonoid (Finsupp Nat ℝ)), inferInstanceAs (Module ℝ (Finsupp Nat ℝ))⟩
  | .arr a b =>
      let da := semDomOf a
      let db := semDomOf b
      letI : SemDom a := da
      letI : SemDom b := db
      ⟨carrier a →ₗ[ℝ] carrier b,
       inferInstanceAs (AddCommMonoid (carrier a →ₗ[ℝ] carrier b)),
       inferInstanceAs (Module ℝ (carrier a →ₗ[ℝ] carrier b))⟩

instance (t : Ty) : SemDom t := semDomOf t

abbrev Sem (t : Ty) : Type := carrier t

/-- The encoding of a Boolean value in R^2: true is e_0, false is e_1. -/
def bVec : Bool → Fin 2 → ℝ
  | true => fun i => if i = 0 then 1 else 0
  | false => fun i => if i = 1 then 1 else 0

/-- The encoding of the natural n is the basis vector e_n. -/
def nVec (n : Nat) : Finsupp Nat ℝ := Finsupp.single n 1

example : Sem Ty.bool = (Fin 2 → ℝ) := rfl
example : Sem Ty.nat = (Finsupp Nat ℝ) := rfl
example : Sem (Ty.arr Ty.bool Ty.bool) = ((Fin 2 → ℝ) →ₗ[ℝ] (Fin 2 → ℝ)) := rfl
example (t : Ty) : Sem t → Sem t := fun x => x + x
example (t : Ty) (x : Sem t) (c : ℝ) : Sem t := c • x

end Rum
