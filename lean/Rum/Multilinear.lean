import Rum.Syntax
import Rum.Semantics
import Rum.Denotation
import Mathlib.Algebra.Module.Pi
import Mathlib.Data.Finsupp.SMul
import Mathlib.Algebra.Module.LinearMap.Defs

open LinearMap

noncomputable section

namespace Rum

def oneEnv (i : Nat) (u : Fin 2 → ℝ) : VecEnv := [(i, u)]

theorem denote_additive (i : Nat) (e : Term) (u v : Fin 2 → ℝ)
    (hvar : e = Term.var i) :
    denoteBool (oneEnv i (fun j => u j + v j)) e =
      fun j => denoteBool (oneEnv i u) e j + denoteBool (oneEnv i v) e j := by
  subst e
  funext j
  simp [denoteBool, oneEnv, vecGet]

theorem denote_homogeneous (i : Nat) (e : Term) (c : ℝ) (u : Fin 2 → ℝ)
    (hvar : e = Term.var i) :
    denoteBool (oneEnv i (fun j => c * u j)) e =
      fun j => c * denoteBool (oneEnv i u) e j := by
  subst e
  funext j
  simp [denoteBool, oneEnv, vecGet]

#print axioms denote_additive
#print axioms denote_homogeneous

end Rum
