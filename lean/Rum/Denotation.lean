import Rum.Syntax
import Rum.Semantics
import Mathlib.Algebra.Module.Pi
import Mathlib.Data.Finsupp.SMul
import Mathlib.Algebra.Module.LinearMap.Defs

open LinearMap

noncomputable section

namespace Rum

abbrev VecEnv := List (Nat × (Fin 2 → ℝ))

def vecGet (i : Nat) : VecEnv → Option (Fin 2 → ℝ)
  | [] => none
  | (j, v) :: rest => if i = j then some v else vecGet i rest

def denoteBool : VecEnv → Term → (Fin 2 → ℝ)
  | env, Term.var i => (vecGet i env).getD (fun _ => 0)
  | _, Term.truth => fun i => if i = 0 then 1 else 0
  | _, Term.falsity => fun i => if i = 1 then 1 else 0
  | env, Term.cond p l r =>
      let bp := denoteBool env p
      let bl := denoteBool env l
      let br := denoteBool env r
      fun i => bp 0 * bl i + bp 1 * br i
  | env, Term.app (Term.lam _ _) body =>
      -- a closed application binds its argument; denoteBool is used on closed
      -- terms in the bridge, so an unbound lambda denotes zero here
      denoteBool env body
  | _, _ => fun _ => 0

theorem denote_truth : denoteBool [] Term.truth 0 = 1 := by simp [denoteBool]
theorem denote_falsity : denoteBool [] Term.falsity 1 = 1 := by simp [denoteBool]

end Rum
