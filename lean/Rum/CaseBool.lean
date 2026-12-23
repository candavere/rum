import Rum.Syntax
import Rum.Semantics
import Rum.Denotation
import Mathlib.Tactic

noncomputable section

namespace Rum

/-- Capture-avoiding substitution of a Boolean value for binder id i. A binder
with the same id is left unchanged (it shadows the substituted variable). -/
def substB (i : Nat) (v : Bool) : Term → Term
  | Term.var j => if i = j then (if v then Term.truth else Term.falsity) else Term.var j
  | Term.app f a => Term.app (substB i v f) (substB i v a)
  | Term.cond p l r => Term.cond (substB i v p) (substB i v l) (substB i v r)
  | Term.lam j b => if i = j then Term.lam j b else Term.lam j (substB i v b)
  | Term.iter c z y s => Term.iter (substB i v c) (substB i v z) y (if i = y then s else substB i v s)
  | Term.truth => Term.truth
  | Term.falsity => Term.falsity
  | Term.zero => Term.zero
  | Term.succ n => Term.succ (substB i v n)

def caseExpand (i : Nat) (e : Term) : Term :=
  Term.cond (Term.var i) (substB i true e) (substB i false e)

theorem caseBool_denote_true (i : Nat) (e : Term) (env : VecEnv) :
    denoteBool ((i, bVec true) :: env) (caseExpand i e) =
      denoteBool ((i, bVec true) :: env) (substB i true e) := by
  funext j
  simp [caseExpand, denoteBool, substB, vecGet, bVec]

theorem caseBool_denote_false (i : Nat) (e : Term) (env : VecEnv) :
    denoteBool ((i, bVec false) :: env) (caseExpand i e) =
      denoteBool ((i, bVec false) :: env) (substB i false e) := by
  funext j
  simp [caseExpand, denoteBool, substB, vecGet, bVec]

#print axioms caseBool_denote_true
#print axioms caseBool_denote_false

end Rum
