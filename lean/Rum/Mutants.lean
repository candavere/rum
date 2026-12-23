import Rum.CaseBool
import Rum.Linking
import Mathlib.Tactic

namespace Rum
namespace Mutants

/-- Bool Case swapped-substitution regression check: weighting the two
    substitutions by opposite coordinates disagrees with the proved expansion. -/
def caseExpandSwapped (i : Nat) (e : Term) : Term :=
  Term.cond (Term.var i) (substB i false e) (substB i true e)

theorem caseSwappedSubst_killed :
    denoteBool ([(0, bVec true)] : VecEnv) (caseExpandSwapped 0 (Term.var 0)) ≠
      denoteBool ([(0, bVec true)] : VecEnv) (substB 0 true (Term.var 0)) := by
  intro h
  have h1 := congrArg (fun f : Fin 2 → ℝ => f 0) h
  simp [caseExpandSwapped, denoteBool, substB, vecGet, bVec, bCond] at h1

end Mutants
end Rum
