/-
The five pinned statements of the core theorem as Lean theorems, each proved
by citing the corresponding library theorem. This file is hash-pinned by
statements.sha256; a change here requires a matching manifest update. Every
statement depends only on {propext, Classical.choice, Quot.sound}.
-/
import Rum.Compile
import Rum.GeneralDenote
import Rum.GeneralLink
import Rum.CorePlan

noncomputable section

namespace Rum

/-- compile_correct_a. For every closed well-typed term of base type and every
    ordinary value v, if big-step evaluation returns v then compile d equals
    the canonical encoding of v. -/
theorem compile_correct_a_pinned {T : Table} {e : Term} {t : Ty} {ρ : Ids}
    (d : Strict T e t [] ρ) (ht : t = Ty.bool ∨ t = Ty.nat)
    (env : VEnv T) (v : Val) (hv : BigStep [] e v) :
    compile d env = encodeBase t v :=
  compile_correct_base_a d ht env v hv

/-- compile_correct_b. For every closed well-typed term of base type, if
    evaluation returns v and w differs from v, then compile d differs from the
    canonical encoding of w. -/
theorem compile_correct_b_pinned {T : Table} {e : Term} {t : Ty} {ρ : Ids}
    (d : Strict T e t [] ρ) (ht : t = Ty.bool ∨ t = Ty.nat)
    (env : VEnv T) (v w : Val) (hv : BigStep [] e v) (hw : w ≠ v) :
    compile d env ≠ encodeBase t w :=
  compile_correct_base_b d ht env v w hv hw

/-- compile_multilinear. For every well-typed term in the exact consumed
    linear context, compile d is additive and homogeneous in every consumed
    binder. -/
theorem compile_multilinear_pinned {T : Table} {e : Term} {t : Ty} {Γ ρ : Ids}
    (d : Strict T e t Γ ρ) :
    ∀ x ∈ consumedIds e Γ, IsLinearIn T x (compile d) :=
  compile_multilinear d

/-- compile_linking. For every strict well-typed derivation in the exact
    consumed linear context, both claims hold. (1) For every environment of
    arbitrary vectors in the declared spaces of the consumed context, the
    compiler output equals the independently defined source denotation. (2)
    For every ordinary and vector environment related on the exact consumed
    binder projection, if big-step evaluation returns a value, the compiler
    output is related to that value at the result type by the type-indexed
    relation. -/
theorem compile_linking_pinned {T : Table} {e : Term} {t : Ty} {Γ ρ : Ids}
    (d : Strict T e t Γ ρ) :
    (∀ env : VEnv T, compile d env = (denote d).1 env) ∧
    (∀ (envB : Env) (envV : VEnv T), EvRel T (consumedIds e Γ) envB envV →
      ∀ v, BigStep envB e v → Rel t v (compile d envV)) :=
  compile_linking d

/-- plan_replay_sound. For every decoded CorePlan of type Bool, Nat, or
    Bool -> Bool executed step by step under a per-operation rounding model R
    with |R x - x| ≤ eps, every output coordinate on admitted inputs differs
    from the program denotation by at most the sum of the encoding bound and
    the structurally accumulated rounding bound corePlanRoundBound. -/
theorem plan_replay_sound_pinned (R : ℝ → ℝ) (eps : ℝ)
    (hR : ∀ x : ℝ, |R x - x| ≤ eps) :
    (∀ (bytes : List Nat) (p : CorePlan Ty.bool) (denote : Sem Ty.bool) (encBound : ℝ),
      decodeCorePlan Ty.bool bytes = some p →
      (∀ i : Fin 2, |corePlanExact p i - denote i| ≤ encBound) →
      ∀ i : Fin 2,
        |corePlanExec R p i - denote i| ≤
          corePlanBound p encBound (corePlanRoundBound p eps).1) ∧
    (∀ (bytes : List Nat) (p : CorePlan Ty.nat) (denote : Sem Ty.nat) (encBound : ℝ),
      decodeCorePlan Ty.nat bytes = some p →
      (∀ i : Nat,
        |(show Finsupp Nat ℝ from corePlanExact p) i - (show Finsupp Nat ℝ from denote) i| ≤ encBound) →
      ∀ i : Nat,
        |corePlanExec R p i - (show Finsupp Nat ℝ from denote) i| ≤
          corePlanBound p encBound (corePlanRoundBound p eps).1) ∧
    (∀ (bytes : List Nat) (p : CorePlan (Ty.arr Ty.bool Ty.bool))
       (denote : Sem (Ty.arr Ty.bool Ty.bool)) (encBound : ℝ)
       (xExec xExact : Fin 2 → ℝ) (ex mx : ℝ),
      decodeCorePlan (Ty.arr Ty.bool Ty.bool) bytes = some p →
      (∀ k : Fin 2, |xExec k - xExact k| ≤ ex) →
      (∀ k : Fin 2, |xExact k| ≤ mx) →
      (∀ i : Fin 2,
        |applyPlanLin (corePlanExact p) xExact i -
          applyPlanLin denote xExact i| ≤ encBound) →
      ∀ i : Fin 2,
        |corePlanExec R p xExec i -
          applyPlanLin denote xExact i| ≤
          corePlanBound p encBound (corePlanRoundBound p eps (ex, mx)).1) :=
  plan_replay_sound_core R eps hR

#print axioms compile_correct_a_pinned
#print axioms compile_correct_b_pinned
#print axioms compile_multilinear_pinned
#print axioms compile_linking_pinned
#print axioms plan_replay_sound_pinned

end Rum
