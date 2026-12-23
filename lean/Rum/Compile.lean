import Rum.Syntax
import Rum.Semantics
import Rum.Denotation
import Rum.Eval
import Mathlib.Tactic
import Mathlib.Algebra.Module.Pi

open LinearMap

noncomputable section

namespace Rum

def evalBoolCore : Term → Option Bool
  | Term.truth => some true
  | Term.falsity => some false
  | Term.cond p l r => do
      let vp <- evalBoolCore p
      if vp then evalBoolCore l else evalBoolCore r
  | _ => none

def compileBool : Term → Option (Fin 2 → ℝ)
  | Term.truth => some (bVec true)
  | Term.falsity => some (bVec false)
  | Term.cond p l r => do
      let cp <- compileBool p
      let cl := (compileBool l).getD (bVec false)
      let cr := (compileBool r).getD (bVec false)
      some (fun i => cp 0 * cl i + cp 1 * cr i)
  | _ => none

inductive BoolCore : Term → Prop where
  | truth : BoolCore Term.truth
  | falsity : BoolCore Term.falsity
  | cond : BoolCore p → BoolCore l → BoolCore r → BoolCore (Term.cond p l r)

theorem compile_correct_a (e : Term) (hc : BoolCore e) :
    ∀ (v : Bool), evalBoolCore e = some v → compileBool e = some (bVec v) := by
  induction hc with
  | truth =>
      intro v hv
      simp [evalBoolCore] at hv
      subst v
      simp [compileBool, bVec]
  | falsity =>
      intro v hv
      simp [evalBoolCore] at hv
      subst v
      simp [compileBool, bVec]
  | cond hp hl hr ihp ihl ihr =>
      rename_i p l r
      intro v hv
      simp [evalBoolCore] at hv
      cases hpe : evalBoolCore p with
      | none => simp [hpe] at hv
      | some bp =>
          have hcp : compileBool p = some (bVec bp) := ihp bp hpe
          dsimp [compileBool]
          rw [hcp]
          cases bp with
          | false =>
              have hvr : evalBoolCore r = some v := by simpa [hpe] using hv
              have hcr := ihr v hvr
              simp [hcr]
              funext i
              fin_cases i <;> simp [bVec]
          | true =>
              have hvl : evalBoolCore l = some v := by simpa [hpe] using hv
              have hcl := ihl v hvl
              simp [hcl]
              funext i
              fin_cases i <;> simp [bVec]

theorem bVec_inj {v w : Bool} (h : bVec v = bVec w) : v = w := by
  cases v <;> cases w
  · rfl
  · have hf := congrFun h (0 : Fin 2); norm_num [bVec] at hf
  · have hf := congrFun h (0 : Fin 2); norm_num [bVec] at hf
  · rfl

theorem compile_correct_b (e : Term) (hc : BoolCore e) (v w : Bool)
    (hv : evalBoolCore e = some v) (hw : evalBoolCore e = some w) : v = w := by
  have hv' := compile_correct_a e hc v hv
  have hw' := compile_correct_a e hc w hw
  rw [hv'] at hw'
  injection hw' with h
  exact bVec_inj h

theorem compile_eq_denote (e : Term) (hc : BoolCore e) :
    compileBool e = some (denoteBool [] e) := by
  induction hc with
  | truth => simp [compileBool, denoteBool, bVec]
  | falsity => simp [compileBool, denoteBool, bVec]
  | cond hp hl hr ihp ihl ihr =>
      rename_i p l r
      dsimp [compileBool, denoteBool]
      rw [ihp, ihl, ihr]
      simp

#print axioms compile_correct_a
#print axioms compile_correct_b
#print axioms compile_eq_denote

end Rum
