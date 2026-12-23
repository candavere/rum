import Rum.Syntax
import Rum.Semantics
import Mathlib.Algebra.Module.Pi
import Mathlib.Tactic

noncomputable section

namespace Rum

def natSucc : Sem Ty.nat → Sem Ty.nat := Finsupp.mapDomain (fun n => n + 1)

def bCond (b : Fin 2 → ℝ) (l r : Fin 2 → ℝ) : Fin 2 → ℝ :=
  fun i => b 0 * l i + b 1 * r i

def blink (i : Nat) : List (Nat × Sem Ty.bool) → Option (Sem Ty.bool)
  | [] => none
  | (j, v) :: rest => if j = i then some v else blink i rest

def evalBoolCoreAt : List (Nat × Bool) → Term → Option Bool
  | _, Term.truth => some true
  | _, Term.falsity => some false
  | env, Term.var i => (env.find? (fun p => p.1 = i)).map (fun p => p.2)
  | env, Term.cond p l r => do
      let bp <- evalBoolCoreAt env p
      if bp then evalBoolCoreAt env l else evalBoolCoreAt env r
  | _, _ => none

def denoteBoolEnv : List (Nat × Sem Ty.bool) → Term → Sem Ty.bool
  | env, Term.var i => (blink i env).getD (fun _ => 0)
  | _, Term.truth => bVec true
  | _, Term.falsity => bVec false
  | env, Term.cond p l r => bCond (denoteBoolEnv env p) (denoteBoolEnv env l) (denoteBoolEnv env r)
  | _, _ => fun _ => 0

def compileBoolEnv : List (Nat × Sem Ty.bool) → Term → Sem Ty.bool
  | env, Term.var i => (blink i env).getD (fun _ => 0)
  | _, Term.truth => bVec true
  | _, Term.falsity => bVec false
  | env, Term.cond p l r =>
      let cp := compileBoolEnv env p
      let cl := compileBoolEnv env l
      let cr := compileBoolEnv env r
      fun i => cp 0 * cl i + cp 1 * cr i
  | _, _ => fun _ => 0

theorem compile_eq_denote_env (env : List (Nat × Sem Ty.bool)) (e : Term) :
    compileBoolEnv env e = denoteBoolEnv env e := by
  induction e generalizing env with
  | cond p l r ihp ihl ihr =>
      funext i
      simp [compileBoolEnv, denoteBoolEnv, bCond, ihp, ihl, ihr]
  | _ => simp [compileBoolEnv, denoteBoolEnv]

inductive NoBool (b : Nat) : Term → Prop where
  | truth : NoBool b Term.truth
  | falsity : NoBool b Term.falsity
  | zero : NoBool b Term.zero
  | var : b ≠ k → NoBool b (Term.var k)
  | cond : NoBool b p → NoBool b l → NoBool b r → NoBool b (Term.cond p l r)

inductive LinBool (b : Nat) : Term → Prop where
  | var : LinBool b (Term.var b)
  | cond_test : LinBool b p → NoBool b l → NoBool b r → LinBool b (Term.cond p l r)
  | cond_branch : NoBool b p → LinBool b l → LinBool b r → LinBool b (Term.cond p l r)

theorem denote_ignore (b : Nat) (e : Term) (hnb : NoBool b e) :
    ∀ (env : List (Nat × Sem Ty.bool)) (u v : Sem Ty.bool),
    denoteBoolEnv ((b, u) :: env) e = denoteBoolEnv ((b, v) :: env) e := by
  induction hnb with
  | truth => intro env u v; rfl
  | falsity => intro env u v; rfl
  | zero => intro env u v; rfl
  | var hne => intro env u v; simp [denoteBoolEnv, blink, hne]
  | cond hp hl hr ihp ihl ihr =>
      intro env u v
      funext i
      simp [denoteBoolEnv, bCond, ihp env u v, ihl env u v, ihr env u v]

theorem compileBoolEnv_add (b : Nat) (e : Term) (hlin : LinBool b e)
    (env : List (Nat × Sem Ty.bool)) (u v : Sem Ty.bool) :
    compileBoolEnv ((b, fun j => u j + v j) :: env) e =
      fun j => compileBoolEnv ((b, u) :: env) e j + compileBoolEnv ((b, v) :: env) e j := by
  induction hlin with
  | var => simp [compileBoolEnv, blink]
  | cond_test hp hl hr ihp =>
      rename_i p l r
      rw [compile_eq_denote_env, compile_eq_denote_env, compile_eq_denote_env]
      have ihp' : denoteBoolEnv ((b, fun j => u j + v j) :: env) p =
          fun j => denoteBoolEnv ((b, u) :: env) p j + denoteBoolEnv ((b, v) :: env) p j := by
        rw [← compile_eq_denote_env, ← compile_eq_denote_env, ← compile_eq_denote_env]
        exact ihp
      have hcl := denote_ignore b l hl env (fun j => u j + v j) u
      have hcr := denote_ignore b r hr env (fun j => u j + v j) u
      have hcl2 := denote_ignore b l hl env v u
      have hcr2 := denote_ignore b r hr env v u
      funext i
      simp [denoteBoolEnv, bCond, ihp', hcl, hcr, hcl2, hcr2]
      ring
  | cond_branch hp hl hr ihl ihr =>
      rename_i p l r
      rw [compile_eq_denote_env, compile_eq_denote_env, compile_eq_denote_env]
      have ihl' : denoteBoolEnv ((b, fun j => u j + v j) :: env) l =
          fun j => denoteBoolEnv ((b, u) :: env) l j + denoteBoolEnv ((b, v) :: env) l j := by
        rw [← compile_eq_denote_env, ← compile_eq_denote_env, ← compile_eq_denote_env]
        exact ihl
      have ihr' : denoteBoolEnv ((b, fun j => u j + v j) :: env) r =
          fun j => denoteBoolEnv ((b, u) :: env) r j + denoteBoolEnv ((b, v) :: env) r j := by
        rw [← compile_eq_denote_env, ← compile_eq_denote_env, ← compile_eq_denote_env]
        exact ihr
      have hcp := denote_ignore b p hp env (fun j => u j + v j) u
      have hcp2 := denote_ignore b p hp env v u
      funext i
      simp [denoteBoolEnv, bCond, ihl', ihr', hcp, hcp2]
      ring

theorem compileBoolEnv_smul (b : Nat) (e : Term) (hlin : LinBool b e)
    (env : List (Nat × Sem Ty.bool)) (c : ℝ) (u : Sem Ty.bool) :
    compileBoolEnv ((b, fun j => c * u j) :: env) e =
      fun j => c * compileBoolEnv ((b, u) :: env) e j := by
  induction hlin with
  | var => simp [compileBoolEnv, blink]
  | cond_test hp hl hr ihp =>
      rename_i p l r
      simp only [compile_eq_denote_env]
      have ihp' : denoteBoolEnv ((b, fun j => c * u j) :: env) p =
          fun j => c * denoteBoolEnv ((b, u) :: env) p j := by
        simp only [← compile_eq_denote_env]
        exact ihp
      have hcl := denote_ignore b l hl env (fun j => c * u j) u
      have hcr := denote_ignore b r hr env (fun j => c * u j) u
      funext i
      simp [denoteBoolEnv, bCond, ihp', hcl, hcr]
      ring
  | cond_branch hp hl hr ihl ihr =>
      rename_i p l r
      simp only [compile_eq_denote_env]
      have ihl' : denoteBoolEnv ((b, fun j => c * u j) :: env) l =
          fun j => c * denoteBoolEnv ((b, u) :: env) l j := by
        simp only [← compile_eq_denote_env]
        exact ihl
      have ihr' : denoteBoolEnv ((b, fun j => c * u j) :: env) r =
          fun j => c * denoteBoolEnv ((b, u) :: env) r j := by
        simp only [← compile_eq_denote_env]
        exact ihr
      have hcp := denote_ignore b p hp env (fun j => c * u j) u
      funext i
      simp [denoteBoolEnv, bCond, ihl', ihr', hcp]
      ring

def RelBool (v : Bool) (u : Sem Ty.bool) : Prop := u = bVec v

theorem linking_part2_bool (e : Term) (envB : List (Nat × Bool)) (envV : List (Nat × Sem Ty.bool))
    (hrel : ∀ (n : Nat) (b : Bool), (envB.find? (fun p => p.1 = n)).map (fun p => p.2) = some b →
      blink n envV = some (bVec b)) :
    ∀ v, evalBoolCoreAt envB e = some v → compileBoolEnv envV e = bVec v := by
  induction e with
  | truth => intro v hv; simp [evalBoolCoreAt, compileBoolEnv, bVec] at hv ⊢; subst v; rfl
  | falsity => intro v hv; simp [evalBoolCoreAt, compileBoolEnv, bVec] at hv ⊢; subst v; rfl
  | var i =>
      intro v hv
      have hfind : (envB.find? (fun p => p.1 = i)).map (fun p => p.2) = some v := by
        simpa [evalBoolCoreAt] using hv
      cases hvb : envB.find? (fun p => p.1 = i) with
      | none => simp [hvb] at hfind
      | some pair =>
          have hpair2 : pair.2 = v := by simpa [hvb] using hfind
          have hb : (envB.find? (fun p => p.1 = i)).map (fun p => p.2) = some pair.2 := by simp [hvb]
          have hvv := hrel i pair.2 hb
          simp [compileBoolEnv, blink, hvv, hpair2]
  | cond p l r ihp ihl ihr =>
      intro v hv
      have hrest : (evalBoolCoreAt envB p).bind
          (fun bp => if bp then evalBoolCoreAt envB l else evalBoolCoreAt envB r) = some v := hv
      cases hpe : evalBoolCoreAt envB p with
      | none => simp [hpe] at hrest
      | some bp =>
          have hcp := ihp bp hpe
          have hr : (if bp then evalBoolCoreAt envB l else evalBoolCoreAt envB r) = some v := by
            simpa [hpe] using hrest
          cases bp with
          | false =>
              have hev : evalBoolCoreAt envB r = some v := by simpa using hr
              have hcr := ihr v hev
              simp [compileBoolEnv, hcp, hcr, bCond, bVec]
          | true =>
              have hev : evalBoolCoreAt envB l = some v := by simpa using hr
              have hcl := ihl v hev
              simp [compileBoolEnv, hcp, hcl, bCond, bVec]
  | _ => intro v hv; simp [evalBoolCoreAt] at hv

#print axioms compile_eq_denote_env
#print axioms compileBoolEnv_add
#print axioms compileBoolEnv_smul
#print axioms linking_part2_bool

end Rum
