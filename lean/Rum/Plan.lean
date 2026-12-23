import Rum.Compile
import Rum.Semantics
import Mathlib.Tactic

noncomputable section

namespace Rum

inductive EncConst where
  | e0
  | e1

def encReal : EncConst → ℝ
  | EncConst.e0 => 0
  | EncConst.e1 => 1

def encByte : EncConst → Nat
  | EncConst.e0 => 0
  | EncConst.e1 => 1

def decEnc : Nat → Option EncConst
  | 0 => some EncConst.e0
  | 1 => some EncConst.e1
  | _ => none

lemma decEnc_encByte (e : EncConst) : decEnc (encByte e) = some e := by
  cases e <;> rfl

structure BoolPlan where
  tag0 : Nat
  c0 : EncConst
  tag1 : Nat
  c1 : EncConst

def constTag : Nat := 0

def canonPlan : Bool → BoolPlan
  | true => ⟨constTag, EncConst.e1, constTag, EncConst.e0⟩
  | false => ⟨constTag, EncConst.e0, constTag, EncConst.e1⟩

def planBytes (p : BoolPlan) : List Nat :=
  [p.tag0, encByte p.c0, p.tag1, encByte p.c1]

def decodeBoolPlan : List Nat → Option BoolPlan
  | [0, a, 0, b] => do
      let ca <- decEnc a
      let cb <- decEnc b
      some ⟨0, ca, 0, cb⟩
  | _ => none

lemma decode_planBytes (p : BoolPlan) (h0 : p.tag0 = 0) (h1 : p.tag1 = 0) :
    decodeBoolPlan (planBytes p) = some p := by
  cases p with
  | mk t0 c0 t1 c1 =>
      simp only [BoolPlan.tag0] at h0
      simp only [BoolPlan.tag1] at h1
      subst t0
      subst t1
      simp [planBytes, decodeBoolPlan, decEnc_encByte]

def planExact (p : BoolPlan) : Fin 2 → ℝ :=
  fun i => if i = 0 then encReal p.c0 else encReal p.c1

def planExec (R : ℝ → ℝ) (p : BoolPlan) : Fin 2 → ℝ :=
  fun i => if i = 0 then R (encReal p.c0) else R (encReal p.c1)

/-- The encoding bound: canonical constants are exact, so it is zero. -/
def encBound : ℝ := 0

def opCount (p : BoolPlan) : Nat :=
  (match p.tag0 with | _ => 1) + (match p.tag1 with | _ => 1)

def planBound (p : BoolPlan) (roundErr : ℝ) : ℝ := encBound + (opCount p : ℝ) * roundErr

lemma planExact_canonPlan (v : Bool) : planExact (canonPlan v) = bVec v := by
  funext i
  fin_cases i <;> cases v <;> rfl

lemma planExec_error (R : ℝ → ℝ) (p : BoolPlan) (eps : ℝ)
    (hR : ∀ e : EncConst, |R (encReal e) - encReal e| ≤ eps) :
    ∀ i, |planExec R p i - planExact p i| ≤ eps := by
  intro i
  fin_cases i
  · dsimp [planExec, planExact]
    exact hR p.c0
  · dsimp [planExec, planExact]
    exact hR p.c1

/-- Replay soundness. For a decoded plan whose discrete structure and encoded
    constants match the proved compile, every executed output coordinate differs
    from the program denotation by at most the proved bound on all inputs. The
    bound is the sum of the exact canonical encoding bound and the declared
    rounding bound. -/
theorem plan_replay_sound (bytes : List Nat) (p : BoolPlan) (v : Bool)
    (R : ℝ → ℝ) (eps : ℝ)
    (hdec : decodeBoolPlan bytes = some p)
    (hmatch : p = canonPlan v)
    (hR : ∀ e : EncConst, |R (encReal e) - encReal e| ≤ eps) :
    ∀ i, |planExec R p i - bVec v i| ≤ planBound p eps := by
  intro i
  subst p
  have hround := planExec_error R (canonPlan v) eps hR i
  have hexact : planExact (canonPlan v) i = bVec v i := by
    rw [planExact_canonPlan]
  have htri : |planExec R (canonPlan v) i - bVec v i| ≤
      |planExec R (canonPlan v) i - planExact (canonPlan v) i| +
        |planExact (canonPlan v) i - bVec v i| := by
    calc
      |planExec R (canonPlan v) i - bVec v i| =
          |(planExec R (canonPlan v) i - planExact (canonPlan v) i) +
            (planExact (canonPlan v) i - bVec v i)| := by ring
      _ ≤ |planExec R (canonPlan v) i - planExact (canonPlan v) i| +
            |planExact (canonPlan v) i - bVec v i| := abs_add _ _
  have hzero : |planExact (canonPlan v) i - bVec v i| = 0 := by
    rw [hexact, sub_self, abs_zero]
  rw [hzero, add_zero] at htri
  have heps : 0 ≤ eps := by
    have hnon := abs_nonneg (R (encReal EncConst.e0) - encReal EncConst.e0)
    exact le_trans hnon (hR EncConst.e0)
  dsimp [planBound, encBound, opCount]
  norm_num
  linarith

#print axioms decode_planBytes
#print axioms plan_replay_sound

end Rum
