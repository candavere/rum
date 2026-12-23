import Rum.GeneralDenote
import Mathlib.Tactic

noncomputable section

namespace Rum

/-- The core plan IR. `accVar` denotes the iteration accumulator and only
    occurs inside iteration steps. Linear-map application (`app`) and constant
    linear maps (`constMap`) are included; the canonical constant format stores
    exact rational matrix entries. -/
inductive CorePlan : Ty → Type where
  | basis : Bool → CorePlan Ty.bool
  | natBasis : Nat → CorePlan Ty.nat
  | shift : CorePlan Ty.nat → CorePlan Ty.nat
  | add : CorePlan Ty.nat → CorePlan Ty.nat → CorePlan Ty.nat
  | natMix : CorePlan Ty.bool → CorePlan Ty.nat → CorePlan Ty.nat → CorePlan Ty.nat
  | boolMix : CorePlan Ty.bool → CorePlan Ty.bool → CorePlan Ty.bool → CorePlan Ty.bool
  | iter : CorePlan Ty.nat → CorePlan t → CorePlan t → CorePlan t
  | app : CorePlan (Ty.arr a b) → CorePlan a → CorePlan b
  | constMap : (Fin 2 → Fin 2 → ℚ) → CorePlan (Ty.arr Ty.bool Ty.bool)
  | accVar : CorePlan t

def funPow {M : Type} (S : M → M) : Nat → M → M
  | 0, w => w
  | n + 1, w => S (funPow S n w)

def applyPlanLin {a b : Ty} (F : Sem (Ty.arr a b)) (x : Sem a) : Sem b :=
  (show Sem a →ₗ[ℝ] Sem b from F) x

def constMapLin (M : Fin 2 → Fin 2 → ℚ) : Sem (Ty.arr Ty.bool Ty.bool) :=
  { toFun := fun x => fun i => (M i 0 : ℝ) * x 0 + (M i 1 : ℝ) * x 1
    map_add' := by
      intro x y
      funext i
      change (M i 0 : ℝ) * (x 0 + y 0) + (M i 1 : ℝ) * (x 1 + y 1) =
        ((M i 0 : ℝ) * x 0 + (M i 1 : ℝ) * x 1) +
          ((M i 0 : ℝ) * y 0 + (M i 1 : ℝ) * y 1)
      ring
    map_smul' := by
      intro c x
      funext i
      change (M i 0 : ℝ) * (c * x 0) + (M i 1 : ℝ) * (c * x 1) =
        c * ((M i 0 : ℝ) * x 0 + (M i 1 : ℝ) * x 1)
      ring }

def corePlanExactAcc {t : Ty} (p : CorePlan t) (acc : Sem t) : Sem t :=
  match p with
  | CorePlan.basis v => bVec v
  | CorePlan.natBasis n => nVec n
  | CorePlan.shift q => genNatSucc (corePlanExactAcc q acc)
  | CorePlan.add q r => corePlanExactAcc q acc + corePlanExactAcc r acc
  | CorePlan.natMix s q r =>
      (corePlanExactAcc s 0) 0 • corePlanExactAcc q acc + (corePlanExactAcc s 0) 1 • corePlanExactAcc r acc
  | CorePlan.boolMix s q r =>
      (corePlanExactAcc s 0) 0 • corePlanExactAcc q acc + (corePlanExactAcc s 0) 1 • corePlanExactAcc r acc
  | CorePlan.iter cnt base step =>
      let S : Sem t → Sem t := fun w => corePlanExactAcc step w
      linCombo (fun n => funPow S n (corePlanExactAcc base 0)) (corePlanExactAcc cnt 0)
  | CorePlan.app f a => applyPlanLin (corePlanExactAcc f 0) (corePlanExactAcc a 0)
  | CorePlan.constMap M => constMapLin M
  | CorePlan.accVar => acc

def corePlanExact {t : Ty} (p : CorePlan t) : Sem t := corePlanExactAcc p 0

/-- The proved bound of a plan: the sum of the encoding bound and the rounding
    bound. -/
def corePlanBound {t : Ty} (_p : CorePlan t) (encBound rndBound : ℝ) : ℝ :=
  encBound + rndBound

theorem planExact_basis (v : Bool) : corePlanExact (CorePlan.basis v) = bVec v := rfl
theorem planExact_natBasis (n : Nat) : corePlanExact (CorePlan.natBasis n) = nVec n := rfl

inductive DecTy where
  | bool
  | nat
  | arr (arg res : DecTy)

def decTyToTy : DecTy → Ty
  | DecTy.bool => Ty.bool
  | DecTy.nat => Ty.nat
  | DecTy.arr a b => Ty.arr (decTyToTy a) (decTyToTy b)

def tyToDecTy : Ty → DecTy
  | Ty.bool => DecTy.bool
  | Ty.nat => DecTy.nat
  | Ty.arr a b => DecTy.arr (tyToDecTy a) (tyToDecTy b)

theorem decTyToTy_tyToDecTy (a : Ty) : decTyToTy (tyToDecTy a) = a := by
  induction a with
  | bool => rfl
  | nat => rfl
  | arr x y ihx ihy => simp [tyToDecTy, decTyToTy, ihx, ihy]

/-- Canonical variable-length Nat bytes: a leading 0 ends the chunk stream, a
    leading 1 continues it. -/
def natBytes : Nat → List Nat
  | n => if n < 256 then [0, n] else [1, n % 256] ++ natBytes (n / 256)
termination_by n => n
decreasing_by omega

def readNat : List Nat → Option (Nat × List Nat)
  | 0 :: b :: rest => some (b, rest)
  | 1 :: b :: rest => do
      let (n, rest') <- readNat rest
      some (b + 256 * n, rest')
  | _ => none

lemma natBytes_lt (n : Nat) (h : n < 256) : natBytes n = [0, n] := by
  rw [natBytes.eq_1]; simp [h]

lemma natBytes_ge (n : Nat) (h : ¬ n < 256) :
    natBytes n = [1, n % 256] ++ natBytes (n / 256) := by
  rw [natBytes.eq_1]; simp [h]

theorem readNat_natBytes (n : Nat) (rest : List Nat) :
    readNat (natBytes n ++ rest) = some (n, rest) := by
  induction n using Nat.strong_induction_on generalizing rest with
  | h n ih =>
      by_cases hn : n < 256
      · rw [natBytes_lt n hn]; rfl
      · rw [natBytes_ge n hn]
        have hdiv : n / 256 < n := by omega
        change (do let (m, r) <- readNat (natBytes (n / 256) ++ rest)
                   some (n % 256 + 256 * m, r)) = some (n, rest)
        rw [ih (n / 256) hdiv rest]

        simp only [Option.map, Option.bind]
        exact congrArg (fun k => some (k, rest)) (Nat.mod_add_div n 256)

theorem natBytes_readNat (n : Nat) : readNat (natBytes n) = some (n, []) := by
  simpa using readNat_natBytes n []

def encTy : DecTy → List Nat
  | DecTy.bool => [0]
  | DecTy.nat => [1]
  | DecTy.arr a b => [2] ++ encTy a ++ encTy b

def readDecTyFuel : Nat → List Nat → Option (DecTy × List Nat)
  | 0, _ => none
  | f + 1, bs =>
      match bs with
      | 0 :: rest => some (DecTy.bool, rest)
      | 1 :: rest => some (DecTy.nat, rest)
      | 2 :: rest => do
          let (a, r1) <- readDecTyFuel f rest
          let (b, r2) <- readDecTyFuel f r1
          some (DecTy.arr a b, r2)
      | _ => none

def readDecTy (bs : List Nat) : Option (DecTy × List Nat) :=
  readDecTyFuel (bs.length + 1) bs

theorem readDecTyFuel_encTy_append (d : DecTy) (rest : List Nat) :
    ∀ fuel, (encTy d).length ≤ fuel →
      readDecTyFuel fuel (encTy d ++ rest) = some (d, rest) := by
  induction d generalizing rest with
  | bool =>
      intro fuel h; cases fuel with
      | zero => simp [encTy] at h
      | succ _ => rfl
  | nat =>
      intro fuel h; cases fuel with
      | zero => simp [encTy] at h
      | succ _ => rfl
  | arr a b iha ihb =>
      intro fuel h; cases fuel with
      | zero => simp [encTy] at h
      | succ fuel =>
          simp only [encTy, List.length_append, List.length_cons, List.length_nil] at h
          have ha := iha (encTy b ++ rest) fuel (by omega)
          have hb := ihb rest fuel (by omega)
          rw [show encTy (a.arr b) ++ rest = 2 :: encTy a ++ encTy b ++ rest from rfl]
          simp [readDecTyFuel, ha, hb]

theorem readDecTy_encTy (d : DecTy) : readDecTy (encTy d) = some (d, []) := by
  unfold readDecTy
  simpa using readDecTyFuel_encTy_append d [] ((encTy d).length + 1) (by omega)

lemma int_sign_natAbs (z : ℤ) :
    (if z < 0 then -(z.natAbs : ℤ) else (z.natAbs : ℤ)) = z := by
  cases z with
  | ofNat n => simp
  | negSucc n => simp; omega

def ratBytes (q : ℚ) : List Nat :=
  (if q.num < 0 then 1 else 0) :: natBytes q.num.natAbs ++ natBytes q.den

def readRat : List Nat → Option (ℚ × List Nat)
  | s :: nbs =>
      match readNat nbs with
      | none => none
      | some (n, r1) =>
          match readNat r1 with
          | none => none
          | some (d, r2) =>
              if d = 0 then none
              else
                let num : ℤ := if s = 1 then -(n : ℤ) else (n : ℤ)
                some (Rat.divInt num (d : ℤ), r2)
  | [] => none

theorem readRat_ratBytes (q : ℚ) (rest : List Nat) :
    readRat (ratBytes q ++ rest) = some (q, rest) := by
  rw [show ratBytes q ++ rest =
    (if q.num < 0 then 1 else 0) :: (natBytes q.num.natAbs ++ (natBytes q.den ++ rest)) from by
      simp [ratBytes, List.append_assoc]]
  simp only [readRat]
  rw [readNat_natBytes]
  simp only []
  rw [readNat_natBytes]
  simp only [Rat.den_nz, ↓reduceIte]
  have hs : (if (if q.num < 0 then 1 else 0) = 1 then
        -(q.num.natAbs : ℤ) else (q.num.natAbs : ℤ)) = q.num := by
    by_cases hq : q.num < 0
    · simp only [if_pos hq, if_pos rfl]
      have := int_sign_natAbs q.num
      simpa [hq] using this
    · simp only [if_neg hq, if_neg (by decide : (0 : Nat) ≠ 1)]
      have := int_sign_natAbs q.num
      simpa [hq] using this
  rw [hs, Rat.divInt_self q]

theorem ratBytes_readRat (q : ℚ) : readRat (ratBytes q) = some (q, []) := by
  simpa using readRat_ratBytes q []

inductive RawPlan where
  | basis : Bool → RawPlan
  | natBasis : Nat → RawPlan
  | shift : RawPlan → RawPlan
  | add : RawPlan → RawPlan → RawPlan
  | natMix : RawPlan → RawPlan → RawPlan → RawPlan
  | boolMix : RawPlan → RawPlan → RawPlan → RawPlan
  | iter : RawPlan → RawPlan → RawPlan → RawPlan
  | app : Ty → RawPlan → RawPlan → RawPlan
  | constMap : (Fin 2 → Fin 2 → ℚ) → RawPlan
  | accVar : RawPlan

def rawOf : {t : Ty} → CorePlan t → RawPlan
  | _, CorePlan.basis v => RawPlan.basis v
  | _, CorePlan.natBasis n => RawPlan.natBasis n
  | _, CorePlan.shift p => RawPlan.shift (rawOf p)
  | _, CorePlan.add p q => RawPlan.add (rawOf p) (rawOf q)
  | _, CorePlan.natMix s p q => RawPlan.natMix (rawOf s) (rawOf p) (rawOf q)
  | _, CorePlan.boolMix s p q => RawPlan.boolMix (rawOf s) (rawOf p) (rawOf q)
  | _, CorePlan.iter c b s => RawPlan.iter (rawOf c) (rawOf b) (rawOf s)
  | _, CorePlan.app (a := a) f x => RawPlan.app a (rawOf f) (rawOf x)
  | _, CorePlan.constMap M => RawPlan.constMap M
  | _, CorePlan.accVar => RawPlan.accVar

def encodeRaw : RawPlan → List Nat
  | RawPlan.basis v => [10, if v then 1 else 0]
  | RawPlan.natBasis n => [11] ++ natBytes n
  | RawPlan.shift p => [12] ++ encodeRaw p
  | RawPlan.add p q => [13] ++ encodeRaw p ++ encodeRaw q
  | RawPlan.natMix s p q => [14] ++ encodeRaw s ++ encodeRaw p ++ encodeRaw q
  | RawPlan.boolMix s p q => [15] ++ encodeRaw s ++ encodeRaw p ++ encodeRaw q
  | RawPlan.iter c b s => [17] ++ encodeRaw c ++ encodeRaw b ++ encodeRaw s
  | RawPlan.app a f x => [16] ++ encTy (tyToDecTy a) ++ encodeRaw f ++ encodeRaw x
  | RawPlan.constMap M =>
      [19] ++ ratBytes (M 0 0) ++ ratBytes (M 0 1) ++ ratBytes (M 1 0) ++ ratBytes (M 1 1)
  | RawPlan.accVar => [18]

def encodeCorePlan {t : Ty} (p : CorePlan t) : List Nat := encodeRaw (rawOf p)

/-- Fuel-bounded untyped decoding, returning the plan and remaining bytes. -/
def decodeRawFuel : Nat → List Nat → Option (RawPlan × List Nat)
  | 0, _ => none
  | f + 1, bs =>
      match bs with
      | 10 :: 0 :: rest => some (RawPlan.basis false, rest)
      | 10 :: 1 :: rest => some (RawPlan.basis true, rest)
      | 10 :: _ :: _ => none
      | 11 :: nbs => (readNat nbs).map (fun q => (RawPlan.natBasis q.1, q.2))
      | 12 :: rest =>
          (decodeRawFuel f rest).map (fun r1 => (RawPlan.shift r1.1, r1.2))
      | 13 :: rest =>
          (decodeRawFuel f rest).bind (fun r1 =>
            (decodeRawFuel f r1.2).map (fun r2 => (RawPlan.add r1.1 r2.1, r2.2)))
      | 14 :: rest =>
          (decodeRawFuel f rest).bind (fun r1 =>
            (decodeRawFuel f r1.2).bind (fun r2 =>
              (decodeRawFuel f r2.2).map (fun r3 =>
                (RawPlan.natMix r1.1 r2.1 r3.1, r3.2))))
      | 15 :: rest =>
          (decodeRawFuel f rest).bind (fun r1 =>
            (decodeRawFuel f r1.2).bind (fun r2 =>
              (decodeRawFuel f r2.2).map (fun r3 =>
                (RawPlan.boolMix r1.1 r2.1 r3.1, r3.2))))
      | 17 :: rest =>
          (decodeRawFuel f rest).bind (fun r1 =>
            (decodeRawFuel f r1.2).bind (fun r2 =>
              (decodeRawFuel f r2.2).map (fun r3 =>
                (RawPlan.iter r1.1 r2.1 r3.1, r3.2))))
      | 16 :: rest =>
          (readDecTyFuel f rest).bind (fun d =>
            (decodeRawFuel f d.2).bind (fun r1 =>
              (decodeRawFuel f r1.2).map (fun r2 =>
                (RawPlan.app (decTyToTy d.1) r1.1 r2.1, r2.2))))
      | 19 :: rest =>
          (readRat rest).bind (fun q00 =>
            (readRat q00.2).bind (fun q01 =>
              (readRat q01.2).bind (fun q10 =>
                (readRat q10.2).map (fun q11 =>
                  (RawPlan.constMap (fun i j =>
                    match i, j with
                    | 0, 0 => q00.1 | 0, 1 => q01.1 | 1, 0 => q10.1 | _, _ => q11.1), q11.2)))))
      | 18 :: rest => some (RawPlan.accVar, rest)
      | _ => none

def decodeRaw (bs : List Nat) : Option (RawPlan × List Nat) :=
  decodeRawFuel (bs.length + 1) bs

def checkRaw : (t : Ty) → RawPlan → Option (CorePlan t)
  | Ty.bool, RawPlan.basis v => some (CorePlan.basis v)
  | Ty.nat, RawPlan.natBasis n => some (CorePlan.natBasis n)
  | Ty.nat, RawPlan.shift p => do
      let p' <- checkRaw Ty.nat p
      some (CorePlan.shift p')
  | Ty.nat, RawPlan.add p q => do
      let p' <- checkRaw Ty.nat p
      let q' <- checkRaw Ty.nat q
      some (CorePlan.add p' q')
  | Ty.nat, RawPlan.natMix s p q => do
      let s' <- checkRaw Ty.bool s
      let p' <- checkRaw Ty.nat p
      let q' <- checkRaw Ty.nat q
      some (CorePlan.natMix s' p' q')
  | Ty.bool, RawPlan.boolMix s p q => do
      let s' <- checkRaw Ty.bool s
      let p' <- checkRaw Ty.bool p
      let q' <- checkRaw Ty.bool q
      some (CorePlan.boolMix s' p' q')
  | _, RawPlan.iter c b s => do
      let c' <- checkRaw Ty.nat c
      let b' <- checkRaw _ b
      let s' <- checkRaw _ s
      some (CorePlan.iter c' b' s')
  | _, RawPlan.app a f x => do
      let f' <- checkRaw (Ty.arr a _) f
      let x' <- checkRaw a x
      some (CorePlan.app f' x')
  | Ty.arr Ty.bool Ty.bool, RawPlan.constMap M => some (CorePlan.constMap M)
  | _, RawPlan.accVar => some CorePlan.accVar
  | _, _ => none

/-- Total core-plan decoder bounded by the remaining byte count. -/
def decodeCorePlan (t : Ty) (bs : List Nat) : Option (CorePlan t) :=
  match decodeRaw bs with
  | some (r, []) => checkRaw t r
  | _ => none

theorem decodeRawFuel_encodeRaw_append (r : RawPlan) (rest : List Nat) :
    ∀ fuel, (encodeRaw r).length ≤ fuel →
      decodeRawFuel fuel (encodeRaw r ++ rest) = some (r, rest) := by
  induction r generalizing rest with
  | basis v =>
      intro fuel h; cases fuel with
      | zero => simp [encodeRaw] at h
      | succ _ => cases v <;> rfl
  | natBasis n =>
      intro fuel h; cases fuel with
      | zero => simp [encodeRaw] at h
      | succ _ =>
          rw [show encodeRaw (RawPlan.natBasis n) ++ rest = 11 :: natBytes n ++ rest from rfl]
          rw [show decodeRawFuel (_ + 1) (11 :: natBytes n ++ rest) =
              (readNat (natBytes n ++ rest)).map (fun q => (RawPlan.natBasis q.1, q.2)) from rfl]
          rw [readNat_natBytes]
          rfl
  | shift p ih =>
      intro fuel h; cases fuel with
      | zero => simp [encodeRaw] at h
      | succ fuel =>
          simp only [encodeRaw, List.length_append, List.length_cons, List.length_nil] at h
          rw [show encodeRaw (RawPlan.shift p) ++ rest = 12 :: (encodeRaw p ++ rest) from rfl]
          rw [show decodeRawFuel (fuel + 1) (12 :: (encodeRaw p ++ rest)) =
              (decodeRawFuel fuel (encodeRaw p ++ rest)).map
                (fun q => (RawPlan.shift q.1, q.2)) from rfl]
          rw [ih rest fuel (by omega)]
          simp only [Option.map, Option.bind]
  | add p q ihp ihq =>
      intro fuel h; cases fuel with
      | zero => simp [encodeRaw] at h
      | succ fuel =>
          simp only [encodeRaw, List.length_append, List.length_cons, List.length_nil] at h
          rw [show encodeRaw (RawPlan.add p q) ++ rest =
              13 :: (encodeRaw p ++ (encodeRaw q ++ rest)) from by simp [encodeRaw, List.append_assoc]]
          rw [show decodeRawFuel (fuel + 1) (13 :: (encodeRaw p ++ (encodeRaw q ++ rest))) =
              (decodeRawFuel fuel (encodeRaw p ++ (encodeRaw q ++ rest))).bind
                (fun r1 => (decodeRawFuel fuel r1.2).map
                  (fun r2 => (RawPlan.add r1.1 r2.1, r2.2))) from rfl]
          rw [ihp (encodeRaw q ++ rest) fuel (by omega)]

          simp only [Option.map, Option.bind]
          rw [ihq rest fuel (by omega)]
  | natMix s p q ihs ihp ihq =>
      intro fuel h; cases fuel with
      | zero => simp [encodeRaw] at h
      | succ fuel =>
          simp only [encodeRaw, List.length_append, List.length_cons, List.length_nil] at h
          rw [show encodeRaw (RawPlan.natMix s p q) ++ rest =
              14 :: (encodeRaw s ++ (encodeRaw p ++ (encodeRaw q ++ rest))) from by simp [encodeRaw, List.append_assoc]]
          rw [show decodeRawFuel (fuel + 1) (14 :: (encodeRaw s ++ (encodeRaw p ++ (encodeRaw q ++ rest)))) =
              (decodeRawFuel fuel (encodeRaw s ++ (encodeRaw p ++ (encodeRaw q ++ rest)))).bind
                (fun r1 => (decodeRawFuel fuel r1.2).bind
                  (fun r2 => (decodeRawFuel fuel r2.2).map
                    (fun r3 => (RawPlan.natMix r1.1 r2.1 r3.1, r3.2)))) from rfl]
          rw [ihs (encodeRaw p ++ (encodeRaw q ++ rest)) fuel (by omega)]

          simp only [Option.map, Option.bind]
          rw [ihp (encodeRaw q ++ rest) fuel (by omega)]
          simp only [Option.map, Option.bind]
          rw [ihq rest fuel (by omega)]
  | boolMix s p q ihs ihp ihq =>
      intro fuel h; cases fuel with
      | zero => simp [encodeRaw] at h
      | succ fuel =>
          simp only [encodeRaw, List.length_append, List.length_cons, List.length_nil] at h
          rw [show encodeRaw (RawPlan.boolMix s p q) ++ rest =
              15 :: (encodeRaw s ++ (encodeRaw p ++ (encodeRaw q ++ rest))) from by simp [encodeRaw, List.append_assoc]]
          rw [show decodeRawFuel (fuel + 1) (15 :: (encodeRaw s ++ (encodeRaw p ++ (encodeRaw q ++ rest)))) =
              (decodeRawFuel fuel (encodeRaw s ++ (encodeRaw p ++ (encodeRaw q ++ rest)))).bind
                (fun r1 => (decodeRawFuel fuel r1.2).bind
                  (fun r2 => (decodeRawFuel fuel r2.2).map
                    (fun r3 => (RawPlan.boolMix r1.1 r2.1 r3.1, r3.2)))) from rfl]
          rw [ihs (encodeRaw p ++ (encodeRaw q ++ rest)) fuel (by omega)]

          simp only [Option.map, Option.bind]
          rw [ihp (encodeRaw q ++ rest) fuel (by omega)]
          simp only [Option.map, Option.bind]
          rw [ihq rest fuel (by omega)]
  | iter c b s ihc ihb ihs =>
      intro fuel h; cases fuel with
      | zero => simp [encodeRaw] at h
      | succ fuel =>
          simp only [encodeRaw, List.length_append, List.length_cons, List.length_nil] at h
          rw [show encodeRaw (RawPlan.iter c b s) ++ rest =
              17 :: (encodeRaw c ++ (encodeRaw b ++ (encodeRaw s ++ rest))) from by simp [encodeRaw, List.append_assoc]]
          rw [show decodeRawFuel (fuel + 1) (17 :: (encodeRaw c ++ (encodeRaw b ++ (encodeRaw s ++ rest)))) =
              (decodeRawFuel fuel (encodeRaw c ++ (encodeRaw b ++ (encodeRaw s ++ rest)))).bind
                (fun r1 => (decodeRawFuel fuel r1.2).bind
                  (fun r2 => (decodeRawFuel fuel r2.2).map
                    (fun r3 => (RawPlan.iter r1.1 r2.1 r3.1, r3.2)))) from rfl]
          rw [ihc (encodeRaw b ++ (encodeRaw s ++ rest)) fuel (by omega)]

          simp only [Option.map, Option.bind]
          rw [ihb (encodeRaw s ++ rest) fuel (by omega)]
          simp only [Option.map, Option.bind]
          rw [ihs rest fuel (by omega)]
  | app a f x ihf ihx =>
      intro fuel h; cases fuel with
      | zero => simp [encodeRaw] at h
      | succ fuel =>
          simp only [encodeRaw, List.length_append, List.length_cons, List.length_nil] at h
          rw [show encodeRaw (RawPlan.app a f x) ++ rest =
              16 :: (encTy (tyToDecTy a) ++ (encodeRaw f ++ (encodeRaw x ++ rest))) from by simp [encodeRaw, List.append_assoc]]
          rw [show decodeRawFuel (fuel + 1) (16 :: (encTy (tyToDecTy a) ++ (encodeRaw f ++ (encodeRaw x ++ rest)))) =
              (readDecTyFuel fuel (encTy (tyToDecTy a) ++ (encodeRaw f ++ (encodeRaw x ++ rest)))).bind
                (fun d => (decodeRawFuel fuel d.2).bind
                  (fun r1 => (decodeRawFuel fuel r1.2).map
                    (fun r2 => (RawPlan.app (decTyToTy d.1) r1.1 r2.1, r2.2)))) from rfl]
          rw [readDecTyFuel_encTy_append (tyToDecTy a)
            (encodeRaw f ++ (encodeRaw x ++ rest)) fuel (by omega)]
          simp only [Option.bind]
          rw [ihf (encodeRaw x ++ rest) fuel (by omega)]
          simp only [Option.map, Option.bind]
          rw [ihx rest fuel (by omega)]
          rw [decTyToTy_tyToDecTy]
  | constMap M =>
      intro fuel h; cases fuel with
      | zero => simp [encodeRaw] at h
      | succ _ =>
          rw [show encodeRaw (RawPlan.constMap M) ++ rest =
              19 :: (ratBytes (M 0 0) ++ (ratBytes (M 0 1) ++
                (ratBytes (M 1 0) ++ (ratBytes (M 1 1) ++ rest)))) from by simp [encodeRaw, List.append_assoc]]
          rw [show decodeRawFuel (_ + 1) (19 :: (ratBytes (M 0 0) ++ (ratBytes (M 0 1) ++
                (ratBytes (M 1 0) ++ (ratBytes (M 1 1) ++ rest))))) =
              (readRat (ratBytes (M 0 0) ++ (ratBytes (M 0 1) ++
                (ratBytes (M 1 0) ++ (ratBytes (M 1 1) ++ rest))))).bind (fun q00 =>
                (readRat q00.2).bind (fun q01 =>
                  (readRat q01.2).bind (fun q10 =>
                    (readRat q10.2).map (fun q11 =>
                      (RawPlan.constMap (fun i j =>
                        match i, j with
                        | 0, 0 => q00.1 | 0, 1 => q01.1 | 1, 0 => q10.1 | _, _ => q11.1),
                        q11.2))))) from rfl]
          rw [readRat_ratBytes]
          simp only [Option.bind]
          rw [readRat_ratBytes]
          simp only [Option.bind]
          rw [readRat_ratBytes]
          simp only [Option.bind]
          rw [readRat_ratBytes]
          simp only [Option.map]
          rw [show (fun i j => match i, j with
                | 0, 0 => M 0 0 | 0, 1 => M 0 1 | 1, 0 => M 1 0 | _, _ => M 1 1) = M from by
              funext i j
              fin_cases i <;> fin_cases j <;> rfl]
  | accVar =>
      intro fuel h; cases fuel with
      | zero => simp [encodeRaw] at h
      | succ _ => rfl

theorem decodeRaw_encodeRaw (r : RawPlan) :
    decodeRaw (encodeRaw r) = some (r, []) := by
  unfold decodeRaw
  simpa using decodeRawFuel_encodeRaw_append r [] ((encodeRaw r).length + 1) (by omega)

theorem checkRaw_rawOf {t : Ty} (p : CorePlan t) : checkRaw t (rawOf p) = some p := by
  induction p with
  | basis v => rfl
  | natBasis n => rfl
  | shift p ih => simp [rawOf, checkRaw, ih]
  | add p q ihp ihq => simp [rawOf, checkRaw, ihp, ihq]
  | natMix s p q ihs ihp ihq => simp [rawOf, checkRaw, ihs, ihp, ihq]
  | boolMix s p q ihs ihp ihq => simp [rawOf, checkRaw, ihs, ihp, ihq]
  | iter c b s ihc ihb ihs => simp [rawOf, checkRaw, ihc, ihb, ihs]
  | app f x ihf ihx => simp [rawOf, checkRaw, ihf, ihx]
  | constMap M => rfl
  | accVar => simp [checkRaw, rawOf]

theorem decodeCorePlan_encode {t : Ty} (p : CorePlan t) :
    decodeCorePlan t (encodeCorePlan p) = some p := by
  unfold decodeCorePlan encodeCorePlan
  rw [decodeRaw_encodeRaw]
  exact checkRaw_rawOf p

abbrev ExecSem : Ty → Type
  | Ty.bool => Fin 2 → ℝ
  | Ty.nat => Finsupp Nat ℝ
  | Ty.arr a b => ExecSem a → ExecSem b

def roundNat (R : ℝ → ℝ) (f : Finsupp Nat ℝ) : Finsupp Nat ℝ :=
  f.support.sum (fun n => Finsupp.single n (R (f n)))

lemma roundNat_apply_mem (R : ℝ → ℝ) (f : Finsupp Nat ℝ) {i : Nat} (hi : i ∈ f.support) :
    roundNat R f i = R (f i) := by
  simp [roundNat, Finsupp.finset_sum_apply, Finsupp.single_apply, hi]

lemma roundNat_apply_not_mem (R : ℝ → ℝ) (f : Finsupp Nat ℝ) {i : Nat} (hi : i ∉ f.support) :
    roundNat R f i = 0 := by
  simp [roundNat, Finsupp.finset_sum_apply, Finsupp.single_apply, hi]

lemma roundNat_support_subset (R : ℝ → ℝ) (f : Finsupp Nat ℝ) :
    (roundNat R f).support ⊆ f.support := by
  intro i hi
  by_contra h
  rw [Finsupp.mem_support_iff] at hi
  exact hi (roundNat_apply_not_mem R f h)

lemma roundNat_err (R : ℝ → ℝ) (eps : ℝ) (hR : ∀ x : ℝ, |R x - x| ≤ eps)
    (f : Finsupp Nat ℝ) (i : Nat) :
    |roundNat R f i - f i| ≤ eps := by
  have heps : 0 ≤ eps := le_trans (abs_nonneg (R 0 - 0)) (by simpa using hR 0)
  by_cases hi : i ∈ f.support
  · rw [roundNat_apply_mem R f hi]
    exact hR (f i)
  · rw [roundNat_apply_not_mem R f hi, Finsupp.not_mem_support_iff.mp hi]
    simpa using heps

lemma roundNat_approx (R : ℝ → ℝ) (eps e : ℝ) (hR : ∀ x : ℝ, |R x - x| ≤ eps)
    (f g : Finsupp Nat ℝ) (hfg : ∀ i : Nat, |f i - g i| ≤ e) (i : Nat) :
    |roundNat R f i - g i| ≤ eps + e := by
  calc |roundNat R f i - g i|
      = |(roundNat R f i - f i) + (f i - g i)| := by ring_nf
    _ ≤ |roundNat R f i - f i| + |f i - g i| := abs_add _ _
    _ ≤ eps + e := add_le_add (roundNat_err R eps hR f i) (hfg i)

def zeroExec : (t : Ty) → ExecSem t
  | Ty.bool => fun _ => 0
  | Ty.nat => 0
  | Ty.arr _ b => fun _ => zeroExec b

def addExec (R : ℝ → ℝ) : {t : Ty} → ExecSem t → ExecSem t → ExecSem t
  | Ty.bool, x, y => fun i => R (x i + y i)
  | Ty.nat, x, y => roundNat R (x + y)
  | Ty.arr _ _, f, g => fun a => addExec R (f a) (g a)

def smulExec (R : ℝ → ℝ) : {t : Ty} → ℝ → ExecSem t → ExecSem t
  | Ty.bool, c, x => fun i => R (c * x i)
  | Ty.nat, c, x => roundNat R (c • x)
  | Ty.arr _ _, c, f => fun a => smulExec R c (f a)

def sumExec (R : ℝ → ℝ) {t : Ty} : List (ExecSem t) → ExecSem t
  | [] => zeroExec t
  | x :: xs => addExec R x (sumExec R xs)

/-- Sorts active support indices before folding so rounded addition order is deterministic. -/
def linComboExec (R : ℝ → ℝ) {t : Ty} (V : Nat → ExecSem t) (cnt : Finsupp Nat ℝ) : ExecSem t :=
  sumExec R ((cnt.support.sort (· ≤ ·)).map (fun n => smulExec R (cnt n) (V n)))

def constMapExec (R : ℝ → ℝ) (M : Fin 2 → Fin 2 → ℚ) : (Fin 2 → ℝ) → (Fin 2 → ℝ) :=
  fun x i => R (R (R (M i 0 : ℝ) * x 0) + R (R (M i 1 : ℝ) * x 1))

def corePlanExecAcc (R : ℝ → ℝ) : {t : Ty} → CorePlan t → ExecSem t → ExecSem t
  | _, CorePlan.basis v, _ => fun i => R (bVec v i)
  | _, CorePlan.natBasis n, _ => roundNat R (nVec n)
  | _, CorePlan.shift q, acc => genNatSucc (corePlanExecAcc R q acc)
  | _, CorePlan.add q r, acc => addExec R (corePlanExecAcc R q acc) (corePlanExecAcc R r acc)
  | _, CorePlan.natMix s q r, acc =>
      let sv := corePlanExecAcc R s (zeroExec Ty.bool)
      addExec R (smulExec R (sv 0) (corePlanExecAcc R q acc))
                (smulExec R (sv 1) (corePlanExecAcc R r acc))
  | _, CorePlan.boolMix s q r, acc =>
      let sv := corePlanExecAcc R s (zeroExec Ty.bool)
      addExec R (smulExec R (sv 0) (corePlanExecAcc R q acc))
                (smulExec R (sv 1) (corePlanExecAcc R r acc))
  | _, CorePlan.iter cnt base step, _ =>
      let S : ExecSem _ → ExecSem _ := fun w => corePlanExecAcc R step w
      linComboExec R (fun n => funPow S n (corePlanExecAcc R base (zeroExec _)))
        (corePlanExecAcc R cnt (zeroExec Ty.nat))
  | _, CorePlan.app f a, _ =>
      corePlanExecAcc R f (zeroExec _) (corePlanExecAcc R a (zeroExec _))
  | _, CorePlan.constMap M, _ => constMapExec R M
  | _, CorePlan.accVar, acc => acc

/-- Execute a `CorePlan` step by step under the per-operation rounding operator `R`. -/
def corePlanExec (R : ℝ → ℝ) {t : Ty} (p : CorePlan t) : ExecSem t :=
  corePlanExecAcc R p (zeroExec t)

abbrev NatBound : Ty → Type
  | Ty.bool => Unit
  | Ty.nat => Nat
  | Ty.arr a b => NatBound a → NatBound b

def maxIdxZero : (t : Ty) → NatBound t
  | Ty.bool => ()
  | Ty.nat => 0
  | Ty.arr _ b => fun _ => maxIdxZero b

def maxIdxJoin : {t : Ty} → NatBound t → NatBound t → NatBound t
  | Ty.bool, _, _ => ()
  | Ty.nat, m, n => max m n
  | Ty.arr _ _, f, g => fun x => maxIdxJoin (f x) (g x)

def maxIdxOf : {t : Ty} → CorePlan t → NatBound t → NatBound t
  | _, CorePlan.basis _, _ => ()
  | _, CorePlan.natBasis n, _ => n
  | _, CorePlan.shift q, acc => maxIdxOf q acc + 1
  | _, CorePlan.add q r, acc => max (maxIdxOf q acc) (maxIdxOf r acc)
  | _, CorePlan.natMix _ q r, acc => max (maxIdxOf q acc) (maxIdxOf r acc)
  | _, CorePlan.boolMix _ _ _, _ => ()
  | _, CorePlan.iter cnt base step, _ =>
      let N := maxIdxOf cnt 0
      let b := maxIdxOf base (maxIdxZero _)
      let S := fun m => maxIdxOf step m
      (List.range (N + 1)).foldl (fun acc n => maxIdxJoin acc (funPow S n b)) (maxIdxZero _)
  | _, CorePlan.app f x, _ => maxIdxOf f (maxIdxZero _) (maxIdxOf x (maxIdxZero _))
  | _, CorePlan.constMap _, _ => fun _ => ()
  | _, CorePlan.accVar, acc => acc

def NatBoundLe : {t : Ty} → NatBound t → NatBound t → Prop
  | Ty.bool, _, _ => True
  | Ty.nat, m, n => m ≤ n
  | Ty.arr _ _, f, g => ∀ x, NatBoundLe (f x) (g x)

lemma natBoundLe_refl {t : Ty} (b : NatBound t) : NatBoundLe b b := by
  induction t with
  | bool => trivial
  | nat => exact le_refl _
  | arr _ _ _ ihb => intro x; exact ihb _

lemma natBoundLe_trans {t : Ty} {a b c : NatBound t}
    (hab : NatBoundLe a b) (hbc : NatBoundLe b c) : NatBoundLe a c := by
  induction t with
  | bool => trivial
  | nat => exact le_trans hab hbc
  | arr _ _ _ ihb => intro x; exact ihb (hab x) (hbc x)

lemma natBoundLe_join_left {t : Ty} (a b : NatBound t) :
    NatBoundLe a (maxIdxJoin a b) := by
  induction t with
  | bool => trivial
  | nat => exact le_max_left a b
  | arr _ _ _ ihb => intro x; exact ihb (a x) (b x)

lemma natBoundLe_join_right {t : Ty} (a b : NatBound t) :
    NatBoundLe b (maxIdxJoin a b) := by
  induction t with
  | bool => trivial
  | nat => exact le_max_right a b
  | arr _ _ _ ihb => intro x; exact ihb (a x) (b x)

lemma natBoundLe_foldl_init {t : Ty} (L : List Nat) (f : Nat → NatBound t) (init : NatBound t) :
    NatBoundLe init (L.foldl (fun acc n => maxIdxJoin acc (f n)) init) := by
  induction L generalizing init with
  | nil => exact natBoundLe_refl init
  | cons x xs ih =>
      exact natBoundLe_trans (natBoundLe_join_left init (f x)) (ih (maxIdxJoin init (f x)))

lemma natBoundLe_foldl_mem {t : Ty} (L : List Nat) (f : Nat → NatBound t) (init : NatBound t)
    {n : Nat} (hn : n ∈ L) :
    NatBoundLe (f n) (L.foldl (fun acc k => maxIdxJoin acc (f k)) init) := by
  induction L generalizing init with
  | nil => cases hn
  | cons x xs ih =>
      rcases List.mem_cons.mp hn with rfl | hxs
      · exact natBoundLe_trans (natBoundLe_join_right init (f n))
          (natBoundLe_foldl_init xs f (maxIdxJoin init (f n)))
      · exact ih (maxIdxJoin init (f x)) hxs

def HasMaxIdxExec : {t : Ty} → ExecSem t → NatBound t → Prop
  | Ty.bool, _, _ => True
  | Ty.nat, x, b => ∀ n ∈ x.support, n ≤ b
  | Ty.arr _ _, f, bf => ∀ x bx, HasMaxIdxExec x bx → HasMaxIdxExec (f x) (bf bx)

lemma natBoundLe_join_le {t : Ty} {a b : NatBound t} (h : NatBoundLe a b) :
    NatBoundLe (maxIdxJoin a b) b := by
  induction t with
  | bool => trivial
  | nat => exact max_le h (le_refl b)
  | arr _ _ _ ihb => intro x; exact ihb (h x)

lemma natBoundLe_join_zero_self {t : Ty} (b : NatBound t) :
    NatBoundLe (maxIdxJoin b (maxIdxJoin (maxIdxZero t) b)) (maxIdxJoin (maxIdxZero t) b) := by
  induction t with
  | bool => trivial
  | nat => exact max_le (le_max_right (0 : Nat) b) (le_refl (max (0 : Nat) b))
  | arr _ _ _ ihb => intro x; exact ihb (b x)

def HasMaxIdxSem : {t : Ty} → Sem t → NatBound t → Prop
  | Ty.bool, _, _ => True
  | Ty.nat, x, b => ∀ n ∈ (show Finsupp Nat ℝ from x).support, n ≤ b
  | Ty.arr _ _, f, bf => ∀ x bx, HasMaxIdxSem x bx → HasMaxIdxSem (applyPlanLin f x) (bf bx)

lemma hasMaxIdxExec_mono {t : Ty} {x : ExecSem t} {b1 b2 : NatBound t}
    (hx : HasMaxIdxExec x b1) (hle : NatBoundLe b1 b2) : HasMaxIdxExec x b2 := by
  induction t with
  | bool => trivial
  | nat => intro n hn; exact le_trans (hx n hn) hle
  | arr _ _ _ ihb => intro a ba ha; exact ihb (hx a ba ha) (hle ba)

lemma hasMaxIdxSem_mono {t : Ty} {x : Sem t} {b1 b2 : NatBound t}
    (hx : HasMaxIdxSem x b1) (hle : NatBoundLe b1 b2) : HasMaxIdxSem x b2 := by
  induction t with
  | bool => trivial
  | nat => intro n hn; exact le_trans (hx n hn) hle
  | arr _ _ _ ihb => intro a ba ha; exact ihb (hx a ba ha) (hle ba)

lemma hasMaxIdxExec_zero (t : Ty) : HasMaxIdxExec (zeroExec t) (maxIdxZero t) := by
  induction t with
  | bool => trivial
  | nat => intro n hn; simp [zeroExec] at hn
  | arr _ _ _ ihb => intro _ _ _; exact ihb

lemma hasMaxIdxSem_zero (t : Ty) : HasMaxIdxSem (0 : Sem t) (maxIdxZero t) := by
  induction t with
  | bool => trivial
  | nat =>
      intro n hn
      have h0 : (show Finsupp Nat ℝ from (0 : Sem Ty.nat)) = 0 := rfl
      rw [h0] at hn
      simp at hn
  | arr _ _ _ ihb =>
      intro x _ _
      change HasMaxIdxSem (0 : Sem _) (maxIdxZero _)
      exact ihb

lemma hasMaxIdxExec_add (R : ℝ → ℝ) {t : Ty} {x y : ExecSem t} {bx by_ : NatBound t}
    (hx : HasMaxIdxExec x bx) (hy : HasMaxIdxExec y by_) :
    HasMaxIdxExec (addExec R x y) (maxIdxJoin bx by_) := by
  induction t with
  | bool => trivial
  | nat =>
      intro n hn
      have h1 : n ∈ (x + y).support := roundNat_support_subset R (x + y) hn
      have h2 := Finsupp.support_add h1
      rcases Finset.mem_union.mp h2 with hx' | hy'
      · exact le_trans (hx n hx') (le_max_left _ _)
      · exact le_trans (hy n hy') (le_max_right _ _)
  | arr _ _ _ ihb =>
      intro a ba ha
      exact ihb (hx a ba ha) (hy a ba ha)

lemma hasMaxIdxSem_add {t : Ty} {x y : Sem t} {bx by_ : NatBound t}
    (hx : HasMaxIdxSem x bx) (hy : HasMaxIdxSem y by_) :
    HasMaxIdxSem (x + y) (maxIdxJoin bx by_) := by
  induction t with
  | bool => trivial
  | nat =>
      intro n hn
      have hadd : (show Finsupp Nat ℝ from x + y) =
          (show Finsupp Nat ℝ from x) + (show Finsupp Nat ℝ from y) := rfl
      rw [hadd] at hn
      rcases Finset.mem_union.mp (Finsupp.support_add hn) with hx' | hy'
      · exact le_trans (hx n hx') (le_max_left _ _)
      · exact le_trans (hy n hy') (le_max_right _ _)
  | arr _ _ _ ihb =>
      intro a ba ha
      change HasMaxIdxSem (applyPlanLin x a + applyPlanLin y a) (maxIdxJoin (bx ba) (by_ ba))
      exact ihb (hx a ba ha) (hy a ba ha)

lemma hasMaxIdxExec_smul (R : ℝ → ℝ) {t : Ty} (c : ℝ) {x : ExecSem t} {bx : NatBound t}
    (hx : HasMaxIdxExec x bx) : HasMaxIdxExec (smulExec R c x) bx := by
  induction t with
  | bool => trivial
  | nat =>
      intro n hn
      have h1 : n ∈ (c • x).support := roundNat_support_subset R (c • x) hn
      exact hx n (Finsupp.support_smul h1)
  | arr _ _ _ ihb =>
      intro a ba ha
      exact ihb (hx a ba ha)

lemma hasMaxIdxSem_smul {t : Ty} (c : ℝ) {x : Sem t} {bx : NatBound t}
    (hx : HasMaxIdxSem x bx) : HasMaxIdxSem (c • x) bx := by
  induction t with
  | bool => trivial
  | nat =>
      intro n hn
      have hsm : (show Finsupp Nat ℝ from c • x) = c • (show Finsupp Nat ℝ from x) := rfl
      rw [hsm] at hn
      exact hx n (Finsupp.support_smul hn)
  | arr _ _ _ ihb =>
      intro a ba ha
      change HasMaxIdxSem (c • applyPlanLin x a) (bx ba)
      exact ihb (hx a ba ha)

lemma hasMaxIdxExec_sumExec (R : ℝ → ℝ) {t : Ty} (xs : List (ExecSem t)) (b : NatBound t)
    (hxs : ∀ x ∈ xs, HasMaxIdxExec x b) :
    HasMaxIdxExec (sumExec R xs) (maxIdxJoin (maxIdxZero t) b) := by
  induction xs with
  | nil => exact hasMaxIdxExec_mono (hasMaxIdxExec_zero t) (natBoundLe_join_left _ _)
  | cons x rest ih =>
      have hx : HasMaxIdxExec x b := hxs x List.mem_cons_self
      have hr : HasMaxIdxExec (sumExec R rest) (maxIdxJoin (maxIdxZero t) b) :=
        ih (fun y hy => hxs y (List.mem_cons_of_mem x hy))
      have hadd := hasMaxIdxExec_add R hx hr
      exact hasMaxIdxExec_mono hadd (natBoundLe_join_zero_self b)

lemma hasMaxIdxSem_finset_sum {t : Ty} {ι : Type} (s : Finset ι) (f : ι → Sem t) (b : NatBound t)
    (hf : ∀ i ∈ s, HasMaxIdxSem (f i) b) :
    HasMaxIdxSem (∑ i ∈ s, f i) (maxIdxJoin (maxIdxZero t) b) := by
  classical
  induction s using Finset.induction_on with
  | empty =>
      simp only [Finset.sum_empty]
      exact hasMaxIdxSem_mono (hasMaxIdxSem_zero t) (natBoundLe_join_left _ _)
  | @insert a s ha ih =>
      rw [Finset.sum_insert ha]
      have hfa := hf a (Finset.mem_insert_self a s)
      have hs := ih (fun i hi => hf i (Finset.mem_insert_of_mem hi))
      exact hasMaxIdxSem_mono (hasMaxIdxSem_add hfa hs) (natBoundLe_join_zero_self b)

lemma hasMaxIdxExec_funPow {t : Ty} (S : ExecSem t → ExecSem t) (Sb : NatBound t → NatBound t)
    (hS : ∀ w b, HasMaxIdxExec w b → HasMaxIdxExec (S w) (Sb b))
    (base : ExecSem t) (bb : NatBound t) (hbase : HasMaxIdxExec base bb) :
    ∀ n : Nat, HasMaxIdxExec (funPow S n base) (funPow Sb n bb) := by
  intro n
  induction n with
  | zero => exact hbase
  | succ k ih => exact hS _ _ ih

lemma hasMaxIdxSem_funPow {t : Ty} (S : Sem t → Sem t) (Sb : NatBound t → NatBound t)
    (hS : ∀ w b, HasMaxIdxSem w b → HasMaxIdxSem (S w) (Sb b))
    (base : Sem t) (bb : NatBound t) (hbase : HasMaxIdxSem base bb) :
    ∀ n : Nat, HasMaxIdxSem (funPow S n base) (funPow Sb n bb) := by
  intro n
  induction n with
  | zero => exact hbase
  | succ k ih => exact hS _ _ ih

lemma corePlanExecAcc_hasMaxIdx (R : ℝ → ℝ) {t : Ty} (p : CorePlan t)
    (acc : ExecSem t) (ba : NatBound t) (hacc : HasMaxIdxExec acc ba) :
    HasMaxIdxExec (corePlanExecAcc R p acc) (maxIdxOf p ba) := by
  induction p with
  | basis _ => trivial
  | natBasis n =>
      intro m hm
      have h1 : m ∈ (nVec n).support := roundNat_support_subset R (nVec n) hm
      have h2 := Finsupp.support_single_subset h1
      simp only [Finset.mem_singleton] at h2
      change m ≤ n
      omega
  | shift q ih =>
      intro m hm
      have h1 := Finsupp.mapDomain_support hm
      rcases Finset.mem_image.mp h1 with ⟨k, hk, rfl⟩
      exact Nat.succ_le_succ (ih acc ba hacc k hk)
  | add q r ihq ihr =>
      exact hasMaxIdxExec_add R (ihq acc ba hacc) (ihr acc ba hacc)
  | natMix _ q r _ ihq ihr =>
      exact hasMaxIdxExec_add R
        (hasMaxIdxExec_smul R _ (ihq acc ba hacc))
        (hasMaxIdxExec_smul R _ (ihr acc ba hacc))
  | boolMix _ _ _ => trivial
  | iter cnt base step ihc ihb ihs =>
      dsimp only [corePlanExecAcc, maxIdxOf, linComboExec]
      set N := maxIdxOf cnt 0
      set bb := maxIdxOf base (maxIdxZero _)
      set Sb := fun m => maxIdxOf step m
      set B := (List.range (N + 1)).foldl (fun a n => maxIdxJoin a (funPow Sb n bb)) (maxIdxZero _)
      have hcnt : HasMaxIdxExec (corePlanExecAcc R cnt (zeroExec Ty.nat)) N :=
        ihc (zeroExec Ty.nat) (maxIdxZero Ty.nat) (hasMaxIdxExec_zero Ty.nat)
      have hbase := ihb (zeroExec _) (maxIdxZero _) (hasMaxIdxExec_zero _)
      have hsum : HasMaxIdxExec
          (sumExec R ((corePlanExecAcc R cnt (zeroExec Ty.nat)).support.sort (· ≤ ·) |>.map
            (fun n => smulExec R (corePlanExecAcc R cnt (zeroExec Ty.nat) n)
              (funPow (fun w => corePlanExecAcc R step w) n (corePlanExecAcc R base (zeroExec _))))))
          (maxIdxJoin (maxIdxZero _) B) := by
        refine hasMaxIdxExec_sumExec R _ B ?_
        intro x hx
        rcases List.mem_map.mp hx with ⟨n, hn, rfl⟩
        have hns : n ∈ (corePlanExecAcc R cnt (zeroExec Ty.nat)).support :=
          (Finset.mem_sort (· ≤ ·)).mp hn
        have hnN : n ≤ N := hcnt n hns
        have hnR : n ∈ List.range (N + 1) := List.mem_range.mpr (by omega)
        have hpow := hasMaxIdxExec_funPow (fun w => corePlanExecAcc R step w) Sb
          (fun w bw hw => ihs w bw hw) _ bb hbase n
        have hmem : NatBoundLe (funPow Sb n bb) B :=
          natBoundLe_foldl_mem (List.range (N + 1)) (fun k => funPow Sb k bb) (maxIdxZero _) hnR
        exact hasMaxIdxExec_smul R _ (hasMaxIdxExec_mono hpow hmem)
      exact hasMaxIdxExec_mono hsum (natBoundLe_join_le (natBoundLe_foldl_init _ _ _))
  | app f a ihf iha =>
      exact ihf (zeroExec _) (maxIdxZero _) (hasMaxIdxExec_zero _)
        _ _ (iha (zeroExec _) (maxIdxZero _) (hasMaxIdxExec_zero _))
  | constMap _ => intro _ _ _; trivial
  | accVar => exact hacc

lemma corePlanExactAcc_hasMaxIdx {t : Ty} (p : CorePlan t)
    (acc : Sem t) (ba : NatBound t) (hacc : HasMaxIdxSem acc ba) :
    HasMaxIdxSem (corePlanExactAcc p acc) (maxIdxOf p ba) := by
  induction p with
  | basis _ => trivial
  | natBasis n =>
      intro m hm
      have h1 : m ∈ (nVec n).support := hm
      have h2 := Finsupp.support_single_subset h1
      simp only [Finset.mem_singleton] at h2
      change m ≤ n
      omega
  | shift q ih =>
      intro m hm
      have h1 := Finsupp.mapDomain_support hm
      rcases Finset.mem_image.mp h1 with ⟨k, hk, rfl⟩
      exact Nat.succ_le_succ (ih acc ba hacc k hk)
  | add q r ihq ihr =>
      exact hasMaxIdxSem_add (ihq acc ba hacc) (ihr acc ba hacc)
  | natMix _ q r _ ihq ihr =>
      exact hasMaxIdxSem_add
        (hasMaxIdxSem_smul _ (ihq acc ba hacc))
        (hasMaxIdxSem_smul _ (ihr acc ba hacc))
  | boolMix _ _ _ => trivial
  | iter cnt base step ihc ihb ihs =>
      dsimp only [corePlanExactAcc, maxIdxOf, linCombo, LinearMap.coe_mk, AddHom.coe_mk, Finsupp.sum]
      set N := maxIdxOf cnt 0
      set bb := maxIdxOf base (maxIdxZero _)
      set Sb := fun m => maxIdxOf step m
      set B := (List.range (N + 1)).foldl (fun a n => maxIdxJoin a (funPow Sb n bb)) (maxIdxZero _)
      have hcnt : HasMaxIdxSem (corePlanExactAcc cnt 0) N :=
        ihc 0 (maxIdxZero Ty.nat) (hasMaxIdxSem_zero Ty.nat)
      have hbase := ihb 0 (maxIdxZero _) (hasMaxIdxSem_zero _)
      have hsum : HasMaxIdxSem
          (∑ n ∈ (show Finsupp Nat ℝ from corePlanExactAcc cnt 0).support,
            (show Finsupp Nat ℝ from corePlanExactAcc cnt 0) n •
              funPow (fun w => corePlanExactAcc step w) n (corePlanExactAcc base 0))
          (maxIdxJoin (maxIdxZero _) B) := by
        refine hasMaxIdxSem_finset_sum _ _ B ?_
        intro n hn
        have hnN : n ≤ N := hcnt n hn
        have hnR : n ∈ List.range (N + 1) := List.mem_range.mpr (by omega)
        have hpow := hasMaxIdxSem_funPow (fun w => corePlanExactAcc step w) Sb
          (fun w bw hw => ihs w bw hw) _ bb hbase n
        have hmem : NatBoundLe (funPow Sb n bb) B :=
          natBoundLe_foldl_mem (List.range (N + 1)) (fun k => funPow Sb k bb) (maxIdxZero _) hnR
        exact hasMaxIdxSem_smul _ (hasMaxIdxSem_mono hpow hmem)
      exact hasMaxIdxSem_mono hsum (natBoundLe_join_le (natBoundLe_foldl_init _ _ _))
  | app f a ihf iha =>
      exact ihf 0 (maxIdxZero _) (hasMaxIdxSem_zero _)
        _ _ (iha 0 (maxIdxZero _) (hasMaxIdxSem_zero _))
  | constMap _ => intro _ _ _; trivial
  | accVar => exact hacc

abbrev ErrSpec : Ty → Type
  | Ty.bool => ℝ × ℝ
  | Ty.nat => ℝ × ℝ
  | Ty.arr a b => ErrSpec a → ErrSpec b

def zeroErr : (t : Ty) → ErrSpec t
  | Ty.bool => (0, 0)
  | Ty.nat => (0, 0)
  | Ty.arr _ b => fun _ => zeroErr b

def addErr : (t : Ty) → ℝ → ErrSpec t → ErrSpec t → ErrSpec t
  | Ty.bool, eps, (e1, m1), (e2, m2) => (eps + e1 + e2, m1 + m2)
  | Ty.nat, eps, (e1, m1), (e2, m2) => (eps + e1 + e2, m1 + m2)
  | Ty.arr _ b, eps, f, g => fun a => addErr b eps (f a) (g a)

def smulErr : (t : Ty) → ℝ → ℝ → ℝ → ErrSpec t → ErrSpec t
  | Ty.bool, eps, ec, mc, (e, m) => (eps + ec * (m + e) + mc * e, mc * m)
  | Ty.nat, eps, ec, mc, (e, m) => (eps + ec * (m + e) + mc * e, mc * m)
  | Ty.arr _ b, eps, ec, mc, f => fun a => smulErr b eps ec mc (f a)

def linComboErr (t : Ty) (eps ec mc : ℝ) (Vs : Nat → ErrSpec t) : List Nat → ErrSpec t
  | [] => zeroErr t
  | n :: rest => addErr t eps (smulErr t eps ec mc (Vs n)) (linComboErr t eps ec mc Vs rest)

def constMapErr (eps : ℝ) (M : Fin 2 → Fin 2 → ℚ) : ErrSpec (Ty.arr Ty.bool Ty.bool) :=
  fun (ex, mx) =>
    let mn := max (|(M 0 0 : ℝ)| + |(M 0 1 : ℝ)|) (|(M 1 0 : ℝ)| + |(M 1 1 : ℝ)|)
    (3 * eps + 2 * eps * (mx + ex) + mn * ex, mn * mx)

def corePlanErrSpec (eps : ℝ) : {t : Ty} → CorePlan t → ErrSpec t → ErrSpec t
  | _, CorePlan.basis _, _ => (eps, 1)
  | _, CorePlan.natBasis _, _ => (eps, 1)
  | _, CorePlan.shift q, acc => corePlanErrSpec eps q acc
  | _, CorePlan.add q r, acc =>
      addErr Ty.nat eps (corePlanErrSpec eps q acc) (corePlanErrSpec eps r acc)
  | _, CorePlan.natMix s q r, acc =>
      let (es, ms) := corePlanErrSpec eps s (zeroErr Ty.bool)
      addErr Ty.nat eps (smulErr Ty.nat eps es ms (corePlanErrSpec eps q acc))
                        (smulErr Ty.nat eps es ms (corePlanErrSpec eps r acc))
  | _, CorePlan.boolMix s q r, acc =>
      let (es, ms) := corePlanErrSpec eps s (zeroErr Ty.bool)
      addErr Ty.bool eps (smulErr Ty.bool eps es ms (corePlanErrSpec eps q acc))
                         (smulErr Ty.bool eps es ms (corePlanErrSpec eps r acc))
  | t, CorePlan.iter cnt base step, _ =>
      let N := maxIdxOf cnt 0
      let (ec, mc) := corePlanErrSpec eps cnt (zeroErr Ty.nat)
      let b := corePlanErrSpec eps base (zeroErr _)
      let S := fun w => corePlanErrSpec eps step w
      linComboErr t eps ec mc (fun n => funPow S n b) (List.range (N + 1))
  | _, CorePlan.app f a, _ =>
      corePlanErrSpec eps f (zeroErr _) (corePlanErrSpec eps a (zeroErr _))
  | _, CorePlan.constMap M, _ => constMapErr eps M
  | _, CorePlan.accVar, acc => acc

/-- Coordinatewise rounding-error and exact-norm bound computed from the structure of `p`. -/
def corePlanRoundBound {t : Ty} (p : CorePlan t) (eps : ℝ) : ErrSpec t :=
  corePlanErrSpec eps p (zeroErr t)

/-- Type-indexed relation pairing coordinatewise rounding error and exact sup-norm bounds. -/
def Approx : (t : Ty) → ExecSem t → Sem t → ErrSpec t → Prop
  | Ty.bool, xExec, xExact, (e, m) =>
      (∀ i : Fin 2, |xExec i - (show Fin 2 → ℝ from xExact) i| ≤ e) ∧
      (∀ i : Fin 2, |(show Fin 2 → ℝ from xExact) i| ≤ m)
  | Ty.nat, xExec, xExact, (e, m) =>
      (∀ i : Nat, |xExec i - (show Finsupp Nat ℝ from xExact) i| ≤ e) ∧
      (∀ i : Nat, |(show Finsupp Nat ℝ from xExact) i| ≤ m)
  | Ty.arr a b, fExec, fExact, sf =>
      ∀ xExec xExact sa, Approx a xExec xExact sa →
        Approx b (fExec xExec) (applyPlanLin fExact xExact) (sf sa)

lemma approx_zeroExec (t : Ty) : Approx t (zeroExec t) 0 (zeroErr t) := by
  induction t with
  | bool =>
      refine ⟨fun i => ?_, fun i => ?_⟩
      · change |(0 : ℝ) - 0| ≤ 0; norm_num
      · change |(0 : ℝ)| ≤ 0; norm_num
  | nat =>
      refine ⟨fun i => ?_, fun i => ?_⟩
      · change |(0 : Finsupp Nat ℝ) i - (0 : Finsupp Nat ℝ) i| ≤ 0; simp
      · change |(0 : Finsupp Nat ℝ) i| ≤ 0; simp
  | arr _ _ _ ihb =>
      intro _ _ _ _
      change Approx _ (zeroExec _) 0 (zeroErr _)
      exact ihb

lemma approx_bVec (v : Bool) : Approx Ty.bool (bVec v) (bVec v) (0, 1) := by
  refine ⟨fun i => by simp, fun i => ?_⟩
  cases v <;> fin_cases i <;> simp [bVec]

lemma approx_addExec (R : ℝ → ℝ) (eps : ℝ) (hR : ∀ x : ℝ, |R x - x| ≤ eps)
    {t : Ty} {xExec yExec : ExecSem t} {xExact yExact : Sem t} {sx sy : ErrSpec t}
    (hx : Approx t xExec xExact sx) (hy : Approx t yExec yExact sy) :
    Approx t (addExec R xExec yExec) (xExact + yExact) (addErr t eps sx sy) := by
  induction t with
  | bool =>
      rcases sx with ⟨e1, m1⟩; rcases sy with ⟨e2, m2⟩
      refine ⟨fun i => ?_, fun i => ?_⟩
      · have h1 := hx.1 i; have h2 := hy.1 i
        have hr := hR (xExec i + yExec i)
        calc |R (xExec i + yExec i) - (xExact i + yExact i)|
            = |(R (xExec i + yExec i) - (xExec i + yExec i)) +
                ((xExec i - xExact i) + (yExec i - yExact i))| := by ring_nf
          _ ≤ |R (xExec i + yExec i) - (xExec i + yExec i)| +
                |(xExec i - xExact i) + (yExec i - yExact i)| := abs_add _ _
          _ ≤ |R (xExec i + yExec i) - (xExec i + yExec i)| +
                (|xExec i - xExact i| + |yExec i - yExact i|) :=
              add_le_add_left (abs_add _ _) _
          _ ≤ eps + e1 + e2 := by linarith
      · calc |xExact i + yExact i| ≤ |xExact i| + |yExact i| := abs_add _ _
          _ ≤ m1 + m2 := add_le_add (hx.2 i) (hy.2 i)
  | nat =>
      rcases sx with ⟨e1, m1⟩; rcases sy with ⟨e2, m2⟩
      refine ⟨fun i => ?_, fun i => ?_⟩
      · change |(roundNat R (xExec + yExec)) i -
            ((show Finsupp Nat ℝ from xExact) + (show Finsupp Nat ℝ from yExact)) i| ≤ eps + e1 + e2
        rw [add_assoc]
        refine roundNat_approx R eps (e1 + e2) hR (xExec + yExec)
          ((show Finsupp Nat ℝ from xExact) + (show Finsupp Nat ℝ from yExact)) (fun j => ?_) i
        change |(xExec j + yExec j) -
            ((show Finsupp Nat ℝ from xExact) j + (show Finsupp Nat ℝ from yExact) j)| ≤ e1 + e2
        calc |(xExec j + yExec j) -
              ((show Finsupp Nat ℝ from xExact) j + (show Finsupp Nat ℝ from yExact) j)|
            = |(xExec j - (show Finsupp Nat ℝ from xExact) j) +
                (yExec j - (show Finsupp Nat ℝ from yExact) j)| := by ring_nf
          _ ≤ |xExec j - (show Finsupp Nat ℝ from xExact) j| +
                |yExec j - (show Finsupp Nat ℝ from yExact) j| := abs_add _ _
          _ ≤ e1 + e2 := add_le_add (hx.1 j) (hy.1 j)
      · change |(show Finsupp Nat ℝ from xExact) i + (show Finsupp Nat ℝ from yExact) i| ≤ m1 + m2
        calc |(show Finsupp Nat ℝ from xExact) i + (show Finsupp Nat ℝ from yExact) i|
            ≤ |(show Finsupp Nat ℝ from xExact) i| + |(show Finsupp Nat ℝ from yExact) i| := abs_add _ _
          _ ≤ m1 + m2 := add_le_add (hx.2 i) (hy.2 i)
  | arr _ _ _ ihb =>
      intro aExec aExact sa ha
      exact ihb (hx aExec aExact sa ha) (hy aExec aExact sa ha)

private lemma mul_err_step {ce cx xe xx ec mc e m : ℝ}
    (hce : |ce - cx| ≤ ec) (hcm : |cx| ≤ mc)
    (hxe : |xe - xx| ≤ e) (hxm : |xx| ≤ m) :
    |ce * xe - cx * xx| ≤ ec * (m + e) + mc * e := by
  have he_nn : 0 ≤ e := le_trans (abs_nonneg _) hxe
  have hec_nn : 0 ≤ ec := le_trans (abs_nonneg _) hce
  have hx_bound : |xe| ≤ m + e := by
    calc |xe| = |(xe - xx) + xx| := by ring_nf
      _ ≤ |xe - xx| + |xx| := abs_add _ _
      _ ≤ e + m := add_le_add hxe hxm
      _ = m + e := by ring
  calc |ce * xe - cx * xx|
      = |(ce - cx) * xe + cx * (xe - xx)| := by ring_nf
    _ ≤ |(ce - cx) * xe| + |cx * (xe - xx)| := abs_add _ _
    _ = |ce - cx| * |xe| + |cx| * |xe - xx| := by rw [abs_mul, abs_mul]
    _ ≤ ec * (m + e) + mc * e :=
        add_le_add
          (mul_le_mul hce hx_bound (abs_nonneg _) hec_nn)
          (mul_le_mul hcm hxe (abs_nonneg _) (le_trans (abs_nonneg _) hcm))

lemma approx_smulExec (R : ℝ → ℝ) (eps : ℝ) (hR : ∀ x : ℝ, |R x - x| ≤ eps)
    {cExec cExact ec mc : ℝ} (hce : |cExec - cExact| ≤ ec) (hcm : |cExact| ≤ mc)
    {t : Ty} {xExec : ExecSem t} {xExact : Sem t} {sx : ErrSpec t}
    (hx : Approx t xExec xExact sx) :
    Approx t (smulExec R cExec xExec) (cExact • xExact) (smulErr t eps ec mc sx) := by
  induction t with
  | bool =>
      rcases sx with ⟨e, m⟩
      refine ⟨fun i => ?_, fun i => ?_⟩
      · have hm := mul_err_step hce hcm (hx.1 i) (hx.2 i)
        have hr := hR (cExec * xExec i)
        calc |R (cExec * xExec i) - cExact * xExact i|
            = |(R (cExec * xExec i) - cExec * xExec i) + (cExec * xExec i - cExact * xExact i)| := by ring_nf
          _ ≤ |R (cExec * xExec i) - cExec * xExec i| + |cExec * xExec i - cExact * xExact i| := abs_add _ _
          _ ≤ eps + (ec * (m + e) + mc * e) := add_le_add hr hm
          _ = eps + ec * (m + e) + mc * e := by ring
      · change |cExact * (show Fin 2 → ℝ from xExact) i| ≤ mc * m
        rw [abs_mul]
        exact mul_le_mul hcm (hx.2 i) (abs_nonneg _) (le_trans (abs_nonneg _) hcm)
  | nat =>
      rcases sx with ⟨e, m⟩
      refine ⟨fun i => ?_, fun i => ?_⟩
      · change |(roundNat R (cExec • xExec)) i - (cExact • (show Finsupp Nat ℝ from xExact)) i| ≤
          eps + ec * (m + e) + mc * e
        rw [add_assoc]
        exact roundNat_approx R eps (ec * (m + e) + mc * e) hR (cExec • xExec)
          (cExact • (show Finsupp Nat ℝ from xExact))
          (fun j => mul_err_step hce hcm (hx.1 j) (hx.2 j)) i
      · change |(cExact • (show Finsupp Nat ℝ from xExact)) i| ≤ mc * m
        rw [Finsupp.smul_apply, smul_eq_mul, abs_mul]
        exact mul_le_mul hcm (hx.2 i) (abs_nonneg _) (le_trans (abs_nonneg _) hcm)
  | arr _ _ _ ihb =>
      intro aExec aExact sa ha
      exact ihb (hx aExec aExact sa ha)

lemma approx_skip_term (eps : ℝ) (heps : 0 ≤ eps)
    {cExact ec mc : ℝ} (hce : |0 - cExact| ≤ ec) (hcm : |cExact| ≤ mc)
    {t : Ty} {xExec : ExecSem t} {xExact : Sem t} {sx : ErrSpec t}
    {rExec : ExecSem t} {rExact : Sem t} {sr : ErrSpec t}
    (hx : Approx t xExec xExact sx) (hr : Approx t rExec rExact sr) :
    Approx t rExec (cExact • xExact + rExact) (addErr t eps (smulErr t eps ec mc sx) sr) := by
  induction t with
  | bool =>
      rcases sx with ⟨e, m⟩; rcases sr with ⟨er, mr⟩
      refine ⟨fun i => ?_, fun i => ?_⟩
      · have he_nn : 0 ≤ e := le_trans (abs_nonneg _) (hx.1 i)
        have hmc_nn : 0 ≤ mc := le_trans (abs_nonneg _) hcm
        have hec_nn : 0 ≤ ec := le_trans (abs_nonneg _) hce
        have hterm : |cExact * xExact i| ≤ ec * m := by
          rw [abs_mul]
          exact mul_le_mul (by simpa using hce) (hx.2 i) (abs_nonneg _) hec_nn
        calc |rExec i - (cExact * xExact i + rExact i)|
            = |(rExec i - rExact i) + -(cExact * xExact i)| := by ring_nf
          _ ≤ |rExec i - rExact i| + |-(cExact * xExact i)| := abs_add _ _
          _ = |rExec i - rExact i| + |cExact * xExact i| := by rw [abs_neg]
          _ ≤ er + ec * m := add_le_add (hr.1 i) hterm
          _ ≤ eps + (eps + ec * (m + e) + mc * e) + er := by nlinarith
      · calc |cExact * xExact i + rExact i|
            ≤ |cExact * xExact i| + |rExact i| := abs_add _ _
          _ = |cExact| * |xExact i| + |rExact i| := by rw [abs_mul]
          _ ≤ mc * m + mr :=
              add_le_add (mul_le_mul hcm (hx.2 i) (abs_nonneg _) (le_trans (abs_nonneg _) hcm)) (hr.2 i)
  | nat =>
      rcases sx with ⟨e, m⟩; rcases sr with ⟨er, mr⟩
      refine ⟨fun i => ?_, fun i => ?_⟩
      · set xx : Finsupp Nat ℝ := xExact
        set rx : Finsupp Nat ℝ := rExact
        have he_nn : 0 ≤ e := le_trans (abs_nonneg _) (hx.1 i)
        have hmc_nn : 0 ≤ mc := le_trans (abs_nonneg _) hcm
        have hec_nn : 0 ≤ ec := le_trans (abs_nonneg _) hce
        have hterm : |cExact * xx i| ≤ ec * m := by
          rw [abs_mul]
          exact mul_le_mul (by simpa using hce) (hx.2 i) (abs_nonneg _) hec_nn
        change |rExec i - (cExact * xx i + rx i)| ≤
          eps + (eps + ec * (m + e) + mc * e) + er
        calc |rExec i - (cExact * xx i + rx i)|
            = |(rExec i - rx i) + -(cExact * xx i)| := by ring_nf
          _ ≤ |rExec i - rx i| + |-(cExact * xx i)| := abs_add _ _
          _ = |rExec i - rx i| + |cExact * xx i| := by rw [abs_neg]
          _ ≤ er + ec * m := add_le_add (hr.1 i) hterm
          _ ≤ eps + (eps + ec * (m + e) + mc * e) + er := by nlinarith
      · set xx : Finsupp Nat ℝ := xExact
        set rx : Finsupp Nat ℝ := rExact
        change |cExact * xx i + rx i| ≤ mc * m + mr
        calc |cExact * xx i + rx i|
            ≤ |cExact * xx i| + |rx i| := abs_add _ _
          _ = |cExact| * |xx i| + |rx i| := by rw [abs_mul]
          _ ≤ mc * m + mr :=
              add_le_add (mul_le_mul hcm (hx.2 i) (abs_nonneg _) (le_trans (abs_nonneg _) hcm)) (hr.2 i)
  | arr _ _ _ ihb =>
      intro aExec aExact sa ha
      exact ihb (hx aExec aExact sa ha) (hr aExec aExact sa ha)

lemma sort_eq_range_filter (s : Finset Nat) (N : Nat) (hsupp : ∀ n ∈ s, n ≤ N) :
    s.sort (· ≤ ·) = (List.range (N + 1)).filter (fun n => decide (n ∈ s)) := by
  have h1 : (s.sort (· ≤ ·)).Sorted (· < ·) :=
    List.Pairwise.imp_of_mem
      (fun {a b} _ _ h => by
        exact lt_of_le_of_ne h.1 h.2)
      ((Finset.sort_sorted (· ≤ ·) s).and (Finset.sort_nodup (· ≤ ·) s))
  have h2 : ((List.range (N + 1)).filter (fun n => decide (n ∈ s))).Sorted (· < ·) :=
    List.Pairwise.filter _ List.pairwise_lt_range
  have hnd1 : (s.sort (· ≤ ·)).Nodup := Finset.sort_nodup (· ≤ ·) s
  have hnd2 : ((List.range (N + 1)).filter (fun n => decide (n ∈ s))).Nodup :=
    List.Nodup.filter _ List.nodup_range
  have hperm : (s.sort (· ≤ ·)).Perm ((List.range (N + 1)).filter (fun n => decide (n ∈ s))) := by
    rw [List.perm_ext_iff_of_nodup hnd1 hnd2]
    intro x
    simp only [Finset.mem_sort, List.mem_filter, List.mem_range, decide_eq_true_eq]
    exact ⟨fun hx => ⟨Nat.lt_succ_of_le (hsupp x hx), hx⟩, fun hx => hx.2⟩
  exact List.eq_of_perm_of_sorted hperm h1 h2

lemma approx_linCombo_list (R : ℝ → ℝ) (eps ec mc : ℝ) (hR : ∀ x : ℝ, |R x - x| ≤ eps)
    {t : Ty} (cntExec cntExact : Finsupp Nat ℝ)
    (hce : ∀ n : Nat, |cntExec n - cntExact n| ≤ ec)
    (hcm : ∀ n : Nat, |cntExact n| ≤ mc)
    (VExec : Nat → ExecSem t) (VExact : Nat → Sem t) (Vs : Nat → ErrSpec t)
    (hV : ∀ n : Nat, Approx t (VExec n) (VExact n) (Vs n))
    (L : List Nat) :
    Approx t
      (sumExec R ((L.filter (fun n => decide (n ∈ cntExec.support))).map
        (fun n => smulExec R (cntExec n) (VExec n))))
      ((L.map (fun n => cntExact n • VExact n)).sum)
      (linComboErr t eps ec mc Vs L) := by
  have heps : 0 ≤ eps := le_trans (abs_nonneg (R 0 - 0)) (by simpa using hR 0)
  induction L with
  | nil => exact approx_zeroExec t
  | cons n rest ih =>
      simp only [List.filter_cons, List.map_cons, List.sum_cons, linComboErr]
      by_cases hn : n ∈ cntExec.support
      · simp only [decide_eq_true hn, ↓reduceIte, List.map_cons, sumExec]
        exact approx_addExec R eps hR
          (approx_smulExec R eps hR (hce n) (hcm n) (hV n)) ih
      · simp only [decide_eq_false hn, Bool.false_eq_true, ↓reduceIte]
        have hzero : cntExec n = 0 := Finsupp.not_mem_support_iff.mp hn
        have hce0 : |0 - cntExact n| ≤ ec := by simpa [hzero] using hce n
        exact approx_skip_term eps heps hce0 (hcm n) (hV n) ih

lemma linCombo_eq_range_sum {t : Ty} (V : Nat → Sem t) (cnt : Finsupp Nat ℝ) (N : Nat)
    (hsupp : ∀ n ∈ cnt.support, n ≤ N) :
    linCombo V cnt = ((List.range (N + 1)).map (fun n => cnt n • V n)).sum := by
  have hsub : cnt.support ⊆ Finset.range (N + 1) :=
    fun n hn => Finset.mem_range.mpr (Nat.lt_succ_of_le (hsupp n hn))
  calc linCombo V cnt
      = ∑ n ∈ cnt.support, cnt n • V n := rfl
    _ = ∑ n ∈ Finset.range (N + 1), cnt n • V n :=
        Finset.sum_subset hsub (fun n _ hn => by
          simp [Finsupp.not_mem_support_iff.mp hn])
    _ = ((List.range (N + 1)).map (fun n => cnt n • V n)).sum := by
        rw [← List.sum_toFinset _ List.nodup_range]
        congr 1
        ext n
        simp

lemma approx_linComboExec (R : ℝ → ℝ) (eps ec mc : ℝ) (hR : ∀ x : ℝ, |R x - x| ≤ eps)
    {t : Ty} (cntExec cntExact : Finsupp Nat ℝ) (N : Nat)
    (hsuppExec : ∀ n ∈ cntExec.support, n ≤ N)
    (hsuppExact : ∀ n ∈ cntExact.support, n ≤ N)
    (hce : ∀ n : Nat, |cntExec n - cntExact n| ≤ ec)
    (hcm : ∀ n : Nat, |cntExact n| ≤ mc)
    (VExec : Nat → ExecSem t) (VExact : Nat → Sem t) (Vs : Nat → ErrSpec t)
    (hV : ∀ n : Nat, Approx t (VExec n) (VExact n) (Vs n)) :
    Approx t
      (linComboExec R VExec cntExec)
      (linCombo VExact cntExact)
      (linComboErr t eps ec mc Vs (List.range (N + 1))) := by
  unfold linComboExec
  rw [sort_eq_range_filter cntExec.support N hsuppExec]
  rw [linCombo_eq_range_sum VExact cntExact N hsuppExact]
  exact approx_linCombo_list R eps ec mc hR cntExec cntExact hce hcm VExec VExact Vs hV
    (List.range (N + 1))

lemma approx_constMapExec (R : ℝ → ℝ) (eps : ℝ) (hR : ∀ x : ℝ, |R x - x| ≤ eps)
    (M : Fin 2 → Fin 2 → ℚ) :
    Approx (Ty.arr Ty.bool Ty.bool) (constMapExec R M) (constMapLin M) (constMapErr eps M) := by
  intro xExec xExact sa hx
  rcases sa with ⟨ex, mx⟩
  set mn := max (|(M 0 0 : ℝ)| + |(M 0 1 : ℝ)|) (|(M 1 0 : ℝ)| + |(M 1 1 : ℝ)|)
  have hterm : ∀ (i j : Fin 2),
      |R (R (M i j : ℝ) * xExec j) - (M i j : ℝ) * xExact j| ≤
        eps + eps * (mx + ex) + |(M i j : ℝ)| * ex := by
    intro i j
    have hm := mul_err_step (hR (M i j : ℝ)) (le_refl |(M i j : ℝ)|) (hx.1 j) (hx.2 j)
    have hr := hR (R (M i j : ℝ) * xExec j)
    calc |R (R (M i j : ℝ) * xExec j) - (M i j : ℝ) * xExact j|
        = |(R (R (M i j : ℝ) * xExec j) - R (M i j : ℝ) * xExec j) +
            (R (M i j : ℝ) * xExec j - (M i j : ℝ) * xExact j)| := by ring_nf
      _ ≤ |R (R (M i j : ℝ) * xExec j) - R (M i j : ℝ) * xExec j| +
            |R (M i j : ℝ) * xExec j - (M i j : ℝ) * xExact j| := abs_add _ _
      _ ≤ eps + (eps * (mx + ex) + |(M i j : ℝ)| * ex) := add_le_add hr hm
      _ = eps + eps * (mx + ex) + |(M i j : ℝ)| * ex := by ring
  have hrow : ∀ i : Fin 2, |(M i 0 : ℝ)| + |(M i 1 : ℝ)| ≤ mn := by
    intro i; fin_cases i
    · exact le_max_left _ _
    · exact le_max_right _ _
  have hex_nn : 0 ≤ ex := le_trans (abs_nonneg _) (hx.1 0)
  have hmx_nn : 0 ≤ mx := le_trans (abs_nonneg _) (hx.2 0)
  refine ⟨fun i => ?_, fun i => ?_⟩
  · have h0 := hterm i 0
    have h1 := hterm i 1
    have hr := hR (R (R (M i 0 : ℝ) * xExec 0) + R (R (M i 1 : ℝ) * xExec 1))
    have hsum : (|(M i 0 : ℝ)| + |(M i 1 : ℝ)|) * ex ≤ mn * ex :=
      mul_le_mul_of_nonneg_right (hrow i) hex_nn
    change |R (R (R (M i 0 : ℝ) * xExec 0) + R (R (M i 1 : ℝ) * xExec 1)) -
        ((M i 0 : ℝ) * xExact 0 + (M i 1 : ℝ) * xExact 1)| ≤
      3 * eps + 2 * eps * (mx + ex) + mn * ex
    calc |R (R (R (M i 0 : ℝ) * xExec 0) + R (R (M i 1 : ℝ) * xExec 1)) -
            ((M i 0 : ℝ) * xExact 0 + (M i 1 : ℝ) * xExact 1)|
        = |(R (R (R (M i 0 : ℝ) * xExec 0) + R (R (M i 1 : ℝ) * xExec 1)) -
              (R (R (M i 0 : ℝ) * xExec 0) + R (R (M i 1 : ℝ) * xExec 1))) +
            ((R (R (M i 0 : ℝ) * xExec 0) - (M i 0 : ℝ) * xExact 0) +
              (R (R (M i 1 : ℝ) * xExec 1) - (M i 1 : ℝ) * xExact 1))| := by ring_nf
      _ ≤ |R (R (R (M i 0 : ℝ) * xExec 0) + R (R (M i 1 : ℝ) * xExec 1)) -
              (R (R (M i 0 : ℝ) * xExec 0) + R (R (M i 1 : ℝ) * xExec 1))| +
            |(R (R (M i 0 : ℝ) * xExec 0) - (M i 0 : ℝ) * xExact 0) +
              (R (R (M i 1 : ℝ) * xExec 1) - (M i 1 : ℝ) * xExact 1)| := abs_add _ _
      _ ≤ |R (R (R (M i 0 : ℝ) * xExec 0) + R (R (M i 1 : ℝ) * xExec 1)) -
              (R (R (M i 0 : ℝ) * xExec 0) + R (R (M i 1 : ℝ) * xExec 1))| +
            (|R (R (M i 0 : ℝ) * xExec 0) - (M i 0 : ℝ) * xExact 0| +
              |R (R (M i 1 : ℝ) * xExec 1) - (M i 1 : ℝ) * xExact 1|) :=
          add_le_add_left (abs_add _ _) _
      _ ≤ eps + ((eps + eps * (mx + ex) + |(M i 0 : ℝ)| * ex) +
            (eps + eps * (mx + ex) + |(M i 1 : ℝ)| * ex)) := by linarith
      _ = 3 * eps + 2 * eps * (mx + ex) + (|(M i 0 : ℝ)| + |(M i 1 : ℝ)|) * ex := by ring
      _ ≤ 3 * eps + 2 * eps * (mx + ex) + mn * ex := by linarith
  · change |(M i 0 : ℝ) * xExact 0 + (M i 1 : ℝ) * xExact 1| ≤ mn * mx
    calc |(M i 0 : ℝ) * xExact 0 + (M i 1 : ℝ) * xExact 1|
        ≤ |(M i 0 : ℝ) * xExact 0| + |(M i 1 : ℝ) * xExact 1| := abs_add _ _
      _ = |(M i 0 : ℝ)| * |xExact 0| + |(M i 1 : ℝ)| * |xExact 1| := by rw [abs_mul, abs_mul]
      _ ≤ |(M i 0 : ℝ)| * mx + |(M i 1 : ℝ)| * mx :=
          add_le_add
            (mul_le_mul_of_nonneg_left (hx.2 0) (abs_nonneg _))
            (mul_le_mul_of_nonneg_left (hx.2 1) (abs_nonneg _))
      _ = (|(M i 0 : ℝ)| + |(M i 1 : ℝ)|) * mx := by ring
      _ ≤ mn * mx := mul_le_mul_of_nonneg_right (hrow i) hmx_nn

lemma genNatSucc_apply_zero (f : Finsupp Nat ℝ) :
    (show Finsupp Nat ℝ from genNatSucc f) 0 = 0 := by
  change Finsupp.mapDomain (fun n => n + 1) f 0 = 0
  exact Finsupp.mapDomain_notin_range f 0 (by rintro ⟨k, hk⟩; exact Nat.succ_ne_zero k hk)

lemma genNatSucc_apply_succ (f : Finsupp Nat ℝ) (k : Nat) :
    (show Finsupp Nat ℝ from genNatSucc f) (k + 1) = f k := by
  change Finsupp.mapDomain (fun n => n + 1) f (k + 1) = f k
  exact Finsupp.mapDomain_apply Nat.succ_injective f k

lemma approx_genNatSucc {xExec xExact : Finsupp Nat ℝ} {s : ℝ × ℝ}
    (hx : Approx Ty.nat xExec xExact s) :
    Approx Ty.nat (genNatSucc xExec) (genNatSucc xExact) s := by
  rcases s with ⟨e, m⟩
  have he_nn : 0 ≤ e := le_trans (abs_nonneg _) (hx.1 0)
  have hm_nn : 0 ≤ m := le_trans (abs_nonneg _) (hx.2 0)
  refine ⟨fun i => ?_, fun i => ?_⟩
  · cases i with
    | zero => simpa [genNatSucc_apply_zero] using he_nn
    | succ k => simpa [genNatSucc_apply_succ] using hx.1 k
  · cases i with
    | zero => simpa [genNatSucc_apply_zero] using hm_nn
    | succ k => simpa [genNatSucc_apply_succ] using hx.2 k

lemma approx_funPow {t : Ty} (SExec : ExecSem t → ExecSem t) (SExact : Sem t → Sem t)
    (Ss : ErrSpec t → ErrSpec t)
    (hS : ∀ wExec wExact sw, Approx t wExec wExact sw → Approx t (SExec wExec) (SExact wExact) (Ss sw))
    (bExec : ExecSem t) (bExact : Sem t) (sb : ErrSpec t)
    (hb : Approx t bExec bExact sb) :
    ∀ n : Nat, Approx t (funPow SExec n bExec) (funPow SExact n bExact) (funPow Ss n sb) := by
  intro n
  induction n with
  | zero => exact hb
  | succ k ih => exact hS _ _ _ ih

theorem corePlanExecAcc_approx (R : ℝ → ℝ) (eps : ℝ) (hR : ∀ x : ℝ, |R x - x| ≤ eps)
    {t : Ty} (p : CorePlan t)
    (accExec : ExecSem t) (accExact : Sem t) (accErr : ErrSpec t)
    (hacc : Approx t accExec accExact accErr) :
    Approx t (corePlanExecAcc R p accExec) (corePlanExactAcc p accExact)
      (corePlanErrSpec eps p accErr) := by
  induction p with
  | basis v =>
      refine ⟨fun i => hR (bVec v i), fun i => ?_⟩
      dsimp only [corePlanExactAcc]
      cases v <;> fin_cases i <;> simp [bVec]
  | natBasis n =>
      refine ⟨fun i => roundNat_err R eps hR (nVec n) i, fun i => ?_⟩
      change |(nVec n) i| ≤ 1
      simp only [nVec, Finsupp.single_apply]
      split_ifs <;> norm_num
  | shift q ih =>
      exact approx_genNatSucc (ih accExec accExact accErr hacc)
  | add q r ihq ihr =>
      exact approx_addExec R eps hR
        (ihq accExec accExact accErr hacc)
        (ihr accExec accExact accErr hacc)
  | natMix s q r ihs ihq ihr =>
      have hs := ihs (zeroExec Ty.bool) 0 (zeroErr Ty.bool) (approx_zeroExec Ty.bool)
      have hq := ihq accExec accExact accErr hacc
      have hr := ihr accExec accExact accErr hacc
      exact approx_addExec R eps hR
        (approx_smulExec R eps hR (hs.1 0) (hs.2 0) hq)
        (approx_smulExec R eps hR (hs.1 1) (hs.2 1) hr)
  | boolMix s q r ihs ihq ihr =>
      have hs := ihs (zeroExec Ty.bool) 0 (zeroErr Ty.bool) (approx_zeroExec Ty.bool)
      have hq := ihq accExec accExact accErr hacc
      have hr := ihr accExec accExact accErr hacc
      exact approx_addExec R eps hR
        (approx_smulExec R eps hR (hs.1 0) (hs.2 0) hq)
        (approx_smulExec R eps hR (hs.1 1) (hs.2 1) hr)
  | iter cnt base step ihc ihb ihs =>
      dsimp only [corePlanExecAcc, corePlanExactAcc, corePlanErrSpec]
      have hcnt := ihc (zeroExec Ty.nat) 0 (zeroErr Ty.nat) (approx_zeroExec Ty.nat)
      have hbase := ihb (zeroExec _) 0 (zeroErr _) (approx_zeroExec _)
      have hsuppExec := corePlanExecAcc_hasMaxIdx R cnt (zeroExec Ty.nat) 0 (hasMaxIdxExec_zero Ty.nat)
      have hsuppExact := corePlanExactAcc_hasMaxIdx cnt 0 0 (hasMaxIdxSem_zero Ty.nat)
      exact approx_linComboExec R eps _ _ hR
        (corePlanExecAcc R cnt (zeroExec Ty.nat))
        (corePlanExactAcc cnt 0)
        (maxIdxOf cnt 0)
        hsuppExec hsuppExact hcnt.1 hcnt.2
        (fun n => funPow (fun w => corePlanExecAcc R step w) n (corePlanExecAcc R base (zeroExec _)))
        (fun n => funPow (fun w => corePlanExactAcc step w) n (corePlanExactAcc base 0))
        (fun n => funPow (fun w => corePlanErrSpec eps step w) n (corePlanErrSpec eps base (zeroErr _)))
        (fun n => approx_funPow _ _ _ (fun wE wX sw hw => ihs wE wX sw hw) _ _ _ hbase n)
  | app f a ihf iha =>
      exact ihf (zeroExec _) 0 (zeroErr _) (approx_zeroExec _)
        _ _ _ (iha (zeroExec _) 0 (zeroErr _) (approx_zeroExec _))
  | constMap M =>
      exact approx_constMapExec R eps hR M
  | accVar =>
      exact hacc

/-- Structural rounding-accumulation bound for `corePlanExec` relative to `corePlanExact`. -/
theorem corePlanExec_approx (R : ℝ → ℝ) (eps : ℝ) (hR : ∀ x : ℝ, |R x - x| ≤ eps)
    {t : Ty} (p : CorePlan t) :
    Approx t (corePlanExec R p) (corePlanExact p) (corePlanRoundBound p eps) :=
  corePlanExecAcc_approx R eps hR p (zeroExec t) 0 (zeroErr t) (approx_zeroExec t)

theorem plan_replay_sound_bool (bytes : List Nat) (p : CorePlan Ty.bool)
    (denote : Sem Ty.bool) (R : ℝ → ℝ) (eps encBound : ℝ)
    (_hdec : decodeCorePlan Ty.bool bytes = some p)
    (hR : ∀ x : ℝ, |R x - x| ≤ eps)
    (hEnc : ∀ i : Fin 2, |corePlanExact p i - denote i| ≤ encBound) :
    ∀ i : Fin 2,
      |corePlanExec R p i - denote i| ≤
        corePlanBound p encBound (corePlanRoundBound p eps).1 := by
  intro i
  have hr := (corePlanExec_approx R eps hR p).1 i
  have he := hEnc i
  calc |corePlanExec R p i - denote i|
      = |(corePlanExec R p i - corePlanExact p i) + (corePlanExact p i - denote i)| := by ring_nf
    _ ≤ |corePlanExec R p i - corePlanExact p i| + |corePlanExact p i - denote i| := abs_add _ _
    _ ≤ (corePlanRoundBound p eps).1 + encBound := add_le_add hr he
    _ = corePlanBound p encBound (corePlanRoundBound p eps).1 := by
        dsimp [corePlanBound]; ring

theorem plan_replay_sound_nat (bytes : List Nat) (p : CorePlan Ty.nat)
    (denote : Sem Ty.nat) (R : ℝ → ℝ) (eps encBound : ℝ)
    (_hdec : decodeCorePlan Ty.nat bytes = some p)
    (hR : ∀ x : ℝ, |R x - x| ≤ eps)
    (hEnc : ∀ i : Nat,
      |(show Finsupp Nat ℝ from corePlanExact p) i - (show Finsupp Nat ℝ from denote) i| ≤ encBound) :
    ∀ i : Nat,
      |corePlanExec R p i - (show Finsupp Nat ℝ from denote) i| ≤
        corePlanBound p encBound (corePlanRoundBound p eps).1 := by
  intro i
  have hr := (corePlanExec_approx R eps hR p).1 i
  have he := hEnc i
  calc |corePlanExec R p i - (show Finsupp Nat ℝ from denote) i|
      = |(corePlanExec R p i - (show Finsupp Nat ℝ from corePlanExact p) i) +
          ((show Finsupp Nat ℝ from corePlanExact p) i - (show Finsupp Nat ℝ from denote) i)| := by ring_nf
    _ ≤ |corePlanExec R p i - (show Finsupp Nat ℝ from corePlanExact p) i| +
          |(show Finsupp Nat ℝ from corePlanExact p) i - (show Finsupp Nat ℝ from denote) i| := abs_add _ _
    _ ≤ (corePlanRoundBound p eps).1 + encBound := add_le_add hr he
    _ = corePlanBound p encBound (corePlanRoundBound p eps).1 := by
        dsimp [corePlanBound]; ring

theorem plan_replay_sound_fun (bytes : List Nat) (p : CorePlan (Ty.arr Ty.bool Ty.bool))
    (denote : Sem (Ty.arr Ty.bool Ty.bool)) (R : ℝ → ℝ) (eps encBound : ℝ)
    (xExec xExact : Fin 2 → ℝ) (ex mx : ℝ)
    (_hdec : decodeCorePlan (Ty.arr Ty.bool Ty.bool) bytes = some p)
    (hR : ∀ x : ℝ, |R x - x| ≤ eps)
    (hxErr : ∀ k : Fin 2, |xExec k - xExact k| ≤ ex)
    (hxNorm : ∀ k : Fin 2, |xExact k| ≤ mx)
    (hEnc : ∀ i : Fin 2,
      |applyPlanLin (corePlanExact p) xExact i -
        applyPlanLin denote xExact i| ≤ encBound) :
    ∀ i : Fin 2,
      |corePlanExec R p xExec i -
        applyPlanLin denote xExact i| ≤
        corePlanBound p encBound (corePlanRoundBound p eps (ex, mx)).1 := by
  intro i
  have hfun := corePlanExec_approx R eps hR p xExec xExact (ex, mx) ⟨hxErr, hxNorm⟩
  have hr := hfun.1 i
  have he := hEnc i
  calc |corePlanExec R p xExec i - applyPlanLin denote xExact i|
      = |(corePlanExec R p xExec i -
            applyPlanLin (corePlanExact p) xExact i) +
          (applyPlanLin (corePlanExact p) xExact i -
            applyPlanLin denote xExact i)| := by ring_nf
    _ ≤ |corePlanExec R p xExec i -
            applyPlanLin (corePlanExact p) xExact i| +
          |applyPlanLin (corePlanExact p) xExact i -
            applyPlanLin denote xExact i| := abs_add _ _
    _ ≤ (corePlanRoundBound p eps (ex, mx)).1 + encBound := add_le_add hr he
    _ = corePlanBound p encBound (corePlanRoundBound p eps (ex, mx)).1 := by
        dsimp [corePlanBound]; ring

theorem plan_replay_sound_fun_basis (bytes : List Nat) (p : CorePlan (Ty.arr Ty.bool Ty.bool))
    (denote : Sem (Ty.arr Ty.bool Ty.bool)) (R : ℝ → ℝ) (eps encBound : ℝ)
    (hdec : decodeCorePlan (Ty.arr Ty.bool Ty.bool) bytes = some p)
    (hR : ∀ x : ℝ, |R x - x| ≤ eps)
    (hEnc : ∀ i j : Fin 2,
      |applyPlanLin (corePlanExact p) (bVec (j = 0)) i -
        applyPlanLin denote (bVec (j = 0)) i| ≤ encBound) :
    ∀ i j : Fin 2,
      |corePlanExec R p (bVec (j = 0)) i -
        applyPlanLin denote (bVec (j = 0)) i| ≤
        corePlanBound p encBound (corePlanRoundBound p eps (0, 1)).1 := by
  intro i j
  have hbx := approx_bVec (j = 0)
  exact plan_replay_sound_fun bytes p denote R eps encBound
    (bVec (j = 0)) (bVec (j = 0)) 0 1 hdec hR hbx.1 hbx.2 (fun k => hEnc k j) i

/-- Replay soundness over decoded `CorePlan` values for `Bool`, `Nat`, and `Bool -> Bool` plans. -/
theorem plan_replay_sound_core (R : ℝ → ℝ) (eps : ℝ) (hR : ∀ x : ℝ, |R x - x| ≤ eps) :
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
  ⟨fun bytes p denote encBound hdec hEnc =>
      plan_replay_sound_bool bytes p denote R eps encBound hdec hR hEnc,
   fun bytes p denote encBound hdec hEnc =>
      plan_replay_sound_nat bytes p denote R eps encBound hdec hR hEnc,
   fun bytes p denote encBound xExec xExact ex mx hdec hxErr hxNorm hEnc =>
      plan_replay_sound_fun bytes p denote R eps encBound xExec xExact ex mx hdec hR hxErr hxNorm hEnc⟩

theorem plan_replay_sound_roundtrip (R : ℝ → ℝ) (eps : ℝ) (hR : ∀ x : ℝ, |R x - x| ≤ eps) :
    (∀ (p : CorePlan Ty.bool) (denote : Sem Ty.bool) (encBound : ℝ),
      (∀ i : Fin 2, |corePlanExact p i - denote i| ≤ encBound) →
      decodeCorePlan Ty.bool (encodeCorePlan p) = some p ∧
      ∀ i : Fin 2,
        |corePlanExec R p i - denote i| ≤
          corePlanBound p encBound (corePlanRoundBound p eps).1) ∧
    (∀ (p : CorePlan Ty.nat) (denote : Sem Ty.nat) (encBound : ℝ),
      (∀ i : Nat,
        |(show Finsupp Nat ℝ from corePlanExact p) i - (show Finsupp Nat ℝ from denote) i| ≤ encBound) →
      decodeCorePlan Ty.nat (encodeCorePlan p) = some p ∧
      ∀ i : Nat,
        |corePlanExec R p i - (show Finsupp Nat ℝ from denote) i| ≤
          corePlanBound p encBound (corePlanRoundBound p eps).1) ∧
    (∀ (p : CorePlan (Ty.arr Ty.bool Ty.bool))
       (denote : Sem (Ty.arr Ty.bool Ty.bool)) (encBound : ℝ)
       (xExec xExact : Fin 2 → ℝ) (ex mx : ℝ),
      (∀ k : Fin 2, |xExec k - xExact k| ≤ ex) →
      (∀ k : Fin 2, |xExact k| ≤ mx) →
      (∀ i : Fin 2,
        |applyPlanLin (corePlanExact p) xExact i -
          applyPlanLin denote xExact i| ≤ encBound) →
      decodeCorePlan (Ty.arr Ty.bool Ty.bool) (encodeCorePlan p) = some p ∧
      ∀ i : Fin 2,
        |corePlanExec R p xExec i -
          applyPlanLin denote xExact i| ≤
          corePlanBound p encBound (corePlanRoundBound p eps (ex, mx)).1) :=
  ⟨fun p denote encBound hEnc =>
      ⟨decodeCorePlan_encode p,
       plan_replay_sound_bool (encodeCorePlan p) p denote R eps encBound
         (decodeCorePlan_encode p) hR hEnc⟩,
   fun p denote encBound hEnc =>
      ⟨decodeCorePlan_encode p,
       plan_replay_sound_nat (encodeCorePlan p) p denote R eps encBound
         (decodeCorePlan_encode p) hR hEnc⟩,
   fun p denote encBound xExec xExact ex mx hxErr hxNorm hEnc =>
      ⟨decodeCorePlan_encode p,
       plan_replay_sound_fun (encodeCorePlan p) p denote R eps encBound
         xExec xExact ex mx (decodeCorePlan_encode p) hR hxErr hxNorm hEnc⟩⟩

abbrev ErrSpecQ : Ty → Type
  | Ty.bool => ℚ × ℚ
  | Ty.nat => ℚ × ℚ
  | Ty.arr a b => ErrSpecQ a → ErrSpecQ b

def zeroErrQ : (t : Ty) → ErrSpecQ t
  | Ty.bool => (0, 0)
  | Ty.nat => (0, 0)
  | Ty.arr _ b => fun _ => zeroErrQ b

def addErrQ : (t : Ty) → ℚ → ErrSpecQ t → ErrSpecQ t → ErrSpecQ t
  | Ty.bool, eps, (e1, m1), (e2, m2) => (eps + e1 + e2, m1 + m2)
  | Ty.nat, eps, (e1, m1), (e2, m2) => (eps + e1 + e2, m1 + m2)
  | Ty.arr _ b, eps, f, g => fun a => addErrQ b eps (f a) (g a)

def smulErrQ : (t : Ty) → ℚ → ℚ → ℚ → ErrSpecQ t → ErrSpecQ t
  | Ty.bool, eps, ec, mc, (e, m) => (eps + ec * (m + e) + mc * e, mc * m)
  | Ty.nat, eps, ec, mc, (e, m) => (eps + ec * (m + e) + mc * e, mc * m)
  | Ty.arr _ b, eps, ec, mc, f => fun a => smulErrQ b eps ec mc (f a)

def linComboErrQ (t : Ty) (eps ec mc : ℚ) (Vs : Nat → ErrSpecQ t) : List Nat → ErrSpecQ t
  | [] => zeroErrQ t
  | n :: rest => addErrQ t eps (smulErrQ t eps ec mc (Vs n)) (linComboErrQ t eps ec mc Vs rest)

def constMapErrQ (eps : ℚ) (M : Fin 2 → Fin 2 → ℚ) : ErrSpecQ (Ty.arr Ty.bool Ty.bool) :=
  fun (ex, mx) =>
    let mn := max (|M 0 0| + |M 0 1|) (|M 1 0| + |M 1 1|)
    (3 * eps + 2 * eps * (mx + ex) + mn * ex, mn * mx)

def corePlanErrSpecQ (eps : ℚ) : {t : Ty} → CorePlan t → ErrSpecQ t → ErrSpecQ t
  | _, CorePlan.basis _, _ => (eps, 1)
  | _, CorePlan.natBasis _, _ => (eps, 1)
  | _, CorePlan.shift q, acc => corePlanErrSpecQ eps q acc
  | _, CorePlan.add q r, acc =>
      addErrQ Ty.nat eps (corePlanErrSpecQ eps q acc) (corePlanErrSpecQ eps r acc)
  | _, CorePlan.natMix s q r, acc =>
      let (es, ms) := corePlanErrSpecQ eps s (zeroErrQ Ty.bool)
      addErrQ Ty.nat eps (smulErrQ Ty.nat eps es ms (corePlanErrSpecQ eps q acc))
                         (smulErrQ Ty.nat eps es ms (corePlanErrSpecQ eps r acc))
  | _, CorePlan.boolMix s q r, acc =>
      let (es, ms) := corePlanErrSpecQ eps s (zeroErrQ Ty.bool)
      addErrQ Ty.bool eps (smulErrQ Ty.bool eps es ms (corePlanErrSpecQ eps q acc))
                          (smulErrQ Ty.bool eps es ms (corePlanErrSpecQ eps r acc))
  | t, CorePlan.iter cnt base step, _ =>
      let N := maxIdxOf cnt 0
      let (ec, mc) := corePlanErrSpecQ eps cnt (zeroErrQ Ty.nat)
      let b := corePlanErrSpecQ eps base (zeroErrQ _)
      let S := fun w => corePlanErrSpecQ eps step w
      linComboErrQ t eps ec mc (fun n => funPow S n b) (List.range (N + 1))
  | _, CorePlan.app f a, _ =>
      corePlanErrSpecQ eps f (zeroErrQ _) (corePlanErrSpecQ eps a (zeroErrQ _))
  | _, CorePlan.constMap M, _ => constMapErrQ eps M
  | _, CorePlan.accVar, acc => acc

/-- Exact rational counterpart to `corePlanRoundBound` used by executable replay. -/
def corePlanRoundBoundQ {t : Ty} (p : CorePlan t) (eps : ℚ) : ErrSpecQ t :=
  corePlanErrSpecQ eps p (zeroErrQ t)

def corePlanBoundQ {t : Ty} (_p : CorePlan t) (encBound rndBound : ℚ) : ℚ :=
  encBound + rndBound

/-- Type-indexed exactness relation equating cast `ErrSpecQ` values to `ErrSpec`. -/
def ErrSpecEq : (t : Ty) → ErrSpecQ t → ErrSpec t → Prop
  | Ty.bool, (eq, mq), (er, mr) => (eq : ℝ) = er ∧ (mq : ℝ) = mr
  | Ty.nat, (eq, mq), (er, mr) => (eq : ℝ) = er ∧ (mq : ℝ) = mr
  | Ty.arr a b, fq, fr =>
      ∀ aq ar, ErrSpecEq a aq ar → ErrSpecEq b (fq aq) (fr ar)

lemma errSpecEq_zero (t : Ty) : ErrSpecEq t (zeroErrQ t) (zeroErr t) := by
  induction t with
  | bool => simp [ErrSpecEq, zeroErrQ, zeroErr]
  | nat => simp [ErrSpecEq, zeroErrQ, zeroErr]
  | arr _ _ _ ihb => intro _ _ _; exact ihb

lemma errSpecEq_add {t : Ty} (eps : ℚ) {xq yq : ErrSpecQ t} {xr yr : ErrSpec t}
    (hx : ErrSpecEq t xq xr) (hy : ErrSpecEq t yq yr) :
    ErrSpecEq t (addErrQ t eps xq yq) (addErr t (eps : ℝ) xr yr) := by
  induction t with
  | bool =>
      rcases xq with ⟨e1q, m1q⟩; rcases yq with ⟨e2q, m2q⟩
      rcases xr with ⟨e1r, m1r⟩; rcases yr with ⟨e2r, m2r⟩
      rcases hx with ⟨h1, h2⟩; rcases hy with ⟨h3, h4⟩
      exact ⟨by push_cast; linarith, by push_cast; linarith⟩
  | nat =>
      rcases xq with ⟨e1q, m1q⟩; rcases yq with ⟨e2q, m2q⟩
      rcases xr with ⟨e1r, m1r⟩; rcases yr with ⟨e2r, m2r⟩
      rcases hx with ⟨h1, h2⟩; rcases hy with ⟨h3, h4⟩
      exact ⟨by push_cast; linarith, by push_cast; linarith⟩
  | arr _ _ _ ihb =>
      intro aq ar ha
      exact ihb (hx aq ar ha) (hy aq ar ha)

lemma errSpecEq_smul {t : Ty} (eps ec mc : ℚ) {xq : ErrSpecQ t} {xr : ErrSpec t}
    (hx : ErrSpecEq t xq xr) :
    ErrSpecEq t (smulErrQ t eps ec mc xq) (smulErr t (eps : ℝ) (ec : ℝ) (mc : ℝ) xr) := by
  induction t with
  | bool =>
      rcases xq with ⟨eq, mq⟩; rcases xr with ⟨er, mr⟩
      rcases hx with ⟨h1, h2⟩
      exact ⟨by push_cast; rw [h1, h2],
             by push_cast; rw [h2]⟩
  | nat =>
      rcases xq with ⟨eq, mq⟩; rcases xr with ⟨er, mr⟩
      rcases hx with ⟨h1, h2⟩
      exact ⟨by push_cast; rw [h1, h2],
             by push_cast; rw [h2]⟩
  | arr _ _ _ ihb =>
      intro aq ar ha
      exact ihb (hx aq ar ha)

lemma errSpecEq_funPow {t : Ty} (Sq : ErrSpecQ t → ErrSpecQ t) (Sr : ErrSpec t → ErrSpec t)
    (hS : ∀ wq wr, ErrSpecEq t wq wr → ErrSpecEq t (Sq wq) (Sr wr))
    (bq : ErrSpecQ t) (br : ErrSpec t) (hb : ErrSpecEq t bq br) :
    ∀ n : Nat, ErrSpecEq t (funPow Sq n bq) (funPow Sr n br) := by
  intro n
  induction n with
  | zero => exact hb
  | succ _ ih => exact hS _ _ ih

lemma errSpecEq_linCombo {t : Ty} (eps ec mc : ℚ)
    (Vq : Nat → ErrSpecQ t) (Vr : Nat → ErrSpec t)
    (hV : ∀ n, ErrSpecEq t (Vq n) (Vr n)) (L : List Nat) :
    ErrSpecEq t (linComboErrQ t eps ec mc Vq L)
      (linComboErr t (eps : ℝ) (ec : ℝ) (mc : ℝ) Vr L) := by
  induction L with
  | nil => exact errSpecEq_zero t
  | cons n rest ih =>
      exact errSpecEq_add eps (errSpecEq_smul eps ec mc (hV n)) ih

lemma errSpecEq_constMap (eps : ℚ) (M : Fin 2 → Fin 2 → ℚ) :
    ErrSpecEq (Ty.arr Ty.bool Ty.bool) (constMapErrQ eps M) (constMapErr (eps : ℝ) M) := by
  intro aq ar ha
  rcases aq with ⟨exq, mxq⟩; rcases ar with ⟨exr, mxr⟩
  rcases ha with ⟨hx, hm⟩
  simp only [ErrSpecEq, constMapErrQ, constMapErr]
  constructor
  · push_cast; rw [hx, hm]
  · push_cast; rw [hm]

theorem corePlanErrSpecQ_eq (eps : ℚ) {t : Ty} (p : CorePlan t)
    (accQ : ErrSpecQ t) (accR : ErrSpec t) (hacc : ErrSpecEq t accQ accR) :
    ErrSpecEq t (corePlanErrSpecQ eps p accQ) (corePlanErrSpec (eps : ℝ) p accR) := by
  induction p with
  | basis _ => simp [ErrSpecEq, corePlanErrSpecQ, corePlanErrSpec]
  | natBasis _ => simp [ErrSpecEq, corePlanErrSpecQ, corePlanErrSpec]
  | shift _ ih => exact ih accQ accR hacc
  | add _ _ ihq ihr =>
      exact errSpecEq_add eps (ihq accQ accR hacc) (ihr accQ accR hacc)
  | natMix s _ _ ihs ihq ihr =>
      have hs := ihs (zeroErrQ Ty.bool) (zeroErr Ty.bool) (errSpecEq_zero Ty.bool)
      rcases hs with ⟨hse, hsm⟩
      exact errSpecEq_add eps
        (by
          have := errSpecEq_smul eps (corePlanErrSpecQ eps s (zeroErrQ Ty.bool)).1
            (corePlanErrSpecQ eps s (zeroErrQ Ty.bool)).2 (ihq accQ accR hacc)
          simpa [hse, hsm] using this)
        (by
          have := errSpecEq_smul eps (corePlanErrSpecQ eps s (zeroErrQ Ty.bool)).1
            (corePlanErrSpecQ eps s (zeroErrQ Ty.bool)).2 (ihr accQ accR hacc)
          simpa [hse, hsm] using this)
  | boolMix s _ _ ihs ihq ihr =>
      have hs := ihs (zeroErrQ Ty.bool) (zeroErr Ty.bool) (errSpecEq_zero Ty.bool)
      rcases hs with ⟨hse, hsm⟩
      exact errSpecEq_add eps
        (by
          have := errSpecEq_smul eps (corePlanErrSpecQ eps s (zeroErrQ Ty.bool)).1
            (corePlanErrSpecQ eps s (zeroErrQ Ty.bool)).2 (ihq accQ accR hacc)
          simpa [hse, hsm] using this)
        (by
          have := errSpecEq_smul eps (corePlanErrSpecQ eps s (zeroErrQ Ty.bool)).1
            (corePlanErrSpecQ eps s (zeroErrQ Ty.bool)).2 (ihr accQ accR hacc)
          simpa [hse, hsm] using this)
  | iter cnt base step ihc ihb ihs =>
      dsimp only [corePlanErrSpecQ, corePlanErrSpec]
      have hc := ihc (zeroErrQ Ty.nat) (zeroErr Ty.nat) (errSpecEq_zero Ty.nat)
      rcases hc with ⟨hce, hcm⟩
      have hb := ihb (zeroErrQ _) (zeroErr _) (errSpecEq_zero _)
      have hpow : ∀ n, ErrSpecEq _
          (funPow (fun w => corePlanErrSpecQ eps step w) n (corePlanErrSpecQ eps base (zeroErrQ _)))
          (funPow (fun w => corePlanErrSpec (eps : ℝ) step w) n (corePlanErrSpec (eps : ℝ) base (zeroErr _))) :=
        errSpecEq_funPow _ _ (fun wq wr hw => ihs wq wr hw) _ _ hb
      have hlin := errSpecEq_linCombo eps
        (corePlanErrSpecQ eps cnt (zeroErrQ Ty.nat)).1
        (corePlanErrSpecQ eps cnt (zeroErrQ Ty.nat)).2 _ _ hpow (List.range (maxIdxOf cnt 0 + 1))
      simpa [hce, hcm] using hlin
  | app _ _ ihf iha =>
      exact ihf (zeroErrQ _) (zeroErr _) (errSpecEq_zero _) _ _
        (iha (zeroErrQ _) (zeroErr _) (errSpecEq_zero _))
  | constMap M => exact errSpecEq_constMap eps M
  | accVar => exact hacc

theorem corePlanRoundBoundQ_eq (eps : ℚ) {t : Ty} (p : CorePlan t) :
    ErrSpecEq t (corePlanRoundBoundQ p eps) (corePlanRoundBound p (eps : ℝ)) :=
  corePlanErrSpecQ_eq eps p (zeroErrQ t) (zeroErr t) (errSpecEq_zero t)

theorem corePlanBoundQ_eq {t : Ty} (p : CorePlan t) (enc rnd : ℚ) :
    (corePlanBoundQ p enc rnd : ℝ) = corePlanBound p (enc : ℝ) (rnd : ℝ) := by
  simp [corePlanBoundQ, corePlanBound]

def parseRatQ (s : String) : Option ℚ :=
  match s.splitOn "/" with
  | [ns, ds] =>
      match ns.toInt?, ds.toNat? with
      | some n, some d =>
          if d = 0 then none
          else some (Rat.divInt n (d : ℤ))
      | _, _ => none
  | [ns] =>
      match ns.toInt? with
      | some n => some (n : ℚ)
      | none => none
  | _ => none

def parseBytesCsv (s : String) : Option (List Nat) :=
  if s.trim.isEmpty then some []
  else
    let parts := s.splitOn ","
    parts.mapM (fun part =>
      match part.trim.toNat? with
      | some b => if b < 256 then some b else none
      | none => none)

def ratStr (q : ℚ) : String :=
  s!"{q.num}/{q.den}"

/-- Decode a canonical `CorePlan` byte stream with total `decodeCorePlan`, check exact
    canonical re-encoding, compute the proved exact rational bound, and enforce exact
    equality with `expectedStr`. -/
def replayLine (tyName bytesCsv epsStr encStr expectedStr exStr mxStr : String) : String :=
  match parseBytesCsv bytesCsv, parseRatQ epsStr, parseRatQ encStr,
        parseRatQ expectedStr, parseRatQ exStr, parseRatQ mxStr with
  | some bs, some epsQ, some encQ, some expectedQ, some exQ, some mxQ =>
      if epsQ < 0 || encQ < 0 || expectedQ < 0 || exQ < 0 || mxQ < 0 then
        "REJECT|negative_parameter"
      else
        match tyName with
        | "bool" =>
            match decodeCorePlan Ty.bool bs with
            | none => "REJECT|decode_failed"
            | some p =>
                if encodeCorePlan p != bs then "REJECT|non_canonical_bytes"
                else
                  let b := corePlanBoundQ p encQ (corePlanRoundBoundQ p epsQ).1
                  if b == expectedQ then s!"ACCEPT|bool|{ratStr b}|{bs.length}"
                  else s!"REJECT|bound_mismatch|{ratStr b}|{ratStr expectedQ}"
        | "nat" =>
            match decodeCorePlan Ty.nat bs with
            | none => "REJECT|decode_failed"
            | some p =>
                if encodeCorePlan p != bs then "REJECT|non_canonical_bytes"
                else
                  let b := corePlanBoundQ p encQ (corePlanRoundBoundQ p epsQ).1
                  if b == expectedQ then s!"ACCEPT|nat|{ratStr b}|{bs.length}"
                  else s!"REJECT|bound_mismatch|{ratStr b}|{ratStr expectedQ}"
        | "bool_to_bool" =>
            match decodeCorePlan (Ty.arr Ty.bool Ty.bool) bs with
            | none => "REJECT|decode_failed"
            | some p =>
                if encodeCorePlan p != bs then "REJECT|non_canonical_bytes"
                else
                  let b := corePlanBoundQ p encQ (corePlanRoundBoundQ p epsQ (exQ, mxQ)).1
                  if b == expectedQ then s!"ACCEPT|bool_to_bool|{ratStr b}|{bs.length}"
                  else s!"REJECT|bound_mismatch|{ratStr b}|{ratStr expectedQ}"
        | _ => "REJECT|unsupported_type"
  | _, _, _, _, _, _ => "REJECT|parse_error"

#print axioms corePlanRoundBoundQ_eq
#print axioms corePlanBoundQ_eq

#print axioms decodeCorePlan_encode
#print axioms corePlanExec_approx
#print axioms plan_replay_sound_bool
#print axioms plan_replay_sound_nat
#print axioms plan_replay_sound_fun
#print axioms plan_replay_sound_fun_basis
#print axioms plan_replay_sound_core
#print axioms plan_replay_sound_roundtrip

end Rum
