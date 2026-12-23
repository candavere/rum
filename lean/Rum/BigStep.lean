import Rum.Eval

namespace Rum

mutual
  inductive BigStep : Env → Term → Val → Prop where
    | var {env : Env} {i : Nat} {v : Val} (h : envGet i env = some v) :
        BigStep env (Term.var i) v
    | truth (env : Env) : BigStep env Term.truth (Val.vb true)
    | falsity (env : Env) : BigStep env Term.falsity (Val.vb false)
    | zero (env : Env) : BigStep env Term.zero (Val.vn 0)
    | succ {env : Env} {n : Term} {k : Nat} (hn : BigStep env n (Val.vn k)) :
        BigStep env (Term.succ n) (Val.vn (k + 1))
    | cond_true {env : Env} {p l r : Term} {v : Val}
        (hp : BigStep env p (Val.vb true)) (hl : BigStep env l v) :
        BigStep env (Term.cond p l r) v
    | cond_false {env : Env} {p l r : Term} {v : Val}
        (hp : BigStep env p (Val.vb false)) (hr : BigStep env r v) :
        BigStep env (Term.cond p l r) v
    | lam (env : Env) (i : Nat) (body : Term) :
        BigStep env (Term.lam i body) (Val.vfun body env i)
    | app {env : Env} {f a : Term} {body : Term} {cenv : Env} {i : Nat} {va v : Val}
        (hf : BigStep env f (Val.vfun body cenv i))
        (ha : BigStep env a va) (hb : BigStep ((i, va) :: cenv) body v) :
        BigStep env (Term.app f a) v
    | iter {env : Env} {c z s : Term} {y k : Nat} {acc v : Val}
        (hc : BigStep env c (Val.vn k)) (hz : BigStep env z acc)
        (hi : IterBigStep env y s k acc v) :
        BigStep env (Term.iter c z y s) v

  inductive IterBigStep : Env → Nat → Term → Nat → Val → Val → Prop where
    | zero (env : Env) (y : Nat) (s : Term) (acc : Val) :
        IterBigStep env y s 0 acc acc
    | succ {env : Env} {y : Nat} {s : Term} {n : Nat} {acc acc' v : Val}
        (hs : BigStep ((y, acc) :: env) s acc')
        (hi : IterBigStep env y s n acc' v) :
        IterBigStep env y s (n + 1) acc v
end

def iterFuelWith (step : Env → Term → Option Val)
    (env : Env) (y : Nat) (s : Term) : Nat → Val → Option Val
  | 0, acc => some acc
  | n + 1, acc => do
      let acc' <- step ((y, acc) :: env) s
      iterFuelWith step env y s n acc'

def evalFuelStep (rec : Env → Term → Option Val) (env : Env) (e : Term) : Option Val :=
  match e with
  | Term.var i => envGet i env
  | Term.truth => some (Val.vb true)
  | Term.falsity => some (Val.vb false)
  | Term.zero => some (Val.vn 0)
  | Term.succ e' => do
      let v <- rec env e'
      match v with
      | Val.vn k => some (Val.vn (k + 1))
      | _ => none
  | Term.cond p l r => do
      let vp <- rec env p
      match vp with
      | Val.vb true => rec env l
      | Val.vb false => rec env r
      | _ => none
  | Term.lam i body => some (Val.vfun body env i)
  | Term.app f a => do
      let vf <- rec env f
      let va <- rec env a
      match vf with
      | Val.vfun body cenv i => rec ((i, va) :: cenv) body
      | _ => none
  | Term.iter c z y s => do
      let vc <- rec env c
      match vc with
      | Val.vn k => do
          let acc <- rec env z
          iterFuelWith rec env y s k acc
      | _ => none

def evalFuel : Nat → Env → Term → Option Val
  | 0, _, _ => none
  | n + 1, env, e => evalFuelStep (evalFuel n) env e

theorem iterFuelWith_sound_of {step : Env → Term → Option Val}
    (ih : ∀ (env : Env) (e : Term) (v : Val), step env e = some v → BigStep env e v) :
    ∀ (env : Env) (y : Nat) (s : Term) (k : Nat) (acc v : Val),
      iterFuelWith step env y s k acc = some v → IterBigStep env y s k acc v := by
  intro env y s k acc v h
  induction k generalizing acc with
  | zero =>
      simp [iterFuelWith] at h
      subst v
      exact IterBigStep.zero env y s acc
  | succ k ihk =>
      simp only [iterFuelWith] at h
      cases hstep : step ((y, acc) :: env) s with
      | none => simp [hstep] at h
      | some acc' =>
          have hs : BigStep ((y, acc) :: env) s acc' := ih ((y, acc) :: env) s acc' hstep
          have hv : iterFuelWith step env y s k acc' = some v := by simpa [hstep] using h
          exact IterBigStep.succ hs (ihk acc' hv)

theorem evalFuel_sound :
    ∀ (n : Nat) (env : Env) (e : Term) (v : Val),
      evalFuel n env e = some v → BigStep env e v := by
  intro n
  induction n with
  | zero =>
      intro env e v h
      simp [evalFuel, evalFuelStep] at h
  | succ n ih =>
      intro env e v h
      cases e with
      | var i => exact BigStep.var (by simpa [evalFuel, evalFuelStep] using h)
      | truth =>
          have hv : v = Val.vb true := by simpa [evalFuel, evalFuelStep] using h.symm
          subst v
          exact BigStep.truth env
      | falsity =>
          have hv : v = Val.vb false := by simpa [evalFuel, evalFuelStep] using h.symm
          subst v
          exact BigStep.falsity env
      | zero =>
          have hv : v = Val.vn 0 := by simpa [evalFuel, evalFuelStep] using h.symm
          subst v
          exact BigStep.zero env
      | succ e' =>
          cases he : evalFuel n env e' with
          | none => simp [evalFuel, evalFuelStep, he] at h
          | some ve =>
              cases ve with
              | vb _ => simp [evalFuel, evalFuelStep, he] at h
              | vfun _ _ _ => simp [evalFuel, evalFuelStep, he] at h
              | vn k =>
                  have hv : Val.vn (k + 1) = v := by simpa [evalFuel, evalFuelStep, he] using h
                  subst v
                  exact BigStep.succ (ih env e' (Val.vn k) he)
      | cond p l r =>
          cases hp : evalFuel n env p with
          | none => simp [evalFuel, evalFuelStep, hp] at h
          | some vp =>
              cases vp with
              | vn _ => simp [evalFuel, evalFuelStep, hp] at h
              | vfun _ _ _ => simp [evalFuel, evalFuelStep, hp] at h
              | vb bp =>
                  cases bp with
                  | false =>
                      exact BigStep.cond_false (ih env p (Val.vb false) hp)
                        (ih env r v (by simpa [evalFuel, evalFuelStep, hp] using h))
                  | true =>
                      exact BigStep.cond_true (ih env p (Val.vb true) hp)
                        (ih env l v (by simpa [evalFuel, evalFuelStep, hp] using h))
      | lam i body =>
          have hv : v = Val.vfun body env i := by simpa [evalFuel, evalFuelStep] using h.symm
          subst v
          exact BigStep.lam env i body
      | app f a =>
          cases hf : evalFuel n env f with
          | none => simp [evalFuel, evalFuelStep, hf] at h
          | some vf =>
              cases ha : evalFuel n env a with
              | none => simp [evalFuel, evalFuelStep, hf, ha] at h
              | some va =>
                  cases vf with
                  | vb _ => simp [evalFuel, evalFuelStep, hf, ha] at h
                  | vn _ => simp [evalFuel, evalFuelStep, hf, ha] at h
                  | vfun body cenv i =>
                      exact BigStep.app (ih env f (Val.vfun body cenv i) hf)
                        (ih env a va ha)
                        (ih ((i, va) :: cenv) body v (by simpa [evalFuel, evalFuelStep, hf, ha] using h))
      | iter c z y s =>
          cases hc : evalFuel n env c with
          | none => simp [evalFuel, evalFuelStep, hc] at h
          | some vc =>
              cases vc with
              | vb _ => simp [evalFuel, evalFuelStep, hc] at h
              | vfun _ _ _ => simp [evalFuel, evalFuelStep, hc] at h
              | vn k =>
                  cases hz : evalFuel n env z with
                  | none => simp [evalFuel, evalFuelStep, hc, hz] at h
                  | some acc =>
                      exact BigStep.iter (ih env c (Val.vn k) hc)
                        (ih env z acc hz)
                        (iterFuelWith_sound_of ih env y s k acc v (by
                          simpa [evalFuel, evalFuelStep, hc, hz] using h))

#print axioms evalFuel_sound

end Rum
