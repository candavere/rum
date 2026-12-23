import Rum.Syntax

namespace Rum

/-- Ordinary values. The function case is a closure, which is strictly
positive because List is a positive functor. -/
inductive Val where
  | vb : Bool → Val
  | vn : Nat → Val
  | vfun : Term → List (Nat × Val) → Nat → Val

abbrev Env := List (Nat × Val)

def envGet (i : Nat) : Env → Option Val
  | [] => none
  | (j, v) :: rest => if i = j then some v else envGet i rest

mutual
  partial def iterGo (env : Env) (y : Nat) (s : Term) : Nat → Val → Val
    | 0, acc => acc
    | n+1, acc => iterGo env y s n (eval ((y, acc) :: env) s |>.getD acc)

  partial def eval : Env → Term → Option Val
    | env, Term.var i => envGet i env
    | _, Term.truth => some (Val.vb true)
    | _, Term.falsity => some (Val.vb false)
    | _, Term.zero => some (Val.vn 0)
    | env, Term.succ n => do
        let v <- eval env n
        match v with
        | Val.vn k => some (Val.vn (k + 1))
        | _ => none
    | env, Term.cond p l r => do
        let vp <- eval env p
        match vp with
        | Val.vb true => eval env l
        | Val.vb false => eval env r
        | _ => none
    | env, Term.lam i body => some (Val.vfun body env i)
    | env, Term.app f a => do
        let vf <- eval env f
        let va <- eval env a
        match vf with
        | Val.vfun body cenv i => eval ((i, va) :: cenv) body
        | _ => none
    | env, Term.iter c z y s => do
        let vc <- eval env c
        match vc with
        | Val.vn k => some (iterGo env y s k (eval env z |>.getD (Val.vn 0)))
        | _ => none
end

def evalClosed (e : Term) : Option Val := eval [] e

end Rum
