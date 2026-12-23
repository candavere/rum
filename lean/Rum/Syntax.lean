namespace Rum

inductive Ty where
  | bool
  | nat
  | arr (a b : Ty)
  deriving DecidableEq, Repr

inductive Term where
  | var (i : Nat)
  | app (f a : Term)
  | cond (p l r : Term)
  | lam (i : Nat) (b : Term)
  | iter (c z : Term) (y : Nat) (s : Term)
  | truth
  | falsity
  | zero
  | succ (n : Term)
  deriving Repr

end Rum
