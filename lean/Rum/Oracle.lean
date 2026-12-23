import Rum.GeneralLink
import Rum.BigStep
import Mathlib.Tactic

noncomputable section

namespace Rum.Oracle

def keywords : List String :=
  ["def", "extern", "Bool", "Nat", "Vec", "fun", "if", "then", "else",
   "true", "false", "zero", "succ", "iter"]

def isKeyword (s : String) : Bool := keywords.contains s

def isIdentStart (c : Char) : Bool :=
  (c ≥ 'a' ∧ c ≤ 'z') || (c ≥ 'A' ∧ c ≤ 'Z') || c = '_'

def isIdentRest (c : Char) : Bool :=
  isIdentStart c || (c ≥ '0' ∧ c ≤ '9')

def isDigit (c : Char) : Bool := c ≥ '0' ∧ c ≤ '9'

def firstChar (s : String) : Option Char := s.toList.head?

def isNumeralStr (s : String) : Bool :=
  match firstChar s with
  | some c => isDigit c && s.toList.all isDigit
  | none => false

def isIdentStr (s : String) : Bool :=
  match firstChar s with
  | some c => isIdentStart c && !isKeyword s
  | none => false

partial def skipComment : List Char → List Char
  | [] => []
  | '\n' :: r => r
  | _ :: r => skipComment r

partial def tokenizeAux : List Char → List String → List String
  | [], acc => acc.reverse
  | '#' :: rest, acc => tokenizeAux (skipComment rest) acc
  | c :: rest, acc =>
      if c = ' ' || c = '\t' || c = '\n' || c = '\r' then
        tokenizeAux rest acc
      else if c = '-' || c = '=' then
        match rest with
        | '>' :: more => tokenizeAux more ((c.toString ++ ">") :: acc)
        | _ => tokenizeAux rest (c.toString :: acc)
      else if c = '(' || c = ')' || c = '{' || c = '}' || c = '[' || c = ']' ||
              c = ':' || c = '.' || c = ';' then
        tokenizeAux rest (c.toString :: acc)
      else if isDigit c then
        let (word, more) := (c :: rest).span isDigit
        tokenizeAux more (word.asString :: acc)
      else if isIdentStart c then
        let (word, more) := (c :: rest).span isIdentRest
        tokenizeAux more (word.asString :: acc)
      else
        []

def tokenize (s : String) : List String := tokenizeAux s.toList []

inductive RExpr where
  | var (name : String)
  | truth
  | falsity
  | zero
  | succ (e : RExpr)
  | app (f a : RExpr)
  | cond (p l r : RExpr)
  | lam (name : String) (ty : Ty) (body : RExpr)
  | iter (count base : RExpr) (name : String) (step : RExpr)

structure RProgram where
  name : String
  ty : Ty
  body : RExpr

mutual
  partial def parseTy : List String → Option (Ty × List String)
    | tok :: rest =>
        if tok = "Bool" then some (Ty.bool, rest)
        else if tok = "Nat" then some (Ty.nat, rest)
        else if tok = "(" then do
          let (t, r1) <- parseTyArrow rest
          match r1 with
          | ")" :: r2 => some (t, r2)
          | _ => none
        else none
    | [] => none

  partial def parseTyArrow (toks : List String) : Option (Ty × List String) := do
    let (t, rest) <- parseTy toks
    match rest with
    | "->" :: more => do
        let (r, rest') <- parseTyArrow more
        some (Ty.arr t r, rest')
    | _ => some (t, rest)
end

def isAtomStart (s : String) : Bool :=
  s = "(" || s = "succ" || s = "true" || s = "false" || s = "zero" ||
  isNumeralStr s || isIdentStr s

def numeralExpr (n : Nat) : RExpr :=
  Nat.rec RExpr.zero (fun _ acc => RExpr.succ acc) n

mutual
  partial def parseAtom : List String → Option (RExpr × List String)
    | "(" :: rest => do
        let (e, r1) <- parseTerm rest
        match r1 with
        | ")" :: r2 => some (e, r2)
        | _ => none
    | "succ" :: rest => do
        let (e, r1) <- parseAtom rest
        some (RExpr.succ e, r1)
    | "true" :: rest => some (RExpr.truth, rest)
    | "false" :: rest => some (RExpr.falsity, rest)
    | "zero" :: rest => some (RExpr.zero, rest)
    | s :: rest =>
        if isNumeralStr s then some (numeralExpr s.toNat!, rest)
        else if isIdentStr s then some (RExpr.var s, rest)
        else none
    | [] => none

  partial def parseAppMore (f : RExpr) : List String → Option (RExpr × List String)
    | toks =>
        if match toks with | t :: _ => isAtomStart t | [] => false then do
          let (a, rest) <- parseAtom toks
          parseAppMore (RExpr.app f a) rest
        else some (f, toks)

  partial def parseTerm : List String → Option (RExpr × List String)
    | "if" :: rest => do
        let (p, r1) <- parseTerm rest
        match r1 with
        | "then" :: r2 => do
            let (l, r3) <- parseTerm r2
            match r3 with
            | "else" :: r4 => do
                let (r, r5) <- parseTerm r4
                some (RExpr.cond p l r, r5)
            | _ => none
        | _ => none
    | "fun" :: name :: ":" :: rest =>
        if !isIdentStr name then none
        else do
          let (ty, r1) <- parseTyArrow rest
          match r1 with
          | "." :: r2 => do
              let (body, r3) <- parseTerm r2
              some (RExpr.lam name ty body, r3)
          | _ => none
    | "iter" :: rest => do
        let (c, r1) <- parseTerm rest
        match r1 with
        | "{" :: "zero" :: "=>" :: r2 => do
            let (z, r3) <- parseTerm r2
            match r3 with
            | ";" :: "succ" :: y :: "=>" :: r4 =>
                if !isIdentStr y then none
                else do
                  let (s, r5) <- parseTerm r4
                  match r5 with
                  | "}" :: r6 => some (RExpr.iter c z y s, r6)
                  | _ => none
            | _ => none
        | _ => none
    | toks => do
        let (f, rest) <- parseAtom toks
        parseAppMore f rest
end

def parseProgram (s : String) : Option RProgram := do
  let toks := tokenize s
  match toks with
  | "def" :: name :: ":" :: rest =>
      if !isIdentStr name then none
      else do
        let (ty, r1) <- parseTyArrow rest
        match r1 with
        | "=" :: r2 => do
            let (body, r3) <- parseTerm r2
            if r3.isEmpty then some ⟨name, ty, body⟩ else none
        | _ => none
  | _ => none

structure RState where
  next : Nat
  scope : List (String × Nat)
  table : Table

def initState : RState := ⟨0, [], fun _ => none⟩

def lookupScope : List (String × Nat) → String → Option Nat
  | [], _ => none
  | (n, id) :: rest, s => if n = s then some id else lookupScope rest s

def mergeTable (T₁ T₂ : Table) : Table :=
  fun b => match T₂ b with | some t => some t | none => T₁ b

/-- Resolve named binders to fresh ids, rejecting shadowing. Returns the resolved
    term and the binder-type table from fun annotations. -/
partial def resolveAux (st : RState) : RExpr → Option (Term × RState)
  | RExpr.var name => do
      let id <- lookupScope st.scope name
      some (Term.var id, st)
  | RExpr.truth => some (Term.truth, st)
  | RExpr.falsity => some (Term.falsity, st)
  | RExpr.zero => some (Term.zero, st)
  | RExpr.succ e => do
      let (e', st') <- resolveAux st e
      some (Term.succ e', st')
  | RExpr.app f a => do
      let (f', st1) <- resolveAux st f
      let (a', st2) <- resolveAux st1 a
      some (Term.app f' a', st2)
  | RExpr.cond p l r => do
      let (p', st1) <- resolveAux st p
      let (l', st2) <- resolveAux st1 l
      let (r', st3) <- resolveAux st2 r
      some (Term.cond p' l' r', st3)
  | RExpr.lam name ty body => do
      if (lookupScope st.scope name).isSome then none
      else do
        let id := st.next
        let st1 : RState :=
          ⟨id + 1, (name, id) :: st.scope, Function.update st.table id ty⟩
        let (body', st2) <- resolveAux st1 body
        some (Term.lam id body', { st2 with scope := st.scope })
  | RExpr.iter c z name s => do
      let (c', st1) <- resolveAux st c
      let (z', st2) <- resolveAux st1 z
      if (lookupScope st2.scope name).isSome then none
      else do
        let id := st2.next
        let st3 : RState := ⟨id + 1, (name, id) :: st2.scope, st2.table⟩
        let (s', st4) <- resolveAux st3 s
        some (Term.iter c' z' id s', { st4 with scope := st2.scope })

def resolve (e : RExpr) : Option (Term × Table) := do
  let (t, st) <- resolveAux initState e
  some (t, st.table)

/-- Pure linear type inference. Returns the inferred type, the residual context,
    and the completed binder table (including inferred iter binder types). -/
def inferTyOnly (T : Table) (Γ : Ids) (e : Term) :
    Option (Ty × Ids × Table) :=
  match e with
  | Term.var b =>
      if _ : b ∈ Γ then
        match T b with
        | some t => some (t, rem Γ (one b), T)
        | none => none
      else none
  | Term.truth => some (Ty.bool, Γ, T)
  | Term.falsity => some (Ty.bool, Γ, T)
  | Term.zero => some (Ty.nat, Γ, T)
  | Term.succ n => do
      let (t, ρ, T') <- inferTyOnly T Γ n
      if t = Ty.nat then some (Ty.nat, ρ, T') else none
  | Term.app f a => do
      let (tf, δ, T₁) <- inferTyOnly T Γ f
      match tf with
      | Ty.arr ta t => do
          let (ta', ρ, T₂) <- inferTyOnly T₁ δ a
          if ta' = ta then some (t, ρ, mergeTable T₁ T₂) else none
      | _ => none
  | Term.cond p l r => do
      let (tp, δ, T₁) <- inferTyOnly T Γ p
      if tp = Ty.bool then do
        let (tl, ρl, T₂) <- inferTyOnly T₁ δ l
        let (tr, ρr, T₃) <- inferTyOnly T₂ δ r
        if tl = tr then
          if ρl = ρr then some (tr, ρr, mergeTable T₂ T₃) else none
        else none
      else none
  | Term.lam b body =>
      if b ∈ Γ then none
      else
        match T b with
        | none => none
        | some a => do
            let (t, ρ, T') <- inferTyOnly T (b :: Γ) body
            if b ∈ ρ then none else some (Ty.arr a t, ρ, T')
  | Term.iter c z y s =>
      if y ∈ Γ then none
      else
        match inferTyOnly T Γ c with
        | none => none
        | some (tc, δ, T₁) =>
            if tc ≠ Ty.nat then none
            else
              match inferTyOnly T₁ δ z with
              | none => none
              | some (tz, ρ, T₂) =>
                  if T₂ y ≠ none then none
                  else
                    let Ty' : Table := Function.update T₂ y tz
                    match inferTyOnly Ty' [y] s with
                    | none => none
                    | some (ts, ρs, T₃) =>
                        if ts = tz && ρs = [] then some (tz, ρ, T₃) else none

def checkStrict (T : Table) (Γ : Ids) (e : Term) :
    Option (Σ (t : Ty), Σ (ρ : Ids), Strict T e t Γ ρ) :=
  match e with
  | Term.var b =>
      if hb : b ∈ Γ then
        match hT : T b with
        | some t => some ⟨t, rem Γ (one b), Strict.var hb hT⟩
        | none => none
      else none
  | Term.truth => some ⟨Ty.bool, Γ, Strict.truth⟩
  | Term.falsity => some ⟨Ty.bool, Γ, Strict.falsity⟩
  | Term.zero => some ⟨Ty.nat, Γ, Strict.zero⟩
  | Term.succ n => do
      let ⟨t, ρ, dn⟩ <- checkStrict T Γ n
      if h : t = Ty.nat then some ⟨Ty.nat, ρ, Strict.succ (h ▸ dn)⟩ else none
  | Term.app f a => do
      let ⟨tf, δ, df⟩ <- checkStrict T Γ f
      match tf with
      | Ty.arr ta t => do
          let ⟨ta', ρ, da⟩ <- checkStrict T δ a
          if h : ta' = ta then some ⟨t, ρ, Strict.app df (h ▸ da)⟩ else none
      | _ => none
  | Term.cond p l r => do
      let ⟨tp, δ, dp⟩ <- checkStrict T Γ p
      if h : tp = Ty.bool then do
        let ⟨tl, ρl, dl⟩ <- checkStrict T δ l
        let ⟨tr, ρr, dr⟩ <- checkStrict T δ r
        if ht : tl = tr then
          if hr : ρl = ρr then
            have dp' : Strict T p Ty.bool Γ δ := by cases h; exact dp
            have dl' : Strict T l tr δ ρr := by cases ht; cases hr; exact dl
            some ⟨tr, ρr, Strict.cond dp' dl' dr⟩
          else none
        else none
      else none
  | Term.lam b body =>
      if hbΓ : b ∈ Γ then none
      else
        match hT : T b with
        | none => none
        | some a => do
            let ⟨t, ρ, db⟩ <- checkStrict T (b :: Γ) body
            if hbρ : b ∈ ρ then none
            else some ⟨Ty.arr a t, ρ, Strict.lam hbΓ hbρ hT db⟩
  | Term.iter c z y s =>
      if hyΓ : y ∈ Γ then none
      else
        match hT : T y with
        | none => none
        | some t => do
            let ⟨tc, δ, dc⟩ <- checkStrict T Γ c
            if hc : tc = Ty.nat then do
              let ⟨tz, ρ, dz⟩ <- checkStrict T δ z
              if hz : tz = t then do
                let ⟨ts, ρs, ds⟩ <- checkStrict T [y] s
                if hs : ts = t then
                  if hr : ρs = [] then
                    have ds' : Strict T s t [y] [] := by cases hs; cases hr; exact ds
                    some ⟨t, ρ, Strict.iter hyΓ hT (hc ▸ dc) (hz ▸ dz) ds'⟩
                  else none
                else none
              else none
            else none

def isArr : Ty → Bool
  | Ty.arr _ _ => true
  | _ => false

/-- For an accepted closed program, the Lean compiler output is related to the
    ordinary value returned by the fuel-indexed evaluator, on every vector
    environment. This certifies the oracle's compiled vector against `compile`. -/
theorem oracle_compile_certified {T : Table} {e : Term} {t : Ty}
    (d : Strict T e t [] []) (fuel : Nat) (v : Val)
    (h : evalFuel fuel [] e = some v) (envV : VEnv T) :
    Rel t v (compile d envV) :=
  compile_linking_part2 d [] envV (by intro b hb; cases hb) v
    (evalFuel_sound fuel [] e v h)

theorem oracle_compile_bool {T : Table} {e : Term}
    (d : Strict T e Ty.bool [] []) (fuel : Nat) (b : Bool)
    (h : evalFuel fuel [] e = some (Val.vb b)) (envV : VEnv T) :
    compile d envV = bVec b :=
  oracle_compile_certified d fuel (Val.vb b) h envV

theorem oracle_compile_nat {T : Table} {e : Term}
    (d : Strict T e Ty.nat [] []) (fuel : Nat) (n : Nat)
    (h : evalFuel fuel [] e = some (Val.vn n)) (envV : VEnv T) :
    (show Finsupp Nat ℝ from compile d envV) = nVec n :=
  oracle_compile_certified d fuel (Val.vn n) h envV

def tyStr : Ty → String
  | Ty.bool => "Bool"
  | Ty.nat => "Nat"
  | Ty.arr a b =>
      (if isArr a then "(" ++ tyStr a ++ ")" else tyStr a) ++ " -> " ++ tyStr b

def argTypes : Ty → List Ty
  | Ty.arr a b => a :: argTypes b
  | _ => []

def resultType : Ty → Ty
  | Ty.arr _ b => resultType b
  | t => t

def valStr : Val → String
  | Val.vb true => "VTrue()"
  | Val.vb false => "VFalse()"
  | Val.vn n => s!"VNat({n})"
  | Val.vfun _ _ _ => "VClosure"

def applyVal (fuel : Nat) : Val → Val → Option Val
  | Val.vfun body cenv i, arg => evalFuel fuel ((i, arg) :: cenv) body
  | _, _ => none

def applyMany (fuel : Nat) : Val → List Val → Option Val
  | v, [] => some v
  | v, a :: rest => do
      let v' <- applyVal fuel v a
      applyMany fuel v' rest

def basisVals : Ty → List Val
  | Ty.bool => [Val.vb true, Val.vb false]
  | Ty.nat => [Val.vn 0, Val.vn 1, Val.vn 2, Val.vn 3]
  | Ty.arr Ty.bool Ty.bool =>
      [ Val.vfun (Term.cond (Term.var 99999) Term.truth Term.truth) [] 99999,
        Val.vfun (Term.cond (Term.var 99999) Term.falsity Term.falsity) [] 99999,
        Val.vfun (Term.var 99999) [] 99999,
        Val.vfun (Term.cond (Term.var 99999) Term.falsity Term.truth) [] 99999 ]
  | _ => []

def basisAssignments : List Ty → List (List Val)
  | [] => [[]]
  | t :: rest => (basisVals t).flatMap (fun v => (basisAssignments rest).map (fun vs => v :: vs))

def encodeVal (fuel : Nat) : (t : Ty) → Val → Option (List Nat)
  | Ty.bool, Val.vb true => some [1, 0]
  | Ty.bool, Val.vb false => some [0, 1]
  | Ty.nat, Val.vn n => some ((List.range n).map (fun _ => 0) ++ [1])
  | Ty.arr Ty.bool b, Val.vfun body cenv i => do
      let f := Val.vfun body cenv i
      let c0 <- (applyVal fuel f (Val.vb true)) >>= encodeVal fuel b
      let c1 <- (applyVal fuel f (Val.vb false)) >>= encodeVal fuel b
      some ((c0.zip c1).flatMap (fun p => [p.1, p.2]))
  | _, _ => none

def joinWith : String → List String → String
  | _, [] => ""
  | sep, s :: rest =>
      s ++ (if rest.isEmpty then "" else sep ++ joinWith sep rest)

def listStr {α : Type} [ToString α] (xs : List α) : String :=
  "[" ++ joinWith "," (xs.map ToString.toString) ++ "]"

/-- Check a rum program in the Lean oracle. Returns the canonical comparison line:
    `REJECT` or `ACCEPT|<inferred type>|<basis checks>`, where each basis check is
    `<result value>:<flattened encoded vector or NA>` in deterministic order. -/
def oracleLine (fuel : Nat) (src : String) : String :=
  match parseProgram src with
  | none => "REJECT"
  | some rp =>
      match resolve rp.body with
      | none => "REJECT"
      | some (e, Tfun) =>
          match inferTyOnly Tfun [] e with
          | none => "REJECT"
          | some (t, _, Tfinal) =>
              if t != rp.ty then "REJECT"
              else
                match checkStrict Tfinal [] e with
                | none => "REJECT"
                | some ⟨t', ρ, _d⟩ =>
                    if t' != rp.ty || ρ != [] then "REJECT"
                    else
                      let v0 := evalFuel fuel [] e
                      let assignments := basisAssignments (argTypes t)
                      let checks := assignments.map (fun args =>
                        match applyMany fuel (v0.getD (Val.vn 0)) args with
                        | none => "error:NA"
                        | some v =>
                            match encodeVal fuel (resultType t) v with
                            | none => s!"{valStr v}:NA"
                            | some vec => s!"{valStr v}:{listStr vec}")
                      s!"ACCEPT|{tyStr t}|{joinWith ";" checks}"

end Rum.Oracle
