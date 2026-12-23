import Rum.Syntax
import Rum.Eval
import Rum.Compile

noncomputable section

namespace Rum.Exec

inductive Tok where
  | lp | rp | atom : String → Tok

partial def tokenize (s : String) : List Tok :=
  let rec go (cs : List Char) (acc : List Tok) : List Tok :=
    match cs with
    | [] => acc.reverse
    | '(' :: rest => go rest (Tok.lp :: acc)
    | ')' :: rest => go rest (Tok.rp :: acc)
    | ' ' :: rest => go rest acc
    | c :: rest =>
        let (word, more) := (c :: rest).span (fun x => x ≠ ' ' && x ≠ '(' && x ≠ ')')
        go more (Tok.atom (word.asString) :: acc)
  go s.toList []

partial def parseTerm : List Tok → Option (Term × List Tok)
  | Tok.atom "true" :: rest => some (Term.truth, rest)
  | Tok.atom "false" :: rest => some (Term.falsity, rest)
  | Tok.lp :: Tok.atom "var" :: Tok.atom n :: Tok.rp :: rest =>
      some (Term.var n.toNat!, rest)
  | Tok.lp :: Tok.atom "if" :: rest => do
      let (p, r1) <- parseTerm rest
      let (l, r2) <- parseTerm r1
      let (r, r3) <- parseTerm r2
      match r3 with
      | Tok.rp :: more => some (Term.cond p l r, more)
      | _ => none
  | _ => none

def parse (s : String) : Option Term := do
  let (t, rest) <- parseTerm (tokenize s)
  if rest.isEmpty then some t else none

def showVal : Option Val → String
  | some (Val.vb true) => "true"
  | some (Val.vb false) => "false"
  | some (Val.vn n) => s!"nat {n}"
  | some (Val.vfun _ _ _) => "function"
  | none => "error"

def showVecOfVal : Option Val → String
  | some (Val.vb true) => "[1, 0]"
  | some (Val.vb false) => "[0, 1]"
  | _ => "error"

def oracle (s : String) : String :=
  match parse s with
  | none => "error: parse"
  | some t =>
      let v := evalClosed t
      s!"bool | {showVal v} | {showVecOfVal v}"

end Rum.Exec
