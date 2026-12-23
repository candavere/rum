# Lean proof status

## Scope

The Lean model in `lean/` uses Lean 4.19.0 and Mathlib v4.19.0, pinned in
`lean/lake-manifest.json`. Every theorem listed here is checked by the Lean
kernel with no `sorry` and no `admit`, using only `propext`,
`Classical.choice` and `Quot.sound`. `Lean.ofReduceBool` is not used.

## Verified fragment

The general denotation, multilinearity and both linking theorems cover the
strict, hole-free core fragment over `Bool`, `Nat` and arrow types: variables,
`true`, `false`, `zero`, `succ`, `if`, `fun`, `app` and `iter`, with named
binders and no shadowing. Closed base-type correctness and distinctness cover
closed `Bool` and `Nat` derivations under the inductive `BigStep` relation.

The core plan format (`Rum.CorePlan`) covers `Bool` basis vectors, `Nat` basis
vectors, `shift`, `add`, `natMix`, `boolMix`, `iter`, `app`, constant rational
2 by 2 maps (`constMap`) and the iteration accumulator (`accVar`).

Unsupported or out-of-scope constructs:

- Programs calling externs or neural holes (tested differentially, not proved).
- `Vec` types, lists and trees.
- `Nat`, list and tree `Case` expressions.
- Non-strict or shadowed binder forms.
- Higher-order `constMap` literals beyond 2 by 2 rational matrices.
- Automated Lean replay inside the Rust certificate checker (Python replay is wired for covered `Bool`, `Nat` and `Bool -> Bool` plans via `rumc._replay`).

## Modules and theorems

- `Rum.Syntax` defines `Bool`, `Nat` and arrow types and core terms.
- `Rum.Typing` defines the `Type`-valued strict linear typing relation `Strict`
  and proves `residual_and_support`, `ordered_typed_residual` and
  `ordered_typed_consumed`.
- `Rum.Semantics` defines the real semantic domain: `Bool` as `Fin 2 -> ℝ`,
  `Nat` as `Finsupp Nat ℝ`, and arrow types as real `LinearMap`.
- `Rum.Eval` and `Rum.BigStep` define an executable evaluator, the inductive
  big-step relation `BigStep`, and the total fuel-indexed evaluator `evalFuel`
  with `evalFuel_sound` connecting it to `BigStep`. The executable `partial`
  functions in `Rum.Eval`, `Rum.Exec` and `Rum.Oracle` are not used by the
  proofs in `Statements.lean`.
- `Rum.General` and `Rum.GeneralDenote` define the exact denotation `denote` by
  recursion on `Strict`, carrying linearity in consumed binders and invariance
  outside them. `compile` is a separate structural recursion on the typing
  derivation; `compile_eq_denote_pointwise` and `compile_linking_part1` prove
  equality with `denote`. `compile_multilinear` proves additivity and
  homogeneity in every consumed binder.
- `Rum.GeneralLink` proves `compile_linking` (both exact compiler-denotation
  equality on arbitrary vector environments and relatedness to `BigStep`
  evaluation on the exact consumed binder projection), `compile_correct_base_a`
  and `compile_correct_base_b`.
- `Rum.CorePlan` defines `CorePlan`, its canonical byte encoder, the total
  fuel-bounded decoder `decodeCorePlan` with `decodeCorePlan_encode`, the
  step-by-step rounded executor `corePlanExec`, and the structural bound
  `corePlanRoundBound` (including `maxIdxOf` for `Nat` iteration support bounds
  and the row L1 operator norm for rational 2 by 2 `constMap` entries).
  `corePlanExec_approx` proves the rounding accumulation bound by structural
  induction on `CorePlan` via the type-indexed relation `Approx`.
  `plan_replay_sound_bool`, `plan_replay_sound_nat`, `plan_replay_sound_fun`,
  `plan_replay_sound_fun_basis`, `plan_replay_sound_core` and
  `plan_replay_sound_roundtrip` combine `corePlanExec_approx` with the separate
  encoding bound and `decodeCorePlan`.
- `Rum.Compile`, `Rum.CaseBool`, `Rum.Linking`, `Rum.Multilinear` and
  `Rum.Plan` contain the first-order Boolean theorems and standalone Bool-plan
  format.
- `Rum.Oracle` and `Main.lean` implement `rumlean --batch` for corpus
  comparison, with `oracle_compile_certified`, `oracle_compile_bool` and
  `oracle_compile_nat`.
- `Rum.Mutants` contains the post-core Bool `Case` swapped-substitution check
  (`caseSwappedSubst_killed`). `tools/run_lean_mutants.sh` patches the actual
  production Lean definitions in isolated temporary copies and checks that each
  semantic defect fails to compile, plus checks that weakening a pinned
  statement breaks `statements.sha256`.

`Statements.lean` pins exactly five theorems and `statements.sha256` pins its
SHA-256 digest:

1. `compile_correct_a_pinned`
2. `compile_correct_b_pinned`
3. `compile_multilinear_pinned`
4. `compile_linking_pinned`
5. `plan_replay_sound_pinned`

## Replay coverage

`plan_replay_sound_pinned` covers decoded `CorePlan` values of type `Bool`,
`Nat` and `Bool -> Bool` executed step by step under any per-operation rounding
model `R` satisfying `|R x - x| <= eps`. For `Bool -> Bool`, the theorem holds
for arbitrary admitted input vectors `xExec` and `xExact` with coordinatewise
error bound `ex` and exact sup-norm bound `mx`, on every output coordinate
(with basis inputs as the corollary `plan_replay_sound_fun_basis`). The total
error bound is `corePlanBound p encBound rndBound = encBound + rndBound`,
keeping the encoding bound and rounding bound separate, and it does not alter
the exact source domain or ordinary inference.

On the Python side, `rumc._certificate` defines the `derivation`,
`proof_check` and optional `weaker_tolerance` fields and `certificate_hash`
over canonical LIR and optional derivation bytes. `rumc._replay` wires
`build_lean_certificate` and `verify_lean_certificate` to `rumlean --replay`:
it checks `proof == "lean"`, `proof_check.proof == "lean"`,
`proof_check.statement.name == "plan_replay_sound"`, exact agreement with
`lean/statements.sha256`, total `decodeCorePlan` decoding, exact canonical
re-encoding (rejecting tampered or non-canonical constants), and exact rational
equality between `proof_check.epsilon` and the proved bound `corePlanBoundQ`
(`corePlanRoundBoundQ_eq` proves equality with `corePlanRoundBound` over `ℝ`).
An optional `weaker_tolerance` field never replaces `proof_check.epsilon` or
changes replay. Default `CompiledModule.certify()` still reports
`paper_and_tests` (or `tests_only` when externs are present) when replay is not
invoked, and ordinary inference is unchanged.

## Post-core Bool Case status

`Rum.CaseBool` proves `caseBool_denote_true` and `caseBool_denote_false` for
capture-avoiding Bool `Case` expansion over the first-order Boolean core, and
`Rum.Mutants.caseSwappedSubst_killed` rejects swapped substitution weights.
Bool `Case` expansion is not yet pinned in `Statements.lean` or wired to
certificate replay.

## Trust statement

The Lean kernel checks the Lean model using `propext`, `Classical.choice` and
`Quot.sound`. The canonical byte decoder `decodeCorePlan` is total and
`decodeCorePlan_encode` is proved inside the kernel. `Lean.ofReduceBool` is not
in the trusted base. The shipped Python implementation is outside the kernel;
it is tied to the Lean model only by differential tests.

Trusted entries for Lean replay:

- the pinned statements in `lean/Statements.lean`, identified by
  `lean/statements.sha256`,
- the Lean 4.19.0 kernel,
- the standard axioms `propext`, `Classical.choice` and `Quot.sound`,
- the declared per-operation rounding model `R` with `|R x - x| <= eps`,
- the proved bound function `corePlanRoundBound`.

## Agreement and mutation evidence

- `#print axioms` on all five pinned theorems in `lean/Statements.lean` reports
  only `[propext, Classical.choice, Quot.sound]`.
- `tools/run_lean_mutants.sh` kills all four core semantic defects by patching
  production Lean definitions in isolated copies (`succ_drops_head`,
  `if_coeffs_swapped`, `iter_off_by_one`, `app_transposed`), catches a weakened
  pinned statement via `statements.sha256`, and builds `Rum.Mutants`.
- Lean versus Python three-way agreement (`rumlean --batch` against `rumc`)
  over 112,235 cases (6 golden programs, 112,221 exhaustive size-7 programs
  over two top-level binders with fresh inner binders in scope, 4 audit
  rejections and 4 `Nat` controls past 10) gives 46 accepted (including 18
  `iter` programs), 112,189 rejected and 0 mismatches on typing, inferred type,
  evaluation and encoded compiled vectors.
