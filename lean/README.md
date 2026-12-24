# Lean model of the strict core fragment

This directory holds the Lean 4 model of the strict, hole-free core fragment
of the language. It is developer-side only: Lean is not a runtime dependency
and is not packaged with the library.

## Toolchain

`lean-toolchain` pins `leanprover/lean4:v4.19.0`. `lakefile.lean` and
`lake-manifest.json` pin Mathlib `v4.19.0` and its dependencies.

```sh
elan show
lake build
```

## Modules

- `Rum/Syntax.lean`, `Rum/Typing.lean`: types (`Bool`, `Nat`, arrow types),
  terms of the strict core fragment, and the `Type`-valued linear typing
  relation `Strict` with consumed-context lemmas.
- `Rum/Semantics.lean`: real semantic domains (`Fin 2 -> ℝ` for `Bool`,
  `Finsupp Nat ℝ` for `Nat`, Mathlib `LinearMap` for arrow types).
- `Rum/Eval.lean`, `Rum/BigStep.lean`: executable evaluator, inductive
  `BigStep` relation, and total fuel-indexed `evalFuel` with `evalFuel_sound`.
- `Rum/General.lean`, `Rum/GeneralDenote.lean`: exact denotation `denote`,
  separate structural compiler `compile`, and `compile_multilinear`.
- `Rum/GeneralLink.lean`: `compile_linking` and closed base-type
  correctness and distinctness (`compile_correct_base_a`,
  `compile_correct_base_b`).
- `Rum/CorePlan.lean`: core plan IR (including `app` and `constMap`), byte
  encoder, total fuel-bounded decoder `decodeCorePlan` with
  `decodeCorePlan_encode`, rounded step-by-step executor `corePlanExec`,
  structural error bound `corePlanRoundBound`, and `plan_replay_sound_core`.
- `Rum/Compile.lean`, `Rum/CaseBool.lean`, `Rum/Linking.lean`,
  `Rum/Multilinear.lean`, `Rum/Denotation.lean`, `Rum/Plan.lean`: first-order
  Boolean results and standalone Bool-plan format.
- `Rum/Oracle.lean`, `Rum/Exec.lean`, `Main.lean`: `rumlean` CLI oracle and
  batch corpus runner (compared against the Rust-backed `rumc` front end and
  Python reference evaluator via `tools/check_lean_diff.py`).
- `Rum/Mutants.lean`: planted-bug variants with kill proofs.
- `Statements.lean`, `statements.sha256`: the five pinned theorems and their
  SHA-256 manifest.

See `docs/proof.md` for the proof summary, fragment scope, trust statement,
and agreement evidence.
