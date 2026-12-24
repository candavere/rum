# rum

rum compiles typed linear rules into differentiable PyTorch modules.
The compiler front end (lexer, parser, resolver, linear type checker, TIR
verifier, normalizer, lowering, LIR verifier, layout, and hashing) lives in
Rust (`crates/rumc-core`, exposed via PyO3 in `crates/rumc-py` as
`rumc._core`). The Python `rumc` package owns tensor materialization,
`nn.Module` wrappers, linking, the shared buffer store, the reference
evaluator, encoding/decoding, certificates, and Lean replay.

It supports Booleans, naturals, opaque `Vec[n]` inputs, typed functions,
application, soft conditionals and iteration. Each bound variable must be
used exactly once on each branch path.

## Install and run

Use Python 3.11 or newer in a fresh virtual environment. From this directory:

```sh
python -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch==2.10.0'
python -m pip install .
python -m rumc check examples/identity.rum
python -m rumc run examples/identity.rum true
python -m rumc run examples/apply.rum '[[0,1],[1,0]]' true
python -m rumc run examples/guard.rum '[0.25, 0.75]' '[0.8, 0.2]' --dtype float64
python -m rumc check examples/parity.rum
python -m rumc run examples/parity.rum 501
python -m rumc run examples/parity.rum '[0.1, 0.4, 0.2, 0.3]' --dtype float64
python -m rumc run examples/add.rum '[0,1]' '[0,0,1,0]'
python -m rumc lir examples/parity.rum
```

Pass one JSON argument per parameter. The Boolean axis is **[true, false]**:
true is `[1,0]`, false is `[0,1]`.
Matrices use `[output,input]`. Give every input the same optional leading batch
size. Nat inputs can have different support lengths even in the same call.
For CUDA, install the corresponding PyTorch 2.10 CUDA build and pass
`--device cuda`. With no device argument the CLI uses CPU.

At a Nat input, an integer such as `501` is shorthand for a one-hot vector
with its 501st zero-based coordinate set. A JSON array provides the actual
coordinates, so `[0,1]` represents 1 and `[0,0,1,0]` represents 2 with one
extra zero. The parity example returns `[1.0,0.0]` for 501 (odd) or
approximately `[0.7,0.3]` for the soft vector above. The addition example
returns `[0.0,0.0,0.0,1.0,0.0]`, the basis for 3 with trailing padding.
The CLI prints coordinates, not decoded values.

## Language

| Form | Example |
| --- | --- |
| Definition | `def identity : Bool -> Bool = fun x: Bool. x` |
| Boolean literals | `true`, `false` |
| Natural literals and successor | `zero`, `27`, `succ 27` |
| Function | `fun f: Bool -> Bool. f true` |
| Application | `(fun x: Bool. x) false` |
| Opaque vector type | `Vec[3]`, passed as a numeric vector of length 3 |
| Strict conditional | `if b then x else (if x then false else true)` |
| Iteration | `iter n { zero => m ; succ y => succ y }` |

Both conditional branches must use the same linear variables, and the
selector must use a disjoint set. The selector's true and false coordinates
weight the two branch outputs; the compiled conditional is not a lazy
branch. In the guard, a definite hazard returns `[0, g_true + g_false]`
(false for a normalized decision vector), and a definite absence of hazard
returns the go input.

In an iteration, the count must have type `Nat`. The base and body must
have the same type. The iteration variable is the only linear variable the
body may use. The body can also call declared external functions.
For a basis count `k`, the result is the body applied `k` times to the base.
For a soft count, its coordinates weight all those results, including the
base at coordinate zero. Nat results of different lengths are zero-padded
to the longer length before weighting and summing.

## Limits

Nat does not have a fixed semantic cutoff. Execution reads the support
length from the tensor shape. Successor grows that length by one, and
iteration work can grow with the count's support. The default
`max_nat_support=4096` limits the number of coordinates, not the meaning
of a value. In Python, set the limit with
`rumc.compile(program, max_nat_support=8192)` if you need a larger budget.
Exceeding it gives `R0404` when known at compile time or
`RumShapeError` (`R0701`) for input-dependent shapes. A function over Nat
can be used internally but cannot cross a boundary that requires a finite
function matrix (`R0403`).

Use [the Python API](docs/api.md) to link externs and select a weight mode.
Default compilation reports `paper_and_tests` for hole-free programs and
`tests_only` for programs with externs; see [certificates](docs/certificates.md).
The Lean 4 model in [lean/README.md](lean/README.md) proves multilinearity,
linking, base-type correctness, and plan-replay soundness for the strict,
hole-free core fragment, with replay wired through `rumc._replay` for covered
`Bool`, `Nat`, and `Bool -> Bool` plans; see [proof status](docs/proof.md).
Automatic copy and discard is not available.
The shipped Rust and Python implementation is tied to the Lean model by
differential tests rather than kernel verification. The synthetic guard
experiment does not establish safety in a real system. Soft inputs are not
checked for calibration. MIT license.

## Development checks

Use Python 3.12, Rust stable (via `rust-toolchain.toml`), Git, and uv.

Rust checks:

```sh
cargo fmt --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
cargo deny check
```

Fuzzing uses the dated nightly pinned in
`crates/rumc-core/fuzz/rust-toolchain.toml`:

```sh
cargo fuzz run --manifest-path crates/rumc-core/fuzz/Cargo.toml parse -- -max_total_time=15
cargo fuzz run --manifest-path crates/rumc-core/fuzz/Cargo.toml check -- -max_total_time=15
```

Python, stub/schema drift, Lean differential, and CPU checks:

```sh
uv sync --locked --extra cpu --group dev --group test
just check-cpu
uv run python tools/check_lean_diff.py
```

For CUDA checks, install the CUDA dependencies with `--extra cu128` instead of
`--extra cpu`, then run `just check` on a system with a working CUDA device.
The CUDA tests fail if the device is unavailable.

The Lean model builds with `elan` and `lake build` inside `lean/`.
The CUDA check also requires Java 21 and the local TLC 1.7.4 JAR.
Set `RUM_TLC_JAR` to its path. The CPU check also runs TLC when the JAR is
configured. See [shared buffers](docs/shared-buffers.md).
