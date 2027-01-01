# rum

rum compiles typed linear rules into differentiable PyTorch modules.

A safety guard can block an action when a detector flags a hazard.
Otherwise, it passes the policy's decision through.

```rum
def guard : Bool -> Bool -> Bool =
  fun hazard: Bool. fun go: Bool.
    if hazard then (if go then false else false) else go
```

With a hazard score of 0.25 and a go score of 0.8, the guard returns a go
score of 0.6: `(1 - 0.25) * 0.8`.

## Run the guard

Use stable Rust and Python 3.11 through 3.14. For CPU, run this from the
repository root in a fresh virtual environment:

```sh
python -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch==2.10.0'
python -m pip install .
```

```python
from pathlib import Path

import torch
import rumc
from rumc.diagnostics import check_compile

source = Path("examples/guard.rum").read_text()
guard = rumc.compile(source)
hazard = torch.tensor([0.25, 0.75])
go = torch.tensor([0.8, 0.2])
torch.testing.assert_close(guard(hazard, go), torch.tensor([0.6, 0.4]))

check_compile(guard, hazard, go)
```

Pass your detector and policy outputs directly to `guard`. Use
`[true, false]` for Booleans and `[output, input]` for matrices. For batches,
give every input the same leading dimension.
See the [guard experiment](experiments/safety_guard/README.md) for training
and the [Python API](docs/api.md) for linking a PyTorch layer.

## Command line

The CLI takes one JSON argument per input and prints the output coordinates.
For `Nat`, an integer `k` selects coordinate `k` in a one-hot vector.
An array supplies the coordinates directly.

```sh
python -m rumc check examples/guard.rum
python -m rumc run examples/identity.rum true
python -m rumc run examples/apply.rum '[[0,1],[1,0]]' true
python -m rumc run examples/guard.rum '[0.25, 0.75]' '[0.8, 0.2]' --dtype float64
python -m rumc run examples/parity.rum 501
python -m rumc run examples/parity.rum '[0.1, 0.4, 0.2, 0.3]' --dtype float64
python -m rumc run examples/add.rum '[0,1]' '[0,0,1,0]'
python -m rumc lir examples/parity.rum
```

The parity rule returns `[1, 0]` for 501 and approximately `[0.7, 0.3]`
for the soft count above. Addition returns `[0,0,0,1,0]` for 1 + 2,
preserving the trailing padding.

## Language

Use each bound variable exactly once per branch.

| Form | Example |
| --- | --- |
| Definition | `def identity : Bool -> Bool = fun x: Bool. x` |
| Boolean literals | `true`, `false` |
| Natural literals and successor | `zero`, `27`, `succ 27` |
| Function | `fun f: Bool -> Bool. f true` |
| Application | `(fun x: Bool. x) false` |
| Opaque vector | `Vec[3]` |
| Strict conditional | `if b then x else (if x then false else true)` |
| Iteration | `iter n { zero => m ; succ y => succ y }` |

Each branch uses the same variables. The selector uses a separate set.
Its two coordinates weight the two outputs.

An iteration starts with a base value. Its body can use the current state
and [external functions](docs/language.md). A count of `k` applies the body
`k` times. A soft count weights the results of each iteration, starting
with the base at coordinate zero.

## Devices and graph capture

| Device | Python dtypes |
| --- | --- |
| CPU | `float32`, `float64` |
| CUDA | `float32`, `float64`, `float16`, `bfloat16` |

With a CUDA build of PyTorch 2.10, use
`rumc.compile(source, device="cuda", dtype=torch.float16)` for half precision.
Match each input's device and dtype to the module. A mismatch or an
unsupported pair raises `RumDeviceError` (`R0702`). The CLI defaults to CPU
and accepts `--device cuda` with `--dtype float32` or `--dtype float64`.

Pass representative inputs to `check_compile` to find which linked layer
breaks graph capture. Try each `Nat` support length you use.
The [CUDA tests](tests/test_cuda.py) exercise `torch.compile(fullgraph=True)`
and `torch.export` and check for host synchronisation during forward calls.

## Memory and work limits

Set a budget with `rumc.compile(source, max_dense_elems=8192)`.

| Option | Default | Limits |
| --- | ---: | --- |
| `max_dense_elems` | 16,777,216 | Elements per dense intermediate, buffer or `to_dense()` result (`R0402`) |
| `max_nat_support` | 4,096 | Coordinates per natural number (`R0404`) |
| `max_plan_ops` | 1,048,576 | Plan operations (`R0405`) |

Call the module directly if `to_dense()` exceeds your budget. For example,
the identity on `Vec[8192]` passes its input through, but its dense matrix
needs 67,108,864 elements, four times the default limit.

The compiler limits fused `einsum` expressions to 52 distinct labels
(`R0402`). Split larger contractions into smaller functions. A dimension
overflow raises `R0401`.

A count of 501 needs 502 coordinates. Successor adds one coordinate.
Inputs can have different support lengths. An oversized `Nat` input raises
`RumShapeError` (`R0701`). Keep functions over `Nat` inside the program
when a boundary requires a finite function matrix (`R0403`).

## Guarantees

The proofs cover the strict core, not external modules or real-world safety.

Differential tests compare the Rust and Python implementations with the
Lean model. Calibrate soft inputs before use.

By default, [certificates](docs/certificates.md) report `paper_and_tests`
for programs without externs and `tests_only` for programs with externs.
See [proof status](docs/proof.md) for Lean replay.

## Development checks

The [Rust front end](crates/rumc-core) parses, checks and lowers each rule.
The [Python package](python/rumc) builds PyTorch modules from that plan.

Use Python 3.12, stable Rust, Git, uv and just. Run `lake build Rum rumlean`
in `lean/` for the [Lean checks](lean/README.md).

```sh
uv sync --locked --extra cpu --group dev --group test
just check-cpu
```

For `just check`, replace `--extra cpu` with `--extra cu128`, use a CUDA host,
and set `RUM_TLC_JAR` to a local TLC 1.7.4 JAR with Java 21 for the
[linker model](docs/shared-buffers.md). Install `cargo-deny` and Kani for
Rust checks. Fuzzing uses `cargo-fuzz` and the
[pinned nightly](crates/rumc-core/fuzz/rust-toolchain.toml).
Run the longer checks separately. Compare elapsed time with the targets below.

| Command | What it runs | Target | Report under `results/` |
| --- | --- | --- | --- |
| `just bench` | All seven benchmarks on a CUDA host | Per benchmark | `benches.json` |
| `just check-timed` | Local check durations, including CUDA | 20 min | `check-timings.json` |
| `just nightly` | Property tests, Z3 agreement, Kani and fuzzing | 3 h | `nightly-timings.json` |
| `just weekly` | Mutation checks, fuzzing and a clean Lean build | 12 h | `weekly-timings.json` |

The [benchmark suite](benches/run_benches.py) covers parsing through layout
(P1), import time (P2), a direct conditional against handwritten PyTorch
(P3), CUDA synchronisation (P4), graph capture and export (P5), budget
errors (P6) and natural number iteration (P7).

By default, `just bench` requests 30 repetitions after warmup and reports
medians, interquartile ranges and `MET` or `MISSED` for each target.
P4 times how long the host takes to queue work and checks for synchronisation.
The benchmark command in `just check` fails on a P4 or P5 miss.

[MIT license](LICENSE).
