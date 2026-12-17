# rum

rum compiles typed linear rules into differentiable PyTorch modules.
The current language supports Booleans, opaque `Vec[n]` inputs, typed
functions, application and soft conditionals. Each bound variable must be
used exactly once on each branch path.

## Install and run

Use Python 3.11 or newer in a fresh virtual environment. From this directory:

```sh
python -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch==2.10.0'
python -m pip install .
python -m rumc check examples/identity.rum
python -m rumc run examples/identity.rum true
python -m rumc run examples/identity.rum '[0.25, 0.75]' --dtype float64
python -m rumc run examples/apply.rum '[[0,1],[1,0]]' true
python -m rumc lir examples/apply.rum
python -m rumc check examples/guard.rum
python -m rumc run examples/guard.rum true true
python -m rumc run examples/guard.rum '[0.25, 0.75]' '[0.8, 0.2]' --dtype float64
```

Pass one JSON argument per parameter. The Boolean axis is **[true, false]**:
true is `[1,0]` and false is `[0,1]`.
Matrices use [output,input]. Give every input the same optional leading batch
size. For CUDA, use the corresponding PyTorch 2.10 CUDA build and pass
`--device cuda`. With no device argument the CLI uses CPU.

## Language

| Form | Example |
| --- | --- |
| Definition | `def identity : Bool -> Bool = fun x: Bool. x` |
| Literal | `true`, `false` |
| Function | `fun f: Bool -> Bool. f true` |
| Application | `(fun x: Bool. x) false` |
| Opaque vector type | `Vec[3]`, passed as a numeric vector of length 3 |
| Strict conditional | `if b then x else (if x then false else true)` |

Both branches must use the same linear variables, and the selector must use
a disjoint set. The selector's true and false coordinates weight the two
branch outputs; the compiled conditional is not a lazy branch. In the guard,
a definite hazard returns `[0, g_true + g_false]` (false for a normalized decision vector), and a definite absence of hazard returns
the go input.

## Scope

This development build implements a small strict language. It does not yet
support externs, naturals, automatic copy and discard, trainable modes,
certificates or a proof of compiler correctness. Numerical agreement on tests is not a proof.
No soft input is checked for calibration. MIT license.

## Development checks

Use Python 3.12, Git and uv on Linux x86-64. The lockfile separates the CPU
and CUDA 12.8 PyTorch builds. For a CPU development run:

```sh
uv sync --locked --extra cpu --group dev --group test
. .venv/bin/activate
ruff check .
pyright --pythonpath .venv/bin/python
RUM_PROFILE=ci python -m pytest -q
python tools/run_mutants.py
```

For a GPU run, use the cu128 extra instead of cpu, then set
`RUM_REQUIRE_CUDA=1` for pytest. A CPU run is not a device qualification.
The mutation runner checks an unmodified baseline, then applies each
registered patch in isolation and requires the named test to detect it.

## Automated checks

For CUDA tests on Linux, use Python 3.12, uv, and just:

```sh
uv sync --locked --python 3.12 --extra cu128 --group dev --group test
just check-cuda
```

The command requires a working CUDA device and writes per-command exit status
and timing to `results/cuda.jsonl`. It fails on the first unsuccessful
check. It does not treat unavailable CUDA or an omitted device suite as a
pass. The executable without just is
`uv run --no-sync python tools/run_checks.py --target cuda`.

For CPU development on Linux x86-64, use
`uv sync --locked --python 3.12 --extra cpu --group dev --group test`
followed by `just check-cpu`. CPU checks write `results/cpu.jsonl` and do
not qualify as target validation.
