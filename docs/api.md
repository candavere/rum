# Link a PyTorch module

Declare each external function in the source and pass a PyTorch module
under the same name. For example, this rule either passes a vector
through or transforms it with a learned layer.

```python
import torch
import rumc

source = """
extern transform : Vec[3] -> Vec[3]
def choose : Bool -> Vec[3] -> Vec[3] =
  fun b: Bool. fun x: Vec[3]. if b then x else transform x
"""
plan = rumc.compile(source, dtype=torch.float64)
model = rumc.link(plan, {"transform": torch.nn.Linear(3, 3)})
model.eval()
b = torch.tensor([0.25, 0.75], dtype=torch.float64)
x = torch.tensor([1., 2., 3.], dtype=torch.float64)
torch.testing.assert_close(model(b, x), 0.25 * x + 0.75 * model.holes["transform"](x))
```

You can link the same plan again with another module. You can also pass
source text, a parsed program or a checked program directly to `rumc.link`.
An unbound plan is available for inspection with `plan.lir()` but cannot
run until you bind its external functions.

Each hole receives a batch of flat feature vectors, even for an unbatched
call. Return one row per input with the declared output width, on the
same device and with the same dtype. A natural number uses a nonempty
row of coordinates up to `max_nat_support`. Use `bool_outputs="softmax"`
to normalize Boolean and natural outputs. Vector outputs are unchanged.

Linking checks the names and runs a shape check on the meta device.
It then probes each module twice in evaluation mode with the same input.
An incompatible shape, a state update or differing outputs can raise
`RumLinkError` (`R0704`). A passing probe does not prove determinism.
The module must be a deterministic function of its input in evaluation
mode. Training may use dropout. Linked modules register the supplied
objects as submodules, so moving or training a linked model also affects
those objects.

Programs with holes, including calls inside iteration, go beyond the
papers' theorems. Use `rumc.multilinear_slots(rumc.check(source))` to
find the zero-based input indices that do not feed hole arguments.
In this example only the selector, index 0, qualifies.

## Change compiled weights

- `frozen` keeps compiled weights out of `parameters()`. Inputs and linked
  layers can still receive gradients.
- `trainable` registers private parameters. Starting from frozen weights
  preserves the initial output. Training may change the program's meaning.
- `type_only` draws private parameters in float64 using an explicit CPU
  generator, then casts and moves them to the target dtype and device.

```python
generator = torch.Generator(device="cpu").manual_seed(17)
rule = rumc.compile("def yes: Bool = true")
rule.set_mode("type_only", generator=generator)
rule.set_mode("frozen")
```

Freezing restores the original compiled weights. Save any trained weights
you need first. A failed switch leaves the module unchanged. After a
successful switch, rebuild the optimizer with the current parameters.
`set_mode` is not thread-safe: run only one switch at a time per process,
including across modules that use the same buffer store.

## Check graph capture

```python
from rumc.diagnostics import check_compile

check_compile(model, b, x)
```

This checks full graph capture in evaluation mode, first for each hole,
then for the linked model. If a hole breaks graph capture, the error
names it. Check representative support lengths for natural inputs.
