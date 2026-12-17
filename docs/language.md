# Call an external function

An `extern` declaration gives a name and a function type to a module
you supply when you [link the program](api.md).

```rum
extern smooth : Vec[4] -> Vec[4]
def repeat : Nat -> Vec[4] -> Vec[4] =
  fun n: Nat. fun x: Vec[4].
    iter n { zero => x ; succ y => smooth y }
```

For a count of zero the result is `x`. For two it is
`smooth (smooth x)`. A soft count with coordinates `[0.25, 0, 0.75]`
returns a quarter of the initial vector plus three quarters of the
twice-transformed vector.

External functions can be called repeatedly, left unused or called
inside iteration. Declare a name only once. A function parameter or
iteration variable cannot reuse an external name. Inside the iteration
body, the only linear variable available is the current state, here `y`.
The external name `smooth` does not count as a linear variable.

Programs that declare external functions go beyond the papers' theorems.
The example is linear in the count coordinates for a fixed input vector
and a fixed deterministic module. It need not be linear in the vector:
the module could square its input.
