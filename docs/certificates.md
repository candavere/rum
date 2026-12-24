# Check compiled weights

Run `rumc certify examples/identity.rum` to inspect a source file.

Call `module.certify()` to compare the compiled weights with a fresh
compilation. It reports `valid` for unchanged weights, `modified` for
changed weights, and `type_only` for random control weights. It does not
check the weights of linked modules supplied for externs.

The hash identifies the canonical, versioned intermediate representation
computed by the Rust core (`rumc._core`). It does not identify the trained
weights, the device, or the Rum package version. Default `module.certify()`
reports `paper_and_tests` for programs without externs and `tests_only` for
programs that declare externs. For covered strict hole-free `Bool`, `Nat`,
and `Bool -> Bool` plans, `rumc._replay` (`build_lean_certificate` and
`verify_lean_certificate`) checks the encoded plan against `rumlean --replay`
and produces certificates with `proof: "lean"`. See [proof status](proof.md).

Save with `torch.save(module.state_dict(), path)`. Compile the same
program in the same weight mode before loading. A frozen load compares every
saved compiled tensor without writing to the module's shared buffers.
Incompatible state raises `rumc.CertificateError`. After an IR version
change, Rum recompiles the saved source and requires it to match the
current program, then compares every saved compiled tensor before writing
anything, regardless of mode. A changed trainable or random control weight
cannot be migrated under that rule. Loading into the same IR version
continues to restore trainable and random control weights.
