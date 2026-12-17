# Share frozen buffers

Link the same program on the same device and with the same dtype to reuse its frozen tensors. Links use a process-local store by default. Pass the same `BufferStore` explicitly to control which links can share. Use `store.refcount(key)` to inspect a buffer's holder count. The key is the layout hash, buffer name, device, and dtype.

Trainable and `type_only` modes use private weights. Changing or training one module leaves the frozen weights in other modules unchanged. Switching back to frozen mode restores the compiler's weights. Moving a module to another device or dtype may stop it sharing the old buffers.

Save or load weights with `state_dict()` and `load_state_dict()`. A frozen load checks the saved weights but does not write to the store. Load a trainable snapshot into a module in the same mode. Do not edit frozen tensors directly.

Call `set_mode()` on one module at a time. It acquires all buffers before publishing the new mode and releases any pending acquisitions if a switch fails. This does not make concurrent calls or arbitrary hooks on external modules transactional.

Linked loads check ordinary hole tensors before changing compiled weights. Custom load hooks retain their PyTorch behavior.

Call the linked module's own `load_state_dict()` for strict hole key validation before writes. An enclosing PyTorch module controls missing and unexpected keys, so its load is not a transaction across child modules. The linked module still checks ordinary hole tensor shapes and copy compatibility before changing its compiled child.

Run the bounded linker model with Java 21 and a local TLC 1.7.4 JAR. Set `RUM_TLC_JAR` to the file path before running `just check-cpu`. The default CPU check does not run TLC without a configured JAR and records that distinction. The CUDA check (`just check`, or `uv run --no-sync python tools/run_checks.py --target cuda`) requires Java 21 and the local TLC 1.7.4 JAR. The checker verifies its checksum and saves the model logs beside the check report. Pass `--tlc-full` to the checker to also run without symmetry.
