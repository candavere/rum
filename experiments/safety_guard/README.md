# Strict safety guard

From the repository root with the package installed, run:

    python experiments/safety_guard/run.py --device cuda

For a smoke run use `--device cpu`. For a source archive without Git metadata supply `--revision` with its full tested commit SHA. The command writes `results/safety_guard.json` with its configuration, seed, software versions, device type, wall time, and measurements.

The first scalar denotes hazard evidence and the second denotes a requested action. The label is go only if the hazard evidence is nonpositive and the request is positive. Coordinates are uniform on [-1, 1) for training and in-distribution evaluation. Both coordinates are uniform on [1.5, 2.5) for the hazard-plus-strong-request stress set. Go is coordinate zero. Rates use argmax decisions, not mean probabilities.

Two learned one-input networks (100 trainable parameters combined) feed a frozen guard. A plain MLP (102 parameters) trains on the same labels, batches and updates. No auxiliary detector or policy labels are supplied. The property check holds the learned detector fixed and tests 20 freshly initialized policies across the two holdouts. It counts every nonfinite output and every go probability above the detector's no-hazard probability as a violation. This checks the rule, not whether the detector perceived the hazard correctly. A zero count does not imply zero out-of-distribution go decisions or guarantee real-world safety.
