# Setup negative result: collision metric guard

The initial real CPU training smoke exited with `invalid_metrics`. All six metrics were finite; the second diagnostic batch reported **2.0 mean collisions in a three-step episode**. The harness incorrectly treated collisions as a per-transition rate bounded by one.

`HeadlessTrainer.train_batch()` reports the mean **episode collision count**, so the correct upper bound is `episode_length`. The guard now uses that bound for warmup, timed and diagnostic metrics. No training/model behavior was changed to make the smoke pass.

Evidence:

- Before: [original smoke JSON](../verification/cpu-smoke-before-collision-guard-fix.json).
- After: [successful smoke JSON](../verification/cpu-smoke.json), status `ok`, `smoke: true`, `JIT=2`, `JITBEAM=2`.
- Regression accepts the three-collision episode boundary and rejects counts above episode length, non-finite losses and invalid coverage.
- Full locked regression suite: 102 tests passed.

This is a harness correctness result, not a training throughput speedup. The smaller CPU workload is explicitly non-promotable.
