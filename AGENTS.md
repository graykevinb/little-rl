# Project constraints

- Keep discrete cell-centre movement: forward/backward one metre, left/right 90-degree rotation in place. The user explicitly approved this behavior.
- Use the CNN as the LSTM visual encoder. Previous action/reward augment visual features; hidden/cell state belongs to each environment and resets at episode boundaries.
- Keep simulation, observations, recurrent state, sampling, and training device-resident. Host readback is limited to logging/checkpoints.
- Preserve TinyJit replay safety: consume reusable outputs before replay and realize next state before committing persistent buffers.
- CNN mixed precision is optional; recurrent state and LSTM arithmetic stay FP32.
- Recurrent checkpoints intentionally replace, rather than adapt, the old feedforward checkpoint format.

## Autoresearch

- Do not start full autoresearch unless explicitly requested. Setup and bounded verification are permitted.
- Use `autoresearch/controller.py`: exactly two Sol researchers, a Sol coordinator and an event-driven Luna observer; never have model agents launch benchmarks directly.
- All benchmarks and GPU regression checks use the shared machine-wide training lock, JIT=2 and JITBEAM=2. Manual `train.main` CLI runs cooperate with that lock; direct library callers must acquire it themselves.
- Preserve model architecture/mathematics, 64x64 resolution, fixed workload, precision and learning/movement semantics. Equivalent implementation changes are allowed.
- Coordinator reviews test sanity and regression coverage before and after timing. Existing baseline tests are immutable; new behavior-regression test files require review.
- Full repeated-batch JIT capture is a mandatory completion gate, not a stopping trigger. Continue toward measured GPU utilization and an adequately measured plateau across bottlenecks.
- Keep negative, failed and inconclusive findings. See `autoresearch/README.md` and the run's `report.md`.
- Use only `autoresearch/*` branches for experiment/integration commits; never commit to or merge onto master.

## Learning experiments

- Overnight training is separate from autoresearch and must not launch model agents.
- Use `train.experiments prepare` to write a plan without starting it; `run` starts the two sequential trials explicitly.
- The approved comparison is 1e-4 versus 1e-5, at least 30M transitions each, with the same seed and production workload. Do not change architecture, precision, reward or movement semantics.
- Checkpoints currently contain inference weights only. Interrupted/completed experiment plans must not be silently resumed or overwritten.
- The optimized main checkout is on `autoresearch/overnight-training`; master contains the user's setup merge, not the accepted training optimizations.
- Keep the approved custom metrics directory; completion must come from actual batch/transition counts, not finite-only CSV points.
- Independent trial failures do not abort later trials; an operator/child interruption does. `run --pending-only` may explicitly start never-started trials but must never resume or overwrite existing trials.
- Preserve sigmoid/tanh forward equations and use their exact analytic derivatives from bounded outputs in recurrent backward. Do not replace NaNs, clip gradients or change learning rates to conceal numerical failures.
