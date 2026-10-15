# Immediate goals

- Preserve the completed 1e-4 overnight run and its metrics/checkpoints; leave the never-started 1e-5 run pending unless explicitly launched.
- Use the optimized accepted implementation plus tooling fixes in the main checkout on `autoresearch/overnight-training`; preserve the user's master merge.
- Keep seed 42, 8x8 mazes, batch 8, 256-step episodes, 64x64 observations and FP32 fixed.
- Use METAL, JIT=2 and JITBEAM=2, with the shared machine-wide training lock.
- Actual-count completion records now separate training budgets from finite-only curves; real NaN-model and independent-continuation checks passed. Preserve this distinction.
- Retain native LSTM forward equations and exact analytic backward rules without clipping or precision changes. CPU analytic checks and production-workload Metal capture/replay passed; long-run stability remains unmeasured.
- Leave autoresearch paused; future research retains its capture, GPU-telemetry and plateau gates.
