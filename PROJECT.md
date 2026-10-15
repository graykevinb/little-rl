# Project

Device-resident maze exploration reinforcement learning in `/Users/kevin/focus_on/rl_robot`.

- Python, tinygrad, and Metal; dependency/runtime management via uv.
- `sim/`: maze generation, GPU rendering, and discrete cell dynamics.
- `train/`: 64x64 grayscale CNN encoder, 256-unit LSTM actor-critic, terminal-episode A2C, and rollout capture.
- `interpret/`: training metrics and dashboard.
- `autoresearch/`: explicit-start omp controller, fixed-workload benchmark, serialized SQLite experiment queue, role prompts and durable reports.
- Training carries recurrent state throughout 256-step episodes by default, with 64-step truncated backpropagation and full-episode discounted targets.
- Run regressions with `uv run python -m unittest discover -s tests -v`.
- Autoresearch uses branch-isolated workspaces and persistent role-local omp sessions, not a new session for every hypothesis.
- Production comparisons keep 8x8 mazes, batch 8, episode length 256, FP32 and METAL fixed, with JIT=2 JITBEAM=2. Start with one measured batch per warmed process and five paired runs; expand only short/unstable windows.
- Successful research completion requires runtime plus source-audit evidence of full-batch JIT capture, measured GPU active residency and a scoped statistical plateau. Setup must not start a full run.
- `train/experiments.py`: prepared, explicit-start sequential learning-rate comparisons, independent processes, shared training lock, manifests, logs and model checkpoints under ignored `training-runs/`.
- The overnight comparison uses 1e-4 and 1e-5, 30,001,152 transitions per trial, and a shared seed 42; its CSVs can be compared with the existing interpret server's `--runs` option.
- Training completion is recorded separately from finite-only CSV curves in per-run `training-result.json`; sampled numerical health and actual transition counts are distinct.
- `run --pending-only` starts only never-started trials after failure/interruption, preserving previous evidence. Recurrent nonlinearities retain native forward expressions and use exact analytic gradients from bounded outputs to keep saturated backward finite.
