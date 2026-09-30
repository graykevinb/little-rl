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
