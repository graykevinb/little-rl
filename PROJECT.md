# Project

Device-resident maze exploration reinforcement learning in `/Users/kevin/focus_on/rl_robot`.

- Python, tinygrad, and Metal; dependency/runtime management via uv.
- `sim/`: maze generation, GPU rendering, and discrete cell dynamics.
- `train/`: 64x64 grayscale CNN encoder, 256-unit LSTM actor-critic, terminal-episode A2C, and rollout capture.
- `interpret/`: training metrics and dashboard.
- Training carries recurrent state throughout 256-step episodes by default, with 64-step truncated backpropagation and full-episode discounted targets.
- Run regressions with `uv run python -m unittest discover -s tests -v`.
