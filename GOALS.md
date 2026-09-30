# Immediate goals

- Save model weights every N batches via `--save-every N`, defaulting to 10.
- Always save final weights on normal completion and graceful Ctrl-C, without a `--checkpoint` flag.
- Stop at a complete batch boundary so interrupted checkpoints do not contain partially updated parameters.
- Keep checkpoint runs isolated under `checkpoints/`; preserve the existing model, rewards and movement.
- Stop after checkpoint support is complete. Training bottleneck work is a separate task.
