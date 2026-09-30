# Project constraints

- Keep discrete cell-centre movement: forward/backward one metre, left/right 90-degree rotation in place. The user explicitly approved this behavior.
- Use the CNN as the LSTM visual encoder. Previous action/reward augment visual features; hidden/cell state belongs to each environment and resets at episode boundaries.
- Keep simulation, observations, recurrent state, sampling, and training device-resident. Host readback is limited to logging/checkpoints.
- Preserve TinyJit replay safety: consume reusable outputs before replay and realize next state before committing persistent buffers.
- CNN mixed precision is optional; recurrent state and LSTM arithmetic stay FP32.
- Recurrent checkpoints intentionally replace, rather than adapt, the old feedforward checkpoint format.
