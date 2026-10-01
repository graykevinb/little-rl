# Autoresearch report

**Setup verified; full research not started. No production speedup claimed.**

## Configuration

- Sol coordinator and exactly two parallel Sol researchers: `openai-codex/gpt-6.1-sol`.
- Event-driven observer: `openai-codex/gpt-6-luna`, low reasoning.
- Durable SQLite queue, one machine-wide training lock, immutable branch revisions and supervised child teardown.
- Fixed model, 64x64 resolution, workload, FP32 and learning/movement semantics.
- `JIT=2 JITBEAM=2`; two warmups, initially one measured full batch with bounded adaptation, two untimed capture diagnostics, five alternating paired runs.
- Sol test-sanity, equivalence and regression-coverage reviews before and after timing.
- Successful completion requires full repeated-batch capture, real GPU telemetry and a scoped statistically supported plateau. Capture alone never stops research.

## Verification highlights

- **102 tests passed** in 312.757 seconds with `JIT=2 JITBEAM=2`, under the global lock and actual child supervisor. [Raw log](verification/full-suite/full-suite.log).
- **35 infrastructure tests passed**, including serialization across independent queues, immutable/trusted code, negative statistical decisions, detached child cancellation and hard-worker-exit recovery.
- Queue smoke passed without GPU work.
- Real CPU CNN-LSTM smoke passed; capture/replay diagnostics were recorded and the result is explicitly non-promotable. [Measurement artifact](verification/cpu-smoke.json).
- Manual training CLI waited while the same global lock was held, then trained two minimal CPU episode batches and saved periodic plus final weights.
- Real Luna session and explicit same-session continuation passed.
- Execution-guard smoke blocked an actual requested `bash` tool call before command execution.
- Real Luna ingestion accepted a 256-byte result digest from a 4,100,354-byte synthetic raw-data fixture; nested GPU samples remain in artifacts, not role prompts.
- Isolated CLI `prepare` → `status` → `stop` passed without starting models or GPU work; its temporary branch and worktree were removed.

## Negative findings retained

- [Collision guard rejected a healthy episode count](findings/setup-collision-guard.md): corrected metric units, not training behavior.
- [Exec changed process identity and stalled orphan recovery](findings/setup-orphan-recovery.md): replaced command-name identity with stable kernel birth identity and added an exec-transition regression.
- [Nested GPU samples inflated observer prompts](findings/setup-bounded-ingestion.md): excluded raw per-run samples and retained aggregate statistics plus artifact references.
- [Operator interrupted opaque controller execution](findings/controller-visibility.md): added visible phases, local heartbeats and owner-aware status. Subsequent infrastructure verification passed 39 tests and real subprocess visibility smokes without resuming research.
- [Hardware GPU residency parsing and expected Ctrl-C](findings/telemetry-and-interrupt.md): recognized the real macOS output format and removed expected-interrupt tracebacks. Verified 30 saved telemetry files, released training lock, real CLI SIGINT behavior, and 41 infrastructure tests without resuming research.

## Not yet measured

Full-batch capture, production throughput improvements, real GPU active residency and plateau have not been established by setup. The CPU smoke still observes partial capture; it is not evidence that the full training loop has been captured.

GPU telemetry needs an operator-approved, narrowly scoped noninteractive `powermetrics` collector. No permissions were granted. The `mac_task` device returned `Not Found`, so automatic supervisor registration was unavailable; no service was started.

## Run reports and commands

After `controller prepare`, the live main report is [results/report.md](results/report.md). Each positive, negative, failed and inconclusive experiment has its own report and raw artifacts there. Runtime evidence is retained locally but Git-ignored; back it up separately.

```sh
uv run python -m autoresearch.controller prepare  # branch/workspace only
uv run python -m autoresearch.controller status
# Explicit start later, not performed during setup:
uv run python -m autoresearch.controller run
```

See [operation and policy details](README.md) and [machine-readable setup evidence](setup-results.json).
