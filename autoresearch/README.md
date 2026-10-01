# Training autoresearch

The setup does **not** start research. `controller prepare` creates a run and integration branch only. `controller run` is the explicit start action.

## Roles and execution

- Coordinator: `openai-codex/gpt-6.1-sol`, high reasoning.
- Exactly two parallel researchers: the same Sol model, independent Git worktrees.
- Results observer: `openai-codex/gpt-6-luna`, low reasoning, called on completed experiments only.

These are the installed catalog selectors for the requested OpenAI models. `.omp/autoresearch.yml` is an explicit run overlay, not a change to ordinary omp chats. Model fallback and advisors are disabled for this workflow.

The Python controller schedules bounded omp print-mode turns and resumes the same role-local JSONL session at its explicit path. Researcher workspaces have stable paths but a separate branch per hypothesis. Prompt-cache keys stay stable per role; this preserves continuity, not a promise of provider cache retention. No token-generating polling or keepalive conversations. The controller sends compact result digests and artifact paths, not every raw log, to models.

`guard.ts` blocks execution, nested agents and internal-URL writes. Researchers can edit `sim/` and `train/` Python implementation files and add new regression test files. Existing baseline tests, research tooling, settings, dependencies and Git metadata cannot be edited by researchers. The coordinator and observer are read-only. This is tool policy, not an OS sandbox for arbitrary candidate Python code; Sol's source review remains mandatory.

## Queue and ownership

SQLite provides durable FIFO jobs. A single worker takes `~/.omp/locks/rl-robot-training.lock` for the entire regression-and-timing experiment. Another worker or standalone benchmark waits. Child processes inherit the lock; trusted subprocess tracking covers detached/asyncio training children, timeout/cancellation teardown and dead-worker recovery.

Manual `uv run python -m train.main ...` invocations also use this lock. Library callers that instantiate `HeadlessTrainer` directly must acquire `autoresearch.benchmark.training_lock()` themselves. Other applications using the GPU do not cooperate automatically; keep the machine otherwise quiet during comparisons.

Submissions pin immutable Git commits. The queue uses temporary detached measurement worktrees and a trusted harness outside the candidate code. Researchers commit only on `autoresearch/*` branches. The coordinator fast-forwards the dedicated accepted branch to one measured candidate; it never combines two unmeasured patches or touches master. Rejected experiment branches and reports remain available. Measurement worktrees are removed after execution.

## Fixed benchmark and minimum work

`config.json` fixes 64x64 observations, the unchanged CNN-LSTM model, 8x8 mazes, batch 8, episode length 256, seed 42, FP32, optimizer settings and METAL. Resolution, architecture, precision, workload or algorithm changes cannot be claimed as implementation speedups.

Every regression/timing subprocess runs with **JIT=2 JITBEAM=2**, installed before tinygrad imports. Complete batches are synchronized before/after timing. Each fresh process performs:

1. Two warmup batches: the minimum first-call/capture sequence.
2. Initially **one measured full batch**. Extend only when the window is shorter than one second or, with multiple observations, unstable; cap at 12 batches.
3. Two separate diagnostic batches to prove consecutive replay behavior. Capture instrumentation is absent from the timing window.

Five baseline/candidate pairs, alternating order, supply the statistical comparison. Timed work includes environment/reset, rollout and learning, but excludes logging, checkpoints, initial setup, warmups and diagnostic batches. Short CPU verification uses `smoke-config.json` and is explicitly non-promotable; it is not a production speedup measurement.

## Regression and acceptance gates

Sol audits baseline test sanity before planning and each candidate before and after timing. Passing tests alone does not establish equivalence. Review must approve model/workload invariants and sufficient behavior-regression coverage. Existing tests cannot be weakened or deleted; new deterministic, isolated behavior tests may be added. Source-text assertions, wiring/mock echoes, tautologies and timing-threshold tests are not acceptable coverage.

The queue runs the candidate's complete unittest suite before timing, verifies fixed workload/model signatures and finite/range-valid metrics, and preserves every failure. Parameter/layer signatures cannot prove mathematical equivalence; Sol must inspect changed operations, recurrent state lifetime, gradients, optimizer behavior and capture safety. A missing regression or a failed test blocks acceptance.

The two-sided 95% Student-t interval is calculated on **paired run median log-speedups**, not correlated batches treated as independent samples. Any interval entirely above zero establishes a speedup, even below 3%; any entirely below zero establishes a slowdown. The 3% `minimum_effect` is only the equivalence/sensitivity band: an interval spanning zero and contained in that band is negligible, while a wider interval is inconclusive. Inconclusive results never establish a plateau. Intervals assume independent, representative paired runs; inspect thermal drift and other load in raw evidence.

Full capture has priority. Neutral capture progress may be accepted only when meaningful slowdown is ruled out. After capture, a statistically supported GPU active-residency improvement may be accepted without calling it a throughput speedup, provided throughput is nonregressing. Established capture cannot be lost by a later accepted candidate.

## Completion and telemetry

Full repeated-batch JIT capture is mandatory **but does not stop research**. Runtime evidence requires two consecutive complete replay-only diagnostic batches, with no new capture/eager realization outside replay. Sol must independently audit source for uncaptured CPU maze/reset work, host dispatch and any path bypassing the hooks. Replay counts alone cannot certify the full loop.

GPU telemetry uses actual `powermetrics` GPU active residency. This is a busy-time metric, **not shader occupancy**. The default collector is `sudo -n /usr/bin/powermetrics --samplers gpu_power -i 100 --buffer-size 1`; it never requests an interactive password or grants privileges. An operator must authorize a narrowly scoped collector before the unattended run. Do not run the entire omp controller as root. A collector failure is recorded as unavailable, never as invented utilization.

The parser accepts both `GPU active residency` and macOS `GPU HW active residency`, extracting the overall percentage rather than per-frequency entries. Previously collected raw telemetry is retained, but completed result files are not silently rewritten when parsing changes.

Successful completion requires all of:

- Full-capture runtime evidence and Sol source approval on the accepted revision.
- Real paired GPU telemetry.
- Eight adequately measured, semantically approved negative/negligible candidates against the current accepted baseline, with no intervening significant improvement.
- Coverage of environment/reset, rollout capture, renderer, CNN-LSTM, backward/optimizer and host-dispatch gaps.
- Sol confirming the scoped plateau.

Promotion resets baseline coverage. Unchanged telemetry verification does not count as a research candidate or plateau evidence. Missing telemetry after reaching capture blocks rather than declaring success or burning more research rounds. You can change only `gpu_sampler` in the existing run contract, then resume; the controller verifies the unchanged accepted revision before continuing. Manual stop, model failure, infrastructure failure or a bounded-round pause is not successful completion.

## Commands

```sh
# Branch/workspace setup only: no models, training, profiler or worker starts.
uv run python -m autoresearch.controller prepare

# State and queue inspection: no model/GPU work.
uv run python -m autoresearch.controller status

# Machine-readable state, queue, owner liveness and per-role/process phases.
uv run python -m autoresearch.controller status --json

# EXPLICIT START: autonomous research until the completion policy is satisfied.
uv run python -m autoresearch.controller run

# Optional bounded trial; pauses after a round, does not declare success.
uv run python -m autoresearch.controller run --rounds 1

# Stop admission, cancel queued work and terminate active owned work safely.
uv run python -m autoresearch.controller stop "operator requested stop"
```

Select another independent run with global `--state /absolute/path`; select a config with global `--config PATH`. Full workload/model/statistical contract changes require a new run. A stopped/completed run is terminal; a paused/blocked run can resume. Interrupted candidate work, reviews and completed measurements are retained and reused; an interrupted queue experiment is logged as interrupted rather than promoted.

To pause resumably, press Ctrl-C once and wait for cleanup. The CLI exits with code 130 without a traceback; controller state is blocked/resumable, active children are killed and waited for, and partial measurements remain an interrupted experiment rather than a valid comparison. Resuming preserves that finding; it does not automatically retry partial benchmark pairs. The explicit `stop` command is terminal and is not a pause.

`run` prints an immediate run banner and each role/process phase to stderr, flushed even when redirected. Long operations emit local heartbeats every 15 seconds with elapsed time, PID and log size; these are process observations, not model calls or evidence of semantic progress. Regression and paired benchmark phases include their log paths. Silence from a print-mode model is visible as a waiting role rather than a silent controller.

`status` is human-readable by default. It checks the controller lock, shows active/recent operations and resume guidance, and does not start work. A stale `running` record without a controller owner is reported as interrupted, not live. Use `status --json` for the structured interface. Raw model output remains in the linked log; a heartbeat does not imply that the model has produced tokens.

The standalone queue CLI also supports `init`, `submit`, `work --once`, `status` and `stop`. Do not enqueue manual jobs in a controller-owned run: that controller owns its experiment ledger.

For long-running execution, register and start `uv run python -m autoresearch.controller run` with the project's `mac_task` supervisor. The setup does not start this service. On this workstation the `mac_task` device returned `Not Found` during setup, so automatic supervisor registration was unavailable; use the command explicitly when ready or register it when the device is available.

## Reports

Default run folder: `autoresearch/results/` (runtime artifacts are Git-ignored, not deleted).

- `report.md`: status, accepted revision, gate status, key findings and links.
- `contract.json`, `controller.json`, `queue.sqlite3`: durable contract/state.
- `experiments/000001/`: `report.md`, `result.json`, `timings.json`, raw per-pair JSON, telemetry and regression/process logs.
- `observations/<id>/`: Luna interpretation and Sol review as separate JSON/report files.
- `findings/`: rejected hypotheses/preflight findings with no fabricated timing claim.
- `plans/`, `candidates/`, `sessions/`, `model-calls/`: traceable decisions and resumable contexts.
- `progress/events.jsonl`, `progress/*.json`: local phase/heartbeat history and atomic per-operation snapshots, including interrupted work.

Positive, negative, failed, cancelled and inconclusive results are all retained. Back up the runtime folder if results must survive machine loss; Git commits preserve candidate source, not ignored runtime evidence.

## Bounded verification

```sh
uv run python -m unittest discover -s tests -p 'test_autoresearch*.py' -v
uv run python -m autoresearch.queue smoke
uv run python -m autoresearch.benchmark --config autoresearch/smoke-config.json \
    --output autoresearch/verification/cpu-smoke.json --device CPU
```

The queue smoke exercises real SQLite/Git/process lifecycle without training. The CPU smoke runs the real CNN-LSTM trainer with capture/replay and fixed JIT settings, but is intentionally ineligible for performance claims. See [setup report](report.md) for actually exercised evidence.
