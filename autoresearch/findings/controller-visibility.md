# Controller visibility after an operator interruption

The operator stopped research because the terminal showed no useful progress. Saved state was `blocked`, reason `Interrupted`, round zero, no experiments and no pending candidates. The initial coordinator log contained only `Working...`. Research was not resumed during this fix.

Problem: omp print-mode output was redirected to files, and the controller did not announce or report long-running phases. A durable state file alone did not tell an operator whether anything was active.

Correction: immediate flushed stderr phase announcements; local 15-second elapsed/PID/log-size heartbeats; durable phase snapshots and event history; human-readable status with controller-lock liveness, active phases, log paths and resume guidance. JSON consumers now use `status --json`. Lost controller ownership makes stale running phases appear interrupted. Raw model output is retained; heartbeats prove local waiting/liveness, not token generation or model progress. No model polling or keepalive calls were added.

Verification: 39 autoresearch infrastructure tests passed, including owner-loss, killed-owner recovery, interruption evidence, and independent parallel-role visibility regressions. A real isolated CPU-only child showed an active PID/log in CLI JSON status and a completed snapshot after exit. A separate real subprocess emitted its first START line before exiting, then WAIT heartbeats and completion. Temporary branches/worktrees were removed. The actual interrupted run remained blocked; no research, training or model calls were restarted.
