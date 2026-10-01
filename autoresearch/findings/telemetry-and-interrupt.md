# Hardware GPU residency parsing and expected Ctrl-C

## Findings

The collector was authorized and produced real samples, but `parse_gpu_samples` only matched `GPU active residency`; this Mac emitted `GPU HW active residency`. A saved experiment-10 candidate artifact had zero recognized samples before the fix.

The operator interrupted experiment 12. Cleanup completed despite the CLI traceback: durable result verdict was `interrupted`, child PID was cleared, four partial timing observations remained, and the accepted revision stayed `ffed95cef914ae01c850441b33ebf9b36588dd70`. A nonblocking acquisition proved the shared training lock was free. The traceback came from allowing an expected KeyboardInterrupt to escape the CLI entry point after cleanup.

## Changes

- Recognize optional `HW` in the GPU residency label while preserving percentage validation and excluding frequency-breakdown/idle percentages.
- Catch KeyboardInterrupt at the CLI entry point, print a short status hint, and exit 130. Child cleanup, interrupted-result preservation and blocked/resumable controller state are unchanged.
- Preserve historical result JSON and incomplete comparisons; no retroactive promotion, implicit benchmark retry or accepted-revision change.

## Verification

- All 30 saved raw telemetry files from experiments 9, 10 and 11 parsed finite percentages after the fix. The previously unrecognized example yielded ten samples.
- 41 autoresearch infrastructure tests passed. New behavior coverage checks the real hardware label and a real CLI SIGINT with a controlled waiting executable in place of the provider: child reaped, state resumable, accepted revision unchanged and no traceback.
- Separate CLI surface smoke emitted INTERRUPTED and RUN BLOCKED, then a concise hint, with exit 130 and no stack trace. Temporary branches/worktrees were removed; no actual provider calls or GPU work occurred.
- The actual research run was not resumed, and its accepted improvement and partial experiment-12 evidence were retained.
