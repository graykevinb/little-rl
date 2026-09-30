# Setup negative result: process identity changed across exec

The initial infrastructure suite timed out after 300 seconds in the hard-worker-exit recovery scenario. A detached CPU heartbeat process survived after its worker was killed and retained the inherited lock.

The child registry identified processes by birth time **plus executable/comm**. During exec, a venv Python launch changed from a `.../.venv/bin/python3` command identity to `Python`. Recovery treated the still-live child as a different process, skipped termination and then waited indefinitely for its lock.

The Mac implementation now uses `proc_pidinfo(PROC_PIDTBSDINFO)` with the kernel's microsecond-resolution process birth identity, independent of command names. Zombie state is read from the same kernel record. This preserves identity across exec while protecting against PID reuse.

The recovery regression now has a bounded subprocess deadline. A separate real shell-to-cat exec scenario proves that birth identity remains stable across an executable change. Trusted child tracking also preserves explicit inner-queue environment ownership rather than overwriting it with outer supervision metadata.

Verification:

- 35 infrastructure regressions passed after the fix, including hard worker exit, detached asyncio children, timeout/cancel teardown and serialization across separate queue databases.
- Standalone queue smoke passed FIFO, durable reopen, timeout kill/wait, abandoned recovery, stop cancellation and refusal of later submissions; no GPU used.
- Full suite subsequently passed **102 tests with JIT=2 JITBEAM=2**, under the actual global lock and trusted subprocess supervisor.

This is a safety/recovery result, not a training performance claim. The orphan created by the failed setup test was stopped explicitly.
