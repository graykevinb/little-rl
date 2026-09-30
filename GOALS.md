# Immediate goals

- Set up autoresearch infrastructure without starting the full run.
- Use GPT-6.1-Sol for the coordinator and exactly two parallel researchers; GPT-6-Luna ingests completed results.
- Serialize every training benchmark and GPU regression check behind a persistent queue and a machine-wide lock.
- Preserve 64x64 observations, model architecture/mathematics, workload, precision, movement and learning semantics.
- Measure with JIT=2 and JITBEAM=2; use the minimum warmed batch window that supports an adequately measured comparison.
- Require sane behavior/regression tests before acceptance and preserve existing baseline tests.
- Successful completion requires full repeated-batch JIT capture, real GPU-utilization evidence, and a statistically supported plateau; capture alone never ends research.
- Retain positive, negative, failed and inconclusive experiments as individual reports with a main report index.
- Commit experiments only on autoresearch branches, never master; do not merge unmeasured combinations.
