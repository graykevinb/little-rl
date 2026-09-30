# Setup finding: nested GPU samples inflated role prompts

Status: corrected; setup-only ingestion smoke, not a performance experiment.

`result_digest()` excluded a top-level GPU `samples` field but still forwarded `runs`, including each run's raw samples. This could make coordinator and observer requests scale with telemetry volume rather than the bounded result summary.

The digest now excludes `samples`, `runs`, and `paired_differences`. Aggregate verdicts, confidence intervals, capture evidence, GPU status, and artifact references remain available. Raw experiment records are unchanged.

Verification: a synthetic fixture with 100,000 top-level samples, five runs of 100,000 samples, and 100,000 paired differences serialized to 4,100,354 bytes. Its result digest serialized to 256 bytes. An actual Luna observer request consumed the digest and returned the required schema, explicitly recognizing the synthetic fixture and refusing to claim measured speedup or GPU utilization. These byte counts describe the fixture and result digest, not total provider context or billed tokens.
