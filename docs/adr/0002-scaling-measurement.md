# ADR 0002: Global batch fixed across rank counts; slowest rank sets throughput

## Context
Scaling numbers are easy to inflate: grow the batch with the number of workers, report each worker's
own speed, or average rank speeds so a straggler disappears.

## Decision
- `--batch-size` is the GLOBAL batch. Each rank takes a fixed slice of a deterministic global shuffle,
  so N ranks see exactly the samples one rank would see with the same global batch.
  `tests/test_ddp.py` checks that 2 Gloo ranks with half batches produce the same gradients as one
  process with the full batch.
- Two scaling modes are measured and labelled:
  - strong: same global batch for every rank count (time-to-train for a fixed recipe),
  - weak: per-rank batch fixed, global batch grows with ranks (what throughput-oriented scaling
    tables usually show).
- A step's time is the MAX over ranks (all-reduce MAX), the first 10% of steps are dropped, runs are
  repeated and interleaved (1,2,4,6,1,2,4,6,...) and the median is reported.
- Efficiency = speedup / (N / N0).

## Consequences
- On this laptop every rank is a CPU process with 2 threads speaking Gloo over loopback. The M5 Pro
  has 5 performance and 10 efficiency cores, so adding ranks also adds slower cores; the CPU table
  is a test of the code path, not a prediction of GPU scaling. GPU numbers need `slurm/` on a cluster.
