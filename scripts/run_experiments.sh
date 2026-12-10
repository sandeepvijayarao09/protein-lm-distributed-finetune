#!/bin/bash
# The exact commands behind results/ (one Apple M5 Pro: DDP on CPU Gloo ranks, training on MPS).
# Run alone: other load on the machine skews throughput. ~1 hour in total.
set -euo pipefail
cd "$(dirname "$0")/.."
P=.venv/bin/protft

$P data
$P baselines                                  # -> results/baselines.json

# DDP throughput: strong / weak / independent-process control, then gradient accumulation 4
$P scale --nprocs 1,2,4,6 --modes strong,weak,indep --threads 2 --batch 48 --steps 40 --repeats 3 \
  --out results/scale-accum1
$P scale --nprocs 1,2,4,6 --modes weak --threads 2 --batch 48 --steps 40 --repeats 3 \
  --out results/scale-accum4 --accum 4

bash scripts/run_training.sh                  # -> results/ablation, results/ood
$P report                                     # -> results/tables.md
