#!/bin/bash
# The exact commands behind results/ (single Apple M5 Pro: ablations on MPS, DDP on CPU Gloo ranks).
# Run alone: other load on the machine skews throughput. ~1 hour in total.
set -euo pipefail
cd "$(dirname "$0")/.."
P=.venv/bin/protft
COMMON="--batch-size 32 --max-steps 2000 --eval-every 200 --warmup 100"

$P data
$P baselines                                  # -> results/baselines.json

# DDP throughput: strong / weak / independent-process control, then gradient accumulation 4
$P scale --nprocs 1,2,4,6 --modes strong,weak,indep --threads 2 --batch 48 --steps 40 --repeats 3 \
  --out results/scale-accum1
$P scale --nprocs 1,2,4,6 --modes weak --threads 2 --batch 48 --steps 40 --repeats 3 \
  --out results/scale-accum4 --accum 4

# data size x objective (seed 0), then 2 more seeds for the two full-data fine-tunes
$P ablate --sizes 1000,4000,16000,53614 --objectives probe,mse,rank,mse_mlm --seeds 0 \
  --out results/ablation $COMMON
$P ablate --sizes 53614 --objectives mse,rank --seeds 1,2 --out results/ablation $COMMON

# leave-one-topology-out: unfamiliar fold families
for top in none EEHEE EHEE HEEH HHH; do
  ex=""; [ "$top" != none ] && ex="--exclude-topology $top"
  $P train --objective mse $ex --out results/ood/$top $COMMON
done

$P report
