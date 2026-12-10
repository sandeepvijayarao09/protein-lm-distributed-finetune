#!/bin/bash
# Training experiments behind results/ablation and results/ood (single process on MPS / CUDA / CPU).
# ~45 minutes on an Apple M5 Pro. Finished cells are skipped, so it can be re-run after an interruption.
set -euo pipefail
cd "$(dirname "$0")/.."
P=.venv/bin/protft
COMMON=(--batch-size 32 --max-steps 2000 --eval-every 200 --warmup 100)

# data size x objective (seed 0), then 2 more seeds for the two full-data fine-tunes
$P ablate --sizes 1000,4000,16000,53614 --objectives probe,mse,rank,mse_mlm --seeds 0 \
  --out results/ablation "${COMMON[@]}"
$P ablate --sizes 53614 --objectives mse,rank --seeds 1,2 --out results/ablation "${COMMON[@]}"

# leave-one-topology-out: unfamiliar fold families
for top in none EEHEE EHEE HEEH HHH; do
  [ -f "results/ood/$top/result.json" ] && continue
  ex=()
  [ "$top" != none ] && ex=(--exclude-topology "$top")
  $P train --objective mse ${ex[@]+"${ex[@]}"} --out "results/ood/$top" "${COMMON[@]}"
done
