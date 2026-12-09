#!/bin/bash
# GPU scaling sweep on Slurm (NOT RUN, needs a CUDA cluster). Weak scaling: 32 sequences per GPU.
# Submits 1, 2, 4, 8 GPUs (8 = 2 nodes x 4) in --bench mode and collects result.json files.
#   bash slurm/scale_sweep.sh   then   protft report
set -euo pipefail
mkdir -p runs
for spec in "1 1" "1 2" "1 4" "2 4"; do
  read -r nodes gpus <<<"$spec"
  sbatch --nodes="$nodes" --gpus-per-node="$gpus" slurm/train_ddp.sbatch \
    --bench --max-steps 200 --warmup 10
done
