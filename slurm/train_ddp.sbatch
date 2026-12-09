#!/bin/bash
# Multi-node / multi-GPU fine-tuning on Slurm (NOT RUN: written for a CUDA cluster; this repo's numbers
# come from CPU Gloo ranks on one Apple M5 Pro). One torchrun agent per node, NCCL between GPUs.
#
#   sbatch --nodes=2 --gpus-per-node=4 slurm/train_ddp.sbatch --objective mse --max-steps 3000
#
#SBATCH --job-name=protft-ddp
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=16
#SBATCH --time=02:00:00
#SBATCH --output=runs/slurm-%j.out
set -euo pipefail

GPUS=${SLURM_GPUS_ON_NODE:-4}
HEAD=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n1)
PORT=${PORT:-29511}
export OMP_NUM_THREADS=$((SLURM_CPUS_PER_TASK / GPUS))
export NCCL_ASYNC_ERROR_HANDLING=1

srun --kill-on-bad-exit=1 .venv/bin/python -m torch.distributed.run \
  --nnodes="$SLURM_NNODES" --nproc-per-node="$GPUS" \
  --rdzv-id="$SLURM_JOB_ID" --rdzv-backend=c10d --rdzv-endpoint="$HEAD:$PORT" \
  -m protft.train --device cuda --batch-size $((32 * GPUS * SLURM_NNODES)) \
  --out "runs/slurm-$SLURM_JOB_ID" "$@"
