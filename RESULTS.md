# RESULTS: mapped to the spec

Every number below comes from a committed result file (`results/`). `protft report` regenerates
`results/tables.md` from those files. The machine is an Apple M5 Pro (24 GB). DDP ranks are CPU processes over
Gloo, and ablation training is single-process on MPS. No NVIDIA GPU was used.

## Milestones

| milestone | status | evidence |
|---|---|---|
| Reproduce a public baseline on a single device | done (MPS, not a GPU) | ESM-2 8M fine-tune on TAPE stability: test Spearman 0.705-0.720 (mse, n=53,614, 3 seeds) and 0.718 (mse_mlm). TAPE paper reports 0.73 for its pretrained Transformer (Rao et al. 2019) |
| Scale to multi-GPU with DDP and measure scaling efficiency | done on CPU ranks; **GPU numbers TBD** | `results/scale-accum1`, `results/scale-accum4`; Slurm/NCCL scripts in `slurm/` not run |
| Ablations on data size and training objective | done | `results/ablation/` (16 cells at seed 0, plus seeds 1-2 for mse/rank at full data) |
| Held-out results with uncertainty | done | example and parent-cluster bootstrap CIs, paired bootstrap differences, 3-seed spread |

## Spec bullets

1. "Fine-tuned a protein language model with PyTorch DDP on <metric> GPUs, reaching <metric> scaling efficiency"
   - GPUs: **TBD** (none available). Measured instead with up to **6 CPU ranks over Gloo**. Weak-scaling
     efficiency is 61% (2 ranks), 35% (4) and 27% (6). The independent-process control reaches 26% at 6, so the
     loss comes from shared laptop hardware, not communication (one gradient all-reduce takes 18.9 ms of a 671 ms
     step).
   - The DDP training loop itself was tested for correctness: 2-rank gradients match single-process gradients
     (`tests/test_ddp.py`).
2. "Ran ablations on data size and objective, improving held-out accuracy from <metric> to <metric>"
   - Within-parent Spearman (main metric): **0.368 → 0.543 ± 0.006** (mse, n=1k → n=53.6k, 3 seeds). The paired
     difference at seed 0 is +0.168, parent-bootstrap 95% CI [+0.116, +0.217].
   - Balanced beneficial-mutation accuracy: **0.585 → 0.638 ± 0.006** (same cells).
   - TAPE's raw beneficial-mutation accuracy is 0.671 → 0.698 (3-seed mean). Do not quote it as a gain: answering "destabilising"
     for every mutant already scores 0.749.
   - Objective choice (rank / mse_mlm vs mse) made no reliable difference at full data; both CIs include 0.

## README "should demonstrate"

- Scaling results across worker counts: README table. These are CPU ranks; GPU rows are TBD.
- Ablation table with bootstrap CIs: `results/tables.md` (ablation + paired differences + seed spread).
- Limitations and generalisation to unfamiliar families: leave-one-topology-out drops held-out within-parent
  Spearman by 0.11-0.14 for EEHEE, EHEE and HHH, and by 0.01 for HEEH (single seed each). On natural proteins,
  the frozen probe (0.72) beats full-data fine-tunes (0.47-0.60).

## Not measured (TBD)

- Any GPU throughput or scaling efficiency, NCCL all-reduce cost, and multi-node runs.
- Larger ESM-2 checkpoints (35M+).
- Multiple seeds for the leave-one-topology-out runs and for the n<53.6k cells.
