# Design: protein LM fine-tuning with DDP, ablations and shortcut-aware evaluation

## Goal
Fine-tune a small protein language model on a public property-prediction benchmark, scale the
training loop across workers with PyTorch DDP, run controlled ablations on training-set size and
training objective, and report held-out results with uncertainty, including how the model does on
protein families it did not see.

## Pieces

| module | job |
|---|---|
| `data.py` | downloads TAPE stability (raw JSON, 1.8 MB); defines a neighbourhood id per test row (parent design, or the natural protein's name); nested deterministic subsets; leave-one-topology-out filter; writes the 684-row test fixture |
| `model.py` | ESM-2 33-token tokenizer (hard-coded, checked against HF); `EsmForMaskedLM` backbone + mean-pool + MLP head; the four objectives; freezes parameters an objective never touches so DDP does not wait on them |
| `train.py` | one loop for 1 device or N DDP ranks: deterministic global batches sliced per rank, optional gradient accumulation with `no_sync`, warmup + cosine LR, best-on-valid checkpoint in memory, per-step timing (max over ranks), all-reduce microbenchmark, test predictions + metrics |
| `metrics.py` | Spearman / Pearson / RMSE, within-parent Spearman, TAPE beneficial-mutation accuracy and its balanced version, example and parent-cluster bootstrap CIs, paired bootstrap differences |
| `baselines.py` | topology mean, parent oracle (a deliberate cheat), amino-acid composition ridge, one-hot ridge |
| `cli.py` | `data`, `train [--nproc N]`, `baselines`, `scale`, `ablate`, `rescore`, `report`; torchrun launcher with its own process group and a timeout that kills every rank |
| `report.py` | regenerates `results/tables.md` from committed result files only |
| `slurm/` | sbatch + sweep for real multi-GPU nodes (written, not run) |

## Data flow
```
TAPE JSON -> data.load_all -> subsample(n, seed, exclude_topology)
          -> GlobalBatches(step) -> rank slice -> encode -> StabilityModel -> loss_fn(objective)
          -> DDP all-reduce (Gloo on CPU, NCCL on CUDA) -> AdamW
every eval_every steps (rank 0): valid Spearman -> keep best state
end: best state -> test predictions -> metrics.summarize -> result.json + preds_test.json.gz
```

## Why these evaluation choices
See `adr/0001-within-parent-metric.md`. In short: 17 neighbourhoods, not 12,851 independent rows.
Global Spearman is kept for comparison with TAPE, but the claims rest on within-parent Spearman
and on balanced beneficial-mutation accuracy, with CIs that resample whole parents.

## Scaling measurement
See `adr/0002-scaling-measurement.md`. Strong, weak, and an independent-process control
(N single-process runs at once, no communication) separate "Gloo is slow" from "the laptop's
cores and memory are shared". The all-reduce microbenchmark gives the communication cost of one
gradient sync directly.

## What does not run here
- Real multi-GPU numbers: there is no NVIDIA GPU on the dev machine. `slurm/train_ddp.sbatch` and
  `slurm/scale_sweep.sh` are the exact launch path (torchrun c10d rendezvous across nodes, NCCL,
  `--device cuda`), unrun.
- Larger ESM-2 checkpoints: `--pretrained facebook/esm2_t12_35M_UR50D` etc. work, but the grid was
  run with the 8M model only.

## Failure handling
- `cli.launch` starts torchrun in its own session; on timeout it kills the whole process group, so a
  hung collective cannot leave orphaned ranks. This exists because one sweep hung when source files
  changed while ranks were importing (each rank loaded a different version of `train.py`).
- `rescore` recomputes metrics for finished runs from saved predictions (same bootstrap seed), so a
  metric added later does not need retraining.
