# protft: protein LM fine-tuning with DDP, ablations and shortcut-aware evaluation

Fine-tunes ESM-2 (8M, `facebook/esm2_t6_8M_UR50D`) on the TAPE stability benchmark (Rocklin et al. 2017;
53,614 train / 2,512 valid / 12,851 test designed mini-proteins and their mutants). One training loop runs on
one device or across N ranks with PyTorch DDP. The repo contains:

- **a DDP scaling table** (strong scaling, weak scaling, a control with independent processes, gradient accumulation),
- **a data-size x objective ablation** (4 sizes x 4 objectives, 3 seeds on the full-data cells) with bootstrap CIs,
- **shortcut probes** that show which metrics a model can score well on without learning mutation effects,
- **leave-one-topology-out runs** that measure generalisation to fold families left out of training.

**Hardware honesty.** Everything here ran on one Apple M5 Pro laptop (24 GB, no NVIDIA GPU). The "GPUs" in the
scaling table are **CPU worker processes over Gloo** (PyTorch has no MPS process-group backend); ablation
training ran as a single process on MPS. `slurm/` contains the multi-node GPU launch path (torchrun c10d
rendezvous, NCCL); those scripts are written but have not been run. The numbers show how the code behaves, not how
an A100 cluster would perform.

## Quick start

```bash
uv venv --python 3.12 && uv pip install -e '.[dev]'
.venv/bin/python -m pytest -q          # 20 tests, ~10 s (incl. DDP-vs-single-process gradient match, 2-rank torchrun)
bash scripts/demo.sh                   # ~1 min, no download: committed 684-row fixture + tiny random ESM
bash scripts/run_experiments.sh        # the full set of commands behind results/ (~1 h on an M5 Pro)
```

CLI: `protft data | baselines | train [--nproc N] | scale | ablate | rescore | report`.

## Results (all measured; full tables in [`results/tables.md`](results/tables.md), notes in [RESULTS.md](RESULTS.md))

### Scaling across worker counts (CPU ranks over Gloo, 2 threads each, median of 3 interleaved repeats)

| mode | ranks | global batch | samples/s | speedup | efficiency | 1 grad all-reduce |
|---|---:|---:|---:|---:|---:|---:|
| weak | 1 | 48 | 269.5 | 1.00x | 100% | - |
| weak | 2 | 96 | 328.2 | 1.22x | 61% | 4.7 ms |
| weak | 4 | 192 | 376.5 | 1.40x | 35% | 9.7 ms |
| weak | 6 | 288 | 428.9 | 1.59x | 27% | 18.9 ms |
| indep (no communication) | 6 | 6 x 48 | 426.3 | 1.57x | 26% | - |

The control is the important row. Six independent single-process runs started together get the same
aggregate throughput (1.57x) as 6-rank DDP (1.59x). So the poor efficiency comes from the laptop's shared cores and
memory bandwidth, not from gradient synchronisation: an all-reduce takes 19 ms out of a 671 ms step. Gradient
accumulation 4 does not change this (1.59x at 6 ranks). Strong scaling at a fixed global batch of 48 peaks at
1.20x on 2 ranks.

### Ablation: training-set size x objective (TAPE test set, seed 0 unless noted)

The test set has only 17 parent proteins, each with 631-829 single mutants, so its 12,851 rows are far from
independent. The main metric is therefore **within-parent Spearman**: rank correlation inside each parent's mutant
neighbourhood, averaged over parents, with a 95% CI from a bootstrap that resamples parents (see
[ADR 0001](docs/adr/0001-within-parent-metric.md)).

| objective | n=1,000 | n=4,000 | n=16,000 | n=53,614 |
|---|---:|---:|---:|---:|
| probe (frozen encoder) | 0.426 | 0.490 | 0.496 | 0.496 |
| mse (full fine-tune) | 0.368 | 0.466 | 0.498 | 0.536 (3 seeds: 0.543 ± 0.006) |
| rank (MSE + pairwise RankNet) | 0.339 | 0.419 | 0.495 | 0.539 (3 seeds: 0.546 ± 0.007) |
| mse_mlm (MSE + 0.5 x MLM) | 0.387 | 0.494 | 0.543 | 0.546 |

- Data size matters most. Full-data fine-tuning beats the 1k-row run by +0.168 within-parent Spearman (mse;
  paired parent-bootstrap 95% CI [+0.116, +0.217]).
- Fine-tuning only beats the frozen-encoder probe once there is enough data. At n=53,614, mse is better than probe by
  +0.040 within-parent (CI [+0.009, +0.072]); at n≤4,000, probe is as good or better.
- The two extra objectives make no reliable difference. Rank vs mse is +0.003 (CI [-0.009, +0.013]), and mse_mlm
  vs mse is +0.009 (CI [-0.017, +0.033]).
- Balanced beneficial-mutation accuracy rises from 0.585 (mse, n=1k) to 0.638 ± 0.006 (mse, n=53.6k, 3 seeds).

### Shortcut probes (why global metrics are not enough)

| predictor | global Spearman | within-parent Spearman | TAPE beneficial-mutation accuracy | balanced accuracy |
|---|---:|---:|---:|---:|
| parent oracle (true mean of each parent's neighbourhood; a deliberate cheat) | **0.769** | 0.000 | 0.749 | 0.500 |
| one-hot ridge | 0.521 | 0.239 | 0.601 | 0.584 |
| best fine-tune (rank, n=53.6k, seed 0) | 0.698 | 0.539 | 0.708 | 0.647 |

A predictor that only knows which family a sequence belongs to beats every fine-tuned model on global Spearman.
Answering "destabilising" for every mutant beats every model on TAPE's raw accuracy (0.749). For this reason the
claims here rest on within-parent Spearman and on balanced accuracy, which score those shortcuts at 0 and 0.5.

### Limitations and generalisation to unfamiliar protein families

Leave-one-topology-out: each run trains with one designed fold family removed (mse, all remaining data), then is
scored on that family's test parents. Within-parent Spearman on the held-out family, compared with the run that
saw every family:

| held-out family | trained without it | trained with it | change |
|---|---:|---:|---:|
| EEHEE | 0.50 | 0.62 | -0.12 |
| EHEE | 0.41 | 0.55 | -0.14 |
| HEEH | 0.52 | 0.53 | -0.01 |
| HHH | 0.39 | 0.50 | -0.11 |

- Unseen fold families lose about 0.11-0.14 within-parent Spearman (3 of 4 families). HEEH barely changes.
  These are single seeds; the n=53.6k seed spread is about ±0.007.
- On the 3 natural proteins (Pin1, hYAP65, villin), which differ most from the de novo training designs,
  full-data fine-tuning (0.47-0.60 Spearman over 7 runs) is *worse* than the frozen probe (0.72). Fine-tuning on designs appears to
  overwrite part of what the pretrained model knows about natural sequences.
- All results are for an 8M-parameter model and a fixed 2,000-step budget (batch 32) with no per-cell tuning.
  Larger ESM-2 checkpoints load through `--pretrained` but were not run.
- The test set has 17 parents. Parent-cluster CIs are wide, and differences under about 0.03 within-parent
  Spearman cannot be resolved.

## Layout

```
src/protft/   data.py  model.py  train.py  metrics.py  baselines.py  cli.py  report.py
tests/        data, metrics, model, DDP (gradient match, 2-rank torchrun) + 684-row real-data fixture
scripts/      demo.sh, run_experiments.sh, run_training.sh
slurm/        train_ddp.sbatch, scale_sweep.sh   (multi-GPU path, not run)
results/      scale-accum1/ scale-accum4/ ablation/ ood/ baselines.json tables.md (+ gzipped test predictions)
docs/         design.md, adr/0001-0003
```

## Running on a real GPU cluster

`sbatch slurm/train_ddp.sbatch` (set `--nodes` / `--gpus-per-node` and your partition) runs torchrun with c10d
rendezvous, NCCL and `--device cuda`. `slurm/scale_sweep.sh` submits a 1/2/4/8-GPU weak-scaling sweep, and
`protft report` then builds the same tables. Not run yet: no GPU access.

MIT licence. Data: TAPE stability (Rao et al. 2019; Rocklin et al. 2017), downloaded by `protft data`, not
committed except for the 684-row test fixture.
