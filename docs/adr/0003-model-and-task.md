# ADR 0003: ESM-2 8M on TAPE stability as the local stand-in

## Context
The spec asks for a small protein language model fine-tuned on a public property benchmark, with
multi-GPU DDP. This machine has no NVIDIA GPU (Apple M5 Pro, 24 GB).

## Decision
- Model: `facebook/esm2_t6_8M_UR50D` (6 layers, 320 wide, 7.5M parameters), the smallest ESM-2.
  Mean-pooled residue embeddings feed a 2-layer MLP head. Larger ESM-2 checkpoints (35M, 150M,
  650M) load through the same `--pretrained` flag.
- Task: TAPE stability (Rocklin et al. 2017), 53,614 train / 2,512 valid / 12,851 test, sequences of
  43-50 residues. Short sequences make a full fine-tune of every ablation cell feasible on MPS in
  about 1-3 minutes.
- Objectives compared: `probe` (frozen encoder, MSE on the head), `mse` (full fine-tune),
  `rank` (MSE + RankNet pairwise loss inside the batch, aimed at the Spearman metric), `mse_mlm`
  (MSE + 0.5 x masked-language-model loss on 15% of residues, to keep the pretrained representation).
- Ablation runs use one process on MPS. DDP runs use CPU ranks over Gloo, because PyTorch has no
  MPS process-group backend. The training code is the same in both.

## Consequences
- Absolute numbers are for an 8M model and a fixed 2,000-step budget, not tuned per cell.
- Data-size cells are nested subsets (the 1k set is inside the 4k set, and so on) with the same seed,
  so they differ only by the added rows.
