"""ESM-2 encoder + regression head, and the three training objectives.

The tokenizer is ESM-2's fixed 33-token alphabet, hard-coded so tests and the CI demo run without a
download (tests/test_model.py checks it matches the Hugging Face tokenizer when that is cached).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

ESM_VOCAB = ["<cls>", "<pad>", "<eos>", "<unk>", "L", "A", "G", "V", "S", "E", "R", "T", "I", "D", "P",
             "K", "Q", "N", "F", "Y", "M", "H", "W", "C", "X", "B", "U", "Z", "O", ".", "-", "<null_1>",
             "<mask>"]
TOK = {t: i for i, t in enumerate(ESM_VOCAB)}
CLS, PAD, EOS, UNK, MASK = TOK["<cls>"], TOK["<pad>"], TOK["<eos>"], TOK["<unk>"], TOK["<mask>"]
AA_IDS = [TOK[a] for a in "LAGVSERTIDPKQNFYMHWC"]

PRETRAINED = "facebook/esm2_t6_8M_UR50D"


def encode(seqs: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
    """<cls> seq <eos>, right-padded. Returns (input_ids, attention_mask)."""
    L = max(len(s) for s in seqs) + 2
    ids = torch.full((len(seqs), L), PAD, dtype=torch.long)
    for i, s in enumerate(seqs):
        row = [CLS] + [TOK.get(c, UNK) for c in s] + [EOS]
        ids[i, : len(row)] = torch.tensor(row)
    return ids, (ids != PAD).long()


def mask_tokens(ids: torch.Tensor, p: float = 0.15, generator: torch.Generator | None = None):
    """BERT-style masking on amino-acid positions only. Returns (masked_ids, labels with -100)."""
    is_aa = (ids != PAD) & (ids != CLS) & (ids != EOS)
    r = torch.rand(ids.shape, generator=generator, device="cpu").to(ids.device)
    sel = (r < p) & is_aa
    labels = torch.where(sel, ids, torch.full_like(ids, -100))
    r2 = torch.rand(ids.shape, generator=generator, device="cpu").to(ids.device)
    masked = ids.clone()
    masked[sel & (r2 < 0.8)] = MASK
    rand_tok = torch.tensor(AA_IDS, device=ids.device)[
        torch.randint(0, len(AA_IDS), ids.shape, generator=generator, device="cpu").to(ids.device)]
    swap = sel & (r2 >= 0.8) & (r2 < 0.9)
    masked[swap] = rand_tok[swap]
    return masked, labels


def build_esm(pretrained: str | None = PRETRAINED, tiny: dict | None = None):
    """EsmForMaskedLM from the hub, or a small random-init one (tests / offline demo)."""
    from transformers import EsmConfig, EsmForMaskedLM

    if tiny is not None or pretrained is None:
        t = {"hidden_size": 64, "num_hidden_layers": 2, "num_attention_heads": 4, "intermediate_size": 128,
             **(tiny or {})}
        cfg = EsmConfig(vocab_size=len(ESM_VOCAB), pad_token_id=PAD, mask_token_id=MASK,
                        max_position_embeddings=1026, position_embedding_type="rotary",
                        token_dropout=True, emb_layer_norm_before=False, **t)
        return EsmForMaskedLM(cfg)
    return EsmForMaskedLM.from_pretrained(pretrained)


class StabilityModel(nn.Module):
    """Mean-pooled ESM-2 embedding -> MLP -> stability score.

    Parameters that a given objective never touches are frozen (requires_grad=False) so DDP does not
    wait for their gradients: the LM head unless use_mlm, the contact head always, the whole encoder
    for a linear-probe run.
    """

    def __init__(self, mlm: nn.Module, freeze_encoder: bool = False, use_mlm: bool = False,
                 head_dropout: float = 0.1):
        super().__init__()
        self.mlm = mlm
        self.use_mlm = use_mlm
        h = mlm.config.hidden_size
        self.head = nn.Sequential(nn.Dropout(head_dropout), nn.Linear(h, h), nn.GELU(), nn.Linear(h, 1))
        for name, p in self.mlm.named_parameters():
            unused = "contact_head" in name or (name.startswith("lm_head") and not use_mlm)
            if freeze_encoder or unused:
                p.requires_grad_(False)

    def embed(self, ids, attn):
        hs = self.mlm.esm(input_ids=ids, attention_mask=attn).last_hidden_state
        keep = (attn.bool() & (ids != CLS) & (ids != EOS)).unsqueeze(-1).float()
        return (hs * keep).sum(1) / keep.sum(1).clamp_min(1.0)

    def forward(self, ids, attn, masked_ids=None):
        """Returns predictions, plus MLM logits for masked_ids when given (one DDP forward)."""
        pred = self.head(self.embed(ids, attn)).squeeze(-1)
        if masked_ids is None:
            return pred
        logits = self.mlm(input_ids=masked_ids, attention_mask=attn).logits
        return pred, logits


def pairwise_rank_loss(pred: torch.Tensor, y: torch.Tensor, min_gap: float = 0.0) -> torch.Tensor:
    """RankNet logistic loss over all ordered pairs in the batch with |y_i - y_j| > min_gap."""
    dy = y.unsqueeze(0) - y.unsqueeze(1)
    dp = pred.unsqueeze(0) - pred.unsqueeze(1)
    valid = dy.abs() > min_gap
    if not valid.any():
        return pred.sum() * 0.0
    return F.softplus(-torch.sign(dy[valid]) * dp[valid]).mean()


OBJECTIVES = ("mse", "rank", "mse_mlm", "probe")


def loss_fn(model: StabilityModel, objective: str, ids, attn, y, mlm_weight: float = 0.5,
            rank_weight: float = 1.0, generator=None) -> tuple[torch.Tensor, dict]:
    """objective: mse | rank (mse + pairwise rank) | mse_mlm (mse + MLM aux) | probe (mse, frozen encoder)."""
    if objective not in OBJECTIVES:
        raise ValueError(objective)
    if objective == "mse_mlm":
        masked, labels = mask_tokens(ids, generator=generator)
        pred, logits = model(ids, attn, masked)
    else:
        pred = model(ids, attn)
    mse = F.mse_loss(pred, y)
    parts = {"mse": float(mse.detach())}
    loss = mse
    if objective == "rank":
        r = pairwise_rank_loss(pred, y, min_gap=0.1)
        parts["rank"] = float(r.detach())
        loss = loss + rank_weight * r
    elif objective == "mse_mlm":
        m = F.cross_entropy(logits.reshape(-1, logits.size(-1)), labels.reshape(-1), ignore_index=-100)
        parts["mlm"] = float(m.detach())
        loss = loss + mlm_weight * m
    return loss, parts
