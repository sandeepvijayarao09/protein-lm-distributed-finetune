import pytest
import torch

from protft import model as Mo

TINY = {"hidden_size": 32, "num_hidden_layers": 1, "num_attention_heads": 2, "intermediate_size": 64,
        "hidden_dropout_prob": 0.0, "attention_probs_dropout_prob": 0.0}


def test_encode_layout():
    ids, attn = Mo.encode(["ACD", "LA"])
    assert ids.shape == (2, 5)
    assert ids[0].tolist() == [Mo.CLS, Mo.TOK["A"], Mo.TOK["C"], Mo.TOK["D"], Mo.EOS]
    assert ids[1, -1].item() == Mo.PAD and attn[1].tolist() == [1, 1, 1, 1, 0]


def test_vocab_matches_hf_tokenizer_if_cached():
    try:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(Mo.PRETRAINED, local_files_only=True)
    except Exception:
        pytest.skip("ESM-2 tokenizer not cached")
    assert tok("MKTAYIAK")["input_ids"] == Mo.encode(["MKTAYIAK"])[0][0].tolist()


def test_mask_tokens_only_touches_residues():
    ids, _ = Mo.encode(["ACDEFGHIKLMNPQRSTVWY" * 2, "AC"])
    g = torch.Generator().manual_seed(0)
    masked, labels = Mo.mask_tokens(ids, p=0.5, generator=g)
    special = (ids == Mo.CLS) | (ids == Mo.EOS) | (ids == Mo.PAD)
    assert (labels[special] == -100).all()
    assert (masked[special] == ids[special]).all()
    assert (labels != -100).sum() > 5


def test_rank_loss_prefers_correct_order():
    y = torch.tensor([0.0, 1.0, 2.0])
    good = Mo.pairwise_rank_loss(torch.tensor([0.0, 1.0, 2.0]), y)
    bad = Mo.pairwise_rank_loss(torch.tensor([2.0, 1.0, 0.0]), y)
    assert good < bad


@pytest.mark.parametrize("objective", Mo.OBJECTIVES)
def test_objectives_backprop(objective):
    m = Mo.StabilityModel(Mo.build_esm(None, TINY), freeze_encoder=objective == "probe",
                          use_mlm=objective == "mse_mlm")
    ids, attn = Mo.encode(["ACDEFGHIKL", "MNPQRSTVWYAA"])
    loss, parts = Mo.loss_fn(m, objective, ids, attn, torch.tensor([0.5, -0.5]))
    loss.backward()
    enc_grads = [p.grad for n, p in m.mlm.named_parameters() if "layer" in n and p.requires_grad]
    if objective == "probe":
        assert not enc_grads
    else:
        assert enc_grads and all(g is not None for g in enc_grads)
    assert all(p.grad is not None for p in m.head.parameters())
    assert ("mlm" in parts) == (objective == "mse_mlm")
