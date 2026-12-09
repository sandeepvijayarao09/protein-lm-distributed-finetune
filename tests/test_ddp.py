"""Real multi-process DDP over Gloo: gradients of 2 ranks x half batch == 1 rank x full batch,
and the torchrun launcher trains end to end on the committed fixture."""
import json
import os
import socket
import tempfile
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from protft import model as Mo

FIX = Path(__file__).parent / "fixtures" / "stability"
TINY = {"hidden_size": 32, "num_hidden_layers": 2, "num_attention_heads": 2, "intermediate_size": 64,
        "hidden_dropout_prob": 0.0, "attention_probs_dropout_prob": 0.0}
SEQS = ["ACDEFGHIKLMN", "PQRSTVWYAC", "LLLLKKKKEE", "GGSGGSGGSAA"]
Y = torch.tensor([0.3, -1.0, 1.2, 0.1])


def _model():
    torch.manual_seed(0)
    return Mo.StabilityModel(Mo.build_esm(None, TINY), head_dropout=0.0)


def _worker(rank, world, port, out):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    dist.init_process_group("gloo", rank=rank, world_size=world)
    from torch.nn.parallel import DistributedDataParallel as DDP

    m = DDP(_model())
    per = len(SEQS) // world
    ids, attn = Mo.encode(SEQS)  # pad to the global max so shapes match the single-rank run
    sl = slice(rank * per, (rank + 1) * per)
    loss, _ = Mo.loss_fn(m, "mse", ids[sl], attn[sl], Y[sl])
    loss.backward()
    if rank == 0:
        torch.save({n: p.grad.clone() for n, p in m.module.named_parameters() if p.grad is not None}, out)
    dist.barrier()
    dist.destroy_process_group()


def _port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_ddp_gradients_match_single_process():
    m = _model()
    ids, attn = Mo.encode(SEQS)
    loss, _ = Mo.loss_fn(m, "mse", ids, attn, Y)
    loss.backward()
    ref = {n: p.grad for n, p in m.named_parameters() if p.grad is not None}
    with tempfile.TemporaryDirectory() as td:
        out = os.path.join(td, "g.pt")
        os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo0")
        mp.spawn(_worker, args=(2, _port(), out), nprocs=2, join=True)
        got = torch.load(out)
    assert set(got) == set(ref)
    for n in ref:
        torch.testing.assert_close(got[n], ref[n], rtol=1e-4, atol=1e-6)


def test_torchrun_two_ranks_end_to_end(tmp_path):
    from protft.cli import launch

    out = tmp_path / "ddp"
    rc, _ = launch(2, ["--pretrained", "none", "--tiny", json.dumps(TINY), "--data-root", str(FIX),
                       "--device", "cpu", "--batch-size", "16", "--max-steps", "12", "--eval-every", "6",
                       "--warmup", "2", "--bootstrap", "50", "--out", str(out)],
                   log_path=tmp_path / "log.txt", timeout=240)
    assert rc == 0, (tmp_path / "log.txt").read_text()[-2000:]
    r = json.loads((out / "result.json").read_text())
    assert r["world_size"] == 2 and r["backend"] == "gloo"
    assert r["test"]["n"] == 204 and "within_parent" in r["test"]
    assert (out / "preds_test.json.gz").exists()


def test_single_process_train_and_report(tmp_path):
    from protft.report import write_report
    from protft.train import TrainConfig, train

    res = tmp_path / "results"
    for obj in ("mse", "rank"):
        train(TrainConfig(data_root=str(FIX), out=str(res / "ablation" / f"{obj}-n400-s0"), pretrained=None,
                          tiny=TINY, objective=obj, batch_size=16, max_steps=10, eval_every=5, warmup=2,
                          device="cpu", bootstrap=50))
    text = write_report(res)
    assert "Ablation" in text and "rank" in text and "Paired differences" in text
