"""Training loop: single device (CPU / MPS / CUDA) or PyTorch DDP under torchrun.

Under torchrun every rank reads the same deterministic shuffle and takes its own slice of each global
batch, so a run with N ranks and per-rank batch B sees exactly the same samples per step as one rank
with batch N*B (tests/test_ddp.py checks the gradients match).
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import json
import math
import os
import random
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

from . import data as D
from . import metrics as M
from .model import OBJECTIVES, StabilityModel, build_esm, encode, loss_fn, PRETRAINED


@dataclass
class TrainConfig:
    data_root: str = "data/stability"
    out: str = "runs/default"
    pretrained: str | None = PRETRAINED  # None -> tiny random-init ESM (tests / offline demo)
    tiny: dict | None = None
    objective: str = "mse"
    n_train: int | None = None
    exclude_topology: str | None = None
    batch_size: int = 32  # GLOBAL batch; each rank gets batch_size // world_size
    accum: int = 1  # micro-batches per optimizer step on each rank (DDP no_sync on all but the last)
    max_steps: int = 500
    lr: float = 1e-4
    head_lr: float = 1e-3
    weight_decay: float = 0.01
    warmup: int = 50
    eval_every: int = 100
    n_valid: int | None = None
    n_test: int | None = None
    seed: int = 0
    device: str = "auto"
    threads: int = 0
    mlm_weight: float = 0.5
    rank_weight: float = 1.0
    bench: bool = False  # throughput only: no eval, no checkpoint
    bootstrap: int = 1000
    extra: dict = field(default_factory=dict)


# ---------------------------------------------------------------- distributed helpers

@dataclass
class Dist:
    rank: int = 0
    world: int = 1
    device: torch.device = torch.device("cpu")
    backend: str | None = None

    @property
    def main(self) -> bool:
        return self.rank == 0


def pick_device(name: str, local_rank: int, world: int) -> torch.device:
    if name == "auto":
        if torch.cuda.is_available():
            name = "cuda"
        elif world == 1 and torch.backends.mps.is_available():
            name = "mps"
        else:
            name = "cpu"  # no MPS process-group backend: DDP on a Mac = CPU ranks over Gloo
    if name == "cuda":
        torch.cuda.set_device(local_rank)
        return torch.device("cuda", local_rank)
    return torch.device(name)


def init_dist(device: str, threads: int) -> Dist:
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local = int(os.environ.get("LOCAL_RANK", "0"))
    if threads > 0:
        torch.set_num_threads(threads)
    dev = pick_device(device, local, world)
    backend = None
    if world > 1:
        backend = "nccl" if dev.type == "cuda" else "gloo"
        if not dist.is_initialized():
            dist.init_process_group(backend=backend)
    return Dist(rank, world, dev, backend)


def _sync(d: Dist):
    if d.device.type == "cuda":
        torch.cuda.synchronize()
    elif d.device.type == "mps":
        torch.mps.synchronize()


# ---------------------------------------------------------------- batching

class GlobalBatches:
    """Infinite deterministic global batches; rank r takes rows [r*b:(r+1)*b] of each."""

    def __init__(self, rows: list[D.Example], global_bs: int, rank: int, world: int, seed: int):
        assert global_bs % world == 0, "global batch must divide by world size"
        self.rows, self.gb, self.rank, self.world, self.seed = rows, global_bs, rank, world, seed
        self.per = global_bs // world

    def batch(self, step: int) -> list[D.Example]:
        n = len(self.rows)
        per_epoch = max(1, n // self.gb)
        epoch, k = divmod(step, per_epoch)
        order = list(range(n))
        random.Random(self.seed * 100003 + epoch).shuffle(order)
        g = order[k * self.gb:(k + 1) * self.gb]
        return [self.rows[i] for i in g[self.rank * self.per:(self.rank + 1) * self.per]]


def to_tensors(rows, mu, sd, device):
    ids, attn = encode([r.seq for r in rows])
    y = torch.tensor([(r.y - mu) / sd for r in rows], dtype=torch.float32)
    return ids.to(device), attn.to(device), y.to(device)


@torch.no_grad()
def predict(model, rows, mu, sd, device, bs: int = 256) -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, len(rows), bs):
        ids, attn = encode([r.seq for r in rows[i:i + bs]])
        out.append(model(ids.to(device), attn.to(device)).float().cpu().numpy())
    model.train()
    return np.concatenate(out) * sd + mu if out else np.zeros(0)


def lr_lambda(warmup: int, total: int):
    def f(step):
        if step < warmup:
            return (step + 1) / warmup
        prog = (step - warmup) / max(1, total - warmup)
        return 0.5 * (1 + math.cos(math.pi * min(1.0, prog)))
    return f


# ---------------------------------------------------------------- main loop

def train(cfg: TrainConfig) -> dict:
    assert cfg.objective in OBJECTIVES, cfg.objective
    d = init_dist(cfg.device, cfg.threads)
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    random.seed(cfg.seed)
    out = Path(cfg.out)
    if d.main:
        out.mkdir(parents=True, exist_ok=True)
        (out / "config.json").write_text(json.dumps(asdict(cfg), indent=2))

    splits = D.load_all(cfg.data_root)
    train_rows = D.subsample(splits["train"], cfg.n_train, cfg.seed, cfg.exclude_topology)
    valid_rows = D.subsample(splits["valid"], cfg.n_valid, 0)
    test_rows = splits["test"] if cfg.n_test is None else D.subsample(splits["test"], cfg.n_test, 0)
    ys = np.array([r.y for r in train_rows])
    mu, sd = float(ys.mean()), float(ys.std() + 1e-6)

    core = StabilityModel(build_esm(cfg.pretrained, cfg.tiny), freeze_encoder=cfg.objective == "probe",
                          use_mlm=cfg.objective == "mse_mlm").to(d.device)
    model = core
    if d.backend is not None:
        from torch.nn.parallel import DistributedDataParallel as DDP
        model = DDP(core, device_ids=[d.device.index] if d.device.type == "cuda" else None)

    enc = [p for n, p in core.named_parameters() if p.requires_grad and not n.startswith("head")]
    head = [p for p in core.head.parameters()]
    groups = [{"params": head, "lr": cfg.head_lr}]
    if enc:
        groups.append({"params": enc, "lr": cfg.lr})
    opt = torch.optim.AdamW(groups, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda(cfg.warmup, cfg.max_steps))
    batches = GlobalBatches(train_rows, cfg.batch_size, d.rank, d.world, cfg.seed)
    gen = torch.Generator().manual_seed(cfg.seed * 7 + d.rank)

    n_trainable = sum(p.numel() for p in core.parameters() if p.requires_grad)
    log, best, best_state, step_times = [], -2.0, None, []
    t_start = time.perf_counter()
    for step in range(cfg.max_steps):
        _sync(d)
        t0 = time.perf_counter()
        rows = batches.batch(step)
        k = max(1, cfg.accum)
        chunks = [rows[i::k] for i in range(k)] if k > 1 else [rows]
        opt.zero_grad(set_to_none=True)
        for ci, chunk in enumerate(chunks):
            ids, attn, y = to_tensors(chunk, mu, sd, d.device)
            # all-reduce gradients only on the last micro-batch (DDP no_sync on the others)
            ctx = model.no_sync() if (d.backend is not None and ci < k - 1) else contextlib.nullcontext()
            with ctx:
                loss, parts = loss_fn(model, cfg.objective, ids, attn, y, cfg.mlm_weight, cfg.rank_weight, gen)
                (loss / k).backward()
        torch.nn.utils.clip_grad_norm_(core.parameters(), 1.0)
        opt.step()
        sched.step()
        _sync(d)
        step_times.append(time.perf_counter() - t0)
        if d.main and (step % 20 == 0 or step == cfg.max_steps - 1):
            log.append({"step": step, "loss": float(loss.detach()), **parts})
        last = step == cfg.max_steps - 1
        if not cfg.bench and d.main and ((step + 1) % cfg.eval_every == 0 or last):
            pv = predict(core, valid_rows, mu, sd, d.device)
            rho = M.spearman([r.y for r in valid_rows], pv)
            log.append({"step": step, "valid_spearman": rho})
            if rho > best:
                best, best_state = rho, copy.deepcopy(core.state_dict())
        if not cfg.bench and d.backend is not None and ((step + 1) % cfg.eval_every == 0 or last):
            dist.barrier()
    wall = time.perf_counter() - t_start

    # throughput: drop the first 10% of steps (warm-up, allocator, Gloo buckets)
    skip = max(1, len(step_times) // 10) if len(step_times) > 10 else 0
    st = np.array(step_times[skip:])
    st_max = st.copy()
    if d.backend is not None:  # the slowest rank sets the pace
        t = torch.tensor(st, dtype=torch.float64)
        dist.all_reduce(t, op=dist.ReduceOp.MAX)
        st_max = t.numpy()
    result = {
        "config": asdict(cfg), "world_size": d.world, "device": str(d.device), "backend": d.backend,
        "threads_per_rank": torch.get_num_threads(), "n_train": len(train_rows),
        "trainable_params": n_trainable, "wall_s": wall,
        "step_s_median": float(np.median(st_max)) if len(st_max) else None,
        "samples_per_s": float(cfg.batch_size / np.median(st_max)) if len(st_max) else None,
    }
    if d.backend is not None and cfg.bench:
        # isolated cost of one gradient all-reduce (same size as the trainable params), median of 10
        flat = torch.zeros(n_trainable, dtype=torch.float32, device=d.device)
        ts = []
        for _ in range(12):
            dist.barrier()
            _sync(d)
            t1 = time.perf_counter()
            dist.all_reduce(flat)
            _sync(d)
            ts.append(time.perf_counter() - t1)
        result["allreduce_ms_median"] = float(np.median(ts[2:]) * 1000)
        result["grad_mb"] = n_trainable * 4 / 1e6
    if not cfg.bench and d.main:
        core.load_state_dict(best_state)
        pt = predict(core, test_rows, mu, sd, d.device)
        yt = [r.y for r in test_rows]
        result["best_valid_spearman"] = best
        result["test"] = M.summarize(yt, pt, [r.parent for r in test_rows], [r.topology for r in test_rows],
                                     n_boot=cfg.bootstrap, seed=cfg.seed,
                                     is_parent=[r.is_parent for r in test_rows])
        # gzip + 4 decimals keeps every cell's predictions committable (~100 KB instead of ~800 KB)
        import gzip

        (out / "preds_test.json.gz").write_bytes(gzip.compress(json.dumps(
            {"y": [round(v, 4) for v in yt], "pred": [round(float(v), 4) for v in pt],
             "parent": [r.parent for r in test_rows], "topology": [r.topology for r in test_rows],
             "is_parent": [r.is_parent for r in test_rows]}).encode(),
            mtime=0))
    if d.main:
        (out / "log.json").write_text(json.dumps(log))
        (out / "result.json").write_text(json.dumps(result, indent=2, default=float))
    if d.backend is not None:
        dist.barrier()
        dist.destroy_process_group()
    return result


def config_from_args(argv=None) -> TrainConfig:
    p = argparse.ArgumentParser("protft train")
    for f in TrainConfig.__dataclass_fields__.values():
        if f.name in ("extra",):
            continue
        name = "--" + f.name.replace("_", "-")
        if f.name == "tiny":
            p.add_argument(name, type=json.loads, default=None, help='JSON, e.g. {"hidden_size":64}')
        elif f.type in ("bool", bool):
            p.add_argument(name, action="store_true")
        elif f.name in ("n_train", "n_valid", "n_test"):
            p.add_argument(name, type=int, default=None)
        elif f.name in ("pretrained", "exclude_topology"):
            p.add_argument(name, default=f.default)
        else:
            typ = {"int": int, "float": float, "str": str}.get(str(f.type), type(f.default))
            p.add_argument(name, type=typ, default=f.default)
    a = p.parse_args(argv)
    kw = vars(a)
    if kw.get("pretrained") in ("none", "None", ""):
        kw["pretrained"] = None
    return TrainConfig(**kw)


def main(argv=None):
    res = train(config_from_args(argv))
    if int(os.environ.get("RANK", "0")) == 0:
        brief = {k: res.get(k) for k in ("world_size", "samples_per_s", "best_valid_spearman")}
        if "test" in res:
            brief["test_spearman"] = res["test"]["spearman"]
            brief["test_within_parent"] = res["test"]["within_parent"]
        print(json.dumps(brief, default=float))


if __name__ == "__main__":
    main()
