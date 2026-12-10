"""protft CLI.

  protft data                 download TAPE stability (1.8 MB) into data/
  protft train [...]          one run (single device); `--nproc N` runs it under torchrun DDP
  protft baselines            shortcut + ridge baselines -> results/baselines.json
  protft scale                DDP throughput over worker counts -> results/scale.json
  protft ablate               data-size x objective grid -> results/ablation/<cell>/result.json
  protft report               results/tables.md (tables, bootstrap CIs, paired diffs)
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def launch(nproc: int, train_args: list[str], log_path: Path | None = None, timeout: float | None = None,
           threads: int = 1) -> tuple[int, float]:
    """Run protft.train on `nproc` ranks via torchrun (Gloo on CPU, NCCL on CUDA)."""
    cmd = [sys.executable, "-m", "torch.distributed.run", "--nnodes=1", f"--nproc-per-node={nproc}",
           "--rdzv-backend=c10d", f"--rdzv-endpoint=127.0.0.1:{_free_port()}", "--local-addr=127.0.0.1",
           "-m", "protft.train"] + train_args
    env = dict(os.environ, OMP_NUM_THREADS=str(threads))
    if sys.platform == "darwin":  # macOS hostnames often don't resolve: pin rendezvous + Gloo to loopback
        env.setdefault("GLOO_SOCKET_IFNAME", "lo0")
    env.setdefault("TORCH_DISABLE_SHARE_RDZV_TCP_STORE", "1")
    t0 = time.perf_counter()
    f = None
    if log_path:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        f = open(log_path, "w")
    # own process group, so a hung run can be killed with all its worker processes
    proc = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT if f else None, env=env,
                            start_new_session=True)
    try:
        rc = proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.wait()
        rc = -9
    finally:
        if f:
            f.close()
    return rc, time.perf_counter() - t0


def launch_indep(n: int, train_args: list[str], run: Path, threads: int, timeout: float | None) -> None:
    """Start n independent world-size-1 training processes at once (no process group)."""
    env = dict(os.environ, OMP_NUM_THREADS=str(threads))
    for k in ("WORLD_SIZE", "RANK", "LOCAL_RANK"):
        env.pop(k, None)
    procs = []
    for i in range(n):
        args = list(train_args)
        args[args.index("--out") + 1] = str(run / f"p{i}")
        (run / f"p{i}").mkdir(parents=True, exist_ok=True)
        log = open(run / f"p{i}" / "launch.log", "w")
        procs.append((subprocess.Popen([sys.executable, "-m", "protft.train"] + args, stdout=log,
                                       stderr=subprocess.STDOUT, env=env, start_new_session=True), log))
    deadline = time.perf_counter() + (timeout or 1e9)
    for p, log in procs:
        try:
            p.wait(timeout=max(1.0, deadline - time.perf_counter()))
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGKILL)
            p.wait()
        log.close()


def hardware() -> dict:
    import torch

    info = {"platform": platform.platform(), "python": platform.python_version(), "torch": torch.__version__,
            "cpu_count": os.cpu_count(), "cuda": torch.cuda.is_available(),
            "mps": torch.backends.mps.is_available()}
    try:
        info["cpu"] = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True,
                                     text=True).stdout.strip()
    except OSError:
        pass
    return info


# ---------------------------------------------------------------- commands

def cmd_data(a):
    from . import data as D

    root = D.download(a.data_dir)
    sizes = {s: len(D.load_split(s, root)) for s in D.SPLITS}
    print(json.dumps({"root": str(root), **sizes}))
    if a.fixture:
        D.write_fixture(root, a.fixture)
        print(f"fixture written to {a.fixture}")


def cmd_train(a, rest):
    if a.threads > 0:
        rest = rest + ["--threads", str(a.threads)]
    if a.nproc <= 1:
        from .train import main as train_main

        train_main(rest)
        return
    rc, wall = launch(a.nproc, rest, threads=max(1, a.threads))
    print(f"torchrun exit={rc} wall={wall:.1f}s")
    sys.exit(rc)


def cmd_baselines(a):
    import numpy as np

    from . import baselines as B
    from . import data as D
    from . import metrics as M

    sp = D.load_all(a.data_root)
    tr = D.subsample(sp["train"], a.n_train, 0)
    test = sp["test"]
    preds = B.run_all(tr, sp["valid"], test)
    y = [r.y for r in test]
    par, top = [r.parent for r in test], [r.topology for r in test]
    isp = [r.is_parent for r in test]
    out = {name: M.summarize(y, p, par, top, n_boot=a.bootstrap, is_parent=isp) for name, p in preds.items()}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=2, default=float))
    pdir = Path(a.out).parent / "baseline_preds"
    pdir.mkdir(exist_ok=True)
    for name, p in preds.items():
        (pdir / f"{name}.json").write_text(json.dumps({"pred": np.asarray(p).tolist()}))
    for name, s in out.items():
        print(f"{name:18s} spearman={s['spearman'][0]:.3f}  within-parent={s['within_parent'][0]:.3f}")


def cmd_scale(a, rest):
    """Interleaved repeats; strong scaling (fixed global batch) and/or weak (fixed per-rank batch)."""
    out = Path(a.out)
    samples = []
    for rep in range(a.repeats):
        for mode in a.modes:
            for n in a.nprocs:
                gb = a.batch if mode in ("strong", "indep") else a.batch * n
                run = out / "runs" / f"{mode}-n{n}-r{rep}"
                args = ["--bench", "--device", "cpu", "--threads", str(a.threads), "--batch-size", str(gb),
                        "--max-steps", str(a.steps), "--warmup", "5", "--out", str(run)] + rest
                wall = None
                if mode == "indep":
                    # control: N independent single-process runs at the same time, no communication.
                    # If these slow down as much as DDP does, the limit is shared hardware, not Gloo.
                    if not a.collect_only:
                        launch_indep(n, args, run, a.threads, a.timeout)
                    parts = [run / f"p{i}" / "result.json" for i in range(n)]
                    if not all(p.exists() for p in parts):
                        print(f"indep n={n} r{rep} FAILED", flush=True)
                        continue
                    rs = [json.loads(p.read_text()) for p in parts]
                    r = {"samples_per_s": sum(x["samples_per_s"] for x in rs),
                         "step_s_median": max(x["step_s_median"] for x in rs),
                         "threads_per_rank": rs[0]["threads_per_rank"]}
                elif a.collect_only:  # rebuild scale.json from existing run dirs
                    if not (run / "result.json").exists():
                        continue
                    r = json.loads((run / "result.json").read_text())
                else:
                    rc, wall = launch(n, args, log_path=run / "launch.log", threads=a.threads, timeout=a.timeout)
                    if rc != 0:
                        print(f"{mode} n={n} r{rep} FAILED rc={rc}; see {run / 'launch.log'}", flush=True)
                        continue
                    r = json.loads((run / "result.json").read_text())
                samples.append({"mode": mode, "nproc": n, "rep": rep, "global_batch": gb,
                                "samples_per_s": r["samples_per_s"], "step_s_median": r["step_s_median"],
                                "allreduce_ms": r.get("allreduce_ms_median"),
                                "threads_per_rank": r["threads_per_rank"], "wall_s": wall})
                print(f"r{rep} {mode:6s} n={n} gb={gb}: {r['samples_per_s']:.1f} samples/s", flush=True)
    import numpy as np

    rows = []
    for mode in a.modes:
        base = None
        for n in a.nprocs:
            v = [s["samples_per_s"] for s in samples if s["mode"] == mode and s["nproc"] == n]
            if not v:
                continue
            med = float(np.median(v))
            ar = [s["allreduce_ms"] for s in samples if s["mode"] == mode and s["nproc"] == n
                  and s.get("allreduce_ms") is not None]
            steps_ = [s["step_s_median"] for s in samples if s["mode"] == mode and s["nproc"] == n]
            base = med if n == a.nprocs[0] and base is None else base
            n0 = a.nprocs[0]
            rows.append({"mode": mode, "nproc": n, "samples_per_s_median": med, "samples_per_s_all": v,
                         "step_ms_median": float(np.median(steps_)) * 1000,
                         "allreduce_ms_median": float(np.median(ar)) if ar else None,
                         "speedup": med / base if base else None,
                         "efficiency": (med / base) / (n / n0) if base else None})
    res = {"hardware": hardware(), "threads_per_rank": a.threads, "steps": a.steps, "repeats": a.repeats,
           "batch": a.batch, "extra_args": rest, "rows": rows, "samples": samples}
    out.mkdir(parents=True, exist_ok=True)
    (out / "scale.json").write_text(json.dumps(res, indent=2))
    for r in rows:
        print(f"{r['mode']:6s} n={r['nproc']}: {r['samples_per_s_median']:.1f}/s  speedup={r['speedup']:.2f}  "
              f"eff={r['efficiency']:.2f}")


def cmd_ablate(a, rest):
    out = Path(a.out)
    for seed in a.seeds:
        for n in a.sizes:
            for obj in a.objectives:
                cell = out / f"{obj}-n{n}-s{seed}"
                if (cell / "result.json").exists() and not a.force:
                    print(f"skip {cell} (exists)")
                    continue
                args = ["--objective", obj, "--n-train", str(n), "--seed", str(seed), "--out", str(cell)] + rest
                t0 = time.perf_counter()
                from .train import config_from_args, train

                r = train(config_from_args(args))
                print(f"{obj:8s} n={n:6d} s{seed}: valid={r['best_valid_spearman']:.3f} "
                      f"test={r['test']['spearman'][0]:.3f} within={r['test']['within_parent'][0]:.3f} "
                      f"({time.perf_counter() - t0:.0f}s)", flush=True)


def cmd_rescore(a):
    """Recompute result.json['test'] for every run dir from its saved predictions + the test split
    (adds metrics introduced after a run finished; same bootstrap seed, so old numbers reproduce)."""
    import gzip

    from . import data as D
    from . import metrics as M

    test = D.load_split("test", a.data_root)
    for f in sorted(Path(a.results).glob("**/preds_test.json.gz")):
        preds = json.loads(gzip.decompress(f.read_bytes()))
        if len(preds["y"]) != len(test) or any(abs(u - r.y) > 1e-3 for u, r in zip(preds["y"], test)):
            print(f"skip {f}: rows do not match the test split")
            continue
        preds["is_parent"] = [r.is_parent for r in test]
        f.write_bytes(gzip.compress(json.dumps(preds).encode(), mtime=0))
        rf = f.parent / "result.json"
        r = json.loads(rf.read_text())
        r["test"] = M.summarize(preds["y"], preds["pred"], preds["parent"], preds["topology"],
                                n_boot=r["config"].get("bootstrap", 1000), seed=r["config"].get("seed", 0),
                                is_parent=preds["is_parent"])
        rf.write_text(json.dumps(r, indent=2, default=float))
        print(f"rescored {rf}: beneficial_acc={r['test']['beneficial_acc'][0]:.3f}")


def cmd_report(a):
    from .report import write_report

    print(write_report(Path(a.results)))


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    p = argparse.ArgumentParser("protft")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("data")
    s.add_argument("--data-dir", default="data")
    s.add_argument("--fixture", default=None)
    s = sub.add_parser("train")
    s.add_argument("--nproc", type=int, default=1)
    s.add_argument("--threads", type=int, default=0, help="torch threads per rank (0 = torch default)")
    s = sub.add_parser("baselines")
    s.add_argument("--data-root", default="data/stability")
    s.add_argument("--n-train", type=int, default=None)
    s.add_argument("--bootstrap", type=int, default=1000)
    s.add_argument("--out", default="results/baselines.json")
    s = sub.add_parser("scale")
    s.add_argument("--nprocs", type=lambda v: [int(x) for x in v.split(",")], default=[1, 2, 4])
    s.add_argument("--modes", type=lambda v: v.split(","), default=["strong", "weak"])
    s.add_argument("--threads", type=int, default=2)
    s.add_argument("--batch", type=int, default=32)
    s.add_argument("--steps", type=int, default=40)
    s.add_argument("--repeats", type=int, default=3)
    s.add_argument("--out", default="results/scale")
    s.add_argument("--collect-only", action="store_true", help="re-aggregate existing runs, launch nothing")
    s.add_argument("--timeout", type=float, default=300, help="kill a run (all ranks) after this many seconds")
    s = sub.add_parser("ablate")
    s.add_argument("--sizes", type=lambda v: [int(x) for x in v.split(",")], default=[2000, 8000, 32000])
    s.add_argument("--objectives", type=lambda v: v.split(","), default=["probe", "mse", "rank", "mse_mlm"])
    s.add_argument("--seeds", type=lambda v: [int(x) for x in v.split(",")], default=[0])
    s.add_argument("--out", default="results/ablation")
    s.add_argument("--force", action="store_true")
    s = sub.add_parser("report")
    s.add_argument("--results", default="results")
    s = sub.add_parser("rescore")
    s.add_argument("--results", default="results")
    s.add_argument("--data-root", default="data/stability")
    a, rest = p.parse_known_args(argv)
    if a.cmd == "train":
        return cmd_train(a, rest)
    if a.cmd == "scale":
        return cmd_scale(a, rest)
    if a.cmd == "ablate":
        return cmd_ablate(a, rest)
    if rest:
        p.error(f"unrecognized arguments: {rest}")
    {"data": cmd_data, "baselines": cmd_baselines, "report": cmd_report, "rescore": cmd_rescore}[a.cmd](a)


if __name__ == "__main__":
    main()
