"""Build results/tables.md from whatever result files exist (scale, baselines, ablation, ood)."""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from . import metrics as M


def _ci(t) -> str:
    p, lo, hi = t
    return f"{p:.3f} [{lo:.3f}, {hi:.3f}]"


def _load_preds(path: Path):
    """preds_test.json(.gz): {y, pred, parent, topology}."""
    gz = path.with_name(path.name + ".gz") if path.suffix == ".json" else path
    if gz.exists():
        import gzip

        return json.loads(gzip.decompress(gz.read_bytes()))
    return json.loads(path.read_text())


def scale_section(res: Path) -> list[str]:
    files = sorted(res.glob("scale*/scale.json"))
    if not files:
        return []
    L = ["## DDP scaling (CPU ranks over Gloo)", ""]
    for f in files:
        s = json.loads(f.read_text())
        hw = s["hardware"]
        extra = " ".join(s.get("extra_args", []))
        accum = 1
        if "--accum" in s.get("extra_args", []):
            accum = int(s["extra_args"][s["extra_args"].index("--accum") + 1])
        L += [f"### `{f.parent.name}` (gradient accumulation = {accum})", "",
              f"Hardware: {hw.get('cpu', '?')}, {hw['cpu_count']} cores, torch {hw['torch']}. "
              f"{s['threads_per_rank']} threads per rank, {s['steps']} optimizer steps per run (first 10% "
              f"dropped), median of {s['repeats']} interleaved repeats. Extra args: `{extra or '-'}`. "
              "Every 'GPU' here is a CPU worker process.", "",
              "| mode | ranks | global batch | samples/s (median) | step ms | 1 grad all-reduce ms | speedup | "
              "scaling efficiency |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
        for r in s["rows"]:
            gb = s["batch"] if r["mode"] in ("strong", "indep") else s["batch"] * r["nproc"]
            ar = r.get("allreduce_ms_median")
            sm = r.get("step_ms_median")
            sm_s = f"{sm:.0f}" if sm is not None else "-"
            ar_s = f"{ar:.1f}" if ar is not None else "-"
            L.append(f"| {r['mode']} | {r['nproc']} | {gb} | {r['samples_per_s_median']:.1f} | {sm_s} | {ar_s} | "
                     f"{r['speedup']:.2f}x | {r['efficiency'] * 100:.0f}% |")
        L.append("")
    return L


def baseline_section(res: Path) -> list[str]:
    f = res / "baselines.json"
    if not f.exists():
        return []
    b = json.loads(f.read_text())
    L = ["## Baselines and shortcut probes (full TAPE test set)", "",
         "| predictor | Spearman (95% CI, example bootstrap) | Spearman (parent-cluster CI) | "
         "within-parent Spearman (cluster CI) | beneficial-mutation accuracy (cluster CI) | balanced accuracy |",
         "|---|---|---|---|---|---|"]
    for name, s in b.items():
        acc = _ci(s["beneficial_acc"]) if "beneficial_acc" in s else "-"
        bacc = _ci(s["beneficial_bacc"]) if "beneficial_bacc" in s else "-"
        L.append(f"| {name} | {_ci(s['spearman'])} | {_ci(s['spearman_cluster'])} | {_ci(s['within_parent'])} "
                 f"| {acc} | {bacc} |")
    return L + [""]


def ablation_section(res: Path) -> list[str]:
    d = res / "ablation"
    if not d.exists():
        return []
    cells = {}
    for f in sorted(d.glob("*/result.json")):
        r = json.loads(f.read_text())
        c = r["config"]
        cells[(c["objective"], r["n_train"], c["seed"])] = (r, f.parent)
    if not cells:
        return []
    objs = sorted({k[0] for k in cells}, key=["probe", "mse", "rank", "mse_mlm"].index)
    sizes = sorted({k[1] for k in cells})
    L = ["## Ablation: training-set size x objective (TAPE test set, 12,851 mutants of 17 parents)", "",
         "Metric: Spearman (95% example-bootstrap CI). Within-parent = mean Spearman inside each parent's "
         "single-mutant neighbourhood (95% parent-cluster bootstrap CI). Beneficial-mutation accuracy = "
         "TAPE's stability accuracy: is the mutant predicted more stable than its parent, and is it? "
         "Most mutants are destabilising, so always answering 'no' already scores about 0.75; the balanced "
         "accuracy (mean of the hit rates on beneficial and non-beneficial mutants) puts that shortcut at "
         "0.50 (both parent-cluster CIs).", "",
         "| objective | n_train | seed | valid Spearman | test Spearman | test within-parent | "
         "beneficial-mutation accuracy | balanced accuracy | natural (3 parents) |",
         "|---|---:|---:|---:|---|---|---|---|---:|"]
    for o in objs:
        for n in sizes:
            for key in sorted(k for k in cells if k[0] == o and k[1] == n):
                r, _ = cells[key]
                t = r["test"]
                acc = _ci(t["beneficial_acc"]) if "beneficial_acc" in t else "-"
                bacc = _ci(t["beneficial_bacc"]) if "beneficial_bacc" in t else "-"
                L.append(f"| {o} | {n} | {key[2]} | {r['best_valid_spearman']:.3f} | "
                         f"{_ci(t['spearman'])} | {_ci(t['within_parent'])} | {acc} | {bacc} | "
                         f"{t['spearman_natural']:.3f} |")
    # seed spread where several seeds exist
    multi = defaultdict(list)
    for (o, n, s), (r, _) in cells.items():
        multi[(o, n)].append(r["test"])
    seeded = {k: v for k, v in multi.items() if len(v) > 1}
    if seeded:
        L += ["", "### Seed spread (cells with several seeds; mean ± sd over seeds)", "",
              "| objective | n_train | seeds | test Spearman | within-parent | beneficial-mutation accuracy | "
              "balanced accuracy |",
              "|---|---:|---:|---|---|---|---|"]
        for (o, n), ts in sorted(seeded.items()):
            def ms(key):
                v = np.array([t[key][0] for t in ts if key in t])
                return f"{v.mean():.3f} ± {v.std(ddof=1):.3f}" if len(v) > 1 else "-"
            L.append(f"| {o} | {n} | {len(ts)} | {ms('spearman')} | {ms('within_parent')} | {ms('beneficial_acc')} "
                     f"| {ms('beneficial_bacc')} |")
    # paired comparisons on identical test rows
    L += ["", "### Paired differences (seed 0, same test rows, 1000 bootstrap resamples)", "",
          "| comparison | metric | diff | 95% CI | share of resamples with no gain |", "|---|---|---:|---|---:|"]
    pairs = []
    if sizes:
        top = sizes[-1]
        for o in objs:
            if o != "mse" and ("mse", top, 0) in cells and (o, top, 0) in cells:
                pairs.append((("mse", top, 0), (o, top, 0)))
        for o in objs:
            if (o, sizes[0], 0) in cells and (o, top, 0) in cells and sizes[0] != top:
                pairs.append(((o, sizes[0], 0), (o, top, 0)))
    for a, b in pairs:
        pa = _load_preds(cells[a][1] / "preds_test.json")
        pb = _load_preds(cells[b][1] / "preds_test.json")
        for metric, cluster in (("spearman", False), ("within", True)):
            r = M.paired_bootstrap_diff(pa["y"], pa["pred"], pb["pred"], pa["parent"], metric, 1000, 0, cluster)
            L.append(f"| {b[0]} n={b[1]} vs {a[0]} n={a[1]} | {metric} | {r['diff']:+.3f} | "
                     f"[{r['lo']:+.3f}, {r['hi']:+.3f}] | {r['p_b_not_better']:.3f} |")
    return L + [""]


def per_parent_section(res: Path) -> list[str]:
    """Per-parent Spearman for the best ablation cell vs the one-hot baseline: where it generalises."""
    d = res / "ablation"
    best = None
    for f in d.glob("*/result.json") if d.exists() else []:
        r = json.loads(f.read_text())
        if best is None or r["best_valid_spearman"] > best[0]["best_valid_spearman"]:
            best = (r, f.parent)
    if best is None:
        return []
    r, path = best
    base = res / "baselines.json"
    bpp = json.loads(base.read_text())["onehot_ridge"]["per_parent"] if base.exists() else {}
    preds = _load_preds(path / "preds_test.json")
    top = {}
    for p, t in zip(preds["parent"], preds["topology"]):
        top[p] = t
    c = r["config"]
    L = [f"## Per-parent within-neighbourhood Spearman (best-valid cell: {c['objective']}, n={r['n_train']})", "",
         "| parent | topology | designed? | model | one-hot ridge |", "|---|---|---|---:|---:|"]
    for p, v in sorted(r["test"]["per_parent"].items(), key=lambda kv: -np.nan_to_num(kv[1], nan=-9)):
        t = top.get(p, "?")
        des = "designed" if t in ("EEHEE", "EHEE", "HEEH", "HHH") else "natural"
        L.append(f"| {p} | {t} | {des} | {v:.3f} | {bpp.get(p, float('nan')):.3f} |")
    return L + [""]


def ood_section(res: Path) -> list[str]:
    d = res / "ood"
    if not d.exists():
        return []
    rows = defaultdict(dict)
    for f in sorted(d.glob("*/result.json")):
        r = json.loads(f.read_text())
        held = r["config"]["exclude_topology"] or "none"
        preds = _load_preds(f.parent / "preds_test.json")
        by = defaultdict(list)
        for i, t in enumerate(preds["topology"]):
            by[t].append(i)
        y, p, par = (np.asarray(preds[k]) for k in ("y", "pred", "parent"))
        for t, ix in by.items():
            ix = np.asarray(ix)
            rows[held][t] = (M.spearman(y[ix], p[ix]), M.within_group_spearman(y[ix], p[ix], par[ix]))
    if not rows:
        return []
    tops = sorted({t for v in rows.values() for t in v})
    L = ["## Leave-one-topology-out (unfamiliar fold families)", "",
         "Each row trains without one designed topology, then scores every test topology. "
         "Cells: Spearman / within-parent Spearman.", "",
         "| held out | " + " | ".join(tops) + " |", "|---|" + "---|" * len(tops)]
    for held in sorted(rows):
        L.append(f"| {held} | " + " | ".join(
            f"{rows[held][t][0]:.2f} / {rows[held][t][1]:.2f}" + (" **(held)**" if t == held else "")
            if t in rows[held] else "-" for t in tops) + " |")
    return L + [""]


def write_report(res: Path) -> str:
    L = ["# Results tables (generated by `protft report`)", ""]
    for sec in (scale_section, baseline_section, ablation_section, per_parent_section, ood_section):
        L += sec(res)
    text = "\n".join(L)
    (res / "tables.md").write_text(text)
    return text
