"""TAPE stability data (Rocklin et al. 2017, as packaged by TAPE, Rao et al. 2019).

Each row: amino-acid sequence (43-50 aa), a stability score (higher = more stable), a topology
(EEHEE / EHEE / HEEH / HHH for de novo designs, or a natural-protein name) and a parent design.

The TAPE test set is out of distribution by construction: 17 parent proteins (14 de novo designs from
rounds 2-3 + 3 natural domains: hYAP65, Pin1, villin) each surrounded by 631-829 single-point mutants. That
makes a "predict the parent's score" shortcut look good on global Spearman while saying nothing about
mutations, so eval.py always reports the within-parent Spearman too.
"""
from __future__ import annotations

import json
import random
import tarfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path

TAPE_URL = "http://s3.amazonaws.com/songlabdata/proteindata/data_raw_pytorch/stability.tar.gz"
DESIGNED = ("EEHEE", "EHEE", "HEEH", "HHH")
SPLITS = ("train", "valid", "test")


@dataclass(frozen=True)
class Example:
    seq: str
    y: float
    topology: str
    parent: str
    id: str = ""

    @property
    def designed(self) -> bool:
        return self.topology in DESIGNED

    @property
    def is_parent(self) -> bool:
        """The unmutated parent itself (designs: '<name>.pdb'; natural proteins: id == topology)."""
        return self.id.endswith(".pdb") or (bool(self.id) and self.id == self.topology)


def download(data_dir: str | Path = "data") -> Path:
    """Fetch and unpack the TAPE raw-JSON stability split (1.8 MB) if absent. Returns the folder."""
    data_dir = Path(data_dir)
    out = data_dir / "stability"
    if all((out / f"stability_{s}.json").exists() for s in SPLITS):
        return out
    data_dir.mkdir(parents=True, exist_ok=True)
    tgz = data_dir / "stability.tar.gz"
    if not tgz.exists():
        urllib.request.urlretrieve(TAPE_URL, tgz)
    with tarfile.open(tgz) as tf:
        members = [m for m in tf.getmembers() if m.name.startswith("stability/") and m.isfile()]
        tf.extractall(data_dir, members=members, filter="data")
    return out


def _parse(row: dict) -> Example:
    y = row["stability_score"]
    if isinstance(y, str):  # TAPE stores "[0.17]"
        y = json.loads(y)
    if isinstance(y, list):
        y = y[0]
    top = row["topology"]
    # Designed mutants carry their parent design; natural-protein mutants (hYAP65, Pin1, villin) carry
    # their own id, so the neighbourhood for those is the protein itself.
    parent = str(row.get("parent") or row.get("id")) if top in DESIGNED else top
    return Example(row["primary"], float(y), top, parent, str(row.get("id", "")))


def load_split(split: str, root: str | Path) -> list[Example]:
    path = Path(root) / f"stability_{split}.json"
    return [_parse(r) for r in json.loads(path.read_text())]


def load_all(root: str | Path) -> dict[str, list[Example]]:
    return {s: load_split(s, root) for s in SPLITS}


def subsample(rows: list[Example], n: int | None, seed: int = 0,
              exclude_topology: str | None = None) -> list[Example]:
    """Deterministic subset. Nested across n for a fixed seed (the 2k set is inside the 8k set),
    so data-size ablations differ only by the extra rows."""
    pool = [r for r in rows if exclude_topology is None or r.topology != exclude_topology]
    order = list(range(len(pool)))
    random.Random(seed).shuffle(order)
    if n is not None:
        order = order[:n]
    return [pool[i] for i in order]


def write_fixture(src_root: str | Path, dst: str | Path, n_train: int = 400, n_valid: int = 80,
                  n_test_per_parent: int = 12, seed: int = 0) -> None:
    """Tiny committed sample of the real data for tests and the CI demo (no network needed)."""
    dst = Path(dst)
    dst.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    for split in SPLITS:
        rows = json.loads((Path(src_root) / f"stability_{split}.json").read_text())
        if split == "test":
            by_parent: dict[str, list] = {}
            for r in rows:
                key = r["parent"] if r["topology"] in DESIGNED else r["topology"]
                by_parent.setdefault(key, []).append(r)
            keep = []
            for p in sorted(by_parent):
                group = by_parent[p]
                par = [r for r in group if r["id"].endswith(".pdb") or r["id"] == r["topology"]]
                rest = [r for r in group if r not in par]
                keep += par[:1] + rng.sample(rest, min(n_test_per_parent - 1, len(rest)))
        else:
            keep = rng.sample(rows, n_train if split == "train" else n_valid)
        slim = [{k: r[k] for k in ("id", "primary", "stability_score", "topology", "parent")} for r in keep]
        (dst / f"stability_{split}.json").write_text(json.dumps(slim))
