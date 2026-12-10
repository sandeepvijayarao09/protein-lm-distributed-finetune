from pathlib import Path

import numpy as np

from protft import baselines as B
from protft import data as D

FIX = Path(__file__).parent / "fixtures" / "stability"


def test_fixture_loads():
    sp = D.load_all(FIX)
    assert len(sp["train"]) == 400 and len(sp["valid"]) == 80
    parents = {r.parent for r in sp["test"]}
    assert len(parents) == 17
    assert sum(r.is_parent for r in sp["test"]) == 17  # every neighbourhood keeps its parent row
    assert {"hYAP65", "Pin1", "villin"} <= {r.topology for r in sp["test"]}
    assert all(43 <= len(r.seq) <= 50 for r in sp["train"])


def test_subsample_nested_and_exclusion():
    rows = D.load_split("train", FIX)
    a, b = D.subsample(rows, 50, seed=3), D.subsample(rows, 200, seed=3)
    assert a == b[:50]
    ex = D.subsample(rows, None, seed=0, exclude_topology="HHH")
    assert ex and all(r.topology != "HHH" for r in ex)


def test_baselines_run_and_oracle_is_a_pure_shortcut():
    from protft import metrics as M

    sp = D.load_all(FIX)
    preds = B.run_all(sp["train"], sp["valid"], sp["test"])
    y = [r.y for r in sp["test"]]
    par = [r.parent for r in sp["test"]]
    assert set(preds) == {"topology_mean", "parent_oracle", "composition_ridge", "onehot_ridge"}
    assert all(len(p) == len(y) and np.isfinite(p).all() for p in preds.values())
    assert M.spearman(y, preds["parent_oracle"]) > 0.5
    assert M.within_group_spearman(y, preds["parent_oracle"], par) == 0.0
