import numpy as np
import pytest

from protft import metrics as M


def test_spearman_basic():
    assert M.spearman([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    assert M.spearman([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1.0)
    assert np.isnan(M.spearman([1, 2, 3], [5, 5, 5]))


def test_within_group_constant_counts_as_zero():
    y = [1, 2, 3, 4, 5, 10, 11, 12, 13, 14]
    g = ["a"] * 5 + ["b"] * 5
    parent_mean = [3] * 5 + [12] * 5  # the family shortcut
    assert M.spearman(y, parent_mean) > 0.8
    assert M.within_group_spearman(y, parent_mean, g) == 0.0
    assert M.within_group_spearman(y, y, g) == pytest.approx(1.0)


def test_bootstrap_ci_brackets_point():
    rng = np.random.default_rng(0)
    y = rng.normal(size=300)
    p = y + rng.normal(scale=1.0, size=300)
    g = np.repeat(np.arange(10), 30)
    for cluster in (False, True):
        pt, lo, hi = M.bootstrap_ci(y, p, g, "spearman", n_boot=200, cluster=cluster)
        assert lo < pt < hi
    pt, lo, hi = M.bootstrap_ci(y, p, g, "within", n_boot=200, cluster=True)
    assert lo < pt < hi


def test_paired_diff_detects_better_model():
    rng = np.random.default_rng(1)
    y = rng.normal(size=400)
    good = y + rng.normal(scale=0.3, size=400)
    bad = y + rng.normal(scale=2.0, size=400)
    r = M.paired_bootstrap_diff(y, bad, good, n_boot=300)
    assert r["diff"] > 0 and r["lo"] > 0 and r["p_b_not_better"] < 0.01


def test_summarize_keys():
    y = list(range(20))
    s = M.summarize(y, y, ["a"] * 10 + ["b"] * 10, ["HHH"] * 10 + ["villin"] * 10, n_boot=50)
    assert s["spearman"][0] == pytest.approx(1.0)
    assert set(s["per_parent"]) == {"a", "b"}
    assert s["spearman_natural"] == pytest.approx(1.0)
