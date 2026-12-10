"""Metrics with uncertainty.

- spearman / pearson / rmse on the whole test set
- within-parent Spearman: Spearman computed inside each parent's mutant neighbourhood, averaged over
  parents. This is the "capability" number: it can only be high if the model ranks mutations.
- bootstrap CIs: example-level (resample test rows) and cluster-level (resample whole parents, which
  is the honest one when the test set is 17 neighbourhoods of correlated mutants).
- paired bootstrap for the difference between two models on the same test rows.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Callable, Sequence

import numpy as np
from scipy.stats import rankdata


def spearman(y: Sequence[float], p: Sequence[float]) -> float:
    y, p = np.asarray(y, float), np.asarray(p, float)
    if len(y) < 3 or np.ptp(y) == 0 or np.ptp(p) == 0:
        return float("nan")
    return float(np.corrcoef(rankdata(y), rankdata(p))[0, 1])


def pearson(y: Sequence[float], p: Sequence[float]) -> float:
    y, p = np.asarray(y, float), np.asarray(p, float)
    if len(y) < 3 or np.ptp(y) == 0 or np.ptp(p) == 0:
        return float("nan")
    return float(np.corrcoef(y, p)[0, 1])


def rmse(y, p) -> float:
    y, p = np.asarray(y, float), np.asarray(p, float)
    return float(np.sqrt(np.mean((y - p) ** 2)))


def within_group_spearman(y, p, groups, min_size: int = 5) -> float:
    idx = defaultdict(list)
    for i, g in enumerate(groups):
        idx[g].append(i)
    y, p = np.asarray(y, float), np.asarray(p, float)
    vals = []
    for ix in idx.values():
        if len(ix) < min_size or np.ptp(y[ix]) == 0:
            continue
        # a predictor that is constant inside a neighbourhood ranks nothing: count it as 0, not NaN
        vals.append(0.0 if np.ptp(p[ix]) == 0 else spearman(y[ix], p[ix]))
    return float(np.mean(vals)) if vals else float("nan")


def per_group(y, p, groups, fn: Callable = spearman) -> dict[str, float]:
    idx = defaultdict(list)
    for i, g in enumerate(groups):
        idx[g].append(i)
    y, p = np.asarray(y, float), np.asarray(p, float)
    return {g: fn(y[ix], p[ix]) for g, ix in sorted(idx.items())}


def bootstrap_ci(y, p, groups=None, metric: str = "spearman", n_boot: int = 1000, seed: int = 0,
                 cluster: bool = False, alpha: float = 0.05) -> tuple[float, float, float]:
    """(point, lo, hi). metric in {spearman, within}. cluster=True resamples whole groups."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    groups = np.asarray(groups if groups is not None else np.zeros(len(y)))
    f = _metric_fn(metric)
    point = f(y, p, groups)
    rng = np.random.default_rng(seed)
    stats = []
    if cluster:
        uniq = np.unique(groups)
        members = {g: np.flatnonzero(groups == g) for g in uniq}
        for _ in range(n_boot):
            pick = rng.choice(uniq, size=len(uniq), replace=True)
            ix = np.concatenate([members[g] for g in pick])
            # relabel so duplicated clusters count as separate groups for the within metric
            g2 = np.concatenate([np.full(len(members[g]), k) for k, g in enumerate(pick)])
            stats.append(f(y[ix], p[ix], g2))
    else:
        n = len(y)
        for _ in range(n_boot):
            ix = rng.integers(0, n, n)
            stats.append(f(y[ix], p[ix], groups[ix]))
    stats = np.asarray([s for s in stats if not np.isnan(s)])
    if len(stats) == 0:
        return float(point), float("nan"), float("nan")
    lo, hi = np.quantile(stats, [alpha / 2, 1 - alpha / 2])
    return float(point), float(lo), float(hi)


def paired_bootstrap_diff(y, p_a, p_b, groups=None, metric: str = "spearman", n_boot: int = 1000,
                          seed: int = 0, cluster: bool = False) -> dict:
    """metric(b) - metric(a) with a CI and the share of resamples where b <= a (one-sided p)."""
    y, p_a, p_b = (np.asarray(v, float) for v in (y, p_a, p_b))
    groups = np.asarray(groups if groups is not None else np.zeros(len(y)))
    f = _metric_fn(metric)
    rng = np.random.default_rng(seed)
    diffs = []
    uniq = np.unique(groups)
    members = {g: np.flatnonzero(groups == g) for g in uniq}
    for _ in range(n_boot):
        if cluster:
            pick = rng.choice(uniq, size=len(uniq), replace=True)
            ix = np.concatenate([members[g] for g in pick])
            g2 = np.concatenate([np.full(len(members[g]), k) for k, g in enumerate(pick)])
        else:
            ix = rng.integers(0, len(y), len(y))
            g2 = groups[ix]
        diffs.append(f(y[ix], p_b[ix], g2) - f(y[ix], p_a[ix], g2))
    diffs = np.asarray(diffs)
    lo, hi = np.quantile(diffs, [0.025, 0.975])
    return {"diff": float(f(y, p_b, groups) - f(y, p_a, groups)), "lo": float(lo), "hi": float(hi),
            "p_b_not_better": float(np.mean(diffs <= 0))}


def _metric_fn(metric: str):
    if metric == "spearman":
        return lambda y, p, g: spearman(y, p)
    if metric == "within":
        return lambda y, p, g: within_group_spearman(y, p, g)
    raise ValueError(metric)


def beneficial_accuracy(y, p, groups, is_parent, balanced: bool = False) -> float:
    """TAPE's stability accuracy: a mutant is 'beneficial' if it is more stable than its parent; the model
    is right when (pred_mut > pred_parent) == (y_mut > y_parent). Pooled over all mutants.
    Most mutants are destabilising, so 'never beneficial' already scores ~0.75 here; balanced=True
    averages the hit rate on beneficial and on non-beneficial mutants (that shortcut scores 0.5)."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    groups, is_parent = np.asarray(groups), np.asarray(is_parent, bool)
    truth, guess = [], []
    for g in np.unique(groups):
        ix = np.flatnonzero(groups == g)
        par = ix[is_parent[ix]]
        if len(par) == 0:
            continue
        mut = ix[~is_parent[ix]]
        truth.append(y[mut] > y[par[0]])
        guess.append(p[mut] > p[par[0]])
    if not truth:
        return float("nan")
    t, q = np.concatenate(truth), np.concatenate(guess)
    if not balanced:
        return float(np.mean(t == q))
    rates = [np.mean(q[t == c] == c) for c in (True, False) if np.any(t == c)]
    return float(np.mean(rates))


def beneficial_accuracy_ci(y, p, groups, is_parent, n_boot: int = 1000, seed: int = 0, balanced: bool = False):
    """(point, lo, hi) with whole parents resampled."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    groups, is_parent = np.asarray(groups), np.asarray(is_parent, bool)
    point = beneficial_accuracy(y, p, groups, is_parent, balanced)
    uniq = np.unique(groups)
    members = {g: np.flatnonzero(groups == g) for g in uniq}
    rng = np.random.default_rng(seed)
    stats = []
    for _ in range(n_boot):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        ix = np.concatenate([members[g] for g in pick])
        g2 = np.concatenate([np.full(len(members[g]), k) for k, g in enumerate(pick)])
        stats.append(beneficial_accuracy(y[ix], p[ix], g2, is_parent[ix], balanced))
    stats = np.asarray([s for s in stats if not np.isnan(s)])
    if len(stats) == 0:
        return float(point), float("nan"), float("nan")
    lo, hi = np.quantile(stats, [0.025, 0.975])
    return float(point), float(lo), float(hi)


def summarize(y, p, parents, topologies, n_boot: int = 1000, seed: int = 0, is_parent=None) -> dict:
    """Everything the report needs for one model's test predictions."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    designed = np.asarray([t in ("EEHEE", "EHEE", "HEEH", "HHH") for t in topologies])
    out = {
        "n": int(len(y)),
        "spearman": bootstrap_ci(y, p, parents, "spearman", n_boot, seed),
        "spearman_cluster": bootstrap_ci(y, p, parents, "spearman", n_boot, seed, cluster=True),
        "within_parent": bootstrap_ci(y, p, parents, "within", n_boot, seed, cluster=True),
        "pearson": pearson(y, p),
        "rmse": rmse(y, p),
        "spearman_designed": spearman(y[designed], p[designed]) if designed.any() else float("nan"),
        "spearman_natural": spearman(y[~designed], p[~designed]) if (~designed).any() else float("nan"),
        "per_parent": per_group(y, p, parents),
    }
    if is_parent is not None and any(is_parent):
        out["beneficial_acc"] = beneficial_accuracy_ci(y, p, parents, is_parent, n_boot, seed)
        out["beneficial_bacc"] = beneficial_accuracy_ci(y, p, parents, is_parent, n_boot, seed, balanced=True)
    return out
