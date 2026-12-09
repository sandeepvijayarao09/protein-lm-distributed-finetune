"""Non-neural baselines and shortcut probes.

- topology_mean: predicts the training mean of the sequence's topology. Pure "which family is this".
- parent_oracle: predicts the TRUE mean score of each test parent's neighbourhood. It cheats on
  purpose: it is the best any family-level shortcut can do. High global Spearman, zero within-parent.
- composition_ridge: ridge on amino-acid composition (20 features + length).
- onehot_ridge: ridge on position-wise one-hot (50 x 20), the TAPE paper's simplest supervised baseline style.
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np

from .data import Example

AA = "ACDEFGHIKLMNPQRSTVWY"
AIX = {a: i for i, a in enumerate(AA)}
MAXLEN = 50


def composition(rows: list[Example]) -> np.ndarray:
    X = np.zeros((len(rows), len(AA) + 1))
    for i, r in enumerate(rows):
        for c in r.seq:
            if c in AIX:
                X[i, AIX[c]] += 1
        X[i, :-1] /= max(1, len(r.seq))
        X[i, -1] = len(r.seq) / MAXLEN
    return X


def onehot(rows: list[Example]) -> np.ndarray:
    X = np.zeros((len(rows), MAXLEN * len(AA)), dtype=np.float32)
    for i, r in enumerate(rows):
        for j, c in enumerate(r.seq[:MAXLEN]):
            if c in AIX:
                X[i, j * len(AA) + AIX[c]] = 1.0
    return X


def ridge_fit(X: np.ndarray, y: np.ndarray, alpha: float = 1.0):
    mu_x, mu_y = X.mean(0), y.mean()
    Xc = X - mu_x
    w = np.linalg.solve(Xc.T @ Xc + alpha * np.eye(X.shape[1]), Xc.T @ (y - mu_y))
    return lambda Z: (Z - mu_x) @ w + mu_y


def run_all(train: list[Example], valid: list[Example], test: list[Example]) -> dict[str, np.ndarray]:
    from .metrics import spearman

    ytr = np.array([r.y for r in train])
    out: dict[str, np.ndarray] = {}

    by_top = defaultdict(list)
    for r in train:
        by_top[r.topology].append(r.y)
    tmean = {t: float(np.mean(v)) for t, v in by_top.items()}
    out["topology_mean"] = np.array([tmean.get(r.topology, float(ytr.mean())) for r in test])

    by_par = defaultdict(list)
    for r in test:
        by_par[r.parent].append(r.y)
    pmean = {p: float(np.mean(v)) for p, v in by_par.items()}
    out["parent_oracle"] = np.array([pmean[r.parent] for r in test])

    for name, feat in (("composition_ridge", composition), ("onehot_ridge", onehot)):
        Xtr, Xva, Xte = feat(train), feat(valid), feat(test)
        best, best_f = -2.0, None
        for alpha in (0.1, 1.0, 10.0, 100.0):  # pick alpha on valid
            f = ridge_fit(Xtr, ytr, alpha)
            rho = spearman([r.y for r in valid], f(Xva))
            if rho > best:
                best, best_f = rho, f
        out[name] = best_f(Xte)
    return out
