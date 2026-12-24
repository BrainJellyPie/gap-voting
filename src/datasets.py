"""Datasets, random lists and the precision of a ranking."""

import os
import sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import differences as diff

DATA = os.path.join(os.path.dirname(HERE), "data")
KS = (50, 100, 200, 500, 1000, 2000, 5000)


def load(name):
    q = np.load(f"{DATA}/{name}.npz")
    return {k: q[k] for k in q.files}


def small_formula(X):
    """Two or three elements and at most 16 atoms."""
    ne = (X > 0).sum(1)
    na = X.sum(1)
    return (ne >= 2) & (ne <= 3) & (na <= 16)


class Dataset:
    """Reference collection X, and the sampling pool from which the lists are drawn."""

    def __init__(s, name):
        q = load(name)
        s.name = name
        s.X = q["X"]
        s.parts = [str(p) for p in q["parts"]]
        s.q = q
        s.r = diff.hash_constants(s.X.shape[1], 99)
        s.h = diff.hash_entries(s.X, s.r)
        s.formula = name in ("icsd", "mp", "dated", "compounds")
        s.pool = small_formula(s.X) if s.formula else np.ones(len(s.X), bool)

    def is_valid(s, Z):
        """At least two elements and no common divisor of the counts, for formulas."""
        return (
            ((Z > 0).sum(1) >= 2) & (np.gcd.reduce(Z.astype(int), axis=1) == 1)
            if s.formula
            else np.ones(len(Z), bool)
        )

    def draw(s, seed, n):
        """Random list with n entries of the sampling pool."""
        i = np.nonzero(s.pool)[0]
        q = np.random.default_rng(seed).permutation(len(i))[:n]
        S = s.X[i[q]]
        return S, np.setdiff1d(s.h, diff.hash_entries(S, s.r))

    def is_correct(s, Z, truth):
        return np.isin(diff.hash_entries(Z, s.r), truth)


def precision_at(s, y, ks=KS):
    """Precision among the top k candidates."""
    o = np.argsort(-np.asarray(s, float), kind="stable")
    return {k: float(y[o[:k]].mean()) for k in ks}
