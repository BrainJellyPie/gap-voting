"""Direct implementation of the definition of gap voting for small lists, compared with gap_voting.py."""

import sys
import os
import math
import collections
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def direct(X, kappa=50.0, gamma=0.5, penalty=None, rho=0.1, candidates=None, allowed=None):
    """Total votes from the definition, without hashing."""
    n0 = len(X)
    mean = lambda v: sum(v) / len(v)

    def representation(T):
        S = set(T)
        pairs = collections.defaultdict(list)
        for a in T:
            for b in T:
                if a != b:
                    pairs[tuple(y - x for x, y in zip(a, b))].append((a, b))

        def simple(a, b):
            d = [(x, y) for x, y in zip(a, b) if x != y]
            return (len(d) == 1 and d[0][0] > 0 and d[0][1] > 0) or (
                len(d) == 2 and ((d[0][0] == 0 and d[1][1] == 0) or (d[0][1] == 0 and d[1][0] == 0))
            )

        contains = lambda t, p: all(x >= y for x, y in zip(t, p))
        cache = {}

        def frequency(e):
            if e not in cache:
                cache[e] = sum(contains(t, e) for t in T)
            return cache[e]

        w = {}
        for d, pp in pairs.items():
            if len(pp) >= 2 or simple(*pp[0]):
                s = sum(frequency(tuple(map(min, a, b))) ** -gamma for a, b in pp)
                m = frequency(tuple(max(-v, 0) for v in d))
                w[d] = -math.log(1 - min(s / (m + kappa), 0.999))
        return S, w

    rows = [tuple(int(v) for v in x) for x in X]
    S, w = representation(rows)
    D = len(rows[0])
    key = lambda t: tuple((j, v) for j, v in enumerate(t) if v)
    if candidates is None:
        cnt = collections.Counter(tuple(x + y for x, y in zip(a, d)) for a in rows for d in w)
        candidates = [z for z, c in cnt.items() if c >= 2 and min(z) >= 0 and any(z) and z not in S]
        if allowed:
            k = allowed(np.array(candidates, np.int16))
            candidates = [z for z, q in zip(candidates, k) if q]
    R = [(rows, candidates, w)]
    if max(max(b) for b in rows) > 1:
        kinds = sorted({q for b in rows for q in key(b)})
        ix = {q: i for i, q in enumerate(kinds)}
        one = lambda t: tuple(1 if q in set(key(t)) else 0 for q in kinds)
        B = [one(b) for b in rows]
        _, wb = representation(B)
        R.append((B, [one(z) if all(q in ix for q in key(z)) else None for z in candidates], wb))
    cols = []
    for r, (T, Zs, ww) in enumerate(R):
        cols += [(r, d) for d in ww]
    pos = {c: i for i, c in enumerate(cols)}
    W = np.array([R[r][2][d] for r, d in cols])
    A = np.zeros((n0, len(cols)), np.float32)
    Q = np.zeros((len(candidates), len(cols)), np.float32)
    for r, (T, Zs, ww) in enumerate(R):
        for M, L in ((A, T), (Q, Zs)):
            for i, x in enumerate(L):
                if x is None:
                    continue
                for a in T:
                    c = pos.get((r, tuple(p - q for p, q in zip(x, a))))
                    if c is not None:
                        M[i, c] = 1
    W = W / (A @ W).mean()
    V = {"evidence": Q @ W}
    if penalty:
        Aa = A.astype(float)
        Qq = Q.astype(float)
        M = np.vstack([Aa, math.sqrt(rho) * Qq])
        y = np.r_[np.ones(n0), np.zeros(len(candidates))]
        res = y - M @ W
        K = M @ M.T + penalty * np.eye(len(M))
        V["fitted"] = Qq @ (W + M.T @ np.linalg.solve(K, res))
    return candidates, V


if __name__ == "__main__":
    import datasets as ds, gap_voting as gv

    out = {}
    for nm, n, k in (("compounds", 160, 14), ("characters", 130, 16), ("metabolites", 80, 0)):
        Wd = ds.Dataset(nm)
        X = Wd.X[Wd.pool]
        top = np.argsort(-(X > 0).sum(0))[:k] if k else None
        X = X[X.sum(1) == X[:, top].sum(1)] if k else X[X.sum(1) <= 30]
        X = X[np.random.default_rng(4).permutation(len(X))[:n]]
        X = X[:, X.sum(0) > 0]
        m = gv.GapVote(penalties=np.inf, limit=10**7).fit(X)
        m2 = gv.GapVote(penalties=30.0, limit=10**7, iters=400).fit(X)
        candidates, V = direct(X, penalty=30.0 if len(m.Z) < 6000 else None)
        a = {tuple(int(v) for v in z): s for z, s in zip(m.Z, m.score)}
        b = {tuple(int(v) for v in z): s for z, s in zip(m2.Z, m2.score)}
        same = set(a) == set(candidates)
        x = np.array([a[z] for z in candidates if z in a])
        y = np.array([v for z, v in zip(candidates, V["evidence"]) if z in a])
        r = dict(
            n=n,
            candidates=len(candidates),
            candidates_fast=len(a),
            same_candidates=same,
            largest_relative_difference=float(np.abs(x - y).max() / np.abs(y).max()),
        )
        if "fitted" in V:
            x = np.array([b[z] for z in candidates if z in b])
            y = np.array([v for z, v in zip(candidates, V["fitted"]) if z in b])
            r["fitted_largest_relative_difference"] = float(np.abs(x - y).max() / np.abs(y).max())
        out[nm] = r
        print(nm, r, flush=True)
