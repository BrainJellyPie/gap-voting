"""Path and matrix methods on all unlisted entries that combine an environment and a block of the list.

extended_candidates.py DATASET SEEDS"""

import sys, os, json, time, numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import differences as diff, datasets as ds, competing_methods as cm
from experiments import dataset, OUT, SIZE

KS = ds.KS


def extended(T, X, M, W, truth, listed, chunk=1000):
    """Total score of every unlisted entry that combines an environment and a block, and the precision of the ranking."""
    h = diff.hash_entries(X, T.r)
    i, j = np.nonzero(X)
    c = X[i, j].astype(np.int64)
    env = h[i] - c.astype(np.uint64) * T.r[j]
    e = np.searchsorted(T.envs, env)
    first = np.full(len(T.envs), -1)
    first[e[::-1]] = np.arange(len(e))[::-1]
    E = X[i[first]].copy()
    E[np.arange(len(E)), j[first]] = 0
    part = T.items // 1000
    num = (T.items % 1000).astype(np.int64)
    step = num.astype(np.uint64) * T.r[part]
    H, S, A, B = [], [], [], []
    for s in range(0, len(E), chunk):
        ok = E[s : s + chunk][:, part] == 0
        a, b = np.nonzero(ok)
        a = a + s
        k = T.envs[a] + step[b]
        new = ~np.isin(k, listed)
        H.append(k[new])
        S.append(M[a[new], b[new]])
        A.append(a[new].astype(np.int32))
        B.append(b[new].astype(np.int32))
    H, S, A, B = (np.concatenate(v) for v in (H, S, A, B))
    u, f, inv = np.unique(H, return_index=True, return_inverse=True)
    v = np.bincount(inv.ravel(), S, minlength=len(u))
    o = np.argsort(-v, kind="stable")[:60000]
    Z = E[A[f[o]]].copy()
    Z[np.arange(len(o)), part[B[f[o]]]] = num[B[f[o]]]
    Z = Z[W.is_valid(Z)][:20000]
    y = np.isin(diff.hash_entries(Z, W.r), truth)
    return {str(k): float(y[:k].mean()) for k in KS}, len(u)


if __name__ == "__main__":
    nm = sys.argv[1]
    W = dataset(nm)
    for sd in map(int, sys.argv[2].split(",")):
        f = f"{OUT}/extended_{nm}_{sd}.json"
        if os.path.exists(f):
            continue
        S, tr = W.draw(sd, SIZE[nm])
        T = cm.Table(S, S[:2])
        listed = np.sort(diff.hash_entries(S, T.r))
        out = dict(list=nm, seed=sd, results={})
        for k, g in {
            "L3": lambda: cm.l3(T),
            "EASE": lambda: cm.ease(T, 100.0),
            "ALS": lambda: cm.als(T, 20),
            "BPR": lambda: cm.bpr(T, 40),
            "SVD": lambda: cm.svd(T, 20),
            "NMF": lambda: cm.nmf(T, 20),
        }.items():
            t = time.time()
            h, n = extended(T, S, np.asarray(g()), W, tr, listed)
            out["results"][k] = dict(precision=h, candidates=n)
            print(nm, sd, k, h["1000"], n, round(time.time() - t, 1), flush=True)
        json.dump(out, open(f, "w"))
