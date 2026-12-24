"""Shuffled datasets and lists with altered entries.

shuffled_and_altered.py shuffled DATASET SEEDS    parts are exchanged between entries, and all frequencies stay the same
shuffled_and_altered.py altered DATASET SEEDS     a fraction of the list is replaced by entries outside the dataset
"""

import sys
import os
import json
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import differences as diff, datasets as ds, competing_methods as cm, gap_voting as gv
from experiments import dataset, OUT, SIZE


def shuffle(X, rng, rounds=12):
    """Random exchanges of the parts that only one of two paired entries contains, together with their counts."""
    R = [dict(zip(np.nonzero(x)[0].tolist(), x[np.nonzero(x)[0]].tolist())) for x in X]
    n = len(R)
    for t in range(rounds):
        q = rng.permutation(n)
        for i, j in zip(q[::2], q[1::2]):
            a, b = R[i], R[j]
            ka = [k for k in a if k not in b]
            kb = [k for k in b if k not in a]
            for k in a:
                if k in b and a[k] != b[k] and rng.random() < 0.5:
                    a[k], b[k] = b[k], a[k]
            if ka and kb:
                m = [(k, a[k]) for k in ka] + [(k, b[k]) for k in kb]
                p = rng.permutation(len(m))
                for k in ka:
                    del a[k]
                for k in kb:
                    del b[k]
                a.update(m[s] for s in p[: len(ka)])
                b.update(m[s] for s in p[len(ka) :])
    Y = np.zeros_like(X)
    for i, r in enumerate(R):
        Y[i, list(r)] = list(r.values())
    return Y


if __name__ == "__main__":
    task, nm = sys.argv[1:3]
    seeds = [int(s) for s in sys.argv[3].split(",")]
    W = dataset(nm)
    n = SIZE[nm]
    for sd in seeds:
        f = f"{OUT}/{task}_{nm}_{sd}.json"
        rng = np.random.default_rng([77, sd])
        if os.path.exists(f):
            continue
        if task == "shuffled":
            P = W.X[W.pool]
            Y = np.unique(shuffle(P, rng), axis=0)
            q = np.random.default_rng(sd).permutation(len(Y))
            out = dict(list=nm, seed=sd, n=n, pool_size=len(P), distinct=len(Y))
            for tag, Q in (("original", P), ("shuffled", Y)):
                q = np.random.default_rng(sd).permutation(len(Q))
                S = Q[q[:n]]
                g = gv.GapVote(seed=sd).fit(S, allowed=W.is_valid if tag == "original" else None)
                y = np.isin(diff.hash_entries(g.Z, W.r), diff.hash_entries(Q[q[n:]], W.r))
                c = g.differences[0].count[: len(g.differences[0].key) // 2]
                T = cm.Table(S, g.Z)
                out[tag] = dict(
                    precision=ds.precision_at(g.score, y, ds.KS),
                    l3=ds.precision_at(np.nan_to_num(T.collect(cm.l3(T))), y, ds.KS),
                    random_choice=float(y.mean()),
                    candidates=len(y),
                    correct=int(y.sum()),
                    differences={
                        str(k): int((c >= k).sum())
                        for k in (2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256)
                    },
                    largest=int(c.max()),
                    penalty=str(g.penalty),
                )
                print(nm, sd, tag, out[tag]["precision"], round(out[tag]["random_choice"], 3), flush=True)
        else:
            S0, tr = W.draw(sd, n)
            out = dict(list=nm, seed=sd, n=n, rows=[])
            pool = set(W.h.tolist())
            used = np.nonzero(W.X[W.pool].sum(0))[0]
            q = rng.permutation(n)
            fr = W.X[W.pool]
            pick = (fr > 0).sum(0)[used].astype(float)
            pick /= pick.sum()
            altered = S0.copy()
            for i in range(n):
                while True:
                    x = S0[i].copy()
                    a = rng.choice(np.nonzero(x)[0])
                    b = rng.choice(used, p=pick)
                    if nm == "metabolites":
                        x[a] = max(0, x[a] + int(rng.integers(-4, 5)))
                    elif x[b] == 0:
                        x[b] = x[a]
                        x[a] = 0
                    if x.any() and int(diff.hash_entries(x[None], W.r)[0]) not in pool:
                        altered[i] = x
                        break
            for e in (0.0, 0.05, 0.1, 0.2, 0.4):
                k = int(round(e * n))
                S = S0.copy()
                S[q[:k]] = altered[q[:k]]
                S = np.unique(S, axis=0)
                g = gv.GapVote(seed=sd).fit(S, allowed=W.is_valid)
                y = np.isin(diff.hash_entries(g.Z, W.r), W.h)
                T = cm.Table(S, g.Z)
                r = dict(
                    altered_fraction=e,
                    random_choice=float(y.mean()),
                    penalty=str(g.penalty),
                    gap_voting=ds.precision_at(g.score, y, ds.KS),
                    l3=ds.precision_at(np.nan_to_num(T.collect(cm.l3(T))), y, ds.KS),
                    ease=ds.precision_at(np.nan_to_num(T.collect(cm.ease(T, 100.0))), y, ds.KS),
                    kernel_density=ds.precision_at(np.nan_to_num(cm.kernel_density(S, g.Z, 1.0)), y, ds.KS),
                )
                out["rows"].append(r)
                print(
                    nm,
                    sd,
                    e,
                    {k: v["1000"] if "1000" in v else v[1000] for k, v in r.items() if isinstance(v, dict)},
                    flush=True,
                )
        json.dump(out, open(f, "w"), default=float)
