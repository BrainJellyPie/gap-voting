"""Supporting examples of hidden entries and the percentage of hidden entries with at least two votes, for different listed
fractions.

supporting_examples.py DATASETS"""

import sys, os, json, ctypes, numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import differences as diff
from experiments import dataset, OUT

lib = ctypes.CDLL(os.path.join(HERE, "libsupporting_examples.so"))
P = diff.P
for nm in sys.argv[1].split(","):
    W = dataset(nm)
    T = W.X[W.pool]
    r = np.random.default_rng(3)
    nmax = dict(compounds=16000, characters=12000, metabolites=4000)[nm]
    T = T[r.permutation(len(T))[:nmax]]
    N = len(T)
    rows = []
    for c in (0.05, 0.07, 0.1, 0.14, 0.2, 0.28, 0.4, 0.56, 0.8):
        runs = 8 if c < 0.25 else 4 if c < 0.5 else 2
        sample = 300 if c < 0.3 else 120
        A, D, R = [], [], []
        for t in range(runs):
            q = np.random.default_rng([5, t, int(c * 1000)]).permutation(N)
            k = int(round(c * N))
            S = T[q[:k]]
            x = T[q[k:]]
            L = diff.Differences(S)
            V, K, M = diff.total_votes(L, np.ones(len(L.key), np.float32), x[:1500])
            R.append((K >= 2).mean())
            hs = np.ascontiguousarray(diff.hash_entries(S, W.r))
            hx = np.ascontiguousarray(diff.hash_entries(x[:sample], W.r))
            a, d = np.empty(len(hx)), np.empty(len(hx))
            lib.count_examples(P(hs), ctypes.c_int64(len(hs)), P(hx), ctypes.c_int64(len(hx)), P(a), P(d))
            A.append(a.mean())
            D.append(d.mean())
        rows.append(
            dict(
                c=c,
                n=k,
                examples=float(np.mean(A)),
                se=float(np.std(A, ddof=1) / np.sqrt(runs)),
                examples_with_equal_entries=float(np.mean(D)),
                two_votes=float(np.mean(R)),
            )
        )
        print(nm, rows[-1], flush=True)
    json.dump(dict(list=nm, pool_size=N, rows=rows), open(f"{OUT}/examples_{nm}.json", "w"))
    c = np.array([r["c"] for r in rows])
    y = np.array([r["examples"] for r in rows])
    print(nm, "slope", np.polyfit(np.log(c), np.log(y), 1)[0], flush=True)
