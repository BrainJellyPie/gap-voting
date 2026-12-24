"""Mean total vote of the hidden entries for different listed fractions.

total_votes.py DATASETS"""

import sys, os, json, numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import differences as diff, gap_voting as gv
from experiments import dataset, OUT

for nm in sys.argv[1].split(","):
    W = dataset(nm)
    T = W.X[W.pool]
    r = np.random.default_rng(3)
    T = T[r.permutation(len(T))[: dict(compounds=16000, characters=12000, metabolites=4000)[nm]]]
    N = len(T)
    rows = []
    for c in (0.05, 0.07, 0.1, 0.14, 0.2, 0.28, 0.4, 0.56, 0.8):
        v = []
        for t in range(4 if c < 0.25 else 2):
            q = np.random.default_rng([5, t, int(c * 1000)]).permutation(N)
            k = int(round(c * N))
            S = T[q[:k]]
            x = T[q[k:]][:1500]
            L = diff.Differences(S)
            a = diff.total_votes(L, diff.evidence_weight(L, 50.0, 0.5), x)[0].astype(float)
            Xs, u = gv.blocks(S)
            xs, full = gv.as_blocks(x, u)
            M = diff.Differences(Xs, keep=False)
            b = np.zeros(len(x))
            b[full] = diff.total_votes(M, diff.evidence_weight(M, 50.0, 0.5), xs[full])[0]
            v.append((a + b).mean())
        rows.append(dict(c=c, n=k, vote=float(np.mean(v))))
        print(nm, rows[-1], flush=True)
    c = np.array([z["c"] for z in rows])
    y = np.array([z["vote"] for z in rows])
    s = np.polyfit(np.log(c), np.log(y), 1)[0]
    print(nm, "exponent", s, flush=True)
    json.dump(dict(list=nm, pool_size=N, rows=rows, exponent=s), open(f"{OUT}/total_votes_{nm}.json", "w"))
