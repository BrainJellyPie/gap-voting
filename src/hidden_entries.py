"""Number of hidden entries among the top candidates when a random 20 percent of a list is hidden.

hidden_entries.py DATASET:N:SEED ..."""

import sys, os, json, numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import differences as diff
import gap_voting as gv
from experiments import dataset, OUT

KK = [25, 50, 100, 200, 400, 800, 1600]
for a in sys.argv[1:]:
    nm, n, sd = a.split(":")
    n, sd = int(n), int(sd)
    f = f"{OUT}/hidden_entries_{nm}_{n}_{sd}.json"
    if os.path.exists(f):
        continue
    W = dataset(nm)
    S, tr = W.draw(sd, n)
    pool = W.h[W.pool]
    runs = 10
    H = np.zeros((runs, len(KK)))
    Tt = np.zeros_like(H)
    kept = hid = 0
    for t in range(runs):
        q = np.random.default_rng([99, sd, t]).permutation(n)
        hid = int(round(0.2 * n))
        A = S[q[hid:]]
        kept = len(A)
        g = gv.GapVote(penalties=np.inf).build(A, allowed=W.is_valid)
        s = np.asarray(g.AZ @ g.w0).ravel()
        hz = diff.hash_entries(g.Z, W.r)
        o = np.argsort(-s, kind="stable")[: KK[-1]]
        yh = np.isin(hz[o], diff.hash_entries(S[q[:hid]], W.r))
        yt = np.isin(hz[o], np.setdiff1d(pool, diff.hash_entries(A, W.r)))
        for j, k in enumerate(KK):
            H[t, j] = yh[: min(k, len(o))].sum()
            Tt[t, j] = yt[: min(k, len(o))].sum()
    json.dump(
        dict(
            list=nm,
            n=n,
            seed=sd,
            pool_size=len(pool),
            kept=kept,
            hidden=hid,
            k=KK,
            hidden_hits=H.tolist(),
            true_hits=Tt.tolist(),
        ),
        open(f, "w"),
    )
    h = H.mean(0)
    print(
        a,
        "true",
        len(pool),
        "bound",
        [int(kept + hid * k / max(x, 1e-9)) for k, x in zip(KK, h)],
        "hit rate",
        (Tt.mean(0) / KK).round(3),
        "forecast with the true size",
        (h * (len(pool) - kept) / hid / KK).round(3),
        flush=True,
    )
