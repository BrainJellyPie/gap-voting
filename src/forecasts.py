"""Forecast of the number of candidates among the next entries of a list.

forecasts.py random DATASET SEEDS    random lists (after hidden_entries.py)
forecasts.py historical YEARS        historical lists (after experiments.py historical)
forecasts.py all_compounds           list of all compounds"""

import sys, os, json, time, numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import differences as diff
import gap_voting as gv
from experiments import dataset, OUT, SIZE

KK = [25, 50, 100, 200, 400, 800, 1000, 1600]


def top(S, allowed, penalty, limit=200000, k=KK[-1]):
    g = gv.GapVote(penalties=penalty, limit=limit)
    m = g.build(S, allowed=allowed)
    s = np.asarray(m.AZ @ g.solve(m, penalty)).ravel()
    return m.Z[np.argsort(-s, kind="stable")[:k]]


if __name__ == "__main__":
    t = time.time()
    if sys.argv[1] == "random":
        nm = sys.argv[2]
        W = dataset(nm)
        pool = W.h[W.pool]
        for sd in map(int, sys.argv[3].split(",")):
            f = f"{OUT}/forecast_{nm}_{sd}.json"
            if os.path.exists(f):
                continue
            d = json.load(open(f"{OUT}/hidden_entries_{nm}_{SIZE[nm]}_{sd}.json"))
            S, _ = W.draw(sd, SIZE[nm])
            Z = top(S, W.is_valid, np.inf)
            y = np.isin(diff.hash_entries(Z, W.r), np.setdiff1d(pool, diff.hash_entries(S, W.r)))
            c = [int(y[:k].sum()) for k in d["k"]]
            h = d["hidden"]
            H = np.array(d["hidden_hits"]).mean(0)
            json.dump(
                dict(
                    list=nm,
                    seed=sd,
                    n=len(S),
                    pool_size=len(pool),
                    h=h,
                    k=d["k"],
                    forecast=H.tolist(),
                    correct=c,
                    observed=[x * h / (len(pool) - len(S)) for x in c],
                ),
                open(f, "w"),
            )
            print(
                nm,
                sd,
                [(k, round(a, 1), round(x * h / (len(pool) - len(S)), 1)) for k, a, x in zip(d["k"], H, c)],
                round(time.time() - t),
                flush=True,
            )
    else:
        W = dataset("compounds")
        yr = W.q["year"]
        r = np.random.default_rng(4)
        for Y in ([9999] if sys.argv[1] == "all_compounds" else map(int, sys.argv[2].split(","))):
            f = f'{OUT}/forecast_{"all_compounds" if Y==9999 else Y}.json'
            if os.path.exists(f):
                continue
            L = np.nonzero(W.pool & (yr > 0) & (yr <= Y))[0]
            L = r.permutation(L)
            L = L[np.argsort(yr[L], kind="stable")]
            n = len(L)
            h = int(round(0.2 * n))
            A = W.X[L[: n - h]]
            if Y == 9999:
                A = np.concatenate([A, W.X[W.pool & (yr == 0)]])
            excluded = np.setdiff1d(W.h[yr <= Y], np.concatenate([W.h[L], diff.hash_entries(A, W.r)]))
            g = gv.GapVote(
                seed=1, repeats=2 if len(A) < 9000 else 1, limit=300000 if Y == 9999 else 200000
            ).fit(A, allowed=lambda Z: W.is_valid(Z) & ~np.isin(diff.hash_entries(Z, W.r), excluded))
            penalty = float(g.penalty) if np.isfinite(g.penalty) else "inf"
            Z = g.Z[np.argsort(-g.score, kind="stable")[: KK[-1]]]
            y = np.isin(diff.hash_entries(Z, W.r), W.h[L[n - h :]])
            out = dict(
                year=Y,
                n=n,
                h=h,
                penalty=penalty,
                k=KK,
                forecast=[int(y[:k].sum()) for k in KK],
                from_year=int(yr[L[n - h]]),
                to_year=int(yr[L[-1]]),
            )
            if Y != 9999:
                N = np.nonzero(W.pool & (yr > Y))[0]
                N = r.permutation(N)
                N = N[np.argsort(yr[N], kind="stable")][:h]
                q = np.load(f"{OUT}/historical_{Y}.npz")
                z = np.isin(diff.hash_entries(q["Z"][: KK[-1]], W.r), W.h[N])
                out.update(
                    observed=[int(z[:k].sum()) for k in KK], next_year=int(yr[N].max()), available=len(N)
                )
            json.dump(out, open(f, "w"))
            print(out, round(time.time() - t), flush=True)
