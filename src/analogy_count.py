"""Analogy count (equal votes of all differences of the count representation) for the other experiments.

analogy_count.py length DATASET N SEEDS
analogy_count.py altered DATASET SEEDS
analogy_count.py all_compounds
analogy_count.py block SEEDS               percentage of correct characters outside the basic set of Unicode
"""

import sys, os, json, numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import differences as diff, datasets as ds, gap_voting as gv
from experiments import dataset, OUT, SIZE


def count(S, allowed):
    m = gv.GapVote(representations=(0,)).build(S, allowed=allowed)
    return m.Z, np.asarray(m.AZ.sum(1)).ravel().astype(float)


def save(name, d):
    json.dump(d, open(f"{OUT}/{name}.json", "w"), default=float)
    print(name, {k: v for k, v in d.items() if k != "rows"}, flush=True)


if __name__ == "__main__":
    task = sys.argv[1]
    if task == "length":
        nm, n = sys.argv[2], int(sys.argv[3])
        W = dataset(nm)
        for sd in map(int, sys.argv[4].split(",")):
            S, tr = W.draw(sd, n)
            Z, s = count(S, W.is_valid)
            y = W.is_correct(Z, tr)
            save(
                f"analogy_count_length_{nm}_{n}_{sd}",
                dict(
                    list=nm,
                    n=n,
                    seed=sd,
                    candidates=len(Z),
                    correct=int(y.sum()),
                    precision=ds.precision_at(s, y, ds.KS),
                    ap=gv.average_precision(s, y),
                ),
            )
    if task == "altered":
        nm = sys.argv[2]
        W = dataset(nm)
        n = SIZE[nm]
        for sd in map(int, sys.argv[3].split(",")):
            rng = np.random.default_rng([77, sd])
            S0, tr = W.draw(sd, n)
            pool = set(W.h.tolist())
            used = np.nonzero(W.X[W.pool].sum(0))[0]
            q = rng.permutation(n)
            fr = W.X[W.pool]
            pick = (fr > 0).sum(0)[used].astype(float)
            pick /= pick.sum()
            altered = S0.copy()
            rows = []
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
            old = json.load(open(f"{OUT}/altered_{nm}_{sd}.json"))["rows"]
            for e, o in zip((0.0, 0.05, 0.1, 0.2, 0.4), old):
                k = int(round(e * n))
                S = S0.copy()
                S[q[:k]] = altered[q[:k]]
                S = np.unique(S, axis=0)
                Z, s = count(S, W.is_valid)
                y = np.isin(diff.hash_entries(Z, W.r), W.h)
                assert abs(y.mean() - o["random_choice"]) < 1e-12
                rows.append(
                    dict(
                        altered_fraction=e,
                        random_choice=float(y.mean()),
                        precision=ds.precision_at(s, y, ds.KS),
                    )
                )
            save(f"analogy_count_altered_{nm}_{sd}", dict(list=nm, seed=sd, rows=rows))
    if task == "all_compounds":
        d = np.load(f"{OUT}/all_compounds.npz")
        W = dataset("compounds")
        S = W.X[W.pool]
        excluded = np.setdiff1d(W.h, diff.hash_entries(S, W.r))
        m = gv.GapVote(representations=(0,), limit=300000).build(
            S, allowed=lambda Z: W.is_valid(Z) & ~np.isin(diff.hash_entries(Z, W.r), excluded)
        )
        Z = m.Z
        s = np.asarray(m.AZ.sum(1)).ravel()
        assert len(Z) == len(d["score"])
        import pandas as pd
        from pymatgen.core import Composition

        q = pd.read_csv(f"{HERE}/../source/synthnn/Datasets/roost_MP_ehull_preds.csv").dropna(
            subset=["composition"]
        )
        ix = {p: i for i, p in enumerate(W.parts)}
        e = {}
        for f, v in zip(q.composition.astype(str), q.ehull_target):
            c = Composition(f).as_dict()
            x = np.zeros(len(W.parts), np.int64)
            if not set(c) <= set(ix):
                continue
            for a, b in c.items():
                x[ix[a]] = round(b)
            h = int(diff.hash_entries((x // np.gcd.reduce(x))[None], W.r)[0])
            e[h] = min(e.get(h, 9e9), v)
        eh = np.array([e.get(int(h), np.nan) for h in diff.hash_entries(Z, W.r)])
        ok = np.isfinite(eh)
        assert ok.sum() == np.isfinite(d["ehull"]).sum()
        o = np.argsort(-s[ok], kind="stable")
        y = np.cumsum(eh[ok][o] <= 0.025) / np.arange(1, ok.sum() + 1)
        np.savez_compressed(f"{OUT}/analogy_count_all_compounds.npz", curve=y.astype(np.float32))
        save(
            "analogy_count_all_compounds",
            dict(stable={str(k): float(y[k - 1]) for k in (50, 100, 200, 500, 1000, 2000)}),
        )
    if task == "block":
        W = dataset("characters")
        out = []
        for sd in map(int, sys.argv[2].split(",")):
            S, tr = W.draw(sd, 4000)
            m = gv.GapVote(representations=(0,)).build(S, allowed=W.is_valid)
            y = W.is_correct(m.Z, tr)
            h = np.isin(diff.hash_entries(m.Z, W.r), W.h[W.pool]) & y
            out.append([int(y.sum()), int((y & ~h).sum())])
            print(sd, out[-1], flush=True)
        save(
            "analogy_count_block",
            dict(
                correct=[a for a, _ in out],
                outside=[b for _, b in out],
                share=float(np.mean([b / a for a, b in out])),
            ),
        )
