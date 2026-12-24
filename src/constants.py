"""Precision for other values of the constants kappa and gamma of the evidence weights.

constants.py DATASET SEEDS"""

import sys, os, json, numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import differences as diff, datasets as ds, gap_voting as gv
from experiments import dataset, OUT, SIZE

KAP = (10.0, 25.0, 50.0, 100.0, 200.0)
GAM = (0.0, 0.25, 0.5, 0.75, 1.0)
if __name__ == "__main__":
    nm = sys.argv[1]
    W = dataset(nm)
    for sd in map(int, sys.argv[2].split(",")):
        f = f"{OUT}/constants_{nm}_{sd}.json"
        if os.path.exists(f):
            continue
        S, tr = W.draw(sd, SIZE[nm])
        m = gv.GapVote(penalties=np.inf).build(S, allowed=W.is_valid)
        y = W.is_correct(m.Z, tr)
        rows = []
        for k in KAP:
            for g in GAM:
                s = np.asarray(
                    m.AZ
                    @ np.concatenate([diff.evidence_weight(L, k, g) for L in m.differences]).astype(np.float64)
                ).ravel()
                rows.append(
                    dict(
                        kappa=k,
                        gamma=g,
                        precision={str(a): b for a, b in ds.precision_at(s, y).items()},
                        ap=gv.average_precision(s, y),
                    )
                )
        json.dump(dict(list=nm, seed=sd, rows=rows), open(f, "w"))
        print(nm, sd, [(r["kappa"], r["gamma"], r["precision"]["1000"]) for r in rows][10:15], flush=True)
