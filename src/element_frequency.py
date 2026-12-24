"""Mean frequency of the elements in the top 1,000 candidates of the historical lists.

element_frequency.py YEARS"""

import sys, os, json, numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import differences as diff, gap_voting as gv
from experiments import dataset, OUT

W = dataset("compounds")
yr = W.q["year"]
for Y in map(int, sys.argv[1].split(",")):
    L = W.pool & (yr > 0) & (yr <= Y)
    S = W.X[L]
    excluded = np.setdiff1d(W.h[yr <= Y], diff.hash_entries(S, W.r))
    later = np.unique(W.h[yr > Y])
    penalty = float(json.load(open(f"{OUT}/historical_{Y}.json"))["validation"]["penalty"])
    g = gv.GapVote(penalties=penalty)
    m = g.build(S, allowed=lambda Z: W.is_valid(Z) & ~np.isin(diff.hash_entries(Z, W.r), excluded))
    Z = m.Z
    y = np.isin(diff.hash_entries(Z, W.r), later)
    f = (S > 0).mean(0)
    B = Z > 0
    p = (B @ f) / B.sum(1)
    out = dict(year=Y, n=len(S), penalty=penalty, all=float(p.mean()), later=float(p[y].mean()))
    for t, s in (
        ("evidence", np.asarray(m.AZ @ m.w0).ravel()),
        ("fitted", np.asarray(m.AZ @ g.solve(m, penalty)).ravel()),
    ):
        o = np.argsort(-s, kind="stable")[:1000]
        e = B[o].sum(0)
        out[t] = dict(
            precision=float(y[o].mean()),
            mean_share=float(p[o].mean()),
            elements=int((e > 0).sum()),
            largest_element_share=float(e.max() / 1000),
            top_element=W.parts[int(e.argmax())],
            top5=float(np.sort(e)[::-1][:5].sum() / e.sum()),
        )
    json.dump(out, open(f"{OUT}/element_frequency_{Y}.json", "w"))
    print(out, flush=True)
