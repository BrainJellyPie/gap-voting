"""Votes for the compounds AB2X2 from the compounds recorded up to a year.

formula_family.py YEAR"""

import sys, os, json, numpy as np, scipy.sparse as sp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import differences as diff, datasets as ds, gap_voting as gv

year = int(sys.argv[1])
W = ds.Dataset("compounds")
yr = W.q["year"]
ix = {p: i for i, p in enumerate(W.parts)}
A = "Ca Sr Ba La Ce Pr Nd Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Y Th U".split()
B = "Mn Fe Co Ni Cu Ru Rh Pd Ag Ir Pt Au".split()
Xs = "Si Ge P As".split()
cells = [(a, b, x) for a in A for x in Xs for b in B]
Q = np.zeros((len(cells), len(W.parts)), np.int16)
for i, (a, b, x) in enumerate(cells):
    Q[i, ix[a]] = 1
    Q[i, ix[b]] = 2
    Q[i, ix[x]] = 2
h = diff.hash_entries(Q, W.r)
pos = {int(v): i for i, v in enumerate(W.h)}
rep = np.array([(-1 if int(v) not in pos else int(yr[pos[int(v)]])) for v in h])
S = W.X[W.pool & (yr > 0) & (yr <= year)]
old = (rep > 0) & (rep <= year)
excluded = np.setdiff1d(W.h[yr <= year], diff.hash_entries(S, W.r))
g = gv.GapVote(seed=1, repeats=2 if len(S) < 9000 else 1).fit(
    S, allowed=lambda Z: W.is_valid(Z) & ~np.isin(diff.hash_entries(Z, W.r), excluded)
)
E = Q[~old]
Xb, u = gv.blocks(S)
Eb, full = gv.as_blocks(E, u)
V = sp.hstack([gv.matrix(g.differences[0], E), gv.matrix(g.differences[1], Eb, full)]).tocsr()
s = np.full(len(cells), np.nan)
s[~old] = np.asarray(V @ g.w).ravel()
m = {int(a): b for a, b in zip(diff.hash_entries(g.Z, W.r), g.score)}
chk = [(m[int(a)], b) for a, b in zip(h[~old], s[~old]) if int(a) in m]
print("cells also among the candidates", len(chk), "largest difference", max(abs(a - b) for a, b in chk))
ref = np.sort(g.score)
q = np.full(len(cells), np.nan)
q[~old] = 1 + len(ref) - np.searchsorted(ref, s[~old], side="right")
json.dump(
    dict(
        year=year,
        n=len(S),
        penalty=str(g.penalty),
        A=A,
        B=B,
        X=Xs,
        recorded=rep.reshape(len(A), len(Xs), len(B)).tolist(),
        score=np.where(np.isnan(s), -9, s).reshape(len(A), len(Xs), len(B)).tolist(),
        rank=np.where(np.isnan(q), -1, q).reshape(len(A), len(Xs), len(B)).tolist(),
        candidates=len(ref),
    ),
    open(os.path.join(os.path.dirname(HERE), "results", f"formula_family_{year}.json"), "w"),
)
new = ~old
later = rep > year
print(
    year,
    len(S),
    "penalties",
    g.penalty,
    g.quality,
    "known",
    old.sum(),
    "later",
    later.sum(),
    "not on record",
    (rep == -1).sum(),
    "undated",
    (rep == 0).sum(),
)
o = np.argsort(-np.nan_to_num(s, nan=-9))
o = [i for i in o if new[i] and rep[i] != 0]
for k in (25, 50, 100, 200):
    print(k, np.mean([later[i] for i in o[:k]]).round(3), end=" ")
print("base", np.mean([later[i] for i in o]).round(3))
print(["".join(cells[i]) for i in o[:20]])
