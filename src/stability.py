"""Percentage of the top candidates within 25 meV per atom of the convex hull, for all methods on the list of all compounds."""

import sys, os, json, numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import differences as diff
import competing_methods as cm
import chemical_methods as chem
from experiments import dataset, OUT
import pandas as pd
from pymatgen.core import Composition

W = dataset("compounds")
S = W.X[W.pool]
excluded = np.setdiff1d(W.h, diff.hash_entries(S, W.r))
L = diff.Differences(S)
Z, _, m = diff.candidates(L, 2, 300000)
Z = Z[W.is_valid(Z)]
Z = Z[~np.isin(diff.hash_entries(Z, W.r), excluded)]
del L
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
hz = diff.hash_entries(Z, W.r)
eh = np.array([e.get(int(h), np.nan) for h in hz])
ok = np.isfinite(eh)
d = np.load(f"{OUT}/all_compounds.npz")
print(
    "candidates",
    len(Z),
    "stored",
    len(d["score"]),
    "computed",
    ok.sum(),
    "stored",
    np.isfinite(d["ehull"]).sum(),
    flush=True,
)
assert len(Z) == len(d["score"]) and ok.sum() == np.isfinite(d["ehull"]).sum()
Zk, ek = Z[ok], eh[ok]
T = cm.Table(S, Z)
Tk = None
good = ek <= 0.025
KK = (50, 100, 200, 500, 1000, 2000)
out = {}
cur = {}


def add(n, s):
    o = np.argsort(-np.nan_to_num(np.asarray(s, float), nan=-1e9), kind="stable")
    y = np.cumsum(good[o]) / np.arange(1, len(o) + 1)
    out[n] = {str(k): float(y[k - 1]) for k in KK}
    cur[n] = y.astype(np.float32)
    print(n, {k: round(v, 3) for k, v in out[n].items()}, flush=True)


s = d["score"]
y = d["ehull"][np.isfinite(d["ehull"])] <= 0.025
c = np.cumsum(y) / np.arange(1, len(y) + 1)
out["Gap voting"] = {str(k): float(c[k - 1]) for k in KK}
cur["Gap voting"] = c.astype(np.float32)
print("Gap voting", out["Gap voting"], flush=True)
for n, f in {
    "L3": lambda: cm.l3(T),
    "EASE": lambda: cm.ease(T, 100.0),
    "ALS": lambda: cm.als(T, 20),
    "BPR": lambda: cm.bpr(T, 40),
    "SVD": lambda: cm.svd(T, 20),
    "NMF": lambda: cm.nmf(T, 20),
    "Mined substitution": lambda: cm.mined_substitution(T),
    "Atom2Vec": lambda: cm.atom2vec(T),
}.items():
    try:
        add(n, T.collect(f())[ok])
    except Exception as x:
        print(n, "failed", repr(x)[:200], flush=True)
add("Neighbor count", cm.neighbor_count(T)[ok])
add("Independent parts", cm.presence(S, Zk)[0])
add("Kernel density", cm.kernel_density(S, Zk, 1.0))
add("SMACT", chem.smact_valid(Zk, W.parts) * 1e6 + cm.neighbor_count(T)[ok])
add("Ionic substitution", T.collect(chem.ionic_substitution(T, W.parts))[ok])
add("mat2vec", T.collect(chem.mat2vec_similarity(T, W.parts))[ok])
add("SynthNN", chem.synthnn(Zk, W.parts))
add("CGNF", chem.cgnf(Zk, W.parts))
json.dump(
    dict(computed=int(ok.sum()), random_choice=float(good.mean()), stable=out),
    open(f"{OUT}/stability.json", "w"),
)
np.savez_compressed(f"{OUT}/stability.npz", **cur)
