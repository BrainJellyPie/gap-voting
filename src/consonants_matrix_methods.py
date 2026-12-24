"""ALS, BPR and LightGCN on the hidden consonants of consonants.py.

consonants_matrix_methods.py NUMBER_OF_LANGUAGES OUTPUT.json"""

import sys, os, json, numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import datasets as ds, competing_methods as cm, consonants as cons

rk = {k: [] for k in ("ALS", "BPR", "LightGCN")}
meta = []
base = json.load(open(f"{os.path.dirname(ds.HERE)}/results/consonants.json"))
for i, l in enumerate(cons.choose(int(sys.argv[1]))):
    I = cons.inv[l]
    h = np.random.default_rng([11, l]).choice(I)
    K = I[I != h]
    S = cons.X[K]
    C = np.setdiff1d(np.arange(len(cons.X)), K)
    Z = cons.X[C]
    T = cm.Table(S, Z)
    p = np.nonzero(C == h)[0][0]
    assert [int(l), len(K)] == list(base["meta"][i])
    for k, f in {
        "ALS": lambda: cm.als(T, 5),
        "BPR": lambda: cm.bpr(T, 5),
        "LightGCN": lambda: cm.lightgcn(T, 5),
    }.items():
        v = np.nan_to_num(T.collect(np.asarray(f())), nan=-1e9)
        rk[k].append(float(1 + (v > v[p]).sum() + ((v == v[p]).sum() - 1) / 2))
json.dump(rk, open(sys.argv[2], "w"))
