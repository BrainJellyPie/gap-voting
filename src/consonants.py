"""Hidden consonants in the inventories of single languages.

consonants.py NUMBER_OF_LANGUAGES OUTPUT.json"""

import sys
import os
import json
import numpy as np
import warnings

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import differences as diff, datasets as ds, competing_methods as cm

Q = ds.load("consonants")
X = Q["X"]
lang, seg = Q["row_lang"], Q["row_seg"]
nl = lang.max() + 1
inv = [np.sort(seg[lang == l]) for l in range(nl)]
iso = Q["iso"]
r = np.random.default_rng(5)
big = [l for l in range(nl) if len(inv[l]) >= 12]
isos = np.unique([iso[l] for l in big])
r.shuffle(isos)
tuning = set(isos[:300])


def choose(n):
    ls = [l for l in big if iso[l] not in tuning]
    rr = np.random.default_rng(8)
    rr.shuffle(ls)
    seen = set()
    out = []
    for l in ls:
        if iso[l] in seen:
            continue
        seen.add(iso[l])
        out.append(l)
        if len(out) == n:
            break
    return out


M = np.zeros((nl, len(X)), np.float32)
M[lang, seg] = 1


def scores(l, rng):
    I = inv[l]
    h = rng.choice(I)
    K = I[I != h]
    S = X[K]
    C = np.setdiff1d(np.arange(len(X)), K)
    Z = X[C]
    out = {}
    L = diff.Differences(S)
    zz, aa, ll = diff.single_votes(L, Z, cap=4000000)
    out["Gap voting"] = np.bincount(zz, diff.evidence_weight(L, 50.0, 0.5)[ll], minlength=len(Z))
    out["Analogy count"] = np.bincount(zz, minlength=len(Z)).astype(float)
    T = cm.Table(S, Z)
    out["L3"] = T.collect(cm.l3(T))
    out["Neighbor count"] = cm.neighbor_count(T)
    out["EASE"] = T.collect(cm.ease(T, 10.0))
    out["Mined substitution"] = T.collect(cm.mined_substitution(T))
    out["Atom2Vec"] = T.collect(cm.atom2vec(T))
    out["NMF"] = T.collect(cm.nmf(T, 5))
    out["SVD"] = T.collect(cm.svd(T, 5))
    D = (Z[:, None, :] != S[None]).sum(-1) / 2.0
    out["Kernel density"] = np.log(np.exp(-D).sum(1) + 1e-300)
    f = (S.sum(0) + 0.5) / (len(S) + 1.0)
    out["Independent parts"] = Z @ np.log(f)
    pw = (S.T @ S + 0.1) * len(S) / np.outer(S.sum(0) + 0.5, S.sum(0) + 0.5)
    P = np.log(pw)
    np.fill_diagonal(P, 0)
    out["Pair frequencies"] = Z @ np.log(f) + 0.5 * np.einsum("ij,ij->i", Z @ P, Z)
    B = S - S.mean(0)
    U, s, V = np.linalg.svd(B, full_matrices=False)
    V = V[:5]
    q = Z - S.mean(0)
    out["PCA reconstruction"] = -((q - (q @ V.T) @ V) ** 2).sum(1)
    o = iso != iso[l]
    pop = M[o].sum(0)
    out["frequency in other languages"] = pop[C]
    me = np.zeros(len(X))
    me[K] = 1
    sim = (M[o] @ me) / np.sqrt(M[o].sum(1) * me.sum() + 1e-9)
    top = np.argsort(-sim)[:50]
    out["50 most similar languages"] = (sim[top] @ M[o][top])[C]
    return out, np.nonzero(C == h)[0][0], len(K)


if __name__ == "__main__":
    n, output = int(sys.argv[1]), sys.argv[2]
    ranks = {}
    meta = []
    for l in choose(n):
        s, h, m = scores(l, np.random.default_rng([11, l]))
        meta.append((int(l), int(m)))
        for k, v in s.items():
            ranks.setdefault(k, []).append(float(1 + (v > v[h]).sum() + ((v == v[h]).sum() - 1) / 2))
    json.dump(dict(meta=meta, rank=ranks), open(output, "w"))
