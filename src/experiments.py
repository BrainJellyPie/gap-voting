"""Main experiments. Every task writes its results as JSON into results/.

experiments.py comparison DATASET SEEDS    all methods on random lists
experiments.py length DATASET N SEEDS      selected methods on lists with N entries
experiments.py historical YEARS            compounds recorded up to a year, and later records as correct candidates
experiments.py differences DATASETS        most frequent differences of a list
experiments.py all_compounds               candidates from the list of all compounds, with calculated energies
"""

import os, sys, time, json, numpy as np, warnings

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import differences as diff, datasets as ds, competing_methods as cm, gap_voting as gv, chemical_methods as chem

OUT = os.path.join(os.path.dirname(HERE), "results")
os.makedirs(OUT, exist_ok=True)
SIZE = dict(compounds=4000, crystals=4000, characters=4000, metabolites=1000)
KS = ds.KS
INF = np.inf


def dataset(name):
    """Dataset by name. Lists of characters are drawn from the basic set of the Unicode standard."""
    W = ds.Dataset(name)
    if name == "characters":
        W.pool = (W.q["code"] >= 0x4E00) & (W.q["code"] <= 0x9FFF)
    return W


def dump(name, d):
    json.dump(d, open(f"{OUT}/{name}.json", "w"), default=float)
    print(name, "written", flush=True)


def validation_summary(g, ks=(25, 50, 100, 200, 400, 800, 1600)):
    """Selected penalty and the results of the internal validation."""
    return dict(
        penalty=float(g.penalty) if np.isfinite(g.penalty) else "inf",
        quality={str(k): v for k, v in g.quality.items()},
        runs=[
            dict(
                hidden=int(e["hidden"]),
                precision={
                    str(k): int(e["y"][np.argsort(-e["score"][g.penalty], kind="stable")[:k]].sum())
                    for k in ks
                },
            )
            for e in g.validation_runs
        ],
    )


def methods(W, S, Z, T, g):
    """All methods for one list, by name."""
    m = g.model
    n0 = len(m.differences[0].key)
    two = len(m.differences) > 1
    pick = lambda w, r: (
        np.asarray(m.AZ[:, :n0] @ w[:n0]).ravel() if r == 0 else np.asarray(m.AZ[:, n0:] @ w[n0:]).ravel()
    )
    F = {
        "Gap voting": lambda: g.score,
        "Evidence weights": lambda: g.votes,
        "Analogy count": lambda: np.asarray(m.AZ[:, :n0].sum(1)).ravel().astype(float),
        "No discount for shared parts": lambda: np.asarray(
            m.AZ @ np.concatenate([diff.evidence_weight(L, 50.0, 0.0) for L in m.differences])
        ).ravel(),
        "Support as weight": lambda: np.asarray(
            m.AZ @ np.concatenate([L.support(0.5) for L in m.differences])
        ).ravel(),
    }
    if two:
        F["Count representation only"] = lambda: pick(m.w0, 0)
        F["Block representation only"] = lambda: pick(m.w0, 1)
    if np.isinf(g.penalty):
        F["Fitted weights for every list"] = lambda: np.asarray(m.AZ @ g.solve(m, 300.0)).ravel()
    F.update(
        {
            "L3": lambda: T.collect(cm.l3(T)),
            "EASE": lambda: T.collect(cm.ease(T, 100.0)),
            "ALS": lambda: T.collect(cm.als(T, 20)),
            "BPR": lambda: T.collect(cm.bpr(T, 40)),
            "LightGCN": lambda: T.collect(cm.lightgcn(T)),
            "NMF": lambda: T.collect(cm.nmf(T, 20)),
            "SVD": lambda: T.collect(cm.svd(T, 20)),
            "Mined substitution": lambda: T.collect(cm.mined_substitution(T)),
            "Atom2Vec": lambda: T.collect(cm.atom2vec(T)),
            "Neighbor count": lambda: cm.neighbor_count(T),
            "Kernel density": lambda: cm.kernel_density(S, Z, 1.0),
            "Pair frequencies": lambda: cm.presence(S, Z)[1],
            "Independent parts": lambda: cm.presence(S, Z)[0],
            "Latent classes": lambda: cm.latent_classes(S, Z),
            "Boltzmann machine": lambda: cm.boltzmann_machine(S, Z),
            "PCA reconstruction": lambda: cm.pca_reconstruction(S, Z),
            "Boosted trees": lambda: cm.boosted_trees(S, Z),
            "Neural network": lambda: cm.neural_network(S, Z, fractions=W.formula),
        }
    )
    if W.formula:

        def smact():
            c = cm.neighbor_count(T)
            o = np.argsort(-c, kind="stable")[:15000]
            v = np.zeros(len(Z))
            v[o] = chem.smact_valid(Z[o], W.parts)
            return v * 1e6 + c

        F.update(
            {
                "Tucker decomposition": lambda: cm.tucker(S, Z, 5),
                "SMACT": smact,
                "Ionic substitution": lambda: T.collect(chem.ionic_substitution(T, W.parts)),
                "mat2vec": lambda: T.collect(chem.mat2vec_similarity(T, W.parts)),
                "SynthNN": lambda: chem.synthnn(Z, W.parts),
                "CGNF": lambda: chem.cgnf(Z, W.parts),
            }
        )
    return F


SELECTED = (
    "Gap voting",
    "Evidence weights",
    "L3",
    "EASE",
    "ALS",
    "Neighbor count",
    "Mined substitution",
    "Kernel density",
)


def compare(name, seed, n=None, only=None, tag="comparison"):
    """Compare the methods on one random list."""
    n = n or SIZE[name]
    W = dataset(name)
    S, tr = W.draw(seed, n)
    g = gv.GapVote(seed=seed).fit(S, allowed=W.is_valid)
    Z = g.Z
    y = W.is_correct(Z, tr)
    T = cm.Table(S, Z)
    res = {}
    for k, f in methods(W, S, Z, T, g).items():
        if only and k not in only:
            continue
        s = np.nan_to_num(np.asarray(f(), float), nan=-1e9)
        res[k] = dict(precision=ds.precision_at(s, y, KS), ap=gv.average_precision(s, y))
    dump(
        f"{tag}_{name}_{n}_{seed}",
        dict(
            list=name,
            seed=seed,
            n=n,
            candidates=len(Z),
            min_votes=g.min_votes,
            correct=int(y.sum()),
            random_choice=float(y.mean()),
            pool_size=int(W.pool.sum()),
            differences=[len(L.key) for L in g.differences],
            recurring=[int((L.count >= 2).sum()) for L in g.differences],
            votes=int(g.model.AZ.nnz),
            validation=validation_summary(g),
            results=res,
        ),
    )


def historical(year):
    """Compare the methods on the compounds recorded up to a year. Known compounds without a year are excluded."""
    W = dataset("compounds")
    yr = W.q["year"]
    L_ = W.pool & (yr > 0) & (yr <= year)
    S = W.X[L_]
    later = {int(h): int(a) for h, a in zip(W.h[yr > year], yr[yr > year])}
    excluded = np.setdiff1d(W.h[yr <= year], diff.hash_entries(S, W.r))
    allowed = lambda Z: W.is_valid(Z) & ~np.isin(diff.hash_entries(Z, W.r), excluded)
    g = gv.GapVote(seed=1, repeats=2 if len(S) < 9000 else 1).fit(S, allowed=allowed)
    Z = g.Z
    hz = diff.hash_entries(Z, W.r)
    found = np.array([later.get(int(h), 0) for h in hz])
    y = found > 0
    T = cm.Table(S, Z)
    res = {}
    F = methods(W, S, Z, T, g)
    for k, f in F.items():
        if k in ("LightGCN", "Boltzmann machine", "Neural network"):
            continue
        s = np.nan_to_num(np.asarray(f(), float), nan=-1e9)
        res[k] = dict(precision=ds.precision_at(s, y, KS), ap=gv.average_precision(s, y))
    o = np.argsort(-g.score, kind="stable")
    dump(
        f"historical_{year}",
        dict(
            year=year,
            n=len(S),
            later=len(later),
            candidates=len(Z),
            correct=int(y.sum()),
            random_choice=float(y.mean()),
            validation=validation_summary(g),
            results=res,
        ),
    )
    np.savez_compressed(
        f"{OUT}/historical_{year}.npz",
        Z=Z[o[:5000]],
        score=g.score[o[:5000]],
        year_recorded=found[o[:5000]],
    )


def differences(name, top=4000):
    """Most frequent differences of a list."""
    W = dataset(name)
    S = W.X[W.pool]
    r = np.random.default_rng(1)
    S = S[r.permutation(len(S))[: dict(compounds=12000, characters=12000, metabolites=3000)[name]]]
    L = diff.Differences(S)
    w = diff.evidence_weight(L)
    o = np.argsort(-L.count, kind="stable")
    txt = lambda v: " ".join(f"{W.parts[j]}{abs(int(v[j]))}" for j in np.nonzero(v)[0])
    half = len(L.key) // 2
    oo = [i for i in o if i < half][:top]
    rows = [
        dict(
            add=txt(np.maximum(L.D[i], 0)),
            remove=txt(np.minimum(L.D[i], 0)),
            count=int(L.count[i]),
            opportunities=int(L.opportunities[i]),
            opportunities_reverse=int(L.opportunities[i + half]),
            support=float(L.support()[i]),
            weight=float(w[i]),
        )
        for i in oo
    ]
    d = dict(list=name, n=len(S), differences=int(half), rows=rows)
    if name == "compounds":
        D = L.D
        one = ((D > 0).sum(1) == 1) & ((D < 0).sum(1) == 1) & (D.max(1) == -D.min(1))
        a = np.argmin(D[one], 1)
        b = np.argmax(D[one], 1)
        n_ = np.zeros((len(W.parts),) * 2)
        np.add.at(n_, (a, b), L.count[one])
        B = (S > 0).astype(np.float32)
        pres = B.sum(0)
        np.savez_compressed(
            f"{OUT}/differences_compounds.npz",
            count=n_,
            present=pres,
            parts=np.array(W.parts),
            sizes=L.count[:half],
            n=len(S),
        )
    else:
        np.savez_compressed(f"{OUT}/differences_{name}.npz", sizes=L.count[:half])
    dump(f"differences_{name}", d)


def all_compounds(limit=300000):
    """Candidates from the list of all compounds, with energies above the convex hull from the Materials Project."""
    import pandas as pd
    from pymatgen.core import Composition

    W = dataset("compounds")
    S = W.X[W.pool]
    excluded = np.setdiff1d(W.h, diff.hash_entries(S, W.r))
    g = gv.GapVote(seed=1, repeats=1, limit=limit).fit(
        S, allowed=lambda Z: W.is_valid(Z) & ~np.isin(diff.hash_entries(Z, W.r), excluded)
    )
    Z = g.Z
    o = np.argsort(-g.score, kind="stable")
    q = pd.read_csv(f"{os.path.dirname(HERE)}/source/synthnn/Datasets/roost_MP_ehull_preds.csv").dropna(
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
    np.savez_compressed(f"{OUT}/all_compounds.npz", Z=Z[o[:5000]], score=g.score[o], ehull=eh[o], n=len(S))
    dump(
        "all_compounds",
        dict(
            n=len(S),
            candidates=len(Z),
            validation=validation_summary(g),
            with_energy=int(np.isfinite(eh).sum()),
        ),
    )


if __name__ == "__main__":
    t = time.time()
    a = sys.argv[1:]
    if a[0] == "comparison":
        [
            compare(a[1], int(s))
            for s in a[2].split(",")
            if not os.path.exists(f"{OUT}/comparison_{a[1]}_{SIZE[a[1]]}_{s}.json")
        ]
    elif a[0] == "length":
        [
            compare(a[1], int(s), int(a[2]), SELECTED, "length")
            for s in a[3].split(",")
            if not os.path.exists(f"{OUT}/length_{a[1]}_{a[2]}_{s}.json")
        ]
    elif a[0] == "historical":
        [historical(int(y)) for y in a[1].split(",")]
    elif a[0] == "differences":
        [differences(x) for x in a[1].split(",")]
    elif a[0] == "all_compounds":
        all_compounds()
    print(a, round(time.time() - t), "s")
