"""Datasets from the public source files.

prepare_data.py SOURCE OUTPUT"""

import sys, os, re, csv, glob, io, zipfile, collections, warnings, numpy as np, pandas as pd

warnings.filterwarnings("ignore")
SRC, OUT = sys.argv[1:3]
os.makedirs(OUT, exist_ok=True)


def save(name, X, parts, **k):
    np.savez_compressed(f"{OUT}/{name}.npz", X=X.astype(np.int16), parts=np.array(parts), **k)
    print(name, X.shape, {a: getattr(b, "shape", b) for a, b in k.items()})


def matrix(dicts, reduce=True):
    E = sorted({a for p in dicts for a in p})
    ix = {e: i for i, e in enumerate(E)}
    M = np.zeros((len(dicts), len(E)), int)
    for i, p in enumerate(dicts):
        for a, b in p.items():
            M[i, ix[a]] += b
    if reduce:
        g = np.gcd.reduce(M, axis=1)
        M = M // np.maximum(g, 1)[:, None]
    return M, E


simple_formula = lambda f: {a: int(b or 1) for a, b in re.findall(r"([A-Z][a-z]?)(\d*)", f)}


def compounds():
    """Formulas of the Inorganic Crystal Structure Database and of the Materials Project, published with SynthNN."""
    from pymatgen.core import Composition

    def full(fs):
        out = []
        for f in fs:
            try:
                out.append({k: int(round(v)) for k, v in Composition(f).as_dict().items()})
            except Exception:
                pass
        return out

    d = f"{SRC}/synthnn/Datasets"
    M, E = matrix(full([l.split()[1] for l in open(f"{d}/icsd_mpids_unique_shuffled.txt") if l.strip()]))
    save("icsd", np.unique(M, axis=0), E)
    M, E = matrix(full(pd.read_csv(f"{d}/roost_MP_ehull_preds.csv").composition.dropna().astype(str)))
    save("crystals", np.unique(M, axis=0), E)


def dated():
    """Formulas of MPTS-52 with the year of the first record."""
    T = pd.concat(
        [pd.read_csv(f"{SRC}/mpts_52/{s}.csv", usecols=["year", "cif"]) for s in ("train", "val", "test")]
    )
    fs = [re.search(r"_chemical_formula_sum\s+'?([^'\n]+)'?", c).group(1).replace(" ", "") for c in T.cif]
    M, E = matrix([simple_formula(f) for f in fs])
    U, inv = np.unique(M, axis=0, return_inverse=True)
    y = np.full(len(U), 9999)
    np.minimum.at(y, inv.ravel(), T.year.values)
    save("dated", U, E, year=y)


def metabolites():
    """Neutral formulas of the biochemical compounds in ModelSEED."""
    ds = []
    keep = set("C H N O P S F Cl Br I".split())
    for f in sorted(glob.glob(f"{SRC}/modelseed/Biochemistry/compound_[0-9][0-9].tsv")):
        for r in csv.DictReader(open(f), delimiter="\t", quoting=csv.QUOTE_NONE):
            fm, ch = r.get("formula") or "null", r.get("charge") or "0"
            if fm == "null" or not re.fullmatch(r"([A-Z][a-z]?\d*)+", fm):
                continue
            p = simple_formula(fm)
            if not set(p) <= keep or "C" not in p:
                continue
            try:
                h = p.get("H", 0) - int(ch)
            except ValueError:
                continue
            if h < 0 or p["C"] > 60:
                continue
            p["H"] = h
            ds.append({a: b for a, b in p.items() if b})
    M, E = matrix(ds, reduce=False)
    save("metabolites", np.unique(M, axis=0), E)


OPS = {
    "⿰": 2,
    "⿱": 2,
    "⿲": 3,
    "⿳": 3,
    "⿴": 2,
    "⿵": 2,
    "⿶": 2,
    "⿷": 2,
    "⿸": 2,
    "⿹": 2,
    "⿺": 2,
    "⿻": 2,
}


def characters():
    """Arrangement and basic components of every character, with the position of each component."""
    ids = {}
    for l in open(f"{SRC}/cjkvi/ids.txt", encoding="utf8"):
        if l.startswith("#"):
            continue
        c = l.rstrip("\n").split("\t")
        ids[c[1]] = re.sub(r"\[.*?\]", "", c[2])

    def tree(s, i=0):
        if s[i] in OPS:
            j, ch = i + 1, []
            for _ in range(OPS[s[i]]):
                t, j = tree(s, j)
                ch.append(t)
            return (s[i], ch), j
        return s[i], i + 1

    memo = {}

    def leaves(t, depth=0):
        if isinstance(t, tuple):
            return [x for c in t[1] for x in leaves(c, depth)]
        if t in memo:
            return memo[t]
        d = ids.get(t, t)
        if d == t or depth > 12:
            memo[t] = [t]
            return memo[t]
        try:
            r = leaves(tree(d)[0], depth + 1)
        except IndexError:
            r = [t]
        memo[t] = r
        return r

    ds, ch = [], []
    for c, s in ids.items():
        o = ord(c)
        if not (0x4E00 <= o <= 0x9FFF or 0x3400 <= o <= 0x4DBF or 0x20000 <= o <= 0x2FFFF) or s == c:
            continue
        try:
            t, j = tree(s)
        except IndexError:
            continue
        if not isinstance(t, tuple) or j != len(s):
            continue
        p = collections.Counter()
        p[t[0]] += 1
        for slot, x in enumerate(t[1]):
            for y in leaves(x):
                p[f"{y}{slot + 1}"] += 1
        ds.append(p)
        ch.append(o)
    M, E = matrix(ds, reduce=False)
    U, f = np.unique(M, axis=0, return_index=True)
    save("characters", U, E, code=np.array(ch)[f])


def consonants():
    """Consonants of every inventory as feature values."""
    z = zipfile.ZipFile(f"{SRC}/phoible/data/phoible.csv.zip")
    P = pd.read_csv(io.BytesIO(z.read("phoible.csv")), low_memory=False)
    fc = list(P.columns[P.columns.get_loc("tone") :])
    P = P[P.SegmentClass == "consonant"].drop_duplicates(["InventoryID", "Phoneme"])
    V = P.groupby("Phoneme")[fc].first().fillna("0").astype(str)
    keep = [c for c in fc if V[c].nunique() > 1]
    cols = [(c, v) for c in keep for v in sorted(V[c].unique())]
    X = np.stack([(V[c].values == v) for c, v in cols], 1).astype(np.int16)
    u, inv = np.unique(X, axis=0, return_inverse=True)
    inv = inv.ravel()
    rep = {}
    cnt = P.Phoneme.value_counts()
    for i, s in enumerate(V.index):
        if inv[i] not in rep or cnt[s] > cnt[rep[inv[i]]]:
            rep[inv[i]] = s
    sid = {s: inv[i] for i, s in enumerate(V.index)}
    Q = pd.DataFrame(
        dict(
            lang=P.InventoryID.values,
            seg=[sid[s] for s in P.Phoneme],
            iso=P.ISO6393.astype(str).values,
            name=P.LanguageName.astype(str).values,
        )
    ).drop_duplicates(["lang", "seg"])
    codes, uniq = pd.factorize(Q.lang)
    nm = Q.drop_duplicates("lang")
    save(
        "consonants",
        u,
        [f"{c}={v}" for c, v in cols],
        row_lang=codes,
        row_seg=Q.seg.values,
        iso=np.array(list(map(str, nm.iso.values))),
        language=np.array(list(map(str, nm["name"].values))),
        symbol=np.array([rep[i] for i in range(len(u))]),
    )


def crystals():
    """Metadata of the Crystallography Open Database (July 2026)."""
    import fsspec, pyarrow.parquet as pq

    f = fsspec.filesystem("https").open(
        "https://huggingface.co/datasets/LMucko/crystallography-open-database/resolve/main/cod_full.parquet",
        block_size=2**20,
        cache_type="none",
    )
    p = pq.ParquetFile(f)
    pd.concat(
        [
            p.read_row_group(
                i, columns=["file", "year", "formula", "mineral", "journal", "method", "status", "doi"]
            ).to_pandas()
            for i in range(p.metadata.num_row_groups)
        ]
    ).to_parquet(f"{OUT}/cod_meta.parquet")


def recorded():
    """Compounds of all four collections, with the year of the first record (0 for compounds without a year)."""
    if not os.path.exists(f"{OUT}/cod_meta.parquet"):
        crystals()
    q = np.load(f"{OUT}/icsd.npz")
    parts = [str(p) for p in q["parts"]]
    ix = {e: i for i, e in enumerate(parts)}

    def rows(ds):
        X = np.zeros((len(ds), len(parts)), np.int64)
        ok = np.ones(len(ds), bool)
        for i, p in enumerate(ds):
            for a, b in p.items():
                if a in ix:
                    X[i, ix[a]] += b
                else:
                    ok[i] = False
        return X, ok

    d = np.load(f"{OUT}/dated.npz")
    dp = [str(p) for p in d["parts"]]
    X1, k1 = rows([{dp[j]: int(x[j]) for j in np.nonzero(x)[0]} for x in d["X"]])
    c = pd.read_csv(f"{SRC}/cgnf/id_prop.csv", header=None)
    X2, k2 = rows(
        [
            {a: int(round(float(b or 1))) for a, b in re.findall(r"([A-Z][a-z]?)([\d.]*)", f)}
            for f in c[c[1] == 1][0]
        ]
    )
    C = pd.read_parquet(f"{OUT}/cod_meta.parquet")
    memo = {}

    def parse(f):
        if f in memo:
            return memo[f]
        p = {}
        for t in f.strip("- ").split():
            m = re.fullmatch(r"([A-Z][a-z]?)([\d.]*)", t)
            try:
                e = "H" if m[1] in ("D", "T") else m[1]
                p[e] = p.get(e, 0) + float(m[2] or 1)
            except (TypeError, ValueError):
                p = None
                break
        if not p or any(abs(v - round(v)) > 1e-6 or v <= 0 for v in p.values()) or ("C" in p and "H" in p):
            p = None
        else:
            p = {a: int(round(b)) for a, b in p.items()}
        memo[f] = p
        return p

    C["p"] = [parse(f) for f in C.formula.fillna("")]
    C = C[C.p.notna() & (C.method != "theoretical") & (C.status != "retracted")]
    X3, k3 = rows(C.p.tolist())
    A = np.concatenate([q["X"].astype(np.int64), X1[k1], X2[k2], X3[k3]])
    y = np.concatenate(
        [
            np.full(len(q["X"]), np.nan),
            d["year"][k1].astype(float),
            np.full(k2.sum(), np.nan),
            C.year.values[k3].astype(float),
        ]
    )
    src = np.concatenate(
        [np.full(len(q["X"]), 1), np.full(k1.sum(), 2), np.full(k2.sum(), 4), np.full(k3.sum(), 8)]
    )
    A = A // np.gcd.reduce(A, axis=1)[:, None]
    k = A.max(1) < 30000
    A, y, src = A[k], y[k], src[k]
    U, inv = np.unique(A, axis=0, return_inverse=True)
    inv = inv.ravel()
    year = np.full(len(U), np.inf)
    np.fmin.at(year, inv, np.where(np.isnan(y), np.inf, y))
    mask = np.zeros(len(U), int)
    np.bitwise_or.at(mask, inv, src)
    year[np.isinf(year)] = 0
    save("compounds", U, parts, year=year.astype(int), source=mask)


if __name__ == "__main__":
    for f in (
        sys.argv[3].split(",")
        if len(sys.argv) > 3
        else "compounds dated metabolites characters consonants recorded".split()
    ):
        globals()[f]()
