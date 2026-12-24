"""Recurring differences in a list of entries.

An entry is a vector that counts its parts. The difference between two entries removes some parts and adds others,
and a difference recurs when at least two pairs of entries show it. A candidate is an unlisted entry that recurring
differences connect with listed entries. The loops over all pairs of entries are in differences.c."""

import ctypes as C, os, numpy as np

_L = C.CDLL(os.path.join(os.path.dirname(os.path.abspath(__file__)), "libdifferences.so"))
u64, i32, i64p, f32 = np.uint64, np.int32, np.int64, np.float32
P = lambda a: a.ctypes.data_as(C.c_void_p)
for f, t in dict(
    recurring_differences=C.c_int64,
    supporting_pairs=C.c_int64,
    single_votes=C.c_int64,
    candidates=C.c_int64,
    voting_entries=C.c_int64,
    map_new=C.c_void_p,
).items():
    getattr(_L, f).restype = t


def hash_constants(d, seed=0):
    """One random odd integer for each kind of part."""
    return np.random.default_rng(seed).integers(1, 2**63 - 1, size=d, dtype=u64) * u64(2) + u64(1)


def hash_entries(X, r, chunk=200000):
    """Linear hash of every entry. The hash of a difference is the difference of the hashes."""
    out = np.empty(len(X), u64)
    for s in range(0, len(X), chunk):
        out[s : s + chunk] = (X[s : s + chunk].astype(np.int64).astype(u64) * r[None]).sum(1, dtype=u64)
    return out


def sparse(X):
    r, c = np.nonzero(X)
    return (
        np.searchsorted(r, np.arange(len(X) + 1)).astype(np.int64),
        c.astype(i32).copy(),
        X[r, c].astype(i32).copy(),
    )


class HashMap:
    def __init__(s, k, w):
        k = np.ascontiguousarray(k, u64)
        w = np.ascontiguousarray(w, f32)
        s.p = C.c_void_p(_L.map_new(P(k), P(w), C.c_int64(len(k))))

    def __del__(s):
        try:
            _L.map_free(s.p)
        except Exception:
            pass

    def get(s, k):
        k = np.ascontiguousarray(k, u64)
        o = np.empty(len(k), f32)
        _L.map_get(s.p, P(k), C.c_int64(len(k)), P(o))
        return o


def contain(yk, X, r):
    p, i, v = sparse(X)
    yk = np.ascontiguousarray(yk, u64)
    o = np.empty(len(yk), i32)
    _L.contain(P(yk), C.c_int64(len(yk)), P(r), P(p), P(i), P(v), C.c_int64(len(X)), P(o))
    return o


def containing_entries(Y, X, r):
    """Number of listed entries that contain each row of Y."""
    k = hash_entries(Y, r)
    u, f, inv = np.unique(k, return_index=True, return_inverse=True)
    cost = np.prod(X.astype(float) + 1, axis=1).sum()
    if cost < 2e7:
        return contain(u, X, r)[inv.ravel()]
    p, i, v = sparse(Y[f])
    o = np.empty(len(u), i32)
    _L.contain_direct(
        P(p),
        P(i),
        P(v),
        C.c_int64(len(u)),
        P(np.ascontiguousarray(X, np.int16)),
        C.c_int64(len(X)),
        C.c_int64(X.shape[1]),
        P(o),
    )
    return o[inv.ravel()]


def simple_exchanges(X, r, h):
    """Pairs of listed entries that are equal after the removal of one kind of part from each entry."""
    i, j = np.nonzero(X)
    e = h[i] - X[i, j].astype(np.int64).astype(u64) * r[j]
    o = np.argsort(e, kind="stable")
    e, i = e[o], i[o]
    st = np.r_[0, np.nonzero(np.diff(e))[0] + 1, len(e)]
    A, B = [], []
    for s, t in zip(st[:-1], st[1:]):
        if t - s > 1:
            u, v = np.triu_indices(t - s, 1)
            A.append(i[s:t][u])
            B.append(i[s:t][v])
    return (np.concatenate(A), np.concatenate(B)) if A else (np.zeros(0, int), np.zeros(0, int))


class Differences:
    """All recurring differences of a list, in both directions."""

    def __init__(s, X, cmin=2, seed=0, max_differences=None, single=True, keep=True, chunk=400000):
        X = np.ascontiguousarray(X, np.int16)
        n, d = X.shape
        s.X, s.n, s.d = X, n, d
        s.r = hash_constants(d, seed)
        s.h = hash_entries(X, s.r)
        cap = int(min(4e7, max(2e6, n * 400)))
        k, c, a, b = np.empty(cap, u64), np.empty(cap, i32), np.empty(cap, i32), np.empty(cap, i32)
        parts = max(8, int(n * n / 2 / 4e6))
        m = _L.recurring_differences(
            P(s.h), C.c_int64(n), C.c_int(cmin), C.c_int(parts), P(k), P(c), P(a), P(b), C.c_int64(cap)
        )
        s.found = int(m)
        m = min(m, cap)
        k, c, a, b = k[:m], c[:m], a[:m], b[:m]
        if single:
            a1, b1 = simple_exchanges(X, s.r, s.h)
            q = s.h[b1] - s.h[a1]
            fl = (u64(0) - q) < q
            q = np.where(fl, u64(0) - q, q)
            a1, b1 = np.where(fl, b1, a1), np.where(fl, a1, b1)
            q, f = np.unique(q, return_index=True)
            z = np.isin(q, k, invert=True)
            k = np.concatenate([k, q[z]])
            c = np.concatenate([c, np.ones(z.sum(), i32)])
            a = np.concatenate([a, a1[f][z].astype(i32)])
            b = np.concatenate([b, b1[f][z].astype(i32)])
        o = np.lexsort((k, -c))
        o = o[:max_differences] if max_differences else o
        k, c, a, b = k[o], c[o], a[o], b[o]
        Q = []
        Ds = []
        for t in range(0, max(len(k), 1), chunk):
            D = (X[b[t : t + chunk]] - X[a[t : t + chunk]]).astype(np.int16)
            pos, neg = np.maximum(D, 0), np.maximum(-D, 0)
            Q.append(
                (
                    hash_entries(pos, s.r),
                    hash_entries(neg, s.r),
                    containing_entries(pos, X, s.r),
                    containing_entries(neg, X, s.r),
                    (pos.sum(1) + neg.sum(1)).astype(int),
                )
            )
            keep and Ds.append(D)
        kp, kn, mp, mn, z = (np.concatenate(v) for v in zip(*Q))
        D = np.concatenate(Ds) if keep else None
        s.D = np.concatenate([D, -D]) if keep else None
        s.key = np.concatenate([k, u64(0) - k])
        s.count = np.concatenate([c, c])
        s.opportunities = np.concatenate([mn, mp])
        s.add = np.concatenate([kp, kn])
        s.rem = np.concatenate([kn, kp])
        s.back = np.concatenate([mp, mn])
        s.size = np.concatenate([z, z])
        s.pair = (np.concatenate([a, b]), np.concatenate([b, a]))

    def supporting_pairs(s, cap=None):
        """All pairs of listed entries that show a recurring difference, with the number of listed entries that contain the shared parts."""
        if hasattr(s, "pairs_"):
            return s.pairs_
        cap = int(s.count.sum() // 2 + 10)
        m = HashMap(s.key, np.arange(1, len(s.key) + 1, dtype=f32))
        e, a, b = np.empty(cap, u64), np.empty(cap, i32), np.empty(cap, i32)
        c = _L.supporting_pairs(
            P(s.X), C.c_int64(s.n), C.c_int64(s.d), P(s.h), P(s.r), m.p, P(e), P(a), P(b), C.c_int64(cap)
        )
        assert c <= cap
        e, a, b = e[:c], a[:c], b[:c]
        l = m.get(s.h[b] - s.h[a]).astype(np.int64) - 1
        _, f, i = np.unique(e, return_index=True, return_inverse=True)
        s.pairs_ = dict(
            difference=l,
            a=a,
            b=b,
            frequency=containing_entries(np.minimum(s.X[a[f]], s.X[b[f]]), s.X, s.r)[i.ravel()],
        )
        return s.pairs_

    def support(s, gamma=0.5):
        """Support of every difference: its pairs, each weighted by the frequency of the shared parts to the power -gamma."""
        if gamma == 0:
            return s.count.astype(float)
        w = s.supporting_pairs()
        h = len(s.key) // 2
        n = np.bincount(w["difference"], np.maximum(w["frequency"], 1.0) ** -gamma, minlength=len(s.key))
        return n + np.concatenate([n[h:], n[:h]])


def evidence_weight(L, kappa=30.0, gamma=0.5):
    """Evidence weight -log(1-p) with p = support / (opportunities + kappa)."""
    return (-np.log1p(-np.minimum(L.support(gamma) / (L.opportunities + kappa), 0.999))).astype(f32)


def candidates(L, min_votes=2, limit=200000, cap=40000000):
    """Unlisted entries with at least min_votes votes. The minimum rises until at most `limit` candidates remain."""
    p, i, v = sparse(L.D)
    lk = np.ascontiguousarray(L.key)
    lw = np.ones(len(lk), f32)
    has = HashMap(L.h, np.ones(L.n, f32))
    oz, ol, os_, ov = np.empty(cap, u64), np.empty(cap, i32), np.empty(cap, i32), np.empty(cap, f32)
    c = _L.candidates(
        P(L.X),
        C.c_int64(L.n),
        C.c_int64(L.d),
        P(L.h),
        P(lk),
        P(p),
        P(i),
        P(v),
        P(lw),
        C.c_int64(len(lk)),
        has.p,
        P(oz),
        P(ol),
        P(os_),
        P(ov),
        C.c_int64(cap),
    )
    ov = ov[:c]
    m = min_votes
    while (ov >= m).sum() > limit:
        m += 1
    k = np.nonzero(ov >= m)[0]
    return L.X[os_[k]] + L.D[ol[k]].astype(np.int16), ov[k].astype(int), m


def total_votes(L, w, Z=None, hz=None, src=None, entry_weight=None):
    """Total vote of each entry of Z, with the number of votes and the largest single vote."""
    hz = np.ascontiguousarray(hash_entries(Z, L.r) if hz is None else hz, u64)
    m = HashMap(L.key, w)
    n = len(hz)
    V, K, M = np.empty(n, f32), np.empty(n, i32), np.empty(n, f32)
    hs = L.h if src is None else np.ascontiguousarray(hash_entries(src, L.r))
    t = None if entry_weight is None else np.ascontiguousarray(entry_weight, f32)
    _L.total_votes(
        m.p,
        P(hz),
        C.c_int64(n),
        P(hs),
        P(t) if t is not None else None,
        C.c_int64(len(hs)),
        P(V),
        P(K),
        P(M),
    )
    return V, K, M


def single_votes(L, Z, cap=160000000, src=None):
    """All single votes as candidate, voting entry and difference."""
    hz = np.ascontiguousarray(hash_entries(Z, L.r))
    hs = L.h if src is None else np.ascontiguousarray(hash_entries(src, L.r))
    m = HashMap(L.key, np.arange(1, len(L.key) + 1, dtype=f32))
    z, a, l = np.empty(cap, i32), np.empty(cap, i32), np.empty(cap, i32)
    c = _L.single_votes(
        m.p, P(hz), C.c_int64(len(hz)), P(hs), C.c_int64(len(hs)), P(z), P(a), P(l), C.c_int64(cap)
    )
    assert c <= cap, c
    o = np.lexsort((a[:c], z[:c]))
    return z[:c][o], a[:c][o], l[:c][o]


def voting_entries(L, w, z):
    """Listed entries that vote for one candidate, with the weights of their votes."""
    m = HashMap(L.key, w)
    s, q = np.empty(L.n, i32), np.empty(L.n, f32)
    hz = int(hash_entries(z[None], L.r)[0])
    c = _L.voting_entries(m.p, C.c_uint64(hz), P(L.h), C.c_int64(L.n), P(s), P(q))
    return s[:c].copy(), q[:c].copy()
