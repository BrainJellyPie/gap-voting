"""Competing methods that use the list alone.

Path, matrix and substitution methods use a matrix with one row for each environment (an entry without one of its
blocks) and one column for each block (a part together with its count). The score of a candidate combines the scores of
its blocks, and a higher score marks a more likely candidate."""

import sys
import os
import numpy as np
import scipy.sparse as sp
import warnings

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import differences as diff


class Table:
    """Matrix of environments and blocks of a list, and the blocks of the candidates."""

    def __init__(s, X, Z, seed=11):
        s.r = diff.hash_constants(X.shape[1], seed)
        s.n = len(X)
        d = X.shape[1]

        def cells(Y):
            h = diff.hash_entries(Y, s.r)
            i, j = np.nonzero(Y)
            c = Y[i, j].astype(np.int64)
            return i, j * 1000 + c, h[i] - c.astype(np.uint64) * s.r[j]

        i, it, env = cells(X)
        s.items, a = np.unique(it, return_inverse=True)
        s.envs, e = np.unique(env, return_inverse=True)
        s.A = sp.csr_matrix((np.ones(len(a), np.float32), (e, a)), shape=(len(s.envs), len(s.items)))
        s.A.data[:] = 1
        s.item_part = s.items // 1000
        zi, zt, ze = cells(Z)
        p = np.minimum(np.searchsorted(s.items, zt), len(s.items) - 1)
        q = np.minimum(np.searchsorted(s.envs, ze), len(s.envs) - 1)
        ok = (s.items[p] == zt) & (s.envs[q] == ze)
        s.zi, s.zp, s.ze, s.nz = zi[ok], p[ok], q[ok], len(Z)

    def collect(s, M, how="sum"):
        """Combine the scores of the blocks of each candidate."""
        v = M[s.ze, s.zp]
        if how == "sum":
            return np.bincount(s.zi, v, minlength=s.nz)
        out = np.full(s.nz, -1e9)
        np.maximum.at(out, s.zi, v)
        return out

    def max_over_parents(s, W):
        """Highest similarity to the blocks that are listed with the same environment."""
        A = s.A
        out = np.zeros((A.shape[0], W.shape[1]), np.float32)
        for e in range(A.shape[0]):
            out[e] = W[A.indices[A.indptr[e] : A.indptr[e + 1]]].max(0)
        return out


def part_similarity(T, k=20):
    """Number of environments that two blocks share."""
    C_ = np.asarray((T.A.T @ T.A).todense(), float)
    return C_


def neighbor_count(T):
    """Number of blocks that occur with the environment."""
    return T.collect(np.repeat(np.asarray(T.A.sum(1)), T.A.shape[1], 1).astype(np.float32))


def l3(T):
    """Paths of length three with degree normalization (Kovacs et al. 2019)."""
    A = T.A
    ke = np.asarray(A.sum(1)).ravel()
    kp = np.asarray(A.sum(0)).ravel()
    W = sp.diags(kp**-0.5) @ A.T @ sp.diags(ke**-0.5) @ A
    return np.asarray((A @ W).todense(), np.float32)


def ease(T, penalty=10.0):
    """Linear autoencoder (Steck 2019)."""
    P = np.linalg.inv(part_similarity(T) + penalty * np.eye(T.A.shape[1]))
    B = -P / np.diag(P)[None]
    np.fill_diagonal(B, 0)
    return np.asarray(T.A @ B, np.float32)


def atom2vec(T, k=20):
    """Cosine similarity of Atom2Vec vectors (Zhou et al. 2018)."""
    S = part_similarity(T)
    q = np.sqrt(np.diag(S)) + 1e-9
    w, V = np.linalg.eigh(S / q[:, None] / q[None])
    V = V[:, -k:] * np.sqrt(np.maximum(w[-k:], 0))
    V /= np.linalg.norm(V, axis=1, keepdims=True) + 1e-9
    W = V @ V.T
    np.fill_diagonal(W, 0)
    return T.max_over_parents(W.astype(np.float32))


def mined_substitution(T):
    """Log ratio of common environments, after Hautier et al. (2011)."""
    S = part_similarity(T)
    f = np.diag(S) + 0.5
    W = np.log((S - np.diag(np.diag(S)) + 0.05) / (np.outer(f, f) / f.sum() + 0.05))
    np.fill_diagonal(W, 0)
    return T.max_over_parents(W.astype(np.float32))


def nmf(T, k=40, seed=0):
    """Nonnegative matrix factorization (Seko et al. 2018)."""
    from sklearn.decomposition import NMF

    m = NMF(k, init="nndsvda", max_iter=200, random_state=seed, tol=1e-3)
    U = m.fit_transform(T.A)
    return (U @ m.components_).astype(np.float32)


def svd(T, k=40):
    """Singular value decomposition."""
    from scipy.sparse.linalg import svds

    U, s, V = svds(T.A.astype(float), k=min(k, min(T.A.shape) - 1), random_state=0)
    return ((U * s) @ V).astype(np.float32)


def als(T, k=40, reg=0.05, alpha=10.0, seed=0):
    """Alternating least squares (Hu et al. 2008)."""
    from implicit.cpu.als import AlternatingLeastSquares

    m = AlternatingLeastSquares(
        factors=k, regularization=reg, alpha=alpha, iterations=20, random_state=seed, num_threads=2
    )
    m.fit(T.A.tocsr(), show_progress=False)
    return m.user_factors @ m.item_factors.T


def bpr(T, k=40, seed=0, it=200):
    """Bayesian personalized ranking (Rendle et al. 2009)."""
    from implicit.cpu.bpr import BayesianPersonalizedRanking

    m = BayesianPersonalizedRanking(factors=k, iterations=it, random_state=seed, num_threads=1)
    m.fit(T.A.tocsr(), show_progress=False)
    return m.user_factors @ m.item_factors.T


def lightgcn(T, k=40, layers=3, epochs=150, lr=0.02, reg=1e-4, seed=0):
    """LightGCN (He et al. 2020)."""
    import torch

    torch.manual_seed(seed)
    torch.set_num_threads(2)
    A = T.A.tocoo()
    nu, ni = A.shape
    du = np.asarray(T.A.sum(1)).ravel()
    di = np.asarray(T.A.sum(0)).ravel()
    v = torch.tensor((du[A.row] * di[A.col]) ** -0.5, dtype=torch.float32)
    r, c = torch.tensor(A.row, dtype=torch.long), torch.tensor(A.col, dtype=torch.long)
    M = torch.sparse_coo_tensor(torch.stack([r, c]), v, (nu, ni)).coalesce()
    Mt = torch.sparse_coo_tensor(torch.stack([c, r]), v, (ni, nu)).coalesce()
    E = torch.nn.Parameter(torch.randn(nu, k) * 0.1)
    F = torch.nn.Parameter(torch.randn(ni, k) * 0.1)
    opt = torch.optim.Adam([E, F], lr)

    def prop():
        e, f = E, F
        se, sf = e, f
        for _ in range(layers):
            e, f = torch.sparse.mm(M, f), torch.sparse.mm(Mt, e)
            se = se + e
            sf = sf + f
        return se / (layers + 1), sf / (layers + 1)

    for _ in range(epochs):
        e, f = prop()
        ng = torch.randint(0, ni, (len(r),))
        x = (e[r] * f[c]).sum(1) - (e[r] * f[ng]).sum(1)
        loss = -torch.nn.functional.logsigmoid(x).mean() + reg * (
            E[r].pow(2).sum() + F[c].pow(2).sum() + F[ng].pow(2).sum()
        ) / len(r)
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        e, f = prop()
        return (e @ f.T).numpy()


def pattern_term(X, Z):
    """Log frequency of the pattern of counts."""

    def key(Y):
        m = int((Y > 0).sum(1).max())
        s = -np.sort(-Y.astype(np.int64), 1)[:, : max(m, 1)]
        return s

    a, b = key(X), key(Z)
    m = max(a.shape[1], b.shape[1])
    r = diff.hash_constants(m, 3)
    f = lambda s: diff.hash_entries(np.pad(s, ((0, 0), (0, m - s.shape[1]))), r)
    u, c = np.unique(f(a), return_counts=True)
    h = f(b)
    p = np.minimum(np.searchsorted(u, h), len(u) - 1)
    return np.log((np.where(u[p] == h, c[p], 0) + 0.1) / len(X))


def presence(X, Z, chunk=200000):
    """Scores of the models of independent parts and of pair frequencies."""
    B = (X > 0).astype(np.float64)
    n = len(X)
    f = B.sum(0) + 0.5
    lf = np.log(f / n)
    P_ = np.log((B.T @ B + 0.1) * n / np.outer(f, f))
    np.fill_diagonal(P_, 0)
    st = pattern_term(X, Z)
    a = np.empty(len(Z))
    b = np.empty(len(Z))
    for s in range(0, len(Z), chunk):
        Q = (Z[s : s + chunk] > 0).astype(np.float64)
        a[s : s + chunk] = Q @ lf
        b[s : s + chunk] = 0.5 * np.einsum("ij,ij->i", Q @ P_, Q)
    return a + st, a + b + st


def latent_classes(X, Z, K=30, seed=0, chunk=200000):
    """Mixture of Bernoulli distributions."""
    B = (X > 0).astype(np.float64)
    n = len(X)
    r = np.random.default_rng(seed)
    R = r.dirichlet(np.ones(K), n)
    for _ in range(60):
        pi = R.mean(0) + 1e-9
        th = np.clip((R.T @ B + 0.05) / (R.sum(0)[:, None] + 0.1), 1e-6, 1 - 1e-6)
        L = np.log(pi) + B @ np.log(th).T + (1 - B) @ np.log(1 - th).T
        R = np.exp(L - L.max(1, keepdims=True))
        R /= R.sum(1, keepdims=True)
    st = pattern_term(X, Z)
    o = np.empty(len(Z))
    lo = (np.log(th) - np.log(1 - th)).T
    c0 = np.log(pi) + np.log(1 - th).sum(1)
    for s in range(0, len(Z), chunk):
        L = (Z[s : s + chunk] > 0).astype(np.float64) @ lo + c0
        m = L.max(1)
        o[s : s + chunk] = m + np.log(np.exp(L - m[:, None]).sum(1))
    return o + st


def pca_reconstruction(X, Z, k=20, chunk=200000):
    """Negative reconstruction error of a principal component analysis."""
    B = (X > 0).astype(np.float64)
    mu = B.mean(0)
    V = np.linalg.svd(B - mu, full_matrices=False)[2][:k]
    st = pattern_term(X, Z)
    o = np.empty(len(Z))
    for s in range(0, len(Z), chunk):
        Q = (Z[s : s + chunk] > 0) - mu
        o[s : s + chunk] = -((Q - (Q @ V.T) @ V) ** 2).sum(1)
    return o + 0.3 * st


def unlabeled_examples(X, Z, m, seed):
    """Random candidates as unlabeled examples."""
    r = np.random.default_rng(seed)
    return Z[r.choice(len(Z), min(len(Z), m), replace=False)]


def boosted_trees(X, Z, seed=0, chunk=200000):
    """Boosted trees that separate listed entries from unlabeled candidates."""
    import lightgbm as lgb

    V = np.linalg.svd((X > 0) - (X > 0).mean(0), full_matrices=False)[2][:30].T.astype(np.float32)
    fe = lambda Y: np.c_[Y.astype(np.float32), (Y > 0).astype(np.float32) @ V]
    F = unlabeled_examples(X, Z, 5 * len(X), seed)
    m = lgb.LGBMClassifier(
        n_estimators=300, learning_rate=0.05, num_leaves=31, verbose=-1, n_jobs=2, random_state=seed
    ).fit(fe(np.r_[X, F]), np.r_[np.ones(len(X)), np.zeros(len(F))])
    return np.concatenate(
        [m.predict(fe(Z[s : s + chunk]), raw_score=True) for s in range(0, len(Z), chunk)]
    )


def neural_network(X, Z, seed=0, epochs=40, prior=0.05, chunk=200000, fractions=True):
    """Neural network with the layers of SynthNN and a nonnegative risk estimator (Kiryo et al. 2017)."""
    import torch

    torch.manual_seed(seed)
    torch.set_num_threads(2)
    fr = lambda Y: torch.tensor(
        Y / np.maximum(Y.sum(1, keepdims=True), 1) if fractions else np.log1p(Y), dtype=torch.float32
    )
    P_, U = fr(X), fr(unlabeled_examples(X, Z, 10 * len(X), seed))
    d = X.shape[1]
    net = torch.nn.Sequential(
        torch.nn.Linear(d, 30, bias=False),
        torch.nn.Linear(30, 60),
        torch.nn.Tanh(),
        torch.nn.Linear(60, 60),
        torch.nn.Tanh(),
        torch.nn.Linear(60, 1),
    )
    opt = torch.optim.Adam(net.parameters(), 2e-3)
    ls = torch.nn.functional.softplus
    for ep in range(epochs):
        p = torch.randperm(len(U))
        q = torch.randint(0, len(P_), (len(U),))
        for s in range(0, len(U), 2048):
            a, b = net(P_[q[s : s + 2048]])[:, 0], net(U[p[s : s + 2048]])[:, 0]
            rn = ls(b).mean() - prior * ls(a).mean()
            loss = prior * ls(-a).mean() + torch.clamp(rn, min=0)
            opt.zero_grad()
            loss.backward()
            opt.step()
    with torch.no_grad():
        return np.concatenate([net(fr(Z[s : s + chunk]))[:, 0].numpy() for s in range(0, len(Z), chunk)])


def kernel_density(X, Z, h=1.0, chunk=4000):
    """Gaussian kernel density on the vectors of counts."""
    A = X[:, X.sum(0) > 0].astype(np.float32)
    B = Z[:, X.sum(0) > 0].astype(np.float32)
    a2 = (A**2).sum(1)
    o = np.empty(len(Z))
    for s in range(0, len(Z), chunk):
        D = (B[s : s + chunk] ** 2).sum(1)[:, None] + a2[None] - 2 * B[s : s + chunk] @ A.T
        m = D.min(1)
        o[s : s + chunk] = -m / (2 * h * h) + np.log(np.exp(-(D - m[:, None]) / (2 * h * h)).sum(1))
    return o


def boltzmann_machine(X, Z, k=60, seed=0, chunk=200000):
    """Restricted Boltzmann machine."""
    from sklearn.neural_network import BernoulliRBM

    m = BernoulliRBM(k, learning_rate=0.05, batch_size=20, n_iter=60, random_state=seed).fit(
        (X > 0).astype(np.float32)
    )
    st = pattern_term(X, Z)
    return (
        np.concatenate(
            [-m._free_energy((Z[s : s + chunk] > 0).astype(np.float32)) for s in range(0, len(Z), chunk)]
        )
        + st
    )


def tucker(X, Z, rank=10):
    """Tucker decomposition of one tensor for each stoichiometric pattern (Seko et al. 2018)."""
    d = X.shape[1]

    def typ(Y):
        o = np.argsort(-(Y.astype(np.int64) * 1000 + np.arange(d)[::-1]), axis=1, kind="stable")[:, :3]
        v = np.take_along_axis(Y, o, 1).astype(np.int64)
        return o, v

    ox, vx = typ(X)
    oz, vz = typ(Z)
    kx = vx @ [10**6, 10**3, 1]
    kz = vz @ [10**6, 10**3, 1]
    bad = (Z > 0).sum(1) > 3
    out = np.zeros(len(Z))
    keep = (X > 0).sum(1) <= 3
    for t in np.unique(kx[keep]):
        i = np.nonzero((kx == t) & keep)[0]
        j = np.nonzero((kz == t) & ~bad)[0]
        if len(i) < 3 or len(j) == 0:
            continue
        v = vx[i[0]]
        m = int((v > 0).sum())
        idx = [ox[i, c] for c in range(m)]
        T = np.zeros((d,) * m, np.float32)
        T[tuple(idx)] = 1
        for a in range(m):
            for b in range(a + 1, m):
                if v[a] == v[b]:
                    T = np.maximum(T, np.swapaxes(T, a, b))
        Us = []
        for a in range(m):
            M = np.moveaxis(T, a, 0).reshape(d, -1)
            w, V = np.linalg.eigh(M @ M.T)
            Us.append(V[:, -rank:])
        C_ = T
        for a in range(m):
            C_ = np.moveaxis(np.tensordot(Us[a].T, C_, (1, a)), 0, a)
        for a in range(m):
            C_ = np.moveaxis(np.tensordot(Us[a], C_, (1, a)), 0, a)
        out[j] = C_[tuple(oz[j, c] for c in range(m))]
    return out
