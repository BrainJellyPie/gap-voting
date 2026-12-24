"""Gap voting: recurring differences vote for the missing entries of a list.

GapVote().fit(X) takes one row of counts for each listed entry. The result has the candidates (.Z), their total votes
(.score), the total votes with the evidence weights (.votes) and the selected penalty of the fitted weights (.penalty).
"""

import numpy as np, scipy.sparse as sp
from scipy.sparse.linalg import cg, LinearOperator
import differences as diff

f32 = np.float32


def blocks(X):
    """Block representation: one column for every part together with its count."""
    i, j = np.nonzero(X)
    t = j * 1000 + X[i, j].astype(int)
    u, k = np.unique(t, return_inverse=True)
    B = np.zeros((len(X), len(u)), np.int16)
    B[i, k.ravel()] = 1
    return B, u


def as_blocks(X, u):
    """Rows of X in the blocks of a list, and a mark for rows whose blocks all occur in the list."""
    i, j = np.nonzero(X)
    t = j * 1000 + X[i, j].astype(int)
    p = np.minimum(np.searchsorted(u, t), len(u) - 1)
    ok = u[p] == t
    B = np.zeros((len(X), len(u)), np.int16)
    B[i[ok], p[ok]] = 1
    full = np.ones(len(X), bool)
    full[i[~ok]] = False
    return B, full


def matrix(L, Z, full=None, src=None):
    """Matrix with one row for each entry of Z and one column for each difference. An entry of one marks a vote."""
    idx = np.arange(len(Z)) if full is None else np.nonzero(full)[0]
    z, a, l = diff.single_votes(L, Z[idx] if full is not None else Z)
    return sp.csr_matrix((np.ones(len(z), f32), (idx[z], l)), shape=(len(Z), len(L.key)))


def average_precision(score, y):
    """Mean precision at the ranks of all correct candidates."""
    o = np.argsort(-score, kind="stable")
    h = y[o]
    return float((np.cumsum(h)[h] / (np.nonzero(h)[0] + 1)).sum() / max(h.sum(), 1))


class GapVote:
    """Gap voting with the evidence weights or the fitted weights.

    kappa             additional opportunities of every difference
    gamma             exponent for the frequency of the shared parts
    penalties         penalties lambda of the fitted weights, where infinity stands for the evidence weights
    rho               weight of the candidates in the fit
    limit             largest number of candidates
    hidden, repeats   hidden fraction and number of repetitions of the internal validation
    margin            improvement of the average precision that selects the fitted weights"""

    def __init__(
        s,
        kappa=50.0,
        gamma=0.5,
        penalties=(np.inf, 300.0, 100.0),
        rho=0.1,
        limit=200000,
        representations=(0, 1),
        repeats=2,
        hidden=0.2,
        iters=40,
        seed=0,
        margin=1.03,
    ):
        s.margin = margin
        (
            s.kappa,
            s.gamma,
            s.penalties,
            s.rho,
            s.limit,
            s.representations,
            s.repeats,
            s.hidden,
            s.iters,
            s.seed,
        ) = (
            kappa,
            gamma,
            tuple(np.atleast_1d(penalties)),
            rho,
            limit,
            representations,
            repeats,
            hidden,
            iters,
            seed,
        )

    def build(s, X, Z=None, allowed=None):
        """Candidates, votes and evidence weights of a list."""
        X = np.asarray(X, np.int16)
        m = GapVote.__new__(GapVote)
        m.X = X
        L0 = diff.Differences(X)
        m.min_votes = None
        if Z is None:
            Z, _, m.min_votes = diff.candidates(L0, 2, s.limit)
            Z = Z if allowed is None else Z[allowed(Z)]
        m.Z = Z
        m.differences, AS, AZ, W = [], [], [], []
        for r in s.representations:
            if r == 0:
                L, Xs, Zs, full = L0, X, Z, None
            else:
                if X.max() <= 1 and 0 in s.representations:
                    continue
                Xs, u = blocks(X)
                Zs, full = as_blocks(Z, u)
                L = diff.Differences(Xs, keep=False)
            m.differences.append(L)
            AS.append(matrix(L, Xs))
            AZ.append(matrix(L, Zs, full))
            W.append(diff.evidence_weight(L, s.kappa, s.gamma))
        m.AS, m.AZ = sp.hstack(AS).tocsr(), sp.hstack(AZ).tocsr()
        w = np.concatenate(W).astype(np.float64)
        m.w0 = w / max((m.AS @ w).mean(), 1e-12)
        return m

    def solve(s, m, penalty):
        """Weights for one penalty: least squares with a total vote of one for listed entries and zero for candidates."""
        if np.isinf(penalty):
            return m.w0
        if not hasattr(m, "St"):
            m.St, m.Zt = m.AS.T.tocsr(), m.AZ.T.tocsr()
        op = LinearOperator(
            (m.AS.shape[1],) * 2,
            matvec=lambda w: m.St @ (m.AS @ w) + s.rho * (m.Zt @ (m.AZ @ w)) + penalty * w,
            dtype=np.float64,
        )
        return cg(op, m.St @ np.ones(m.AS.shape[0]) + penalty * m.w0, x0=m.w0, maxiter=s.iters, rtol=1e-4)[
            0
        ]

    def validate(s, X, allowed=None):
        """Internal validation: hide a part of the list and score the candidates from the rest."""
        out = []
        r = diff.hash_constants(X.shape[1], 77)
        for t in range(s.repeats):
            q = np.random.default_rng([s.seed, t]).permutation(len(X))
            k = int(round(len(X) * s.hidden))
            A, B = X[q[k:]], X[q[:k]]
            m = s.build(A, allowed=allowed)
            y = np.isin(diff.hash_entries(m.Z, r), diff.hash_entries(B, r))
            out.append(
                dict(
                    y=y, hidden=k, score={l: np.asarray(m.AZ @ s.solve(m, l)).ravel() for l in s.penalties}
                )
            )
        return out

    def fit(s, X, Z=None, allowed=None, validate=None):
        """Select the weights by internal validation and calculate the total votes of all candidates."""
        X = np.asarray(X, np.int16)
        if validate or (validate is None and len(s.penalties) > 1):
            s.validation_runs = s.validate(X, allowed)
            s.quality = {
                l: float(np.mean([average_precision(e["score"][l], e["y"]) for e in s.validation_runs]))
                for l in s.penalties
            }
            b = max(s.penalties, key=lambda l: s.quality[l])
            s.penalty = b if s.quality[b] > s.margin * s.quality[s.penalties[0]] else s.penalties[0]
        else:
            s.penalty = s.penalties[0]
        m = s.build(X, Z, allowed)
        s.model = m
        s.X, s.Z, s.differences, s.min_votes = m.X, m.Z, m.differences, m.min_votes
        s.w = s.solve(m, s.penalty)
        s.score = np.asarray(m.AZ @ s.w).ravel()
        s.votes = np.asarray(m.AZ @ m.w0).ravel()
        return s
