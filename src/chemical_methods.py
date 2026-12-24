"""Competing methods with chemical knowledge or published weights."""

import os
import sys
import json
import warnings
import numpy as np

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
SRC = os.path.join(os.path.dirname(HERE), "source")


def synthnn(Z, parts):
    """SynthNN with published weights (Antoniuk et al. 2023)."""
    from pymatgen.core.periodic_table import Element

    f = {
        k: np.loadtxt(f"{SRC}/synthnn/Trained_models/Paper_final_model/{k}_30M_synth_v3_semi14112.txt")
        for k in ("W1", "F1", "F2", "F3", "b1", "b2", "b3")
    }
    num = np.array([Element(e).number - 1 for e in parts])
    X = np.zeros((len(Z), 94))
    ok = num < 94
    X[:, num[ok]] = Z[:, ok]
    X /= np.maximum(X.sum(1, keepdims=True), 1e-9)
    a = np.tanh(np.tanh(X @ f["W1"] @ f["F1"] + f["b1"]) @ f["F2"] + f["b2"]) @ f["F3"] + f["b3"]
    return a[:, 0] - a[:, 1]


def cgnf(Z, parts, networks=10, chunk=20000):
    """CGNF with published weights (Jang et al. 2024), mean of ten networks."""
    import torch

    torch.set_num_threads(2)
    E = json.load(open(f"{SRC}/cgnf/cgcnn_hd_rcut4_nn8.element_embedding.json"))
    d = len(next(iter(E.values())))
    V = np.array([E.get(e, [0.0] * d) for e in parts], np.float32)
    F = fingerprint(Z, V)
    tot = np.zeros(len(Z))
    for b in range(1, networks + 1):
        s = torch.load(
            f"{SRC}/cgnf/models/checkpoint_bag_{b}.pth.tar", map_location="cpu", weights_only=False
        )["state_dict"]
        sp = torch.nn.functional.softplus
        with torch.no_grad():
            for i in range(0, len(Z), chunk):
                h = sp(
                    torch.nn.functional.linear(
                        torch.tensor(F[i : i + chunk]), s["cgnf_to_fc.weight"], s["cgnf_to_fc.bias"]
                    )
                )
                j = 0
                while f"fcs.{j}.weight" in s:
                    h = sp(torch.nn.functional.linear(h, s[f"fcs.{j}.weight"], s[f"fcs.{j}.bias"]))
                    j += 1
                tot[i : i + chunk] += (
                    torch.log_softmax(
                        torch.nn.functional.linear(h, s["fc_out.weight"], s["fc_out.bias"]), 1
                    )[:, 1]
                    .exp()
                    .numpy()
                )
    return tot / networks


def fingerprint(Z, V):
    """Mean element vector, weighted by the numbers of atoms."""
    return ((Z @ V) / Z.sum(1, keepdims=True)).astype(np.float32)


def smact_valid(Z, parts):
    """Charge neutrality and electronegativity test of SMACT (Davies et al. 2019)."""
    from smact.screening import smact_validity

    out = np.zeros(len(Z))
    for i, z in enumerate(Z):
        try:
            out[i] = smact_validity("".join(f"{parts[j]}{z[j]}" for j in np.nonzero(z)[0]))
        except Exception:
            pass
    return out


def ionic_substitution(T, parts):
    """Published probabilities of ionic substitution (Hautier et al. 2011) in pymatgen."""
    from pymatgen.analysis.structure_prediction.substitution_probability import SubstitutionProbability

    f = f"{HERE}/../data/ionic_substitution.npz"
    if os.path.exists(f):
        d = np.load(f)
        n0 = [str(p) for p in d["parts"]]
        W0 = d["W"]
    else:
        q = SubstitutionProbability()
        sp_ = list(q.species)
        L = np.array([[q.get_lambda(a, b) for b in sp_] for a in sp_])
        C = np.exp(L) / np.array([q.get_px(b) for b in sp_])[None]
        n0 = sorted({a.symbol for a in sp_})
        W0 = np.zeros((len(n0),) * 2)
        for x, a in enumerate(sp_):
            for y, b in enumerate(sp_):
                if a.oxi_state == b.oxi_state and a.symbol != b.symbol:
                    i, j = n0.index(a.symbol), n0.index(b.symbol)
                    W0[i, j] = max(W0[i, j], C[y, x])
        np.savez(f, W=W0, parts=np.array(n0))
    n = len(parts)
    W = np.zeros((n, n))
    ok = [i for i, p in enumerate(parts) if p in n0]
    W[np.ix_(ok, ok)] = W0[np.ix_([n0.index(parts[i]) for i in ok], [n0.index(parts[i]) for i in ok])]
    P = T.item_part
    I = W[np.ix_(P, P)]
    num = T.items % 1000
    I = np.where(num[:, None] != num[None], 0.0, I)
    np.fill_diagonal(I, 0.0)
    return T.max_over_parents(I.astype(np.float32))


def mat2vec_similarity(T, parts):
    """Cosine similarity of mat2vec vectors of the elements (Tshitoyan et al. 2019)."""
    from elementembeddings.core import Embedding

    e = Embedding.load_data("mat2vec").embeddings
    d = len(next(iter(e.values())))
    V = np.array([e.get(p, np.zeros(d)) for p in parts], float)
    V -= V.mean(0)
    V /= np.linalg.norm(V, axis=1, keepdims=True) + 1e-9
    W = V @ V.T
    P = T.item_part
    I = W[np.ix_(P, P)]
    num = T.items % 1000
    I = np.where(num[:, None] != num[None], -1.0, I)
    np.fill_diagonal(I, -1.0)
    return T.max_over_parents(I.astype(np.float32))
