"""Example: gap voting on a small list of halides, oxides and sulfides, with four compounds hidden from the list."""

import os
import re
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gap_voting import GapVote

alkali, earths, halogens = "Li Na K Rb Cs".split(), "Mg Ca Sr Ba".split(), "F Cl Br I".split()
names = [a + x for a in alkali for x in halogens] + [b + x + "2" for b in earths for x in halogens]
names += [a + "2" + x for a in alkali for x in ("O", "S")] + [b + x for b in earths for x in ("O", "S")]
hidden = {"KI", "CaBr2", "Rb2S", "SrO"}
parts = alkali + earths + halogens + ["O", "S"]


def counts(name):
    found = {a: int(n or 1) for a, n in re.findall(r"([A-Z][a-z]?)(\d*)", name)}
    return [found.get(p, 0) for p in parts]


X = np.array([counts(name) for name in names if name not in hidden])
reduced = lambda Z: np.gcd.reduce(Z.astype(int), axis=1) == 1
result = GapVote(penalties=(np.inf,)).fit(X, allowed=reduced)
order = np.argsort(-result.votes, kind="stable")
print(f"{len(X)} listed entries, {len(result.Z)} candidates")
print("rank  candidate  total vote  hidden")
for rank, i in enumerate(order[:8], 1):
    z = result.Z[i]
    name = "".join(parts[j] + (str(z[j]) if z[j] > 1 else "") for j in np.nonzero(z)[0])
    print(f"{rank:4d}  {name:9s}  {result.votes[i]:10.4f}  {'yes' if name in hidden else ''}".rstrip())
