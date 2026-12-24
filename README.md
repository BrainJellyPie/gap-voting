# Gap voting

Code for ranking the missing entries of a list from the differences that recur between its known entries. An entry is a row of counts of its parts, such as the numbers of atoms in a chemical formula. Every listed entry votes for the unlisted entries (candidates) that a recurring difference connects with it.

The repository contains the method, the competing methods and the experiments. The datasets are public, and `prepare_data.py` prepares them from the source files (see Data).

## Requirements

Linux with Python 3.12 or later and a C compiler with OpenMP. The Python packages are listed in `requirements.txt`. The results were calculated with Python 3.13. The installation takes a few minutes.

```
pip install -r requirements.txt
cd src
gcc -O3 -march=native -fopenmp -shared -fPIC -o libdifferences.so differences.c -lm
gcc -O3 -march=native -shared -fPIC -o libsupporting_examples.so supporting_examples.c
```

## Example

`python example.py` hides four compounds from a list of 54 halides, oxides and sulfides and ranks the candidates within a few seconds. The four hidden compounds have the highest total votes:

```
50 listed entries, 41 candidates
rank  candidate  total vote  hidden
   1  SrO            1.3699  yes
   2  CaBr2          0.9806  yes
   3  KI             0.8226  yes
   4  Rb2S           0.5283  yes
   5  MgClBr         0.1630
   6  BaFBr          0.1630
   7  SrClBr         0.1630
   8  BaClBr         0.1630
```

For any other list, `GapVote().fit(X)` takes one row of counts for each entry. `.Z` contains the candidates and `.score` their total votes.

## Files

| File in `src` | Content |
|---|---|
| `differences.py`, `differences.c` | recurring differences, candidates and votes |
| `gap_voting.py` | complete method with internal validation |
| `direct_implementation.py` | direct implementation of the definition for small lists |
| `datasets.py`, `prepare_data.py` | datasets, random lists and precision |
| `competing_methods.py`, `chemical_methods.py` | competing methods |
| `experiments.py` | comparison on random lists, list length, historical lists, list of all compounds |
| `consonants.py`, `consonants_matrix_methods.py` | hidden consonants |
| `extended_candidates.py`, `constants.py`, `analogy_count.py`, `shuffled_and_altered.py`, `stability.py`, `element_frequency.py`, `formula_family.py` | further comparisons |
| `supporting_examples.py`, `total_votes.py` | growth of the evidence with the list |
| `hidden_entries.py`, `forecasts.py` | forecasts (`hidden_entries.py` runs first) |
| `example.py` | small example |
| `run_all.sh` | commands for all experiments |

## Data

The source files are public. `python prepare_data.py ../source ../data` expects these folders in `source`:

| Folder | Source |
|---|---|
| `synthnn` | https://github.com/antoniuk1/SynthNN |
| `cgnf` | https://github.com/kaist-amsg/Synthesizability-stoi-CGNF |
| `mpts_52` | https://github.com/jiaor17/DiffCSP (train, val and test files of MPTS-52) |
| `modelseed` | https://github.com/ModelSEED/ModelSEEDDatabase |
| `cjkvi` | https://github.com/cjkvi/cjkvi-ids |
| `phoible` | https://github.com/phoible/dev |

The formulas and years of the Crystallography Open Database are read from the public copy named in `prepare_data.py`.

## Numerical values

| Step | Value in the code |
|---|---|
| Fitted weights | conjugate gradient method, at most 40 steps from the evidence weights |
| Internal validation | two random selections of the hidden entries for lists with fewer than 9,000 entries, one selection for longer lists |
| Shuffled datasets | 12 rounds of exchanges, with a probability of one half for different counts of a shared part |
| Forecasts on random lists | evidence weights |
| Supporting examples | two to eight random lists for each listed fraction, and a random sample of the hidden entries |
| Equal scores | the same order in all methods, except for consonants, where equal scores share the mean of their ranks |

## Experiments

`bash run_all.sh` in `src` contains the commands for all experiments. Every command writes its results as JSON files or arrays into `results`, and existing files are kept. The complete set takes many hours on one processor core, and single commands can be run separately in the order of the script.

The results are the same on every run, with two exceptions. In the short inventories of consonants, several singular values are equal at the limit of five factors, and the result of SVD therefore depends on the start vector. The scores of LightGCN differ by less than one part in a million between runs.
