#!/bin/bash
# Commands for all results (run in src)
set -e
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p ../results
TEN=1,2,3,4,5,6,7,8,9,10
YEARS=1960,1970,1980,1990,2000,2010

# comparison on random lists
for d in compounds crystals characters metabolites; do
  python experiments.py comparison $d $TEN
  python extended_candidates.py $d $TEN
  python constants.py $d 1,2,3
done
python consonants.py 1000 ../results/consonants.json
python consonants_matrix_methods.py 1000 ../results/consonants_matrix_methods.json

# frequent differences, shuffled datasets, list length and altered entries
python experiments.py differences compounds,characters,metabolites
for d in compounds characters; do
  for n in 1000 2000 8000; do python experiments.py length $d $n 1,2,3; done
  for n in 1000 2000 4000 8000; do python analogy_count.py length $d $n 1,2,3; done
done
for n in 250 500 2000; do python experiments.py length metabolites $n 1,2,3; done
for n in 250 500 1000 2000; do python analogy_count.py length metabolites $n 1,2,3; done
for d in compounds characters metabolites; do
  python shuffled_and_altered.py shuffled $d 1,2,3
  python shuffled_and_altered.py altered $d 1,2,3
  python analogy_count.py altered $d 1,2,3
done
python analogy_count.py block $TEN

# growth of the evidence and forecasts
python supporting_examples.py compounds,characters,metabolites
python total_votes.py compounds,characters,metabolites
python experiments.py historical $YEARS
for s in 1 2 3 4 5 6 7 8; do
  python hidden_entries.py compounds:4000:$s crystals:4000:$s characters:4000:$s metabolites:1000:$s
done
for d in compounds crystals characters metabolites; do python forecasts.py random $d 1,2,3,4,5,6,7,8; done
python forecasts.py historical $YEARS
python element_frequency.py $YEARS
python formula_family.py 1980

# list of all compounds
python experiments.py all_compounds
python forecasts.py all_compounds
python analogy_count.py all_compounds
python stability.py
