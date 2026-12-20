# Exhaustive graph boundary checks

[The script](../../experiments/cospectral_proof.py) runs two mod-2
boundary-matrix rank computations using `simplicial_tensors.graph_ops.boundary_rank_mod2`
(backed by `simplicial_tensors.tensor_ops.bdry` and packed binary elimination)
with vertex relabeling $A^p_{ij}=A_{p(i),p(j)}$:

1. It finds a pair of nonisomorphic six-vertex Graph Atlas graphs with the
   same exact integer characteristic polynomial (candidate-grouped by rounded
   eigenvalues, then confirmed via SymPy `charpoly`) and counts boundary-matrix
   ranks over all $6!=720$ permutations of each graph.
2. It runs either a labeled random permutation sample (`--petersen-samples K --seed S`)
   or the exhaustive $10!=3{,}628{,}800$ search (`--exhaustive-petersen`, default
   when `--petersen-samples` is omitted) on the Petersen graph, stopping early
   if any labeling produces a zero boundary matrix.

## Run

Install NetworkX in addition to the package dependencies.

```sh
python -m pip install -e . networkx
python experiments/cospectral_proof.py --petersen-samples 500 --seed 20261219
python experiments/cospectral_proof.py --exhaustive-petersen
```

Output includes the six-vertex pair, exact characteristic polynomial, both
boundary-matrix rank histograms, Petersen progress or sample summary, and
elapsed time. The program saves no result file.

A nonzero boundary means that the adjacency matrix fails the cycle condition
and cannot represent a homology class in that degree. Boundary-matrix ranks
are distinct from homology dimensions. A sampled Petersen run checks only the
sampled permutations and is explicitly labeled as a sample; only a completed
exhaustive $10!$ run establishes absence of a rank-zero deletion boundary.
