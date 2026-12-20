# Exact boundary-rank distributions for G115 and G117

[The experiment](../../experiments/g115_g117_full_enumeration.py) selects
NetworkX Graph Atlas entries 115 and 117. Both have six vertices and
seven edges. For every vertex permutation $p$, it forms $A^p_{ij}=A_{p(i),p(j)}$,
computes the mod-2 diagonal boundary via `simplicial_tensors.graph_ops.binary_boundary`
(backed by `simplicial_tensors.tensor_ops.bdry`), and computes its $\mathbb F_2$
rank using `graph_ops.pack_binary_rows` and `graph_ops.rank_binary_rows`.

## Run

The program requires NumPy, SymPy, and NetworkX and has no command-line options.

```sh
python -m pip install -e . networkx
python experiments/g115_g117_full_enumeration.py
```

| Boundary rank | G115 | G117 |
|---:|---:|---:|
| 0 | 12 | 0 |
| 2 | 244 | 224 |
| 4 | 464 | 496 |
| Total | 720 | 720 |

Every permutation is counted, including those giving the same adjacency
matrix. Changing the starting vertex order permutes the full set of
labelings, so the differing histograms distinguish these two graph
isomorphism classes.

Adjacency cospectrality is verified via exact integer characteristic
polynomials in SymPy, giving $(x - 1)(x + 1)^2(x^3 - x^2 - 5x + 1)$ for both
G115 and G117. The boundary ranks and counts are exact over $\mathbb F_2$ and
measure individual boundary-matrix ranks rather than homology dimensions.
