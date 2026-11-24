# Degree-word census on 25 vertices

Reads the fifteen graphs in McKay's parameter set $(25,12,5,6)$. For every edge, it deletes its two endpoints and counts open walks whose observed degrees all equal 10. For three-step returns it records each ordered degree word once per root, even when several triangles witness that word. The CSV distinguishes these two counts and includes the ranks for four-step returns.

Run from the repository root.

```sh
PYTHONPATH=src python experiments/cospectral_degree_fibers/verify.py | diff - experiments/results/cospectral_degree_fibers/census.csv
```

The header and fifteen rows are written to standard output. The comparison uses the bundled graph6 data and the installed Python dependencies of this repository.

[Source](../../experiments/cospectral_degree_fibers/verify.py) · [Study guide](cospectral_degree_fibers.md)
