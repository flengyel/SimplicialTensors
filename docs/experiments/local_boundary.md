# Boundary ranks in the common neighborhood of an edge

For each edge of a graph with parameters $(25,12,5,6)$, its two endpoints have five common neighbors. The program takes all 120 orders of these five vertices and computes the binary boundary ranks before and after inserting an isolated vertex between successive vertices. Thus each of the fifteen graphs contributes 18,000 orders.

Run from the repository root.

```sh
PYTHONPATH=src python experiments/paired_boundary_ranks/census/local_boundary.py experiments/results/cospectral_degree_fibers/sr251256.g6 | diff - experiments/results/paired_boundary_ranks/census/local_boundary.csv
```

Pass the catalog in graph6 format as the sole argument. The CSV reports each rank frequency in catalog order. Its ordinary rank-four column separates all fifteen graphs.

[Source](../../experiments/paired_boundary_ranks/census/local_boundary.py) · [Study guide](paired_boundary_ranks.md)
