# Checking the block elimination for boundary rank

Checks three ways of computing the rank after insertion for orders with consecutive row blocks. It takes the boundary of the adjacency matrix using the package operator, doubles the rank of the forward adjacency matrix, and eliminates the pivots within each clique block.

Run from the repository root.

```sh
PYTHONPATH=src python experiments/paired_boundary_ranks/lines/audit.py
```

The check exhausts all 1,296 row-block orders of the cyclic square of order three. It also checks 120 orders for each of the two squares of order five, using fixed seed 32015907. The printed rank frequencies refer to the orders examined.

[Source](../../experiments/paired_boundary_ranks/lines/audit.py) · [Study guide](paired_boundary_ranks.md)
