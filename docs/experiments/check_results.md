# Consistency checks for the joint rank tables

Checks orbit sizes and marginals of the retained joint rank tables. In the six-vertex census it compares the rank-zero closed-walk count with the independent count from induced subgraphs. It also checks the size of the separately stored sample of four million shuffled orders.

Run from the repository root.

```sh
python experiments/paired_boundary_ranks/check_results.py
```

The program uses the checked-in tables and the two explicit Latin squares. A successful run ends with `All checks passed.` The study guide gives the commands for regenerating the tables.

[Source](../../experiments/paired_boundary_ranks/check_results.py) · [Study guide](paired_boundary_ranks.md)
