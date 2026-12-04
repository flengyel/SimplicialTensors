# Bracket trees on the marked five-letter blocks

Compares bracket trees with the measured insertion coefficients of the 25 fixed blocks. It tests 296 possible multisets for the sibling subtree, then uses two nonzero word coefficients to rule out the surviving two-tree cases.

Run from the repository root.

```sh
PYTHONPATH=src python3 experiments/curtis_weight125_tree_grafts.py
```

[Calculation in the research note](../research/curtis_moore_lifts_at_five.md#factorized-tensor-faces-and-bracket-trees-at-weight-125) · [Source](../../experiments/curtis_weight125_tree_grafts.py)
