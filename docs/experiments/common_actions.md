# Common automorphisms of two Latin square graphs

Enumerates the permutations of cells preserving each Latin square graph. Each automorphism permutes the three families of five-cliques (rows, columns, symbols). Intersecting the two permutation groups on the given cell labels gives a cyclic group of order four. The program also verifies a second identification with a common dihedral group of order twelve.

Run from the repository root.

```sh
python experiments/paired_boundary_ranks/common_actions.py
```

The two squares and the second vertex identification are specified in the source. Python's standard library suffices.

[Source](../../experiments/paired_boundary_ranks/common_actions.py) · [Study guide](paired_boundary_ranks.md)
