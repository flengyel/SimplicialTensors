# Simultaneous Hamiltonian orders on consecutive clique blocks

Counts orders that follow a Hamiltonian path in either specified Latin square graph, then counts those that do so in both. Inside each row block every successive pair is adjacent. The dynamic program retains the final cell of each block and tests adjacency across the four transitions between blocks.

Run from the repository root.

```sh
python experiments/paired_boundary_ranks/lines/check_joint_max.py
```

The first number printed for each graph selection counts orders with consecutive rows. The second counts orbits on the union of the row- and column-block families under the common cyclic group of order four. There are 9,626,688,000 orbits giving a Hamiltonian path in both graphs.

[Source](../../experiments/paired_boundary_ranks/lines/check_joint_max.py) · [Study guide](paired_boundary_ranks.md)
