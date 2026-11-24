# Degree words and vertex multiplicities on two cospectral trees

Constructs two labeled trees on 17 vertices and enumerates their matchings. The identical matching counts give identical adjacency characteristic polynomials. The word $(4,3)$ occurs only in the second tree. A separate recursion counts walks in which each vertex occurs as often as its degree.

Run from the repository root.

```sh
python experiments/cospectral_degree_fibers/trees17.py
```

The program takes no arguments. For each tree it prints the matching counts, the presence of the word $(4,3)$, and the occupation count. The occupation counts are 1,680 and 1,728, respectively. Python's standard library suffices.

[Source](../../experiments/cospectral_degree_fibers/trees17.py) · [Study guide](cospectral_degree_fibers.md)
