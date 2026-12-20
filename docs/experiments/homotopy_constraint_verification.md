# Horn coordinate constraints

[Source](../../experiments/homotopy_constraint_verification.py) compares two
exact coordinate sets for a positive integer shape $a=(a_1,\ldots,a_k)$ and
omitted face $0\le h\le n=\min_r a_r-1$:

1. The combinatorial missing-index set from
   `simplicial_tensors.notebooks.horn_map_reduce.compute_missing_indices_dask`,
   and
2. The coordinates $m$ whose coordinate unit $E_m$ is directly annihilated by
   every included diagonal face $d_i$ ($i\ne h$) via
   `simplicial_tensors.tensor_ops.face`.

## Commands

Importing the module requires only core package dependencies and performs no
execution or file I/O. Executing the default `python -m` command without
`dask[bag]` exits with status `1` at the first nontrivial enumeration, because
explicit nontrivial coordinate-set enumeration lazily imports optional
`dask[bag]`:

```sh
python -m pip install 'dask[bag]'
python experiments/homotopy_constraint_verification.py
python -m experiments.homotopy_constraint_verification
```

The default shapes are `(3, 3)`, `(4, 4, 4)`, `(3, 4, 5)`, and `(4, 4, 4, 4)`,
checking omitted faces `0` and `1` when available. The CLI exits with status
`0` if all checks pass and `1` if any check fails.

## Input validation and scope

`verify_constraints(shape, horn_j)` validates that `shape` is a nonempty
ordered sequence of positive exact integers and that `0 <= horn_j <= min(shape) - 1`
before any shortcut (for example, `verify_constraints((2, 3), 2)` and shapes
containing zero raise `ValueError`). Degree-zero shapes (where the included
face family is empty) and shapes with $k<n$ run without Dask.

This checks the horn kernel's coordinate support. It constructs no homotopy
and computes no homology group. See [the horn coordinate enumeration](horn_map_reduce.md).
