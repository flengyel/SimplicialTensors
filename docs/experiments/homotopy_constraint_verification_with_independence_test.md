# Horn constraints and face basis bijection

[Source](../../experiments/homotopy_constraint_verification_with_independence_test.py)
runs two checks on positive exact-integer shapes:

1. `verify_face_map_coordinate_bijection` (also exposed through the retained
   `test_face_map_linear_independence` entry point) checks that every killed
   coordinate unit ($i\in u$) vanishes and every surviving unit ($i\notin u$)
   maps to the prescribed coordinate unit $E_v$ with
   $v_r=u_r-\mathbf{1}_{\{u_r>i\}}$, together with a floating-point
   `np.linalg.matrix_rank` diagnostic on nonempty surviving domains.
2. `verify_constraints` compares the combinatorial missing-index set from
   `simplicial_tensors.notebooks.horn_map_reduce.compute_missing_indices_dask`
   against direct annihilation by all included faces $d_i$ ($i\ne h$).

## Commands

Importing the module requires only core dependencies and performs no execution
or file I/O. Executing the default `python -m` command without `dask[bag]`
exits with status `1` at the first nontrivial enumeration, because running the
full default sweep enumerates nontrivial horn sets and lazily imports optional
`dask[bag]`:

```sh
python -m pip install 'dask[bag]'
python experiments/homotopy_constraint_verification_with_independence_test.py
python -m experiments.homotopy_constraint_verification_with_independence_test
```

The default shapes are `(3, 3)`, `(4, 4, 4)`, `(3, 4, 5)`, `(4, 4, 4, 4)`, and
`(2, 2)`, covering all valid face and horn indices. Both `shape` (positive
exact integers, no zero lengths) and `face_index`/`horn_j` ($0\le\text{index}\le\min a-1$)
are validated before shortcuts (so `verify_constraints((2, 3), 2)` raises
`ValueError`). The CLI exits with status `0` if all checks pass and `1` if any
check fails.

Despite its historical filename, the program checks coordinate-basis faces and
horn support constraints; it constructs no homotopy and computes no homology
group.
