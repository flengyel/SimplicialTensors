# Enumerate coordinates omitted by a horn

The shared implementation is
[src/simplicial_tensors/notebooks/horn_map_reduce.py](../../src/simplicial_tensors/notebooks/horn_map_reduce.py),
with a thin runnable wrapper at
[experiments/horn_map_reduce.py](../../experiments/horn_map_reduce.py).

- `count_missing_indices(shape, horn_j=0) -> int` computes the exact number of
  coordinates killed by every included horn face using arbitrary-precision
  Python-integer inclusion–exclusion. **Dask is not required.**
- `compute_missing_indices_dask(shape, horn_j) -> set[tuple[int, ...]]`
  returns the explicit set of coordinate tuples (in original axis order)
  containing every label in $\{0,\ldots,n\}\setminus\{\text{horn\_j}\}$.

## Commands

Exact counts run with core dependencies only:

```python
from simplicial_tensors.notebooks.horn_map_reduce import count_missing_indices

assert count_missing_indices((2, 2), 1) == 3
assert count_missing_indices((4, 4, 4), 0) == 6
assert count_missing_indices((2, 2**100 + 3), 1) == 2**100 + 4
```

Explicit nontrivial coordinate-set enumeration lazily imports optional
`dask[bag]` and partitions over the first axis rather than copying the full
Cartesian product into memory. Materializing the returned `set` still requires
memory proportional to `count_missing_indices(shape, horn_j)`.

```sh
python -m pip install 'dask[bag]'
python -m simplicial_tensors.notebooks.horn_map_reduce
python experiments/horn_map_reduce.py
```

## Input rules and examples

An empty shape returns `set()` (and count `0`). Every nonempty shape requires
an ordered sequence of positive exact integer axis lengths, and `horn_j` must
be an exact integer in `0, ..., min(shape) - 1`. Booleans, floats, strings,
mappings, and unordered sets are rejected with `ValueError` before the $k<n$
shortcut or Dask import.

- For `k < n` (`len(shape) < min(shape) - 1`), both functions return `set()`
  and `0` immediately without loading Dask (e.g. `(10, 10)` with `horn_j=0`).
- In degree zero (`n = 0`), every coordinate tuple qualifies without loading
  Dask (e.g. `(1, 3)` with `horn_j=0` returns all 3 tuples).
- For `(2, 2)` omitting face `1`, the set is `{(0, 0), (0, 1), (1, 0)}`;
  omitting face `0`, it is `{(1, 1), (0, 1), (1, 0)}`.
- For `(4, 4, 4)` omitting face `0`, the set consists of all six permutations
  of `(1, 2, 3)`.
