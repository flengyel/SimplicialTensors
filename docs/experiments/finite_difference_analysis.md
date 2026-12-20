# Finite-difference analysis helpers

The importable analysis helpers are
[finite_difference_analysis.py](../../src/simplicial_tensors/notebooks/finite_difference_analysis.py)
and
[finite_difference_analysis_horn_invariance.py](../../src/simplicial_tensors/notebooks/finite_difference_analysis_horn_invariance.py).
Both share the exact count, canonical path, finite-difference, and logging
routines and run using only the core package dependencies (**Dask is not
required**).

## Commands

```sh
python -m simplicial_tensors.notebooks.finite_difference_analysis
python -m simplicial_tensors.notebooks.finite_difference_analysis_horn_invariance
```

Importing either module performs no calculation and creates no log files.
Running either module executes its guarded `main()` function and writes a
timestamped table log under
`experiments/results/finite_difference_analysis/runs/logs/` (relative to the
current working directory).

## Exact counts, canonical path, and differences

For a positive integer shape $a=(a_1,\ldots,a_k)$ with degree
$n=\min_i a_i-1$ and omitted face $0\le h\le n$, a coordinate tuple is killed
by every included face $d_r$ ($r\ne h$) precisely when every label in
$\{0,\ldots,n\}\setminus\{h\}$ occurs among its components.
`calculate_missing_indices_wrapper(shape, horn_j=0)` returns the exact Python
`int` count via inclusion–exclusion (delegating to
`horn_map_reduce.count_missing_indices`),

$$
N(a)=\sum_{j=0}^{n}(-1)^j\binom{n}{j}\prod_{i=1}^{k}(a_i-j),
$$

with $N(a)=0$ when $k<n$ and $N(())=0$. Shape lengths and `horn_j` are
validated as exact integers before caching or shortcuts (rejecting Booleans,
floats, and strings). On a fundamental shape $(n+1,\ldots,n+1)$,
$N=n!\,S(k+1,n+1)$ where $S$ is a Stirling number of the second kind.

`generate_greedy_path(target_shape, horn_j=0)` returns a `list[tuple[int, ...]]`
starting at $(m,\ldots,m)$ with $m=\min_i t_i$ and ending at the sorted target
$t$. Each unit increment minimizes `(N(candidate, horn_j), candidate)` in
lexicographic order, which fills coordinates from right to left and achieves
the minimum count at every fixed step among all feasible shapes (see the
right-to-left exchange proof in
[Batch 2 §4](../development/Gemini4-Nano-Batch2.md#4-canonical-path-and-exact-differences)).
`horn_j` is validated even when no move is made and forwarded through path
selection and count calls.

Choosing among tied greedy moves changes later counts and higher differences.
For target `(5, 4, 3, 3)` (sorted `(3, 3, 4, 5)`, starting at `(3, 3, 3, 3)`),
both first moves tie at count `62`:

- **Canonical lexicographic choice** `(3, 3, 3, 4) -> (3, 3, 3, 5) -> (3, 3, 4, 5)`
  yields counts `50, 62, 74, 90` and third difference **`4`**.
- **Alternative greedy choice** `(3, 3, 4, 3) -> (3, 3, 4, 4) -> (3, 3, 4, 5)`
  yields counts `50, 62, 76, 90` and third difference **`-2`**.

`compute_finite_differences(sequence)` returns `list[list[int]]` containing
forward difference rows $\Delta c_i=c_{i+1}-c_i$ starting at order one, using
exact arbitrary-precision Python integers before subtraction (avoiding
fixed-width integer overflow).

## Logging and archived outputs

`setup_logger(log_dir=None)` returns `(logger, logfile_name)` with an isolated
logger (`propagate = False`) and a unique microsecond/sequence-stamped filename
so rapid repeated calls across both modules honor directory changes without
collisions or duplicate output. Call `close_logger(logger)` when finished; the
`main()` entry points close their owned handlers automatically.

The [stored logs dated 24 and 28 June 2025](../../experiments/results/finite_difference_analysis/logs/)
preserve the historical outputs unchanged. Coordinate counts concern the common
kernel of included faces; normalized homology dimensions use the
[separate exact homology API](../api/homology.md).
