# Integer linear algebra growth and timing benchmarks

`experiments/integer_linalg_benchmarks.py` measures intermediate coefficient
bit-length growth separately from uninstrumented wall times and peak process
RSS for [`simplicial_tensors.integer_linalg`](../../src/simplicial_tensors/integer_linalg.py)
(`column_hnf`, `smith_normal_form`, and `integral_kernel`).

The script imports the installed library implementation directly and does not
duplicate any normal-form algorithm.

## Dependencies

Core runtime dependencies only (`numpy`, `sympy`, `scipy`).

## Suites and inputs

- **`smoke`**: Twelve small deterministic cases covering empty rectangles
  (`0x0`, `0x3`, `3x0`), a `3x4` zero matrix, tall full-column-rank (`5x3`),
  wide dependent (`3x5`), dependent and full-rank `4x4` squares, a large-entry
  `2x3` matrix (`> 64` bits), the `(2, 1, 1)` and `(2, 3, 5)` kernel witnesses,
  and the degree-1 generator matrix from
  `integral_generated_complex(incidence_matrix((2, 1, 0)))`.
- **`dense`**: Square `n x n` matrices drawn with a fresh generator per
  `(seed, n)` via `np.random.default_rng(seed).integers(-5, 6, size=(n, n), dtype=np.int64)`.
  Default seeds are `20261219`, `20261220`, and `20261221` at sizes
  `8, 12, 16, 20`. Seed `20261219` at `n = 20` has compact-JSON SHA-256 digest
  `16c0780eba56129dca3f7e6479447d4f01fa383d984a86b2b1f72febb2661d76`.
- **`probe`**: Bounded subprocess probes (default `25x25` and `30x30`
  `column_hnf` on seed `20261219`) with configurable bit-length (`--max-bits`,
  default `32768`), wall-time (`--timeout`, default `30` s), and address-space
  memory (`--mem-mb`, default `2048` MB) limits. Censored probes stop safely
  and report the last completed elementary step and observed lower bound.

## Separation of growth and timing measurements

- **Instrumented growth**: passes a private `BitLengthObserver` hook into the
  library routines, recording operation counts and peak `abs(int(x)).bit_length()`
  over the initial state and every elementary update for the working matrix,
  `left` ($U$), `right` ($V$), `left_inverse` ($U^{-1}$), and `right_inverse`
  ($V^{-1}$) separately from final bit lengths. When inverses are computed by a
  library `.inv()` call, internal inverse peaks are marked `"unknown"`. On
  completed runs the driver verifies that enabling the observer leaves the
  returned object unchanged and that the exact lattice certificate passes.
- **Uninstrumented timings**: each `(case, routine)` pair runs in a fresh
  Python subprocess without the observer (`--warmup 1`, `--repeats 3` by
  default), recording individual wall times, median wall time, and process peak
  RSS (`ru_maxrss` in KiB and MiB). Timings exclude module import and post-run
  certificate verification and include input conversion.

## Runnable commands

Run from an installed checkout. Default runs write JSON reports only under
`experiments/results/integer_linalg_benchmarks/runs/` (which stays untracked):

```bash
# Smoke suite (growth + uninstrumented timings)
python -m experiments.integer_linalg_benchmarks --suite smoke --tag smoke

# Dense suite across declared seeds and sizes 8, 12, 16, 20
python -m experiments.integer_linalg_benchmarks \
  --suite dense --seeds 20261219,20261220,20261221 --sizes 8,12,16,20 \
  --warmup 1 --repeats 3 --tag dense

# Bounded 25x25 and 30x30 HNF probes (seed 20261219, 32768-bit / 30s / 2048 MiB limits)
python -m experiments.integer_linalg_benchmarks \
  --suite probe --probe-seed 20261219 --probe-sizes 25,30 \
  --max-bits 32768 --timeout 30 --mem-mb 2048 --tag probe
```

Pass `--no-write` to print JSON to stdout without writing a run file.

## Interpretation limits

Measurements hold only for the recorded inputs, seeds, sizes, Python/NumPy/SymPy
versions, and hardware; no universal runtime or coefficient-growth bound
follows from these finite runs. Keep timing thresholds out of CI.
