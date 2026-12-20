# Integer linear algebra growth and timing benchmarks

`experiments/integer_linalg_benchmarks.py` measures intermediate coefficient
bit-length growth separately from uninstrumented wall times and peak process
RSS for [`simplicial_tensors.integer_linalg`](../../src/simplicial_tensors/integer_linalg.py)
(`column_hnf`, `smith_normal_form`, and `integral_kernel`).

The driver executes every measurement inside a fresh worker process importing
the installed library implementation directly and does not duplicate any
normal-form algorithm.

## Dependencies

Core runtime dependencies only (`numpy`, `sympy`, `scipy`).

## Independent verification and mathematical sufficiency

Verification runs outside the timed interval and is independent of
`simplicial_tensors.integer_linalg`:

- **Input rank:** For $A \in \mathbb{Z}^{m \times n}$, the exact rational rank
  $r = \operatorname{rank}_{\mathbb{Q}} A$ is computed via SymPy's
  `DomainMatrix.from_Matrix(A).to_field().rank()`, independently of the
  candidate output's dimensions.
- **Hermite and Smith certificates:** Require a valid `HermiteResult` or
  `SmithResult` whose stored `original` matrix equals the actual supplied input
  $A$, whose `verify()` method passes, and whose `rank` equals $r$.
- **Full integral kernel (`integral_kernel`):** Set $z = n - r$. A candidate
  $K$ passes precisely when:
  1. $K$ is an exact SymPy integer matrix (every entry is `sp.Integer`,
     rejecting floats, Booleans, fractions, and malformed objects before
     coercion) of shape $n \times z$;
  2. $A K = 0$;
  3. Either $z = 0$ (where the empty left-inverse condition is automatic) or
     $K$ admits an integral left inverse $B \in \mathbb{Z}^{z \times n}$ with
     $B K = I_z$, tested independently by SymPy's column Hermite normal form
     `hermite_normal_form(K.T) == sp.eye(z)` (equivalently
     $\operatorname{im}_{\mathbb{Z}} K^T = \mathbb{Z}^z$, or all $z$ integral
     Smith invariant factors equal to $1$).

**Why $B K = I_z$ is both necessary and sufficient:** If an integral matrix
$B$ satisfies $B K = I_z$, then the $z$ columns of $K$ are linearly independent
and therefore span $\ker_{\mathbb{Q}} A$ by dimension. For any integral vector
$x \in \mathbb{Z}^n$ with $A x = 0$, write $x = K c$ with $c \in \mathbb{Q}^z$;
then $c = B K c = B x \in \mathbb{Z}^z$, so $K$ spans the entire integral
kernel $\ker_{\mathbb{Z}} A$. Conversely, because $\mathbb{Z}^n / \ker_{\mathbb{Z}} A \cong \operatorname{im}_{\mathbb{Z}} A \subseteq \mathbb{Z}^m$
is a free abelian group, $\ker_{\mathbb{Z}} A$ is a direct summand of
$\mathbb{Z}^n$, so any integral basis $K$ of $\ker_{\mathbb{Z}} A$ admits an
integral left inverse $B$ with $B K = I_z$.

## Suites and inputs

Each input is identified by both its explicit `shape` and the SHA-256 `digest`
of its compact JSON row encoding (`separators=(',', ':')`), distinguishing
zero-dimensional shapes such as `0x0`, `0x3`, and `3x0`.

- **`smoke`**: Twelve deterministic cases covering empty rectangles (`0x0`,
  `0x3`, `3x0`), a `3x4` zero matrix, tall full-column-rank (`5x3`), wide
  dependent (`3x5`), dependent and full-rank `4x4` squares, a large-entry `2x3`
  matrix (`> 64` bits), the `(2, 1, 1)` and `(2, 3, 5)` kernel witnesses, and
  the degree-1 generator matrix from
  `integral_generated_complex(incidence_matrix((2, 1, 0)))`.
- **`nullity`**: Five cases with nonzero nullity (`integral_homology_inc_210_deg1`,
  `wide_3x5_dep`, dense `8x12` and `10x15` matrices from seed `20261219`, and a
  rank-deficient `12x12` product from seed `20261219`).
- **`dense`**: Square `n x n` matrices drawn with a fresh generator per
  `(seed, n)` via `np.random.default_rng(seed).integers(-5, 6, size=(n, n), dtype=np.int64)`.
  Default seeds are `20261219`, `20261220`, and `20261221` at sizes
  `8, 12, 16, 20`. Seed `20261219` at `n = 20` has digest
  `16c0780eba56129dca3f7e6479447d4f01fa383d984a86b2b1f72febb2661d76`.
- **`probe`**: Bounded subprocess probes (default `25x25` and `30x30`
  `column_hnf` on seed `20261219`) with configurable bit-length (`--max-bits`,
  default `32768`), wall-time (`--timeout`, default `30` s), and address-space
  memory (`--mem-mb`, default `2048` MiB) limits.

## Auditability, timing scope, and exit policy

- **Separate labels for kernels and transforms:** `finals.kernel` records the
  final bit length of the returned kernel basis $K$, while `finals.right_transform`
  and `finals.left_transform` record actual returned transforms and are marked
  `"unknown"` when a routine (such as `integral_kernel`) does not return them.
- **Explicit check statuses:** Every record reports `verification_status`
  (`"passed"`, `"failed"`, or `"skipped"`) and `observer_comparison_status`
  (`"passed"`, `"failed"`, or `"skipped"`). Bounded probes skip the second
  uninstrumented comparison by default (`observer_comparison_status: "skipped"`)
  unless `--probe-check-observer` is passed.
- **Resource limits and worker errors:** `limits_applied` reports whether
  `RLIMIT_AS` was actually installed in the worker. Intentional censoring uses
  `status` in `{"censored_bits", "censored_timeout", "censored_memory"}`;
  unexpected worker failures use `status: "worker_error"` and are never
  relabeled as memory limits.
- **Timer and RSS scope:** Uninstrumented timing workers assemble the input
  matrix before warm-up (`--warmup`, default `1`) and timed repetitions
  (`--repeats`, default `3`), sample process peak RSS (`ru_maxrss`, KiB/MiB)
  immediately after the timed loop and **before** post-run verification, and
  record worker provenance (driver/implementation paths, Git revisions, source
  SHA-256 digests, and dirty status). Pass `--impl-python` and
  `--expected-impl-rev` to replay against another editable worktree environment.
- **CLI validation and exit status:** Invalid controls (negative `--warmup`,
  `--repeats < 1`, nonpositive/nonfinite limits, unknown/empty `--routines`, or
  flags that perform no work) fail before execution with exit status `2`.
  Completed runs and intentionally censored probes exit `0` (`overall_status`
  is `"passed"` or `"completed_with_censoring"`). Any worker error,
  verification failure, or observer mismatch writes diagnostic JSON and exits
  with status `1` (`overall_status: "failed"`).

## Runnable commands

Run from an installed checkout. Default runs write JSON reports only under
`experiments/results/integer_linalg_benchmarks/runs/` (untracked):

```bash
# Smoke suite (growth + uninstrumented timings)
python -m experiments.integer_linalg_benchmarks --suite smoke --warmup 1 --repeats 3 --tag smoke

# Nonzero-nullity suite
python -m experiments.integer_linalg_benchmarks --suite nullity --warmup 1 --repeats 3 --tag nullity

# Dense 20x20 comparison across declared seeds
python -m experiments.integer_linalg_benchmarks \
  --suite dense --seeds 20261219,20261220,20261221 --sizes 20 \
  --warmup 1 --repeats 3 --tag dense20

# Bounded 25x25 and 30x30 HNF probes (seed 20261219, 32768-bit / 30s / 2048 MiB limits)
python -m experiments.integer_linalg_benchmarks \
  --suite probe --probe-seed 20261219 --probe-sizes 25,30 \
  --max-bits 32768 --timeout 30 --mem-mb 2048 --tag probe

# Matched replay against a separate detached worktree environment
python -m experiments.integer_linalg_benchmarks \
  --suite dense --seeds 20261219,20261220,20261221 --sizes 20 \
  --impl-python /path/to/worktree-env/bin/python --expected-impl-rev b6b3bb2 \
  --warmup 1 --repeats 3 --tag replay_control
```

Pass `--no-write` to print JSON to stdout without writing a run file.

## Interpretation limits

Measurements hold only for the recorded inputs, seeds, sizes, Python/NumPy/SymPy
versions, loaded implementation revision, and hardware; no universal runtime or
coefficient-growth bound follows from these finite runs. Keep timing thresholds
out of CI.
