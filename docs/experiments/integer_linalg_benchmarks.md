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

## Verification and mathematical sufficiency

Verification runs outside the timed interval. Input rank and integral kernel
primitivity are recomputed independently with SymPy, whereas Hermite and Smith
certificate checks additionally invoke the library's own `verify()` methods:

- **Input rank (independent):** For $A \in \mathbb{Z}^{m \times n}$, the exact
  rational rank $r = \operatorname{rank}_{\mathbb{Q}} A$ is computed via
  SymPy's `DomainMatrix.from_Matrix(A).to_field().rank()`, independently of the
  candidate output's dimensions.
- **Hermite and Smith certificates (library `verify()` plus independent rank):**
  Require a valid `HermiteResult` or `SmithResult` whose stored `original`
  matrix equals the actual supplied input $A$, whose library `verify()` method
  passes, and whose `rank` equals the independently computed $r$.
- **Full integral kernel (`integral_kernel`, independent):** Set $z = n - r$. A
  candidate $K$ passes precisely when:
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

## Measurement modes: growth, probes, and timings

Each worker subprocess runs one of three distinct modes:

- **Growth (`measure_growth_subprocess`, `growth` array in `smoke`/`nullity`/`dense`):**
  Runs an instrumented call (`BitLengthObserver`) across the requested routines
  (`column_hnf`, `smith_normal_form`, `integral_kernel`), checks output
  verification and observer invariance against an uninstrumented call, and
  records operation counts, peak bit lengths, and final bit lengths. Regular
  CLI suites (`smoke`, `nullity`, `dense`) run growth **uncapped** (no
  `max_bits` limit, so any `censored_bits` reply fails validation as an
  unexpected stop); the direct Python helpers `measure_growth` and
  `measure_growth_subprocess` additionally accept an explicit `max_bits`
  (including `0` for zero-bit initialization tests).
- **Probes (`run_bounded_probe_subprocess`, `probes` array in `--suite probe` / `all`):**
  Runs bounded, instrumented `column_hnf`-only subprocesses with positive
  `--max-bits` ($\ge 1$), wall-time `--timeout`, and address-space `--mem-mb`
  limits, optional observer invariance (`--probe-check-observer`), and
  process-level `probe_elapsed_s` / `peak_rss_kib`.
- **Timings (`measure_timing_subprocess`, `timings` array in `smoke`/`nullity`/`dense`):**
  Runs uninstrumented warm-up and timed repetitions without any observer or
  bit-length cap, sampling `ru_maxrss` before post-run per-repetition
  verification.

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

## Auditability, timing scope, source identity, and exit policy

- **Per-repetition timing verification:** Uninstrumented timing workers assemble
  the input matrix before warm-up (`--warmup`, default `1`, recorded separately
  from `--repeats`) and timed repetitions (`--repeats`, default `3`). Each
  uninstrumented call is timed individually; all `repeats` measured results are
  retained (with mutable matrices snapshotted without coercion so later calls
  cannot overwrite earlier evidence) and verified in order outside the timed
  intervals. Every timing record reports ordered `repetition_verifications`
  (one per elapsed time), one-based `failed_repetitions`, `verified_count`, and
  `measured_count`. A completed timing requires exactly `repeats` valid
  measured results; any failure at any position retains individual diagnostic
  `wall_times_s`, withholds `median_s` (`null`), marks the record
  `verification_failed`, and fails the aggregate and CLI.
- **RSS and probe timing scope:** Linux `ru_maxrss` (`peak_rss_kib` /
  `peak_rss_mib`) is a process high-water mark including interpreter startup,
  imports, warm-up, timed calls, and retained outputs for all measured
  repetitions; timing workers sample it immediately after the timed loop and
  **before** post-run verification (`rss_scope:
  "sampled_after_timed_loop_before_verification"`,
  `retained_results_during_rss_sample: true`). Bounded probes report
  `probe_elapsed_s` (parent wall time including process startup, import,
  observation, optional observer comparison, and verification) separately from
  probe `peak_rss_kib` / `peak_rss_mib` and never conflate either with
  uninstrumented timing medians.
- **Separate labels for kernels and transforms:** `finals.kernel` records the
  final bit length of the returned kernel basis $K$, while `finals.right_transform`
  and `finals.left_transform` record actual returned transforms. An unused left
  transform (for `column_hnf` and HNF-based `integral_kernel`) is `null`; an
  actually used transform not returned by the routine (such as
  `right_transform` on `integral_kernel`, or `left_transform` on the historical
  Smith-based `integral_kernel`) is marked `"unknown"`.
- **Worker reply validation and error diagnostics:** Growth, timing, and probe
  subprocesses share one worker execution and validation path. Subprocess
  output is captured as raw bytes and decoded as strict UTF-8 so non-UTF-8
  bytes, invalid JSON (including literal `10**400`), or non-object replies
  become `worker_error` records with `error_stage: "worker_reply_parse"`
  without aborting the parent. By contrast, valid JSON containing the 401-digit
  decimal expansion of $10^{400}$ (in `wall_times_s` or `peak_rss_kib`) parses
  as JSON and is then rejected during validation
  (`error_stage: "worker_reply_validation"`) when conversion to a finite
  IEEE-754 float overflows. Every field is type-checked before membership,
  arithmetic, or float conversion—rejecting lists/objects as statuses,
  booleans or floats in integer dimensions, counts, or indices (including
  nested `input_id.shape`, `repetition`, and `failed_repetitions`), and
  nonfinite or nonnumeric timing/RSS values.
  Completion validation separates checks common to all modes from mode-specific
  fields:
  - *Common to all completed records (growth, probes, and timings):*
    consistent identity (`case`, `family`, `routine`, `shape`, `digest`,
    `input_id`), rank/nullity consistency, verification flags (`verified`,
    `verification_status`), expected observer comparison status
    (`observer_comparison_status`), and provenance.
  - *Growth and probe measurements:* exact nonnegative integer peak and final
    bit lengths satisfying the measured dominance inequalities below
    (respecting absent/inapplicable `null`, unobserved `null` or `"unknown"`,
    control unobservable inverse peaks, Smith- vs HNF-based `integral_kernel`
    transform fields, empty `nullity == 0` kernels with `finals.kernel == 0`,
    and bit-stop peak consistency). Verified growth records do not require
    timing or RSS fields.
  - *Probe worker limits and RSS (vs. parent-added fields):* Hermite-only
    routine (`column_hnf`); the worker validator requires
    `max_bits_applied: true`, a Boolean `mem_limit_applied` (which may be
    `false`), a string note (`mem_limit_note`), and RSS KiB/MiB rounding
    agreement against `round(peak_rss_kib / 1024.0, 3)` within absolute
    tolerance $10^{-9}$ (`rel_tol=0.0, abs_tol=1e-9`). After worker reply
    validation, the parent process adds `timeout_s_applied` and
    `probe_elapsed_s` to the returned probe record.
  - *Timing samples, scope, and repetition verdicts:* RSS KiB/MiB rounding
    agreement within $10^{-9}$, `rss_scope`
    (`"sampled_after_timed_loop_before_verification"`),
    `retained_results_during_rss_sample: true`, all eight `timing_scope`
    boolean flags (`includes_import`, `includes_generator`,
    `includes_input_assembly`, `includes_warmup`, `includes_verification`,
    `includes_observer_comparison`, and `instrumented` all `false`;
    `includes_input_validation` `true`), plus matching timing sample counts
    (`measured_count`, `verified_count`, `repeats`), `median_s`, and ordered
    per-repetition verdicts (`repetition_verifications`, `failed_repetitions`).
  Launch, execution, revision, parse, and
  validation errors emit `status: "worker_error"` preserving requested
  identity, `error_stage` (`worker_launch`, `worker_execution`,
  `worker_revision_check`, `worker_reply_parse`, `worker_reply_validation`),
  and concise error details. Checks that never ran report `verified: null` and
  `verification_status` of `"skipped"` or `"unknown"`, reserving `"failed"`
  for rejected mathematical outputs. Valid sibling records before and after a
  bad worker are preserved in the same report.
- **Measured peak and final dominance inequalities:** For an $m \times n$
  input matrix $A$ with maximum entry bit length $b(A)$ (`0` if empty or all
  zero), every completed growth or probe record must satisfy:
  1. `peaks.working >= b(A)` (and `peaks.working == 0` when $b(A) = 0$).
  2. Every observed transform or inverse starts at an identity matrix of
     dimension $m$ (left) or $n$ (right), so its observed peak is $\ge 1$ in
     positive dimension and `0` in dimension `0`.
  3. For `column_hnf` and `smith_normal_form`, `finals.form <= peaks.working`
     with `finals.form > 0` iff $\operatorname{rank}_{\mathbb Q} A > 0$; each
     returned unimodular transform or inverse has bit length $\ge 1$ in
     positive dimension (`0` in dimension `0`) and fits its own observed peak
     whenever that peak is an integer (never comparing against `"unknown"`).
  4. For `integral_kernel`, the returned basis $K$ consists of columns of the
     right transform $V$, so `finals.form == finals.kernel <= peaks.right`
     with `finals.kernel > 0` iff $z = n - \operatorname{rank}_{\mathbb Q} A > 0$
     (not bounded by `peaks.working`, so $0_{3\times 4}$ and $0\times 3$ remain
     valid with `peaks.working == 0` and `finals.kernel == peaks.right == 1`).
  5. When `--max-bits` is active, no completed observed peak may exceed
     `max_bits`; at a bit stop (`censored_bits`), the exceeded matrix peak
     equals `observed_lower_bound_bits > max_bits` while all other sampled
     observed peaks stay $\le \text{max\_bits}$ and satisfy the input/identity
     lower bounds. For positive `max_bits`, an initialization stop
     (`exceeded_at_step == 0`, `censored_at_init == true`) can occur only when
     $b(A) > \text{max\_bits}$ on `exceeded_matrix == "work"`, with
     `peaks.working == observed_lower_bound_bits == b(A)` and no numeric
     transform or inverse sampled before the stop (`left`, `right`, and
     `left_inverse` are `null`, and `right_inverse` is `null` when observable
     or `"unknown"` on historical unobservable implementations). Conversely,
     when $b(A) > \text{max\_bits}$, a later operation stop is rejected. Direct
     API calls with `max_bits == 0` preserve `on_init` sampling order (`work`,
     then `left` when used, then `right`) on zero and empty shapes and require
     exact nonnegative integers (rejecting Booleans such as `False` and floats
     such as `0.0`) for every sampled peak:
     - On the empty $0 \times 3$ input (`empty_0x3`), `smith_normal_form` (and
       historical Smith-based `integral_kernel`) observes `peaks.working == 0`
       and the empty $0 \times 0$ left identity `peaks.left == 0` (sampled
       zero, which requires zero rows $m = 0$), then stops on the $3 \times 3$
       right identity with `peaks.right == 1` (`exceeded_matrix == "right"`,
       `observed_lower_bound_bits == 1`); `column_hnf` and HNF-based
       `integral_kernel` do not use a left transform (`peaks.left == null`,
       absent) and stop at `peaks.right == 1`.
     - On the zero $3 \times 4$ input (`zero_3x4`), `smith_normal_form`
       observes `peaks.working == 0` and stops on the $3 \times 3$ left
       identity with `peaks.left == 1` (`exceeded_matrix == "left"`,
       `observed_lower_bound_bits == 1`) and `peaks.right == null`
       (unobserved, because initialization stopped before sampling the right
       identity).
     Validation preserves the three-way distinction between **absent**
     (`null` for an unused transform such as `left` on `column_hnf` or
     HNF-based `integral_kernel`), **unobserved** (`null` for a transform not
     reached before an earlier stop, or `"unknown"` when a historical
     implementation does not expose an inverse peak or return a used
     transform), and **sampled zero** (`0`, an exact `int` recorded when an
     empty $0 \times 0$ transform or zero/empty working matrix was actually
     observed).
- **Source identity and `--expected-impl-rev`:** Driver and implementation
  provenance are recorded separately (paths, SHA-256 digests, Git revisions,
  dirty flags, tracked status, blob match, and `*_source_identity_status`),
  allowing different driver and implementation commits. Git identity is bound
  strictly to the resolved file itself: an ignored or untracked module (such as
  a wheel installed under `.venv/` inside a checkout) never inherits the
  enclosing checkout's SHA and reports `impl_git_revision: "unknown"` with an
  unverified status. Without `--expected-impl-rev`, installed wheels run with
  honest unverified source identity. When `--expected-impl-rev` is passed, the
  loaded module must resolve to the tracked
  `src/simplicial_tensors/integer_linalg.py` of a Git worktree whose `HEAD`
  uniquely matches the requested commit and whose on-disk bytes equal the Git
  blob `HEAD:src/simplicial_tensors/integer_linalg.py`.
- **Controls, probe limits, and bit-stop phases:** Bounded probes are
  Hermite-only (`column_hnf`). `--suite probe` defaults to `column_hnf` and
  rejects explicit alternatives; `--suite all` distinguishes
  `regular_routines` from `probe_routine` in `parameters` and rejects explicit
  routine sets excluding `column_hnf` when probes are enabled. Nonnegative RNG
  seeds (`--seeds`, `--probe-seed`) and nonnegative matrix sizes are enforced
  before generation; seed `0` and size `0` are valid and remain distinct from
  `"unknown"`. `parameters` records `probe_timeout_s` (`--timeout`, default
  `30.0` s) separately from `worker_timeout_s` (`max(--timeout, 120.0)` s for
  regular growth and timing workers). Normal probes report actual `RLIMIT_AS`
  installation (`mem_limit_applied: true` or `false` with note) and
  `max_bits_applied: true`; a timeout before any worker reply establishes
  `timeout_s_applied: true` only and marks worker-side `max_bits_applied`,
  `mem_limit_applied`, `completed_operations`, and `last_completed_step` as
  `"unknown"`. Bit-limit stops distinguish initialization (`exceeded_at_step: 0`,
  `censored_at_init: true`, `exceeded_phase: "initialization"`,
  `completed_operations: 0`) from later elementary operations
  (`exceeded_at_step == last_completed_step + 1 >= 1`,
  `exceeded_phase: "operation"`), recording the first observed excess
  (`observed_lower_bound_bits`, `exceeded_matrix`) and completed op counts.
- **Explicit check statuses and exit policy:** Every record reports
  `verification_status` (`"passed"`, `"failed"`, `"skipped"`, or `"unknown"`)
  and `observer_comparison_status` (`"passed"`, `"failed"`, `"skipped"`, or
  `"unknown"`). Bounded probes skip the second uninstrumented comparison by
  default unless `--probe-check-observer` is passed. Invalid CLI controls fail
  before any work with exit status `2`. Verified runs exit `0`
  (`overall_status: "passed"`). Intentional censoring (`censored_bits`,
  `censored_timeout`, `censored_memory`) with zero failures exits `0` with
  `overall_status: "completed_with_censoring"`, an explicit `censoring_reason`,
  and censored records counted in `summary.censored` (never
  `summary.completed`). Any worker error, verification failure, or observer
  mismatch writes diagnostic JSON (to stdout with `--no-write` or to the run
  file) and exits `1` (`overall_status: "failed"`); failure dominates censoring
  in a mixed report.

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
  --max-bits 32768 --timeout 30 --mem-mb 2048 --probe-check-observer --tag probe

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
coefficient-growth bound follows from these finite runs. Local worker reply
validation detects malformed or inconsistent replies from local workers; it
does not establish cryptographic authenticity, re-prove an unobserved
computation, or reconstruct an entire unreported execution from peak values.
Keep timing thresholds out of CI.
