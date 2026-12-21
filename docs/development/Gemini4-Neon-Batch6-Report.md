# Gemini 4 Neon · Batch 6 Evidence Report

20 December 2026 · WSL2 · `flengyel/SimplicialTensors` · `main`

- **Assignment:** [Gemini4-Neon-Batch6.md](Gemini4-Neon-Batch6.md)
- **Prior review:** [Gemini4-Neon-Batch5-Review.md](Gemini4-Neon-Batch5-Review.md)
- **Prior report (preserved untouched):** [Gemini4-Neon-Batch5-Report.md](Gemini4-Neon-Batch5-Report.md)
- **Baseline (`BASE`):** `5d59f9a46a8dff01ac6a80459e270f8e81de9501`
- **Benchmark control implementation (`CONTROL`):** `b6b3bb2ad93ae8e8d7921828f23765fa1a6a261f`
- **Adopted library implementation (`ADOPTED`):** `ac293d5b2cfb453e8af587beee4f6e9b45a76728`
- **Final tested implementation (`TESTED`):** `cbbc8453eb22806fdfe3ee2b24fd0e87d0d3d2d5`
- **Report commit (`REPORT`):** committed alone directly on top of `TESTED` (see `origin/main`).

---

## 1. Environment, provenance, and topic commits

### Host and tool versions (WSL2)

| Component | Version / details |
| --- | --- |
| OS / Kernel | Debian GNU/Linux 13 (trixie), `Linux 6.6.87.2-microsoft-standard-WSL2 x86_64` |
| Local Python | `3.13.5` (only local Python interpreter; `3.10–3.12` tested in hosted GitHub Actions CI; SageMath `sage.all` unavailable locally) |
| Core `.venv` packages | `numpy 2.5.5`, `scipy 1.18.1`, `sympy 1.14.0`, `SimplicialTensors 0.1.0` (editable from `src/`) |
| Dev `.venv` tools | `pytest 9.2.0`, `ruff 0.17.8`, `mypy 2.5.0`, `bandit 1.9.4` (core `.venv` free of `dask` and `networkx`) |
| Optional test packages | `dask 2026.11.0` (`dask[bag]`), `networkx 3.7` (isolated `/tmp` environments only) |

### Intervening changes from Batch 5 report (`3a54fff775db192b5f54fc9306dbc3b3cd7bf450`) to `BASE` (`5d59f9a46a8dff01ac6a80459e270f8e81de9501`)

`git merge-base --is-ancestor 3a54fff775db192b5f54fc9306dbc3b3cd7bf450 "$BASE"` succeeded. The diff added only `docs/development/Gemini4-Neon-Batch5-Review.md` (+63) and `docs/development/Gemini4-Neon-Batch6.md` (+156).

### Batch 6 implementation commits (`BASE..TESTED`, 4 commits, 3 files, `+2049/-239`, **0 changes to `src/`**)

| # | SHA | Topic | Changed files |
| --- | --- | --- | --- |
| 1 | `abd4f3506f0c1609dcc013993f762c3b4733c5aa` | §2 Certify every measured timed return in order, snapshot mutable matrices, withhold `median_s` on failure, label RSS scope including retained results | `experiments/integer_linalg_benchmarks.py`, `tests/test_integer_linalg_benchmarks.py` |
| 2 | `ef942f43760476404c6330443697beaa7ef39c0d` | §3 Shared worker runner and strict reply validator, diagnostic `worker_error` preservation (without false math-failure verdicts), Git tracked-blob source binding for `--expected-impl-rev`, enclosing-checkout regression | `experiments/integer_linalg_benchmarks.py`, `tests/test_integer_linalg_benchmarks.py` |
| 3 | `4c019607290d83a1acf6a96e55cb900e870300fa` | §4 Hermite-only probes, nonnegative RNG seeds (preserving seed `0` and size `0`), separate `worker_timeout_s`/`probe_timeout_s`, unknown worker limits on pre-reply timeout, step-0 vs later bit-stop phases, failure-dominates-censoring exits | `experiments/integer_linalg_benchmarks.py`, `tests/test_integer_linalg_benchmarks.py` |
| 4 | `cbbc8453eb22806fdfe3ee2b24fd0e87d0d3d2d5` | §5 Document exact per-repetition verification, RSS scope, worker validation, Git blob source binding, probe limits, bit-stop phases, and exit semantics | `docs/experiments/integer_linalg_benchmarks.md` |

---

## 2. Disposition of every Batch 5 review issue (§§2–4)

| Issue | Smallest witness | Observed on `BASE` (`5d59f9a`) | Observed on `TESTED` (`cbbc845`) | Named tests & guide impact |
| --- | --- | --- | --- | --- |
| Only last timed return verified (§2) | $A=(1,0)$, `warmup=0`, injected returns $(b,g)$ and $(g,b,g)$ with $g=(0,1)^t$, $b=(0,2)^t$, and HNF/Smith certificates for $(0,1)$ | `(b,g)` and `(g,b,g)` returned `status="completed"`, `verified=True`, `verification_status="passed"` for all 3 routines; only `(g,b)` failed | Retains all `repeats` measured returns through RSS sample (snapshotting mutable matrices without coercion), verifies each in order with 1-based `failed_repetitions`, retains diagnostic `wall_times_s`, withholds `median_s=None`, fails record/aggregate/CLI (`exit 1`) for every failing position | `test_timing_certifies_every_repetition_for_kernel_hnf_and_smith`, `test_timing_distinct_warmup_and_mutable_snapshot_protection`, `test_parent_cli_fails_when_first_timed_repetition_is_bad`; guide updated |
| Minimal / malformed worker reply accepted or crashed without JSON (§3.1–3.2) | Temporary worker printing `{"status":"completed"}` on `--suite dense --sizes 1 --seeds 3 --routines integral_kernel`; nonexistent `--impl-python`; empty stdout; wrong `--expected-impl-rev` | Fake worker exited `0` (`overall_status="passed"`, `completed=2`); nonexistent exe raised uncaught `FileNotFoundError`; empty reply raised `JSONDecodeError`; wrong rev set `verification_status="failed"`, `verified=False` | Shared `_invoke_worker_subprocess` + `_validate_worker_record` rejects incomplete/swapped/contradictory/spurious-skip replies; launch/nonzero/parse/validation/revision errors emit diagnostic `worker_error` JSON (`exit 1`, `verified=None`, `verification_status` `"skipped"` or `"unknown"`, never `"failed"`), preserving valid sibling records in stdout (`--no-write`) and saved files | `test_minimal_completed_worker_rejected_for_growth_timing_and_probe`, `test_validate_worker_record_rejects_swapped_contradictory_missing_and_spurious_skip`, `test_worker_error_diagnostics_and_sibling_preservation`, `test_cli_exits_nonzero_on_worker_failure_retaining_diagnostics` |
| Enclosing Git SHA ascribed to ignored `.venv/` module (§3.3–3.4) | Clean temp Git repo tracking `src/simplicial_tensors/integer_linalg.py` at `SHA`, ignoring `.venv/` containing a different module | `_git_info_for_path(ignored_mod)` returned `(SHA, dirty=False)` | `_git_info_for_file` checks `git ls-files --error-unmatch` and `git cat-file -p HEAD:<relpath>`; ignored `.venv/` module reports `impl_git_revision="unknown"`, `impl_git_dirty=None`, `unverified_untracked_or_ignored_module` and fails `--expected-impl-rev SHA`; changed tracked file and missing revision fail; clean tracked module passes (even with a different driver commit); wheels work without `--expected-impl-rev` | `test_enclosing_checkout_ignored_module_and_source_identity_binding`; exercised in real detached editable worktrees in §3 |
| Controls and reported limits disagreed (§4) | `--suite probe --probe-sizes 1 --routines smith_normal_form`; `--seeds -1`; pre-reply probe timeout (`sleep 5` under `timeout=0.2`); `max_bits=2` init stop | Probe + Smith ran `column_hnf` and exited `0`; `--seeds -1` reached NumPy and exited `1`; pre-reply timeout reported `max_bits_applied=True` | `--suite probe` defaults to `column_hnf` and rejects alternatives (`exit 2`); `--suite all` separates `regular_routines`/`probe_routine` and rejects probe-enabled sets excluding `column_hnf`; negative seeds exit `2` before generation while seed `0` and size `0` pass; `worker_timeout_s` vs `probe_timeout_s` reported separately; pre-reply timeout sets only `timeout_s_applied=True` with `max_bits_applied="unknown"`, `mem_limit_applied="unknown"`, `completed_operations="unknown"`; step-0 init stop distinct from later operation excess; failure dominates censoring (`exit 1`) | `test_cli_rejects_invalid_controls_with_nonzero_exit`, `test_zero_size_and_seed_zero_and_timeout_parameter_reporting`, `test_bit_stop_init_vs_later_and_mem_limit_failure`, `test_probe_pre_reply_timeout_and_mixed_censoring_vs_failure`, `test_bounded_probe_subprocess_censors_cleanly_and_reports_limits` |

---

## 3. Matched benchmark replay: `CONTROL` (`b6b3bb2`) vs `ADOPTED` (`ac293d5`) (§5)

### Setup, provenance, and coverage totals

Using the clean `TESTED` driver (`cbbc8453eb22806fdfe3ee2b24fd0e87d0d3d2d5`, `integer_linalg_benchmarks.py` SHA-256 `ded240ccf79e3e730d9327b2f8d30204e1aeba26828ee63f229a63ef87138542`) with `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1`, we ran both historical commits in separate clean detached worktrees and editable virtual environments:

- **`CONTROL` (`b6b3bb2ad93ae8e8d7921828f23765fa1a6a261f`):** `/tmp/simplicial-b6-tested.UR1vhbBg/control/src/simplicial_tensors/integer_linalg.py`, SHA-256 `48d8c695715f85d213c0ddb3b453df7a13cf65e685cf23d5d22a64e84322bb58`, `impl_git_dirty=False`, `impl_git_tracked=True`, `impl_blob_matches_head=True`, `impl_source_identity_status="verified_tracked_git_blob"`.
- **`ADOPTED` (`ac293d5b2cfb453e8af587beee4f6e9b45a76728`):** `/tmp/simplicial-b6-tested.UR1vhbBg/adopted/src/simplicial_tensors/integer_linalg.py`, SHA-256 `df9e53b3061b8f0b6f471bc0610d857e56405923e51d71553243231cd6af9319`, `impl_git_dirty=False`, `impl_git_tracked=True`, `impl_blob_matches_head=True`, `impl_source_identity_status="verified_tracked_git_blob"`.

**Coverage totals (generated from the 7 untracked JSON files under `experiments/results/integer_linalg_benchmarks/runs/`):**

| Suite / role | Growth records | Timing records | Individual measured timing verifications | Probe records | Overall status |
| --- | ---: | ---: | ---: | ---: | --- |
| `smoke` (`control` + `adopted`, 12 cases × 3 routines × 2) | 72 | 72 | 216 / 216 passed | 0 | `passed` |
| `nullity` (`control` + `adopted`, 5 cases × 3 routines × 2) | 30 | 30 | 90 / 90 passed | 0 | `passed` |
| `dense` $n=20$ (`control` + `adopted`, 3 seeds × 3 routines × 2) | 18 | 18 | 54 / 54 passed | 0 | `passed` |
| `probe` (`adopted` only, $n \in \{25, 30\}$, `--probe-check-observer`) | 0 | 0 | 0 | 2 | `passed` |
| **Total** | **120** | **120** | **360 / 360 passed** | **2** | **`passed`** |

**Timing and RSS scope:** Every timing worker ran `warmup=1` and `repeats=3`, timed only the uninstrumented routine call (excluding import, generator, input assembly, warm-up, and verification), retained all 3 measured results through the `ru_maxrss` sample (Linux process high-water mark including startup, imports, warm-up, timed calls, and retained outputs), and then independently verified every measured return in order outside the timed intervals. Control `matrix.inv()` intermediate inverse peaks remain `"unknown"`.

### Correction to Batch 5 report §3 (`integral_homology_inc_210_deg1`)

Three rows in the historical [Batch 5 report](Gemini4-Neon-Batch5-Report.md) mislabeled `integral_homology_inc_210_deg1` as $4\times 3$. Direct inspection of `integral_generated_complex(incidence_matrix((2, 1, 0))).generator_matrices[1]` and all JSON records across both `smoke` and `nullity` suites and both implementations confirms:

$$
A = \begin{pmatrix}0 & 1 & -1 \\ 0 & 1 & -1 \\ 1 & 0 & -1\end{pmatrix},
\qquad \text{shape } 3\times 3, \quad \operatorname{rank}_{\mathbb Q} A = 2, \quad \operatorname{nullity} = 1,
\qquad \ker_{\mathbb Z} A = \mathbb Z (1, 1, 1)^t
$$

with row digest `9d0c4c86bee4882698113f1d308f7c38303cc8650c850e339abe603c56b781b0` (primitive kernel generator $(1, 1, 1)^t$ up to sign, verified in both suites). The historical Batch 5 report is preserved untouched; the tables below record the corrected $3\times 3$ shape.

### Dense $20\times 20$ matched replay (all 9 pairs, rank 20, nullity 0)

| Case (digest prefix) | Routine | Work pk (`ctrl -> adopt`) | Right pk (`ctrl -> adopt`) | $V^{-1}$ pk (`ctrl -> adopt`) | Adopt finals (`form`/`K`/`V`) | Ops (`ctrl -> adopt`) | Control times (ms) | Ctrl med (ms) | Adopted times (ms) | Adopt med (ms) | Peak RSS (`ctrl -> adopt`, MiB) |
| --- | --- | ---: | ---: | ---: | --- | ---: | --- | ---: | --- | ---: | --- |
| `dense_s20261219_n20` (`16c0780eba56`) | `column_hnf` | `4824 -> 354` | `4824 -> 353` | `unknown -> 297` | `62` / `None` / `61` | `932 -> 964` | `[31.41, 23.75, 19.48]` | 23.75 | `[44.27, 31.75, 25.86]` | **31.75** (slower) | `72.4 -> 72.5` |
| `dense_s20261219_n20` (`16c0780eba56`) | `smith_normal_form` | `3838 -> 3838` | `3895 -> 3895` | `unknown -> 1864` | `62` / `None` / `3895` | `981 -> 981` | `[191.12, 247.13, 275.67]` | 247.13 | `[58.36, 31.13, 44.84]` | 44.84 | `73.0 -> 72.6` |
| `dense_s20261219_n20` (`16c0780eba56`) | `integral_kernel` | `3838 -> 354` | `3895 -> 353` | `unknown -> 297` | `0` / `0` / `unknown` | `981 -> 964` | `[261.43, 587.27, 481.22]` | 481.22 | `[65.04, 93.83, 40.80]` | 65.04 | `73.0 -> 72.2` |
| `dense_s20261220_n20` (`ad7b14650e0c`) | `column_hnf` | `11879 -> 356` | `11875 -> 351` | `unknown -> 299` | `61` / `None` / `56` | `1001 -> 992` | `[72.30, 87.67, 56.75]` | 72.30 | `[35.70, 35.62, 42.37]` | 35.70 | `73.2 -> 72.0` |
| `dense_s20261220_n20` (`ad7b14650e0c`) | `smith_normal_form` | `2141 -> 2141` | `4282 -> 4282` | `unknown -> 2196` | `64` / `None` / `4282` | `987 -> 987` | `[281.49, 246.01, 311.17]` | 281.49 | `[34.12, 36.97, 34.63]` | 34.63 | `73.1 -> 72.4` |
| `dense_s20261220_n20` (`ad7b14650e0c`) | `integral_kernel` | `2141 -> 356` | `4282 -> 351` | `unknown -> 299` | `0` / `0` / `unknown` | `987 -> 992` | `[224.58, 203.27, 206.32]` | 206.32 | `[139.88, 175.46, 155.64]` | 155.64 | `73.2 -> 72.0` |
| `dense_s20261221_n20` (`16882f2bc192`) | `column_hnf` | `17217 -> 380` | `17215 -> 378` | `unknown -> 322` | `63` / `None` / `61` | `981 -> 1008` | `[140.17, 120.31, 122.52]` | 122.52 | `[30.33, 48.75, 41.15]` | 41.15 | `73.1 -> 72.1` |
| `dense_s20261221_n20` (`16882f2bc192`) | `smith_normal_form` | `1291 -> 1291` | `1348 -> 1348` | `unknown -> 643` | `63` / `None` / `1348` | `924 -> 924` | `[32.19, 33.45, 37.35]` | 33.45 | `[45.17, 30.14, 19.76]` | 30.14 | `72.6 -> 72.5` |
| `dense_s20261221_n20` (`16882f2bc192`) | `integral_kernel` | `1291 -> 380` | `1348 -> 378` | `unknown -> 322` | `0` / `0` / `unknown` | `924 -> 1008` | `[55.33, 81.36, 42.98]` | 55.33 | `[39.05, 31.96, 23.85]` | 31.96 | `72.5 -> 72.4` |

### Nonzero-nullity matched replay (all 15 `--suite nullity` pairs)

| Case (shape, $r$, $z$, digest prefix) | Routine | Work pk (`ctrl -> adopt`) | $V^{-1}$ pk (`ctrl -> adopt`) | Final (`form` or `K`) | Ops (`ctrl -> adopt`) | Control times (ms) | Ctrl med (ms) | Adopted times (ms) | Adopt med (ms) | Peak RSS (`ctrl -> adopt`, MiB) |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | --- | ---: | --- |
| `integral_homology_inc_210_deg1` ($3\times 3$, $r=2, z=1$, `9d0c4c86bee4`) | `column_hnf` | `1 -> 1` | `unknown -> 1` | `1` | `4 -> 4` | `[10.27, 6.47, 1.59]` | 6.47 | `[0.63, 0.60, 0.65]` | 0.63 | `71.9 -> 71.9` |
| `integral_homology_inc_210_deg1` ($3\times 3$, $r=2, z=1$, `9d0c4c86bee4`) | `smith_normal_form` | `1 -> 1` | `unknown -> 1` | `1` | `5 -> 5` | `[2.36, 5.27, 3.12]` | 3.12 | `[0.70, 0.69, 0.74]` | 0.70 | `72.0 -> 72.0` |
| `integral_homology_inc_210_deg1` ($3\times 3$, $r=2, z=1$, `9d0c4c86bee4`) | `integral_kernel` | `1 -> 1` | `unknown -> 1` | `1` | `5 -> 4` | `[12.75, 7.79, 8.13]` | 8.13 | `[1.80, 1.55, 1.67]` | 1.67 | `71.9 -> 71.8` |
| `wide_3x5_dep` ($3\times 5$, $r=2, z=3$, `d87b13fbdb41`) | `column_hnf` | `4 -> 4` | `unknown -> 3` | `2` | `10 -> 10` | `[3.04, 2.28, 2.19]` | 2.28 | `[1.30, 1.33, 1.14]` | 1.30 | `72.4 -> 71.8` |
| `wide_3x5_dep` ($3\times 5$, $r=2, z=3$, `d87b13fbdb41`) | `smith_normal_form` | `4 -> 4` | `unknown -> 3` | `3` | `11 -> 11` | `[4.09, 3.95, 5.24]` | 4.09 | `[3.19, 2.57, 2.62]` | 2.62 | `71.8 -> 71.7` |
| `wide_3x5_dep` ($3\times 5$, $r=2, z=3$, `d87b13fbdb41`) | `integral_kernel` | `4 -> 4` | `unknown -> 3` | `2` | `11 -> 10` | `[3.04, 2.72, 4.76]` | 3.04 | `[1.58, 1.62, 1.25]` | 1.58 | `71.9 -> 71.7` |
| `wide_s20261219_8x12` ($8\times 12$, $r=8, z=4$, `2ee6794d25b5`) | `column_hnf` | `67 -> 32` | `unknown -> 35` | `1` | `154 -> 164` | `[6.28, 6.28, 5.36]` | 6.28 | `[11.68, 4.85, 6.46]` | **6.46** (slower) | `72.2 -> 72.1` |
| `wide_s20261219_8x12` ($8\times 12$, $r=8, z=4$, `2ee6794d25b5`) | `smith_normal_form` | `45 -> 45` | `unknown -> 23` | `1` | `171 -> 171` | `[11.64, 12.60, 12.54]` | 12.54 | `[9.45, 4.34, 4.80]` | 4.80 | `72.2 -> 72.0` |
| `wide_s20261219_8x12` ($8\times 12$, $r=8, z=4$, `2ee6794d25b5`) | `integral_kernel` | `45 -> 32` | `unknown -> 35` | `16` | `171 -> 164` | `[6.79, 6.66, 6.84]` | 6.79 | `[6.85, 6.58, 5.87]` | 6.58 | `72.0 -> 71.8` |
| `wide_s20261219_10x15` ($10\times 15$, $r=10, z=5$, `644e264e2d23`) | `column_hnf` | `339 -> 74` | `unknown -> 77` | `1` | `311 -> 300` | `[8.18, 11.58, 11.08]` | 11.08 | `[10.81, 9.22, 9.52]` | 9.52 | `72.1 -> 71.9` |
| `wide_s20261219_10x15` ($10\times 15$, $r=10, z=5$, `644e264e2d23`) | `smith_normal_form` | `72 -> 72` | `unknown -> 28` | `1` | `273 -> 273` | `[17.43, 15.16, 20.10]` | 17.43 | `[9.55, 8.89, 13.55]` | 9.55 | `71.9 -> 72.2` |
| `wide_s20261219_10x15` ($10\times 15$, $r=10, z=5$, `644e264e2d23`) | `integral_kernel` | `72 -> 74` (**higher pk**) | `unknown -> 77` | `20` | `273 -> 300` | `[42.98, 32.51, 36.88]` | 36.88 | `[27.55, 25.82, 39.46]` | 27.55 | `71.8 -> 72.1` |
| `dep_s20261219_12x12` ($12\times 12$, $r=8, z=4$, `cd9528abb6fe`) | `column_hnf` | `178 -> 71` | `unknown -> 60` | `16` | `226 -> 217` | `[7.01, 6.21, 6.41]` | 6.41 | `[7.80, 7.32, 8.15]` | **7.80** (slower) | `71.8 -> 72.1` |
| `dep_s20261219_12x12` ($12\times 12$, $r=8, z=4$, `cd9528abb6fe`) | `smith_normal_form` | `219 -> 219` | `unknown -> 122` | `1` | `262 -> 262` | `[18.98, 16.89, 18.65]` | 18.65 | `[14.37, 13.89, 21.04]` | 14.37 | `72.2 -> 71.9` |
| `dep_s20261219_12x12` ($12\times 12$, $r=8, z=4$, `cd9528abb6fe`) | `integral_kernel` | `219 -> 71` | `unknown -> 60` | `13` | `262 -> 217` | `[11.85, 12.65, 21.39]` | 12.65 | `[5.10, 5.63, 5.47]` | 5.47 | `72.1 -> 72.0` |

### Selected `--suite smoke` pairs (including `large_entries_2x3` peak regression and $3\times 3$ degree-1 witness)

| Case (shape, $r$, $z$, digest prefix) | Routine | Work pk (`ctrl -> adopt`) | $V^{-1}$ pk (`ctrl -> adopt`) | Final (`form` or `K`) | Ops (`ctrl -> adopt`) | Control times (ms) | Ctrl med (ms) | Adopted times (ms) | Adopt med (ms) | Peak RSS (`ctrl -> adopt`, MiB) |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | --- | ---: | --- |
| `large_entries_2x3` ($2\times 3$, $r=2, z=1$, `aa79e5a193e6`) | `column_hnf` | `362 -> 242` | `unknown -> 241` | `122` | `10 -> 9` | `[2.30, 1.16, 1.02]` | 1.16 | `[0.83, 0.73, 5.06]` | 0.83 | `71.3 -> 71.9` |
| `large_entries_2x3` ($2\times 3$, $r=2, z=1$, `aa79e5a193e6`) | `smith_normal_form` | `122 -> 122` | `unknown -> 121` | `122` | `6 -> 6` | `[2.10, 1.95, 1.58]` | 1.95 | `[1.00, 0.88, 0.90]` | 0.90 | `71.7 -> 72.1` |
| `large_entries_2x3` ($2\times 3$, $r=2, z=1$, `aa79e5a193e6`) | `integral_kernel` | `122 -> 242` (**higher pk**) | `unknown -> 241` | `121` | `6 -> 9` | `[1.90, 2.47, 1.30]` | 1.90 | `[0.96, 1.14, 1.00]` | 1.00 | `71.5 -> 72.1` |
| `kernel_2_1_1` ($1\times 3$, $r=1, z=2$, `3549684c9b88`) | `integral_kernel` | `2 -> 2` | `unknown -> 2` | `2` | `3 -> 2` | `[1.34, 1.31, 1.21]` | 1.31 | `[0.54, 0.52, 1.42]` | 0.54 | `71.9 -> 72.1` |
| `kernel_2_3_5` ($1\times 3$, $r=1, z=2$, `f6d912fc4494`) | `integral_kernel` | `3 -> 3` | `unknown -> 3` | `2` | `4 -> 6` | `[1.19, 2.35, 2.43]` | 2.35 | `[0.82, 1.28, 0.74]` | 0.82 | `71.8 -> 71.7` |
| `integral_homology_inc_210_deg1` ($3\times 3$, $r=2, z=1$, `9d0c4c86bee4`) | `column_hnf` | `1 -> 1` | `unknown -> 1` | `1` | `4 -> 4` | `[1.14, 0.75, 0.71]` | 0.75 | `[0.78, 0.79, 0.86]` | **0.79** (slower) | `71.7 -> 71.4` |
| `integral_homology_inc_210_deg1` ($3\times 3$, $r=2, z=1$, `9d0c4c86bee4`) | `smith_normal_form` | `1 -> 1` | `unknown -> 1` | `1` | `5 -> 5` | `[1.67, 1.73, 1.79]` | 1.73 | `[1.05, 0.81, 0.74]` | 0.81 | `72.0 -> 72.1` |
| `integral_homology_inc_210_deg1` ($3\times 3$, $r=2, z=1$, `9d0c4c86bee4`) | `integral_kernel` | `1 -> 1` | `unknown -> 1` | `1` | `5 -> 4` | `[1.95, 1.71, 1.62]` | 1.71 | `[1.68, 1.81, 1.79]` | **1.79** (slower) | `72.1 -> 71.9` |

Across all 36 `smoke` pairs, `('large_entries_2x3', 'integral_kernel')` (`122 -> 242` bits) was the sole working-peak regression.

### Bounded adopted $25\times 25$ and $30\times 30$ `column_hnf` probes (`ac293d5`, seed `20261219`, `--probe-check-observer`)

| Case (digest prefix) | Status | Rank / nullity | Ver / obs | Ops | Peak bits (work / $V$ / $V^{-1}$) | Final bits ($H$ / $V$ / $V^{-1}$) | Observed limits applied | `probe_elapsed_s` (incl. startup + obs + ver) | Probe peak RSS (MiB) |
| --- | --- | --- | --- | ---: | --- | --- | --- | ---: | ---: |
| `probe_s20261219_n25` (`401c95fe8266`) | `completed` | 25 / 0 | `passed` / `passed` | 1637 | `547` / `543` / `473` | `82` / `79` / `5` | `max_bits=32768` (`True`), `timeout=30s` (`True`), `RLIMIT_AS=2048 MiB` (`True`) | 2.4025 s | 72.742 |
| `probe_s20261219_n30` (`e314f5a8421b`) | `completed` | 30 / 0 | `passed` / `passed` | 2739 | `824` / `820` / `729` | `99` / `95` / `5` | `max_bits=32768` (`True`), `timeout=30s` (`True`), `RLIMIT_AS=2048 MiB` (`True`) | 2.3432 s | 72.965 |

**Interpretation limits:** These endpoint replays compare the combined changes between `b6b3bb2` and `ac293d5`. Both favorable and unfavorable measurements are retained: while HNF working peaks dropped sharply on dense $20\times 20$ matrices (`4824 -> 354`, `11879 -> 356`, `17217 -> 380`), `integral_kernel` working peaks increased on `large_entries_2x3` (`122 -> 242`) and `wide_s20261219_10x15` (`72 -> 74`), and WSL2 timing medians increased on `dense_s20261219_n20`, `wide_s20261219_8x12`, and `dep_s20261219_12x12` `column_hnf`. No universal speedup, growth bound, or isolated single-change attribution follows from these two endpoints.

---

## 4. Full verification matrix: `BASE` vs `TESTED` (§5)

All checks below ran locally in WSL2 (`Python 3.13.5`). Slight procedural note vs §5 shell snippet: temporary `TESTED` wheel environments, the detached `TESTED` worktree, and the detached `CONTROL`/`ADOPTED` worktrees were grouped under one temporary directory (`/tmp/simplicial-b6-tested.UR1vhbBg`) so all `pip` installs finished before the quiet matched replay; every single §5 assertion, command, origin check, and cleanliness check ran verbatim.

| Check | `BASE` (`5d59f9a`) | `TESTED` (`cbbc845`) |
| --- | --- | --- |
| Core `.venv` `python -m pip check` | Exit `0` (`No broken requirements found.`) | Exit `0` (`No broken requirements found.`) |
| Core `.venv` `python -m pytest -o addopts='' -q -ra` | Exit `0`: `965 passed, 25 skipped, 186 subtests passed` (`345.23s`) | Exit `0`: **`975 passed, 25 skipped, 186 subtests passed`** (`479.78s`; +10 new tests in `test_integer_linalg_benchmarks.py`; exact same 25 skips: 18 `sage.all`, 2 `dask`, 5 `networkx`) |
| `ruff check src tests --select F,E9` | Exit `0` (`All checks passed!`) | Exit `0` (`All checks passed!`) |
| `bandit -q -r src/simplicial_tensors -ll` | Exit `0` (0 findings) | Exit `0` (0 findings) |
| `mypy --ignore-missing-imports src/simplicial_tensors` | Exit `0` (`Success: no issues found in 30 source files`) | Exit `0` (`Success: no issues found in 30 source files`) |
| Optional dev env (`-e '.[dev]' 'dask[bag]' networkx`) bounded pytest | Exit `0`: `60 passed, 2 deselected` (0 skips, `157.37s`) | Exit `0`: **`60 passed, 2 deselected`** (0 skips, `382.29s`) |
| Fresh wheel (`pip wheel --no-deps`) | `116,461` bytes, SHA-256 `17ef27adf7650ba1d14fcfed95903d72f1c63a3d6d251680c698be3ff34fa39c` | `116,461` bytes, SHA-256 `7aeba51165acddbc50f0a0e6d27ddd744ba6ae47fd37d070fbb0d0da1e8a3f35` (`src/` unchanged) |
| Isolated core wheel (`pip check`, `python -I tests/wheel_smoke.py --mode core`) | Exit `0`; rejected `--mode optional` | Exit `0`; rejected `--mode optional` |
| Isolated optional wheel (`pip check`, `wheel_smoke.py --mode optional`, `horn_map_reduce`) | Exit `0` (`horn_map_reduce` returned 144); rejected `--mode core` | Exit `0` (`horn_map_reduce` returned 144); rejected `--mode core` |
| Clean detached worktree replay at `TESTED` (`env-tested`, fresh `-e '.[dev]'`) | N/A | `CLEAN_BEFORE=true`, `CLEAN_AFTER=true`, `WORKTREE_PREFIX_AND_ORIGIN_OK`, `pip check` OK, **`975 passed, 25 skipped, 186 subtests passed`** (`762.16s`), `ruff --select F,E9`, `bandit -ll`, and 30-file `mypy` all exit `0` |
| Guide runnable examples & documentation link checks | N/A | `tests/test_documentation_links.py` & `tests/test_package_metadata.py` passed; guide `--suite dense` and `--suite probe --probe-check-observer` verified |

---

## 5. Local vs hosted CI status, skips, and open questions

- **Local vs hosted GitHub Actions CI:** Local WSL2 verification ran on Python `3.13.5` only. Hosted GitHub Actions on the Batch 5 report commit `3a54fff` passed all 7 jobs across Python `3.10–3.13` (Actions run `50673183243`, confirmed in [Batch 5 review](Gemini4-Neon-Batch5-Review.md)). Hosted GitHub Actions runs for Batch 6 (`TESTED` `cbbc845` and `REPORT`) are **pending** upon push.
- **Unverified locally:** Python `3.10–3.12` and **SageMath** (`sage.all`, 18 skipped tests) are not installed in this WSL2 environment.
- **Open questions for coordinator review before any Batch 7:** None blocking. All Batch 5 review findings and Batch 6 acceptance criteria are closed with zero changes to `src/` and zero changes to accepted library algorithms, wheels, or CI configuration.
