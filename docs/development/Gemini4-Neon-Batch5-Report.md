# Gemini 4 Neon · Batch 5 Evidence Report

20 December 2026 · WSL2 · `flengyel/SimplicialTensors` · `main`

- **Assignment:** [Gemini4-Neon-Batch5.md](Gemini4-Neon-Batch5.md)
- **Prior review:** [Gemini4-Neon-Batch4-Review.md](Gemini4-Neon-Batch4-Review.md)
- **Baseline (`BASE`):** `b3717903e564fe8fef166386b200a852b92f9199`
- **Benchmark control implementation (`CONTROL`):** `b6b3bb2ad93ae8e8d7921828f23765fa1a6a261f`
- **Adopted library implementation (`ADOPTED`):** `ac293d5b2cfb453e8af587beee4f6e9b45a76728`
- **Final tested implementation (`TESTED`):** `c4aba01bb2a5ae117cad9b5842cff6f2797d0412`
- **Report commit (`REPORT`):** committed separately on top of `TESTED` (see `origin/main` commit log).

---

## 1. Environment, provenance, and commit summary

### Host and tool versions (WSL2)

| Component | Version / details |
| --- | --- |
| OS / Kernel | Debian GNU/Linux 13 (trixie), `Linux 6.6.87.2-microsoft-standard-WSL2 x86_64` |
| Python | `3.13.5` (only local Python interpreter; `3.10–3.12` tested in hosted GitHub Actions CI; SageMath unavailable locally) |
| Core `.venv` packages | `pip 25.1.1`, `numpy 2.5.5`, `scipy 1.18.1`, `sympy 1.14.0`, `SimplicialTensors 0.1.0` |
| Dev `.venv` tools | `pytest 9.2.0`, `ruff 0.17.8`, `mypy 2.5.0`, `bandit 1.9.4` (core `.venv` free of `dask` and `networkx`) |
| Optional test packages | `dask 2026.11.0` (`dask[bag]`), `networkx 3.7` (isolated `/tmp` environments only) |

### Intervening changes from Batch 4 report (`d71a9e3995477dab47b808fffcc2a2256fe235f1`) to `BASE` (`b3717903e564fe8fef166386b200a852b92f9199`)

`git merge-base --is-ancestor d71a9e3995477dab47b808fffcc2a2256fe235f1 "$BASE"` succeeded. The diff added only `docs/development/Gemini4-Neon-Batch4-Review.md` (+82) and `docs/development/Gemini4-Neon-Batch5.md` (+139).

### Batch 5 implementation commits (`BASE..TESTED`, 4 commits, 10 files, +1146/-201, **0 changes to `src/`**)

| # | SHA | Topic | Changed files |
| --- | --- | --- | --- |
| 1 | `c717227d25c0b579693168e9425a4ed6ac1ced4c` | §§2–3 Independent exact integral kernel verification, certificate input matching, auditable measurement labels/statuses/provenance, and strict CLI validation & exit policy | `experiments/integer_linalg_benchmarks.py`, `docs/experiments/integer_linalg_benchmarks.md`, `tests/test_integer_linalg_benchmarks.py` |
| 2 | `6ce5c2cce23f391720ec2411e0cfebba8b96624d` | §4 Genuine greedy path step-minimality certification (`d3=4` and `-2`), non-greedy negative control, fresh-interpreter lazy-export check before 30-module import, and explicit `--mode core`/`--mode optional` wheel checks | `tests/wheel_smoke.py`, `tests/test_package_metadata.py`, `docs/development/wsl2_development.md`, `.github/workflows/ci.yml` |
| 3 | `185770e00c42b40c39fe428d68462d14c2f88706` | §5 Remove the 5 specified unused imports in 3 test files to establish a clean `ruff --select F,E9` baseline | `tests/test_sagemath_compatible_tensor_ops.py`, `tests/test_tensor_ops.py`, `tests/test_tensor_ops_equivariance.py` |
| 4 | `c4aba01bb2a5ae117cad9b5842cff6f2797d0412` | §5 Promote `ruff check src tests --select F,E9` and `bandit -q -r src/simplicial_tensors -ll` in CI and WSL2 guide | `.github/workflows/ci.yml`, `docs/development/wsl2_development.md` |

---

## 2. Disposition of every Batch 4 review issue (§§2–5)

| Issue | Function / file | Smallest witness | Observed on `BASE` (`b371790`) | Expected & observed on `TESTED` (`c4aba01`) | Named tests & doc impact |
| --- | --- | --- | --- | --- | --- |
| Incomplete / nonintegral kernel accepted | `_verify_output` in `experiments/integer_linalg_benchmarks.py` | `A = sp.Matrix([[1, 0]])`, `K = sp.Matrix([0, t])` for `t in (1, 2, sp.Rational(1, 2))` | Returned `(True, 1)` for all three (`t=1, 2, 1/2`) | `(True, 1)` for `t=±1`; `(False, 1)` for `t=2, 1/2`, float, non-kernel, wrong-shaped, malformed; independent exact rank via SymPy `DomainMatrix` and primitivity via `hermite_normal_form(K.T) == sp.eye(z)`; also rejects `[(-1,2,0)^t, (-1,0,2)^t]` on `(2,1,1)` and proper sublattices of zero maps | `test_verify_output_integral_kernel_rejects_improper_sublattices_and_inexact`, `test_verify_output_parity_2_1_1_and_2_3_5_and_zero_sublattice`; sufficiency proof added to [integer_linalg_benchmarks.md](../experiments/integer_linalg_benchmarks.md) |
| Certificate for wrong input accepted | `_verify_output` in `experiments/integer_linalg_benchmarks.py` | Input `A = (1, 0)` with valid HNF/Smith certificates computed for `B = (0, 1)` | Both `column_hnf` and `smith_normal_form` returned `(True, 1)` | Both return `(False, 1)` (`result.original == A` enforced before `result.verify()`) | `test_verify_output_rejects_certificate_for_wrong_input_matrix` |
| Invalid CLI controls / worker failure exited 0 | `main` in `experiments/integer_linalg_benchmarks.py` | `--suite dense --sizes 2 --seeds 20261219 --routines integral_kernel --skip-growth --repeats 0 --no-write` | Exited `0` even though worker crashed with `AttributeError` on `last_result=None` | Rejects `--repeats 0`, negative `--warmup`, nonpositive/nonfinite limits, empty/unknown `--routines`, and no-work combos before execution with exit `2`; worker error / verification failure / observer mismatch retain diagnostic JSON and exit `1`; intentional censoring exits `0` with `overall_status: "completed_with_censoring"` | `test_cli_rejects_invalid_controls_with_nonzero_exit`, `test_cli_exits_nonzero_on_worker_failure_retaining_diagnostics`, `test_record_failed_distinguishes_completed_censored_and_failures`; exit policy documented in guide |
| Transform vs kernel final labels & probe auditability | `measure_growth`, `_run_timing_in_process`, `run_bounded_probe_subprocess` | Full-rank `dense_s20261219_n20` (`K` empty `20x0`, Hermite `V` max 61 bits), `0x0` vs `0x3`, `probe` resource limits | Reported `finals.right=0` on empty kernel; `0x0`/`0x3` shared digest without shape pair; probe did not report `limits_applied` or explicit status strings | `finals.kernel=0`, `finals.right_transform="unknown"` on `integral_kernel` vs `finals.right_transform=61` on `column_hnf`; `input_id={shape, digest}`; explicit `verification_status`, `observer_comparison_status`, `limits_applied` (`mem_limit_applied=True`), `rss_scope="sampled_after_timed_loop_before_verification"`, `worker_error` distinct from `censored_memory`, worker provenance (`impl_git_revision`, `impl_source_sha256`, dirty flag) | `test_review_dense_20x20_digest_and_final_labels`, `test_smoke_growth_observer_invariance_and_input_ids`, `test_bounded_probe_subprocess_censors_cleanly_and_reports_limits`, `test_uninstrumented_timing_subprocess_and_output_dir` |
| Non-greedy alternate path in wheel check & unverified laziness/mode | `main` in `tests/wheel_smoke.py` | Old alternate path `(3,3,3,3)->(3,3,3,4)->(3,3,4,4)->(3,3,4,5)` took cost `76` at step 2 when `74` at `(3,3,3,5)` was attainable | Accepted non-greedy path; tested lazy exports after importing all 30 modules; inferred core/optional mode silently | Certifies both genuine greedy paths (`(3,3,3,4)->(3,3,3,5)` `d3=4` with lex tie, and `(3,3,4,3)->(3,3,4,4)` `d3=-2`) by direct tuple-count minimality at every step; negative control rejects `(3,3,3,4)->(3,3,4,4)`; checks 19 lazy exports in a fresh isolated interpreter before 30-module import; enforces `--mode core` (lacks `dask` & `networkx`, missing-Dask names `dask` and `count_missing_indices`) and `--mode optional` (requires both) | `test_wheel_smoke_greedy_path_verifier_and_negative_control`, positive & negative `--mode` checks in isolated wheels; updated [wsl2_development.md](wsl2_development.md) & [.github/workflows/ci.yml](../../.github/workflows/ci.yml) |
| Five `F401` unused imports blocking `ruff --select F,E9` | 3 test files (`test_sagemath_compatible_tensor_ops.py`, `test_tensor_ops.py`, `test_tensor_ops_equivariance.py`) | `ruff check src tests --select F,E9` | Exit `1` (`Found 5 errors`) | Exit `0` (`All checks passed!`); promoted `ruff --select F,E9` and `bandit -ll` to `.github/workflows/ci.yml` and `wsl2_development.md` | Cleaned in `185770e`; CI promoted separately in `c4aba01` |

---

## 3. Matched benchmark replay: `b6b3bb2` (control) vs `ac293d5` (adopted) (§3)

### Replay setup and worker import verification

Using the corrected driver (`c717227`) from `/home/flengyel/src/SimplicialTensors`, we created two clean detached worktrees with separate editable virtual environments:

- **Control (`b6b3bb2`):** `/tmp/simplicial-batch5-ctrl-wt` (`dirty=False`), `integer_linalg.py` SHA-256 `48d8c695715f85d2...`, verified by `pip check`, `python -I` origin check (`/tmp/simplicial-batch5-ctrl-wt/src/simplicial_tensors/integer_linalg.py`), and `--expected-impl-rev b6b3bb2ad93ae8e8d7921828f23765fa1a6a261f` inside every fresh worker.
- **Adopted (`ac293d5`):** `/tmp/simplicial-batch5-adopt-wt` (`dirty=False`), `integer_linalg.py` SHA-256 `df9e53b3061b8f0b...`, verified by `pip check`, `python -I` origin check (`/tmp/simplicial-batch5-adopt-wt/src/simplicial_tensors/integer_linalg.py`), and `--expected-impl-rev ac293d5b2cfb453e8af587beee4f6e9b45a76728` inside every fresh worker.

**Exact commands:**
```bash
python -m experiments.integer_linalg_benchmarks --suite smoke --warmup 1 --repeats 3 --impl-python "$PY" --expected-impl-rev "$REV" --tag b5_<role>_smoke
python -m experiments.integer_linalg_benchmarks --suite nullity --warmup 1 --repeats 3 --impl-python "$PY" --expected-impl-rev "$REV" --tag b5_<role>_nullity
python -m experiments.integer_linalg_benchmarks --suite dense --seeds 20261219,20261220,20261221 --sizes 20 --warmup 1 --repeats 3 --impl-python "$PY" --expected-impl-rev "$REV" --tag b5_<role>_dense20
python -m experiments.integer_linalg_benchmarks --suite probe --probe-seed 20261219 --probe-sizes 25,30 --max-bits 32768 --timeout 30 --mem-mb 2048 --probe-check-observer --impl-python "$ADOPT_PY" --expected-impl-rev "$ADOPT_REV" --tag b5_adopt_probe
```

Raw run JSON files stay untracked under `experiments/results/integer_linalg_benchmarks/runs/`. Every completed record passed independent verification (`verification_status="passed"`) and observer invariance (`observer_comparison_status="passed"` on growth/probes). Timings exclude import, generator, input assembly, and post-run verification (`warmup=1`, `repeats=3`); RSS was sampled immediately after the timed loop and before verification (Linux `ru_maxrss`, reported in MiB).

### Dense $20\times 20$ matched replay (rank 20, nullity 0)

| Case | Routine | Work pk (`ctrl -> adopt`) | $V^{-1}$ pk (`ctrl -> adopt`) | `finK` / `finRT` (`adopt`) | Control times (ms) | Control med (ms) | Adopted times (ms) | Adopted med (ms) | Peak RSS (`ctrl -> adopt`, MiB) |
| --- | --- | ---: | ---: | --- | --- | ---: | --- | ---: | --- |
| `dense_s20261219_n20` | `column_hnf` | `4824 -> 354` | `unknown -> 297` | `None` / `61` | `[39.61, 34.36, 32.12]` | 34.36 | `[38.23, 65.50, 41.44]` | **41.44** (regressed) | `70.7 -> 70.5` |
| `dense_s20261219_n20` | `smith_normal_form` | `3838 -> 3838` | `unknown -> 1864` | `None` / `3895` | `[274.50, 360.90, 265.75]` | 274.50 | `[68.54, 89.98, 94.69]` | 89.98 | `71.8 -> 71.0` |
| `dense_s20261219_n20` | `integral_kernel` | `3838 -> 354` | `unknown -> 297` | `0` / `unknown` | `[232.12, 263.95, 226.76]` | 232.12 | `[35.45, 42.41, 50.95]` | 42.41 | `71.5 -> 70.4` |
| `dense_s20261220_n20` | `column_hnf` | `11879 -> 356` | `unknown -> 299` | `None` / `56` | `[36.51, 35.56, 46.16]` | 36.51 | `[36.00, 34.87, 29.89]` | 34.87 | `71.2 -> 70.5` |
| `dense_s20261220_n20` | `smith_normal_form` | `2141 -> 2141` | `unknown -> 2196` | `None` / `4282` | `[231.45, 148.63, 216.81]` | 216.81 | `[89.03, 81.60, 56.66]` | 81.60 | `71.8 -> 71.2` |
| `dense_s20261220_n20` | `integral_kernel` | `2141 -> 356` | `unknown -> 299` | `0` / `unknown` | `[122.93, 214.70, 173.22]` | 173.22 | `[22.84, 32.30, 32.86]` | 32.30 | `71.6 -> 70.9` |
| `dense_s20261221_n20` | `column_hnf` | `17217 -> 380` | `unknown -> 322` | `None` / `61` | `[126.15, 98.60, 84.74]` | 98.60 | `[46.23, 49.76, 114.10]` | 49.76 | `71.6 -> 70.3` |
| `dense_s20261221_n20` | `smith_normal_form` | `1291 -> 1291` | `unknown -> 643` | `None` / `1348` | `[54.38, 48.82, 55.98]` | 54.38 | `[43.82, 28.96, 30.86]` | 30.86 | `71.3 -> 70.8` |
| `dense_s20261221_n20` | `integral_kernel` | `1291 -> 380` | `unknown -> 322` | `0` / `unknown` | `[39.93, 40.12, 44.22]` | 40.12 | `[71.56, 67.57, 49.93]` | **67.57** (regressed) | `71.3 -> 70.6` |

### Nonzero-nullity matched replay (`--suite nullity`, plus selected smoke cases)

| Case (shape, rank $r$, nullity $z$) | Routine | Work pk (`ctrl -> adopt`) | `finK` (`adopt`) | Control times (ms) | Control med (ms) | Adopted times (ms) | Adopted med (ms) | Peak RSS (`ctrl -> adopt`, MiB) |
| --- | --- | ---: | ---: | --- | ---: | --- | ---: | --- |
| `integral_homology_inc_210_deg1` ($4\times 3$, $r=2, z=1$) | `column_hnf` | `1 -> 1` | — | `[2.99, 2.48, 2.81]` | 2.81 | `[1.52, 1.50, 1.42]` | 1.50 | `70.3 -> 70.8` |
| `integral_homology_inc_210_deg1` ($4\times 3$, $r=2, z=1$) | `smith_normal_form` | `1 -> 1` | — | `[6.63, 3.95, 3.39]` | 3.95 | `[0.82, 1.25, 1.84]` | 1.25 | `70.4 -> 70.4` |
| `integral_homology_inc_210_deg1` ($4\times 3$, $r=2, z=1$) | `integral_kernel` | `1 -> 1` | 1 | `[2.45, 4.59, 4.03]` | 4.03 | `[0.84, 1.35, 1.76]` | 1.35 | `70.2 -> 70.4` |
| `wide_3x5_dep` ($3\times 5$, $r=2, z=3$) | `column_hnf` | `4 -> 4` | — | `[4.13, 4.76, 4.39]` | 4.39 | `[1.16, 1.08, 1.08]` | 1.08 | `70.8 -> 70.7` |
| `wide_3x5_dep` ($3\times 5$, $r=2, z=3$) | `integral_kernel` | `4 -> 4` | 2 | `[7.63, 2.88, 3.02]` | 3.02 | `[1.11, 1.25, 1.09]` | 1.11 | `70.3 -> 70.6` |
| `wide_s20261219_8x12` ($8\times 12$, $r=8, z=4$) | `column_hnf` | `67 -> 32` | — | `[7.12, 11.89, 14.40]` | 11.89 | `[6.37, 14.88, 9.36]` | 9.36 | `70.9 -> 70.5` |
| `wide_s20261219_8x12` ($8\times 12$, $r=8, z=4$) | `smith_normal_form` | `45 -> 45` | — | `[26.30, 27.48, 30.58]` | 27.48 | `[21.11, 30.84, 10.90]` | 21.11 | `70.5 -> 70.9` |
| `wide_s20261219_8x12` ($8\times 12$, $r=8, z=4$) | `integral_kernel` | `45 -> 32` | 16 | `[17.85, 15.81, 12.94]` | 15.81 | `[13.14, 15.06, 13.90]` | 13.90 | `70.5 -> 70.7` |
| `wide_s20261219_10x15` ($10\times 15$, $r=10, z=5$, dig `644e264e2d23`) | `column_hnf` | `339 -> 74` | — | `[22.72, 31.46, 26.01]` | 26.01 | `[30.57, 24.63, 18.96]` | 24.63 | `70.4 -> 70.8` |
| `wide_s20261219_10x15` ($10\times 15$, $r=10, z=5$) | `smith_normal_form` | `72 -> 72` | — | `[25.26, 29.28, 60.27]` | 29.28 | `[8.08, 9.57, 11.74]` | 9.57 | `70.6 -> 70.6` |
| `wide_s20261219_10x15` ($10\times 15$, $r=10, z=5$) | `integral_kernel` | `72 -> 74` (regressed) | 20 | `[15.94, 29.47, 39.71]` | 29.47 | `[22.90, 10.61, 13.21]` | 13.21 | `70.2 -> 70.9` |
| `dep_s20261219_12x12` ($12\times 12$, $r=8, z=4$, dig `cd9528abb6fe`) | `column_hnf` | `178 -> 71` | — | `[7.35, 14.80, 12.08]` | 12.08 | `[10.83, 9.16, 12.01]` | 10.83 | `70.4 -> 70.6` |
| `dep_s20261219_12x12` ($12\times 12$, $r=8, z=4$) | `smith_normal_form` | `219 -> 219` | — | `[27.46, 35.03, 26.09]` | 27.46 | `[19.81, 36.93, 22.57]` | 22.57 | `70.6 -> 70.4` |
| `dep_s20261219_12x12` ($12\times 12$, $r=8, z=4$) | `integral_kernel` | `219 -> 71` | 13 | `[17.16, 24.40, 13.28]` | 17.16 | `[8.44, 9.98, 15.90]` | 9.98 | `70.7 -> 70.4` |
| `large_entries_2x3` ($2\times 3$, $r=2, z=1$, smoke) | `integral_kernel` | `122 -> 242` (regressed) | 121 | `[1.33, 5.30, 3.26]` | 3.26 | `[0.60, 0.57, 0.57]` | 0.57 | `70.2 -> 70.4` |
| `kernel_2_1_1` ($1\times 3$, $r=1, z=2$, smoke) | `integral_kernel` | `2 -> 2` | 2 | `[2.45, 2.59, 2.65]` | 2.59 | `[0.53, 0.47, 0.49]` | 0.49 | `70.2 -> 70.4` |

### Adopted bounded $25\times 25$ and $30\times 30$ `column_hnf` probes (`ac293d5`, seed `20261219`, `--probe-check-observer`)

| Case | Status | Rank | Verification | Observer check | Ops | Work / Right / $V^{-1}$ peaks | Final form / $V$ / $V^{-1}$ | Limits applied | Probe elapsed (s, incl. startup + obs + ver) | RSS (MiB) |
| --- | --- | ---: | --- | --- | ---: | --- | --- | --- | ---: | ---: |
| `probe_s20261219_n25` | `completed` | 25 | `passed` | `passed` | 1637 | `547` / `543` / `473` | `82` / `79` / `5` | `max_bits=32768`, `timeout=30s`, `RLIMIT_AS=2048 MiB` (`True`) | 4.2532 | 71.1 |
| `probe_s20261219_n30` | `completed` | 30 | `passed` | `passed` | 2739 | `824` / `820` / `729` | `99` / `95` / `5` | `max_bits=32768`, `timeout=30s`, `RLIMIT_AS=2048 MiB` (`True`) | 3.5399 | 71.5 |

**Corrected interpretation:** These two endpoint replays (`b6b3bb2` vs `ac293d5`) compare the combined set of adopted changes (active-row min-abs sweep pivoting in `column_hnf`, incremental inverses, and HNF-based `integral_kernel`). No isolated single-change timing claim is inferred from them; earlier Batch 4 intermediate variant runs (`varA`–`varC`) remain historical reported observations. On `dense_s20261219_n20 column_hnf` (`34.36 -> 41.44 ms`) and `dense_s20261221_n20 integral_kernel` (`40.12 -> 67.57 ms`), median wall time increased even though working peaks fell sharply (`4824 -> 354`, `1291 -> 380`), and on `wide_s20261219_10x15` and `large_entries_2x3` `integral_kernel` working peak increased slightly (`72 -> 74`, `122 -> 242`) while median wall time fell (`29.47 -> 13.21 ms`, `3.26 -> 0.57 ms`). Probe elapsed times include process startup, import, both observer/control runs, and independent verification, and are not directly comparable to uninstrumented timing medians.

---

## 4. Verification summary: `BASE` vs `TESTED` (§6)

All commands executed locally in WSL2 (`Python 3.13.5`) from `/home/flengyel/src/SimplicialTensors` except isolated wheel runs (run from `/tmp/simplicial-batch5-*`) and the detached worktree replay (run from `/tmp/simplicial-batch5-tested-wt`).

| Check | `BASE` (`b371790`) | `TESTED` (`c4aba01`) |
| --- | --- | --- |
| `.venv` `python -m pip check` | Exit `0` (`No broken requirements found.`) | Exit `0` (`No broken requirements found.`) |
| `.venv` `python -m pytest -o addopts='' -q -ra` | Exit `0`: `958 passed, 25 skipped, 186 subtests passed` (`282.23s`) | Exit `0`: **`965 passed, 25 skipped, 186 subtests passed`** (`307.30s`; +7 tests: +6 in `test_integer_linalg_benchmarks.py`, +1 in `test_package_metadata.py`; exact same 25 skips: 18 `sage.all`, 2 `dask`, 5 `networkx`) |
| `ruff check src tests --select E9,F821,F822,F823` | Exit `0` (`All checks passed!`) | Exit `0` (`All checks passed!`) |
| `bandit -q -r src/simplicial_tensors -lll` | Exit `0` (0 findings) | Exit `0` (0 findings) |
| `mypy --ignore-missing-imports src/simplicial_tensors` | Exit `0` (`Success: no issues found in 30 source files`) | Exit `0` (`Success: no issues found in 30 source files`) |
| `ruff check src tests --select F,E9` | Exit `1`: `Found 5 errors` (5 `F401` in 3 test files, 0 in `src/`) | Exit `0`: **`All checks passed!`** |
| `bandit -q -r src/simplicial_tensors -ll` | Exit `0` (0 findings) | Exit `0` (0 findings) |
| Optional dev env (`-e '.[dev]' 'dask[bag]' networkx`) bounded pytest | Exit `0`: `60 passed, 2 deselected` (0 skips, `122.73s`) | Exit `0`: **`60 passed, 2 deselected`** (0 skips, `165.39s`) |
| Fresh wheel artifact (`pip wheel --no-deps`) | `116,461` bytes, SHA-256 `2a138a39caccaac0f27cf840f27c8644a925642b948fe5d7b91465307f0b7a0a` | `116,461` bytes, SHA-256 `148cfb4e15d64a4b95e189f039e411f165ad7330c46343ad24800d61cffad840` (same byte size; `src/` unchanged) |
| Isolated core wheel (`pip check`, `python -I tests/wheel_smoke.py --mode core`) | Exit `0` (using old `wheel_smoke.py`) | Exit `0` (`SimplicialTensors 0.1.0 (core): 30 Python source files`; verified core lacks `dask` & `networkx`, fresh lazy-export check before 30 imports, both genuine greedy paths & non-greedy negative control, missing-Dask names `dask` & `count_missing_indices`) |
| Isolated optional wheel (`'dask[bag]' networkx`, `wheel_smoke.py --mode optional`, `horn_map_reduce`) | Exit `0` | Exit `0` (`SimplicialTensors 0.1.0 (optional): 30 Python source files`; verified both `dask` & `networkx` present, optional coordinate sets `((2,2),1)->3` & `((4,4,4),0)->6`, `horn_map_reduce` passed); cross-mode negative controls rejected `--mode optional` in core and `--mode core` in optional |
| Clean detached worktree replay at `TESTED` (`/tmp/simplicial-batch5-tested-wt`, fresh `-e '.[dev]'`) | N/A | `CLEAN_BEFORE=true`, `CLEAN_AFTER=true`, `WORKTREE_PREFIX_AND_ORIGIN_OK` inside worktree, `pip check` OK, **`965 passed, 25 skipped, 186 subtests passed`** (`393.50s`), `ruff --select F,E9`, `bandit -ll`, and 30-file `mypy` all exit `0` |

Integral $(1, 3)$ torsion, compatible/incompatible custom-lift descent ($b_q f_q = f_{q-1} a_q$), and the $\mathbb F_3$ negative-comparison distinction remain unchanged and passing in `tests/test_integral_tensor_complex.py`.

---

## 5. Local vs hosted CI scope, limits, and open questions

- **Local vs hosted CI:** All verification above ran locally in WSL2 on Python `3.13.5`. Hosted GitHub Actions CI covers Python `3.10`, `3.11`, `3.12`, and `3.13`, plus the promoted `ruff --select F,E9`, `bandit -ll`, full-package `mypy`, bounded optional tests, and core/optional wheel runs (`--mode core` / `--mode optional`); hosted Actions status is pending upon push.
- **Unavailable checks:** Python `3.10–3.12` and **SageMath** (`sage.all`, 18 skipped tests) are not installed in this WSL2 environment.
- **Open questions for coordinator review before Batch 6:** None blocking. All audit items from the Batch 4 review and Batch 5 assignment are closed with zero changes to `src/`. Please confirm whether the Batch 1–5 cleanup series is complete or specify any remaining scope for Batch 6.
