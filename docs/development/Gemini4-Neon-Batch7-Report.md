# Gemini 4 Neon · Batch 7 Evidence Report

20 December 2026 · WSL2 · `flengyel/SimplicialTensors` · `main`

- **Assignment:** [Gemini4-Neon-Batch7.md](Gemini4-Neon-Batch7.md)
- **Prior review:** [Gemini4-Neon-Batch6-Review.md](Gemini4-Neon-Batch6-Review.md)
- **Prior reports (preserved untouched):** [Gemini4-Neon-Batch6-Report.md](Gemini4-Neon-Batch6-Report.md), [Gemini4-Neon-Batch5-Report.md](Gemini4-Neon-Batch5-Report.md)
- **Baseline (`BASE`):** `85f3f3e60b0378e7b081b7c030a707ed28f22646`
- **Prior Batch 6 report (`B6`):** `4acba59617173a6a623e67377ef854f0469fb4c5`
- **Benchmark control implementation (`CONTROL`):** `b6b3bb2ad93ae8e8d7921828f23765fa1a6a261f`
- **Adopted library implementation (`ADOPTED`):** `ac293d5b2cfb453e8af587beee4f6e9b45a76728`
- **Final tested implementation (`TESTED`):** `1a655592fb59c3bdc8c91f12938c0df4cd79734b`
- **Report commit (`REPORT`):** committed alone directly on top of `TESTED` (see `origin/main`).

---

## 1. Environment, baseline reconciliation, and topic commits

### Host and tool versions (WSL2)

| Component | Version / details |
| --- | --- |
| OS / Kernel | Debian GNU/Linux 13 (trixie), `Linux 6.6.87.2-microsoft-standard-WSL2 x86_64` |
| Core `.venv` Python & packages | `Python 3.13.5`, `numpy 2.5.5`, `scipy 1.18.1`, `sympy 1.14.0`, `SimplicialTensors 0.1.0` (editable from `src/`; free of `dask`, `networkx`, and `sage`) |
| Core `.venv` dev tools | `pytest 9.2.0`, `ruff 0.17.8`, `mypy 2.5.0`, `bandit 1.9.4` |
| Optional isolated env packages | `dask 2026.11.0` (`dask[bag]`), `networkx 3.7` |
| Separate SagePod container (`sagepod`) | `SageMath 10.10` (`2026-09-28`), `Python 3.13.5` (`/sage/local/var/lib/sage/venv-python3.13/bin/python3` via `/sage/sage -python`), `numpy 2.4.4`, `scipy 1.17.1`, `sympy 1.14.0`, `pytest 9.0.2` |

### Intervening changes from `B6` (`4acba59`) to `BASE` (`85f3f3e`)

Both `git merge-base --is-ancestor 4acba59617173a6a623e67377ef854f0469fb4c5 "$BASE"` and `git merge-base --is-ancestor 0b6c10ad21e729c688eefc8e34536d17305d77a3 "$BASE"` succeeded. Between `B6` and `BASE`, commit `0b6c10a` added `tests/test_sphere_adams_comparison.py` (10 offline chart tests: `test_s16_graded_cancellation` plus 9 parametrized `test_s16_rejects_changed_chart_input` cases) and updated the sphere Adams comparison experiment/notes, and `85f3f3e` added `Gemini4-Neon-Batch6-Review.md` and `Gemini4-Neon-Batch7.md`. This accounts exactly for the shift from `975` core passes in Batch 6 to **`985` core passes** at `BASE`.

### Batch 7 topic commits (`BASE..TESTED`, 3 commits, 4 files, `+924/-88`, **0 changes to `src/`, packaging, workflows, or prior reports**)

| # | SHA | Topic | Changed files |
| --- | --- | --- | --- |
| 1 | `d885ff74392f3637e34ff93253274ebf62666194` | §3 Harden raw-byte UTF-8 decoding, strict type guards, peak/final/bit-stop validation, RSS KiB/MiB rounding agreement, `retained_results_during_rss_sample`, and all 8 `timing_scope` boolean flags | `experiments/integer_linalg_benchmarks.py`, `tests/test_integer_linalg_benchmarks.py` |
| 2 | `d6985f8961c1d59326ef87a257636895787763b6` | §3 Document strict worker reply validation checks and reproducibility limits | `docs/experiments/integer_linalg_benchmarks.md` |
| 3 | `1a655592fb59c3bdc8c91f12938c0df4cd79734b` | §2 Add optional SagePod replay section, historical `4acba59` record, and verified `git archive` recipe to WSL2 guide | `docs/development/wsl2_development.md` |

---

## 2. Witness disposition: before (`BASE`) vs after (`TESTED`) (§3)

Every witness below was reproduced on `BASE` (`85f3f3e`) using genuine valid `integral_kernel` records for `dense_s3_n1` (`[[3]]`, `build_dense_cases((3,), (1,))[0]`, `warmup=0, repeats=1`) with temporary local worker executables via `--impl-python`, and re-verified on `TESTED` (`1a65559`).

| Mode | Mutated field / malformed reply | Observed on `BASE` (`85f3f3e`) | Observed on `TESTED` (`1a65559`) | Named tests |
| --- | --- | --- | --- | --- |
| Growth | `status = []` (also `{}`) | Uncaught `TypeError: unhashable type: 'list'`, exit `1`, no JSON | Exit `1`, diagnostic JSON with `status="worker_error"`, `error_stage="worker_reply_validation"`, `verified=None`, `verification_status="unknown"` | `test_validate_growth_rejects_single_field_mutations`, `test_cli_rejects_review_mutations_invalid_bytes_and_preserves_surrounding_siblings` |
| Timing | `wall_times_s = [10**400]` (expanded decimal integer) | Uncaught `OverflowError: int too large to convert to float`, exit `1`, no JSON | Exit `1`, diagnostic JSON with `status="worker_error"`, `error_stage="worker_reply_validation"`, `verified=None`, `verification_status="unknown"` | `test_validate_timing_rejects_single_field_mutations`, `test_cli_rejects_review_mutations_invalid_bytes_and_preserves_surrounding_siblings` |
| Timing | Non-UTF-8 raw bytes (`b"\xff\xfe"`) | Uncaught `UnicodeDecodeError`, exit `1`, no JSON | Exit `1`, diagnostic JSON with `status="worker_error"`, `error_stage="worker_reply_parse"`, `verified=None`, `verification_status="unknown"` | `test_cli_rejects_review_mutations_invalid_bytes_and_preserves_surrounding_siblings` |
| Growth | `peaks.right = -1` | Exited `0`, `overall_status="passed"` | Exit `1`, `worker_error` (`worker_reply_validation`); exact nonnegative int enforced on all measured peaks (including bit stops) while respecting `null` and `"unknown"` | `test_validate_growth_rejects_single_field_mutations`, `test_validate_accepts_control_smith_kernel_and_rejects_bad_bit_stop_peaks`, CLI mutation test |
| Growth | `finals.kernel = -1` | Exited `0`, `overall_status="passed"` | Exit `1`, `worker_error` (`worker_reply_validation`); exact nonnegative int enforced on finals, empty kernel `nullity=0` requires `finals.kernel=0`, unreturned transforms remain `"unknown"` | `test_validate_growth_rejects_single_field_mutations`, `test_validate_accepts_control_smith_kernel_and_rejects_bad_bit_stop_peaks`, CLI mutation test |
| Timing | `retained_results_during_rss_sample = false` | Exited `0`, `overall_status="passed"` | Exit `1`, `worker_error` (`worker_reply_validation`); `retained_results_during_rss_sample is True` and `rss_scope == "sampled_after_timed_loop_before_verification"` enforced | `test_validate_timing_rejects_single_field_mutations`, CLI mutation test |
| Timing | `timing_scope.includes_verification = true` (and all other 7 scope flags) | Exited `0`, `overall_status="passed"` | Exit `1`, `worker_error` (`worker_reply_validation`); all 8 `EXPECTED_TIMING_SCOPE` booleans checked directly with `is` | `test_validate_timing_rejects_single_field_mutations`, CLI mutation test |
| Timing / Probe | `peak_rss_mib = 0` with positive `peak_rss_kib` | Exited `0`, `overall_status="passed"` | Exit `1`, `worker_error` (`worker_reply_validation`); `peak_rss_mib` must match `round(peak_rss_kib / 1024.0, 3)` | `test_validate_timing_rejects_single_field_mutations`, CLI mutation & probe tests |
| Timing | `repetition_verifications[0].repetition = true` (also `1.0`, bool/float in `shape`, `input_id.shape`, `failed_repetitions`) | Exited `0`, `overall_status="passed"` (`True == 1` in Python) | Exit `1`, `worker_error` (`worker_reply_validation`); `_is_strict_int` rejects `bool` and `float` everywhere | `test_validate_growth_rejects_single_field_mutations`, `test_validate_timing_rejects_single_field_mutations`, CLI mutation test |
| Mixed siblings | Bad middle worker (`smith_normal_form` emitting `status=[]` / `wall_times_s=[10**400]`) between valid `column_hnf` and `integral_kernel` | Crashed before completing sibling `integral_kernel` or writing report | Exit `1`, both `--no-write` and saved file preserve valid siblings BEFORE (`column_hnf`) and AFTER (`integral_kernel`), `summary={"total_records":6,"completed":4,"censored":0,"failed":2}` | `test_cli_rejects_review_mutations_invalid_bytes_and_preserves_surrounding_siblings` |

Mathematical invariants remain preserved (`test_degree_one_incidence_case_shape_digest_and_kernel_in_both_suites` also pins the $3\times 3$ degree-1 matrix, rank 2, nullity 1, digest `9d0c4c86bee4882698113f1d308f7c38303cc8650c850e339abe603c56b781b0`, and primitive kernel $\pm(1,1,1)^t$ across `smoke` and `nullity`).

---

## 3. SagePod replay on `TESTED` (`1a65559`) and deviation note (§2)

**Deviation caught and fixed in `wsl2_development.md`:** On the first archive replay without exporting `PYTHONPATH`, 247 tests passed and the 3 child-subprocess entry-point tests in `tests/test_homology.py` (`homology_basis.py`, `normalized_moore_complex_homology.py`, `sagemath_normalized_tensor_homology.py`) failed with `ModuleNotFoundError: No module named 'simplicial_tensors'`, because child processes do not inherit pytest's `pythonpath = ["src", "."]` setting from `pyproject.toml`. Adding `export PYTHONPATH="$work/src:$work"` inside the container script resolved this cleanly and was documented in [wsl2_development.md](wsl2_development.md).

**Exact command executed on committed `TESTED` (`1a655592fb59c3bdc8c91f12938c0df4cd79734b`):**
```bash
REV=1a655592fb59c3bdc8c91f12938c0df4cd79734b
git archive --format=tar "$REV" |
  podman exec -i "${CONTAINER_NAME:-sagepod}" bash -euc '
    work=$(mktemp -d /tmp/simplicial-sage.XXXXXXXX)
    trap "rm -rf -- \"$work\"" EXIT
    tar -xf - -C "$work"
    cd "$work"
    unset PYTHONFAULTHANDLER
    export PYTHONPATH="$work/src:$work"
    /sage/sage -python -m pytest -p no:faulthandler -o addopts="" -q -ra \
      tests/test_sage_graph_reference.py tests/test_sage_homology_reference.py \
      tests/test_sage_kernel_reference.py tests/test_sage_petersen_cosets.py \
      tests/test_sagemath_compatible_tensor_ops.py tests/test_chain_maps.py \
      tests/test_dendroidal_reference.py tests/test_homology.py \
      tests/test_kernel_sequences.py
  '
```

- **Verified interpreter & archive import origin:** `/sage/local/var/lib/sage/venv-python3.13/bin/python3` (invoked via `/sage/sage -python`), `simplicial_tensors.__file__` resolved inside the ephemeral archive `/tmp/simplicial-sage.4OQJdlaE/src/simplicial_tensors/__init__.py` (removed automatically on `EXIT`).
- **Versions:** `Python 3.13.5`, `SageMath 10.10 (2026-09-28)`, `numpy 2.4.4`, `scipy 1.17.1`, `sympy 1.14.0`, `pytest 9.0.2`.
- **Result on `TESTED` (`1a65559`):** **`250 passed in 56.69s`**, `0` skipped, `0` failed (matching the historical `4acba59` replay of `250 passed in 55.93s`; kept separate from core and optional totals because the 9-file selection overlaps with core).

---

## 4. Full verification matrix (`BASE` vs `TESTED`) and matched replay (§4)

### Revision verification (`BASE` `85f3f3e` vs `TESTED` `1a65559`)

| Check | `BASE` (`85f3f3e`) | `TESTED` (`1a65559`) |
| --- | --- | --- |
| Core `.venv` `python -m pip check` | Exit `0` | Exit `0` |
| Core `.venv` `python -m pytest -o addopts='' -q -ra` | Exit `0`: `985 passed, 25 skipped, 186 subtests passed` (`239.94s`; +10 from `test_sphere_adams_comparison.py`) | Exit `0`: **`1025 passed, 25 skipped, 186 subtests passed`** (verified on `0959a62` in `.venv` `292.06s` and on final `1a65559` in detached worktree `284.33s`; +40 new benchmark tests; exact same 25 skips: 18 `sage.all`, 2 `dask`, 5 `networkx`) |
| `ruff check src tests --select F,E9` | Exit `0` | Exit `0` |
| `ruff check experiments/integer_linalg_benchmarks.py --select F,E9` | Exit `0` | Exit `0` |
| `mypy --ignore-missing-imports src/simplicial_tensors` | Exit `0` (`30 source files`) | Exit `0` (`30 source files`) |
| `bandit -q -r src/simplicial_tensors -ll` | Exit `0` (0 findings) | Exit `0` (0 findings) |
| Optional dev env (`-e '.[dev]' 'dask[bag]' networkx`) bounded pytest | Exit `0`: `60 passed, 2 deselected` (0 skips, `102.36s`) | Exit `0`: **`60 passed, 2 deselected`** (0 skips, `119.87s`) |
| Fresh wheel (`pip wheel --no-deps`) | `116,461` bytes, SHA-256 `b08c96981df03c80682a40c45b708b986ca291bfe06d493238389d4da79833e5` | `116,461` bytes, SHA-256 `bc3c118cf6cf7fbeb0a55b9d824040ac0546418c4e8da129f9abdef100bf6d0f` (`src/` & `pyproject.toml` unchanged) |
| Isolated core wheel (`pip check`, `wheel_smoke.py --mode core` + negative `--mode optional`) | Exit `0`; rejected `--mode optional` | Exit `0`; rejected `--mode optional` |
| Isolated optional wheel (`pip check`, `wheel_smoke.py --mode optional` + negative `--mode core`, `horn_map_reduce`) | Exit `0` (`144` missing indices); rejected `--mode core` | Exit `0` (`144` missing indices); rejected `--mode core` |
| Clean detached worktree replay at `TESTED` (`1a65559`, fresh `-e '.[dev]'`) | N/A | `CLEAN_BEFORE=true`, `CLEAN_AFTER=true`, `WORKTREE_PREFIX_AND_ORIGIN_OK`, `pip check` OK, **`1025 passed, 25 skipped, 186 subtests passed`** (`284.33s`), both `ruff` checks, `mypy`, and `bandit -ll` all exit `0` |
| SagePod 9-file archive replay (`1a65559`) | Historical `4acba59`: `250 passed, 0 skipped` (`55.93s`) | **`250 passed, 0 skipped, 0 failed`** (`56.69s`) |

### Batch 7 matched replay (`CONTROL` `b6b3bb2` vs `ADOPTED` `ac293d5`, `b7_` tags)

Run with `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1` using the clean `TESTED` driver (`1a65559`, `integer_linalg_benchmarks.py` SHA-256 `570812c3faa63dac0f4112393c9dbaf6bc19abb7622583153165bf87b33eec25`) against clean detached worktrees and separate editable environments:

- **`CONTROL` (`b6b3bb2`):** SHA-256 `48d8c695715f85d213c0ddb3b453df7a13cf65e685cf23d5d22a64e84322bb58`, `verified_tracked_git_blob` on every worker.
- **`ADOPTED` (`ac293d5`):** SHA-256 `df9e53b3061b8f0b6f471bc0610d857e56405923e51d71553243231cd6af9319`, `verified_tracked_git_blob` on every worker.
- **Totals & deterministic cross-check vs Batch 6:** **`120` growth records, `120` timing records (`360/360` measured repetition verifications passed), and `2` adopted bounded HNF probes (`25x25`, `30x30`, `ver=passed`, `obs=passed`, `RLIMIT_AS=2048 MiB` applied `True`) — `0` discrepancies on all deterministic fields** (`shape`, `digest`, `rank`, `nullity`, `op_counts`, `peaks`, `finals`, `inverse_peak_observable`, `timing_scope`, `rss_scope`, `retained_results_during_rss_sample`) compared to the Batch 6 JSON runs. Raw JSON files remain untracked under `experiments/results/integer_linalg_benchmarks/runs/`.

| Dense $20\times 20$ / Probe case (digest prefix) | Routine | Work pk (`ctrl -> adopt`) | $V^{-1}$ pk (`ctrl -> adopt`) | Ops (`ctrl -> adopt`) | Batch 7 control times & med (ms) | Batch 7 adopted times & med (ms) | Peak RSS (`ctrl -> adopt`, MiB) |
| --- | --- | ---: | ---: | ---: | --- | --- | --- |
| `dense_s20261219_n20` (`16c0780eba56`) | `column_hnf` | `4824 -> 354` | `unknown -> 297` | `932 -> 964` | `[30.06, 31.74, 44.29]` (31.74) | `[88.37, 83.71, 101.77]` (88.37) | `72.7 -> 72.9` |
| `dense_s20261219_n20` (`16c0780eba56`) | `smith_normal_form` | `3838 -> 3838` | `unknown -> 1864` | `981 -> 981` | `[133.46, 142.08, 209.03]` (142.08) | `[39.23, 38.97, 57.12]` (39.23) | `73.9 -> 73.0` |
| `dense_s20261219_n20` (`16c0780eba56`) | `integral_kernel` | `3838 -> 354` | `unknown -> 297` | `981 -> 964` | `[148.36, 213.60, 189.51]` (189.51) | `[22.79, 18.78, 19.33]` (19.33) | `73.4 -> 72.2` |
| `dense_s20261220_n20` (`ad7b14650e0c`) | `column_hnf` | `11879 -> 356` | `unknown -> 299` | `1001 -> 992` | `[78.79, 74.18, 59.66]` (74.18) | `[24.33, 29.76, 23.21]` (24.33) | `73.6 -> 72.7` |
| `dense_s20261220_n20` (`ad7b14650e0c`) | `smith_normal_form` | `2141 -> 2141` | `unknown -> 2196` | `987 -> 987` | `[148.10, 177.59, 207.87]` (177.59) | `[30.28, 22.07, 18.77]` (22.07) | `73.8 -> 73.2` |
| `dense_s20261220_n20` (`ad7b14650e0c`) | `integral_kernel` | `2141 -> 356` | `unknown -> 299` | `987 -> 992` | `[114.52, 115.30, 139.84]` (115.30) | `[95.69, 92.19, 74.57]` (92.19) | `73.4 -> 72.3` |
| `dense_s20261221_n20` (`16882f2bc192`) | `column_hnf` | `17217 -> 380` | `unknown -> 322` | `981 -> 1008` | `[47.13, 43.57, 53.46]` (47.13) | `[30.20, 30.66, 30.33]` (30.33) | `73.9 -> 72.6` |
| `dense_s20261221_n20` (`16882f2bc192`) | `smith_normal_form` | `1291 -> 1291` | `unknown -> 643` | `924 -> 924` | `[35.91, 41.65, 51.03]` (41.65) | `[26.01, 29.21, 30.04]` (29.21) | `72.9 -> 73.0` |
| `dense_s20261221_n20` (`16882f2bc192`) | `integral_kernel` | `1291 -> 380` | `unknown -> 322` | `924 -> 1008` | `[26.03, 25.92, 29.35]` (26.03) | `[14.65, 15.51, 16.84]` (15.51) | `72.6 -> 72.5` |
| `probe_s20261219_n25` (`401c95fe8266`, adopted) | `column_hnf` | `547` (right `543`) | `473` (finals `82/79/5`) | `1637` | — | `probe_elapsed_s = 2.7597 s` (`ver=passed`, `obs=passed`) | `73.051` |
| `probe_s20261219_n30` (`e314f5a8421b`, adopted) | `column_hnf` | `824` (right `820`) | `729` (finals `99/95/5`) | `2739` | — | `probe_elapsed_s = 2.2612 s` (`ver=passed`, `obs=passed`) | `73.551` |

---

## 5. Hosted CI status, local scope, and open questions

- **Prior vs new hosted CI:** Hosted GitHub Actions run `50699819795` on Batch 6 report `4acba59` passed all 7 jobs across Python `3.10–3.13` (per Batch 6 review). Hosted GitHub Actions runs on Batch 7 (`1a65559` / `REPORT`) are **pending** upon push.
- **Local scope:** WSL2 core and optional runs used Python `3.13.5` only (Python `3.10–3.12` are covered in hosted Actions); SageMath coverage came from the separate `sagepod` container (`SageMath 10.10`, `Python 3.13.5`).
- **Open questions before any Batch 8:** None blocking. All Batch 6 review worker-validation findings and the SagePod replay documentation/verification are closed with zero changes to `src/`, packaging, workflows, or earlier reports.
