# Gemini 4 Neon · Batch 4 Evidence Report

20 December 2026 · WSL2 · `flengyel/SimplicialTensors` · `main`

- **Assignment:** [Gemini4-Neon-Batch4.md](Gemini4-Neon-Batch4.md)
- **Prior review:** [Gemini4-Neon-Batch3-Review.md](Gemini4-Neon-Batch3-Review.md)
- **Baseline (`BASE`):** `05d4cdc460a89cf6f61fad9907a4c78d60c443b3`
- **Last corrected before benchmarks (`CORRECTED`):** `2d801626c74f1ba5f49bd182a892ef876ffd19e5`
- **Benchmark control (`BENCH_CONTROL`):** `b6b3bb2ad93ae8e8d7921828f23765fa1a6a261f`
- **Final tested implementation (`TESTED`):** `ac293d5b2cfb453e8af587beee4f6e9b45a76728`
- **Report commit (`REPORT`):** committed separately on top of `TESTED` (see commit log on `origin/main`).

---

## 1. Environment, baseline provenance, and commit map

### Host and tool versions (WSL2)

| Component | Version / details |
| --- | --- |
| OS / Kernel | Debian GNU/Linux 13 (trixie), `Linux 6.6.87.2-microsoft-standard-WSL2 x86_64` |
| Python | `3.13.5` (only local Python interpreter; `3.10`, `3.11`, `3.12` and SageMath unavailable locally) |
| Core `.venv` packages | `pip 25.1.1`, `numpy 2.5.5`, `scipy 1.18.1`, `sympy 1.14.0`, `SimplicialTensors 0.1.0` |
| Dev `.venv` tools | `pytest 9.2.0`, `ruff 0.17.8`, `mypy 2.5.0`, `bandit 1.9.4` (no `dask`, no `networkx`) |
| Optional test packages | `dask 2026.11.0` (`dask[bag]`), `networkx 3.7` (installed only in disposable `/tmp` environments) |
| Extended precision (`np.longdouble`) | `bits=128`, `nmant=63`, `maxexp=16384`, `eps≈1.084202e-19` (`float64` has `nmant=52`, `maxexp=1024`) |

### Intervening changes from Batch 3 report (`138160615c81fdfb026878f5f9551dc0877dafed`) to `BASE` (`05d4cdc460a89cf6f61fad9907a4c78d60c443b3`)

`git merge-base --is-ancestor 138160615c81fdfb026878f5f9551dc0877dafed "$BASE"` succeeded. The diff contained only three files: `AGENTS.md` (+2/-2), `docs/development/Gemini4-Neon-Batch3-Review.md` (+91), and `docs/development/Gemini4-Neon-Batch4.md` (+159).

### Batch 4 implementation commits (`BASE..TESTED`, 8 commits, 29 files, +2276/-198)

| # | SHA | Scope | Primary files |
| --- | --- | --- | --- |
| 1 | `2d801626c74f1ba5f49bd182a892ef876ffd19e5` | §2 Exactness & validation fixes (`CORRECTED`) | `tensor_ops.py`, `integer_linalg.py`, `integral_tensor_complex.py`, tests, API docs |
| 2 | `b6b3bb2ad93ae8e8d7921828f23765fa1a6a261f` | §3 Integer linear algebra benchmark driver, private `_observer` hook, guide, catalog link, tests (`BENCH_CONTROL`) | `integer_linalg.py`, `experiments/integer_linalg_benchmarks.py`, `docs/experiments/integer_linalg_benchmarks.md`, `docs/experiments_catalog.md`, `tests/test_integer_linalg_benchmarks.py` |
| 3 | `cfe31db0e8919d92c795d4e5299ac5d37f6da494` | §4 Adopted pivoted HNF, incremental unimodular inverses, HNF `integral_kernel`, and lattice certificate tests | `integer_linalg.py`, `tests/test_integer_linalg.py` |
| 4 | `586450eab405c5e74bf249f3f68fc0107ca71d5d` | §5 Reuse `_normalized_images` within `kernel_sequence` without changing coordinates | `tensor_chain_complex.py`, `kernel_sequences.py`, `tests/test_kernel_sequences.py` |
| 5 | `120ba22ae8a9dedcdaa3c0e22c52e1688a86f9a4` | §6.1 Clear all 10 full-package mypy diagnostics and declare all 19 lazy exports under `TYPE_CHECKING` | `__init__.py`, `rank_shifted.py`, `sphere_cuts.py`, `tensor_ops.py`, `homology.py`, `symbolic_tensor_ops.py`, `tests/test_package_metadata.py` |
| 6 | `1a267e1f5a7cf166fb9c0d7e1c080d2618060826` | §6.2 Expand `tests/wheel_smoke.py` and metadata checks to all 30 modules with negative controls | `tests/wheel_smoke.py`, `tests/test_package_metadata.py` |
| 7 | `eb35994a814ce8b5a5ecd8e6af3746f74288c7fe` | §6.3/§6.4 CI workflow (Python 3.10–3.13, `contents: read`, full mypy, optional Dask/NetworkX job, out-of-checkout core+optional wheel), small `symbolic_tensor_ops` default with `--large` opt-in, docs | `.github/workflows/ci.yml`, `symbolic_tensor_ops.py`, `tests/test_symbolic_and_exact_contracts.py`, `README.md`, `docs/` |
| 8 | `ac293d5b2cfb453e8af587beee4f6e9b45a76728` | Annotate local `b: np.ndarray` in `tensor_ops._get_degeneracy_system_matrix` so legacy 8-file `--follow-imports=skip` mypy also exits 0 | `src/simplicial_tensors/tensor_ops.py` |

---

## 2. Closure of Batch 3 counterexamples (§2)

All four issues were reproduced on unmodified `BASE` (`05d4cdc`) before editing and closed in commit `2d80162` (`CORRECTED`) before any benchmark or algorithm changes.

| Issue | Input / witness | Observed on `BASE` (`05d4cdc`) | Expected & observed on `CORRECTED` (`2d80162`) / `TESTED` (`ac293d5`) | Named regression tests |
| --- | --- | --- | --- | --- |
| `longdouble` / `clongdouble` precision in `decompose_degen` | `x = np.longdouble(1)`, `y = np.nextafter(x, np.longdouble(2))` (`nmant=63`, `x != y`, `float(x) == float(y)`); `a = np.array([x, y])`, `b = 1j * a`, `a.astype(object)`, `b.astype(object)`; `(y, y)` / `(iy, iy)`; finite `2**1524` beyond `float64` | Returned `[array([1])]` / `[array([I])]` and `is_degen == True` on unequal `(x, y)` and `(ix, iy)` pairs | Unequal pairs return `None` / `is_degen == False`; `(y, y)` and `(iy, iy)` (native and object) reconstruct exactly against `y.as_integer_ratio() == (9223372036854775809, 9223372036854775808)`; finite `2**1524` beyond binary64 range handled exactly via native `.as_integer_ratio()` and `np.isfinite()` | `tests/test_axes_horns_and_degeneracy.py::test_decompose_degen_longdouble_clongdouble_and_beyond_binary64` |
| `np.matrix` recursion in `integer_matrix` | `integer_matrix(np.matrix([[2]]))` (warning suppressed only in test fixture) | `RecursionError: maximum recursion depth exceeded` | Returns exact `ImmutableDenseMatrix([[2]])`; preserves empty `np.matrix`, vectors, exact rationals, large ints, and rejects float/bool/string `np.matrix` | `tests/test_integer_linalg.py::IntegerNormalFormTests::test_integer_matrix_rejects_nested_arrays_strings_floats_bools_and_masked` |
| `IntegralComplex.verify()` vertex-tuple types | `replace(C, generator_vertices=(v, C.generator_vertices[1]))` on `C = integral_generated_complex([1, 3], missing_face=1)` for `v` in `(((False,), (True,)), ((0.0,), (1.0,)), np.array([[0], [1]]), ((np.array([0, 1]),), (1,)))` | Returned `True`, `True`, raised `ValueError`, raised `ValueError` | Returns exact Boolean `False` for all four cases by checking exact `tuple` of exact non-bool `int` tuples before equality | `tests/test_integral_tensor_complex.py::IntegralTensorRegression::test_verify_rejects_malformed_generator_vertices_and_out_of_range_zero_rows` |
| `IntegralComplex.verify()` ambient bounds on zero rows | On `integral_generated_complex([0, 0])`, degree-0 label `((99,),)`, lift `1x0` zero, generator `1x2` zero, matching HNF witness | Standalone HNF verified `True`; `bad_Z.verify()` returned `True` | Standalone HNF still verifies `True`; `bad_Z.verify()` returns `False` (`0 <= i_j < q + 1 + s_j` enforced on every degree-$q$ label); valid zero row `((0,),)`, shifted zero rows, and custom complexes with arbitrary names still pass | Same test as above |
| Masked coefficients | `integral_generated_complex(np.ma.array([1, h], mask=[0, 1]))`, `relative_homology(sp.zeros(0, 1), np.ma.array([[h]], mask=True))`, `decompose_degen(np.ma.array([1, h], mask=[0, 1]))`, nested masked rows, and object containers with `np.ma.masked` (varying hidden `h` in `{1, 3, 777, 999}`) | `integral_generated_complex` returned differential `[[2]]`; `relative_homology` returned torsion `(2,)`; `decompose_degen` returned `[array([1])]` | Every masked case raises `TypeError` before coercion for every hidden value; all-false mask controls (`mask=[0, 0]`, `mask=False`) succeed identically to unmasked controls | `tests/test_axes_horns_and_degeneracy.py::test_decompose_degen_rejects_masked_entries_and_accepts_unmasked_controls`, `tests/test_integer_linalg.py`, `tests/test_integral_tensor_complex.py::IntegralTensorRegression::test_masked_inputs_rejected_for_integral_tensors_and_relations` |

---

## 3. Integer linear algebra benchmarks and algorithm evaluation (§3 & §4)

### Methodology and reproducibility

- **Driver:** `experiments/integer_linalg_benchmarks.py` (guide: [docs/experiments/integer_linalg_benchmarks.md](../experiments/integer_linalg_benchmarks.md); catalog entry added in [docs/experiments_catalog.md](../experiments_catalog.md); bounded tests in `tests/test_integer_linalg_benchmarks.py`).
- **Private observer:** `_observer=None` hook in `column_hnf`, `smith_normal_form`, and `integral_kernel` records initial state and each elementary update (`swap_row`, `swap_col`, `add_row`, `add_col`, `neg_row`, `neg_col`) and verifies `observer_invariant == True` on every completed growth run. When inverses use SymPy `.inv()`, internal inverse peaks are explicitly reported as `"unknown"` (`inverse_peak_observable=False`).
- **Uninstrumented timing protocol:** each `(case, routine)` executes in a fresh Python subprocess without `_observer`, with `warmup=1` and `repeats=3`, reporting individual wall times, median wall time (`perf_counter`), and peak process RSS (`ru_maxrss`, reported in KiB and MiB). Timings exclude module import and post-run verification and include input conversion.
- **Exact commands (run from checkout root in `.venv`):**
  ```bash
  python -m experiments.integer_linalg_benchmarks --suite smoke --warmup 1 --repeats 3 --tag <variant>_smoke
  python -m experiments.integer_linalg_benchmarks --suite dense --seeds 20261219,20261220,20261221 --sizes 8,12,16,20 --warmup 1 --repeats 3 --tag <variant>_dense
  python -m experiments.integer_linalg_benchmarks --suite probe --probe-seed 20261219 --probe-sizes 25,30 --max-bits 32768 --timeout 30 --mem-mb 2048 --tag <variant>_probe
  ```
- Raw run JSON outputs were written only under the ignored directory `experiments/results/integer_linalg_benchmarks/runs/`.

### Baseline reproduction of the review's $20\times 20$ seed-`20261219` benchmark

On `BENCH_CONTROL` (`b6b3bb2`, unmodified algorithm with `_observer`), `dense_s20261219_n20` reproduced the review's compact-JSON SHA-256 digest `16c0780eba56129dca3f7e6479447d4f01fa383d984a86b2b1f72febb2661d76` and every entry of the review's peak bit-length table bit for bit:

| Routine (`control`, `b6b3bb2`) | Rank | Working peak | Left peak | Right peak | Left inv peak | Right inv peak | Final form | Final left inv | Final right inv |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `column_hnf` | 20 | 4824 | — | 4824 | — | unknown | 62 | — | 5 |
| `smith_normal_form` | 20 | 3838 | 3835 | 3895 | unknown | unknown | 62 | 3896 | 1864 |

### One-at-a-time variant comparison on dense $20\times 20$ matrices (`[-5, 5]`)

Variants evaluated independently against `control` (`b6b3bb2`):
- **`control`**: original algorithm (SymPy `.inv()`, first-nonzero pivots, Smith-based `integral_kernel`).
- **`varA_inc_inv`**: incremental unimodular inverses ($U^{-1}, V^{-1}$) ONLY.
- **`varB_min_pivot`**: min-abs pivot ONLY (active row with tie `(abs(val), pivot_col - j)` for HNF; active submatrix with tie `(abs(val), i, j)` for Smith; SymPy `.inv()`).
- **`varC_hnf_kernel`**: HNF-based `integral_kernel` ONLY (calling unpivoted `column_hnf`).
- **`varD1_combined` (adopted in `cfe31db`)**: `column_hnf` with min-abs active-row pivot + incremental $V^{-1}$; `smith_normal_form` with incremental $U^{-1}, V^{-1}$ (retaining simpler `control` pivot); `integral_kernel` via pivoted `column_hnf`.

| Seed (`n=20`) | Variant | Routine | Ops | Work pk | Left pk | Right pk | $U^{-1}$ pk | $V^{-1}$ pk | Final form | Median (ms) | Peak RSS (MiB) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `20261219` | `control` | `column_hnf` | 932 | 4824 | — | 4824 | — | unknown | 62 | 28.08 | 75.3 |
| `20261219` | `varA_inc_inv` | `column_hnf` | 932 | 4824 | — | 4824 | — | 4767 | 62 | 170.89 | 74.7 |
| `20261219` | `varB_min_pivot` | `column_hnf` | 964 | 354 | — | 353 | — | unknown | 62 | 73.65 | 75.1 |
| `20261219` | **`varD1_combined`** | `column_hnf` | 964 | **354** | — | **353** | — | **297** | 62 | 95.10 | 74.2 |
| `20261219` | `control` | `smith_normal_form` | 981 | 3838 | 3835 | 3895 | unknown | unknown | 62 | 260.55 | 75.3 |
| `20261219` | `varA_inc_inv` | `smith_normal_form` | 981 | 3838 | 3835 | 3895 | 3896 | 1864 | 62 | 175.70 | 74.7 |
| `20261219` | `varB_min_pivot` | `smith_normal_form` | 977 | 7388 | 7386 | 7444 | unknown | unknown | 62 | 531.99 | 75.1 |
| `20261219` | **`varD1_combined`** | `smith_normal_form` | 981 | 3838 | 3835 | 3895 | **3896** | **1864** | 62 | **164.90** | 74.2 |
| `20261219` | `control` | `integral_kernel` | 981 | 3838 | 3835 | 3895 | unknown | unknown | 0 | 261.07 | 75.4 |
| `20261219` | `varA_inc_inv` | `integral_kernel` | 981 | 3838 | 3835 | 3895 | 3896 | 1864 | 0 | 96.96 | 75.0 |
| `20261219` | `varB_min_pivot` | `integral_kernel` | 977 | 7388 | 7386 | 7444 | unknown | unknown | 0 | 682.81 | 75.5 |
| `20261219` | `varC_hnf_kernel` | `integral_kernel` | 932 | 4824 | — | 4824 | — | unknown | 0 | 208.50 | 74.9 |
| `20261219` | **`varD1_combined`** | `integral_kernel` | 964 | **354** | — | **353** | — | **297** | 0 | **38.81** | 74.8 |
| `20261220` | `control` | `column_hnf` | 1001 | 11879 | — | 11875 | — | unknown | 61 | 130.05 | 75.3 |
| `20261220` | `varA_inc_inv` | `column_hnf` | 1001 | 11879 | — | 11875 | — | 11823 | 61 | 181.24 | 74.7 |
| `20261220` | `varB_min_pivot` | `column_hnf` | 992 | 356 | — | 351 | — | unknown | 61 | 69.69 | 75.1 |
| `20261220` | **`varD1_combined`** | `column_hnf` | 992 | **356** | — | **351** | — | **299** | 61 | **48.17** | 74.4 |
| `20261220` | `control` | `smith_normal_form` | 987 | 2141 | 4275 | 4282 | unknown | unknown | 64 | 294.17 | 75.3 |
| `20261220` | `varA_inc_inv` | `smith_normal_form` | 987 | 2141 | 4275 | 4282 | 4225 | 2196 | 64 | 40.19 | 74.7 |
| `20261220` | `varB_min_pivot` | `smith_normal_form` | 947 | 1755 | 1804 | 1869 | unknown | unknown | 64 | 115.04 | 75.1 |
| `20261220` | **`varD1_combined`** | `smith_normal_form` | 987 | 2141 | 4275 | 4282 | **4225** | **2196** | 64 | **46.55** | 74.4 |
| `20261220` | `control` | `integral_kernel` | 987 | 2141 | 4275 | 4282 | unknown | unknown | 0 | 204.16 | 75.3 |
| `20261220` | `varC_hnf_kernel` | `integral_kernel` | 1001 | 11879 | — | 11875 | — | unknown | 0 | 312.41 | 74.9 |
| `20261220` | **`varD1_combined`** | `integral_kernel` | 992 | **356** | — | **351** | — | **299** | 0 | **44.18** | 74.4 |
| `20261221` | `control` | `column_hnf` | 981 | 17217 | — | 17215 | — | unknown | 63 | 99.52 | 75.3 |
| `20261221` | `varA_inc_inv` | `column_hnf` | 981 | 17217 | — | 17215 | — | 17159 | 63 | 253.96 | 74.7 |
| `20261221` | `varB_min_pivot` | `column_hnf` | 1008 | 380 | — | 378 | — | unknown | 63 | 80.09 | 75.1 |
| `20261221` | **`varD1_combined`** | `column_hnf` | 1008 | **380** | — | **378** | — | **322** | 63 | **43.31** | 74.4 |
| `20261221` | `control` | `smith_normal_form` | 924 | 1291 | 1287 | 1348 | unknown | unknown | 63 | 83.73 | 75.3 |
| `20261221` | `varA_inc_inv` | `smith_normal_form` | 924 | 1291 | 1287 | 1348 | 1349 | 643 | 63 | 39.67 | 74.7 |
| `20261221` | `varB_min_pivot` | `smith_normal_form` | 889 | 757 | 754 | 810 | unknown | unknown | 63 | 185.50 | 75.1 |
| `20261221` | **`varD1_combined`** | `smith_normal_form` | 924 | 1291 | 1287 | 1348 | **1349** | **643** | 63 | 93.07 | 74.4 |
| `20261221` | `control` | `integral_kernel` | 924 | 1291 | 1287 | 1348 | unknown | unknown | 0 | 84.97 | 75.7 |
| `20261221` | `varC_hnf_kernel` | `integral_kernel` | 981 | 17217 | — | 17215 | — | unknown | 0 | 367.92 | 75.1 |
| `20261221` | **`varD1_combined`** | `integral_kernel` | 1008 | **380** | — | **378** | — | **322** | 0 | **47.55** | 74.9 |

### Seed `20261219` across sizes $n=8,12,16,20$ (`control` vs adopted `varD1_combined`)

| Size | Digest prefix | `column_hnf` work pk | `smith` work pk | `integral_kernel` work pk | `column_hnf` med (ms) | `integral_kernel` med (ms) |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 8 | `320895bdaf1b` | `64 -> 53` | `56 -> 56` | `56 -> 53` | `5.33 -> 10.02` | `12.48 -> 12.39` |
| 12 | `c2a595e2fbc4` | `333 -> 115` | `146 -> 146` | `146 -> 115` | `13.83 -> 19.30` | `30.31 -> 31.11` |
| 16 | `88f2ee9ef4ec` | `1029 -> 233` | `646 -> 646` | `646 -> 233` | `57.43 -> 88.32` | `36.40 -> 37.24` |
| 20 | `16c0780eba56` | `4824 -> 354` | `3838 -> 3838` | `3838 -> 354` | `28.08 -> 95.10` | `261.07 -> 38.81` |

### Bounded $25\times 25$ and $30\times 30$ `column_hnf` subprocess probes (seed `20261219`, limits: `32768` bits, `30` s, `2048` MiB)

| Variant | Size | Digest prefix | Status | Rank | Verified | Ops / last step | Work pk (or lower bound) | Right pk | $V^{-1}$ pk | Final form | Elapsed (s) |
| --- | ---: | --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `control` | 25 | `401c95fe8266` | `censored_bits` | unknown | False | 1033 | >32768 (`33830`) | 22600 | unknown | — | 2.25 |
| `varA_inc_inv` | 25 | `401c95fe8266` | `censored_bits` | unknown | False | 1033 | >32768 (`33830`) | 22600 | 22504 | — | 5.20 |
| `varB_min_pivot` | 25 | `401c95fe8266` | `completed` | 25 | True | 1637 | 547 | 543 | unknown | 82 | 4.73 |
| **`varD1_combined`** | 25 | `401c95fe8266` | **`completed`** | **25** | **True** | 1637 | **547** | **543** | **473** | **82** | **2.33** |
| `control` | 30 | `e314f5a8421b` | `censored_bits` | unknown | False | 1833 | >32768 (`33298`) | 31610 | unknown | — | 2.53 |
| `varA_inc_inv` | 30 | `e314f5a8421b` | `censored_bits` | unknown | False | 1833 | >32768 (`33298`) | 31610 | 17434 | — | 3.09 |
| `varB_min_pivot` | 30 | `e314f5a8421b` | `completed` | 30 | True | 2739 | 824 | 820 | unknown | 99 | 7.59 |
| **`varD1_combined`** | 30 | `e314f5a8421b` | **`completed`** | **30** | **True** | 2739 | **824** | **820** | **729** | **99** | **3.22** |

### Dispositions, rejected candidates, and proofs vs measurements

- **Adopted:**
  1. Min-abs active-row pivoting in `column_hnf`: reduced $20\times 20$ working peaks 13.6x–45.3x and enabled both `25x25` and `30x30` probes to complete and verify at 547 and 824 bits.
  2. Incremental unimodular inverse tracking in `column_hnf` and `smith_normal_form`: removes SymPy dense `.inv()`, exposes exact intermediate inverse peaks, improves `smith_normal_form` and pivoted `25x25`/`30x30` HNF runtimes (`4.73s -> 2.33s`, `7.59s -> 3.22s`).
  3. HNF-based `integral_kernel` (`V[:, :n - r]`) on top of pivoted `column_hnf`: cuts $20\times 20$ working peaks from `3838/2141/1291` to `354/356/380` bits and median times by 1.8x–6.7x.
- **Rejected (negative results reported honestly):**
  1. `min_abs_pivot` in `smith_normal_form`: improved seeds `20261220` (`4282 -> 1869` right peak) and `20261221` (`1348 -> 810`), but regressed seed `20261219` (`3838 -> 7388` work peak, `260.55ms -> 531.99ms`). Kept the simpler verified `control` pivot in `smith_normal_form`.
  2. `varA_inc_inv` alone on unpivoted `column_hnf` and `varC_hnf_kernel` alone on unpivoted `column_hnf`: both regressed without active-row pivoting because unpivoted HNF swells intermediates to 4,824–17,217 bits even when the final matrix is 61 bits.
  3. Euclidean quotient rule change (nearest-integer rounding): not adopted; floor-division with active-row min-abs pivoting already controlled growth across all tested matrices while preserving the simplest termination and canonical residue proof.
- **Proofs vs measurements:** Exact correctness relies on algebraic proofs and runtime certificates—not on timings:
  - Incremental inverse identities ($EU, U^{-1}E^{-1}$ and $VF, F^{-1}V^{-1}$) are proved algebraically and verified on every `HermiteResult.verify()` ($VW = WV = I_n$, $AV=[0\ H]$, $AX=H$, $HY=A$, $YX=I_r$) and `SmithResult.verify()` ($UAV=D$, $UU^{-1}=I_m$, $VV^{-1}=I_n$), plus short mixed-sign elementary sequences in `test_elementary_operation_inverse_tracking_with_negative_multipliers`.
  - Kernel basis change: `integral_kernel` now returns the HNF kernel basis $K = V_{\text{hnf}}[:, :n-r]$ instead of the Smith kernel basis $L = V_{\text{smith}}[:, r:]$. On zero maps both equal $I_n$. On every tested matrix (all 81 $2\times 2$ over $\{-1, 0, 1\}$, empty, zero, large >64-bit, `(2, 1, 1)`, `(2, 3, 5)`, and random rectangular matrices), `test_hnf_and_smith_kernels_have_mutual_unimodular_basis_change` exhibits integral $P = V_{\text{hnf}}^{-1}[:z, :] L$ and $Q = V_{\text{smith}}^{-1}[r:, :] K$ satisfying $KP = L$, $LQ = K$, $PQ = QP = I_z$.
  - `free_homology` retains `cycle_smith` and `relative_homology` retains `precycle_smith` unchanged. `test_parity_kernel_2_1_1_and_torsion_homology` certifies $A=(2, 1, 1)$ with $w=(-1, 1, 1)^t$, incoming $2w$, $H\cong \mathbb Z\oplus\mathbb Z/2$, non-bounding $w$, and bounding $2w$.
  - No universal speed or bit-growth bound follows from the finite benchmark runs above; timings vary by matrix structure and host load.

---

## 4. Reuse of `_normalized_images` within `kernel_sequence` (§5)

In commit `586450e`, `tensor_chain_complex._generated_chain_complex_with_records` returns `(complex_, records)` so `kernel_sequences.kernel_sequence` reuses the per-degree normalized images within a single call without any global cache or public signature change.

Matched solo comparison between detached `BASE` (`05d4cdc`) and `TESTED` (`ac293d5`) in `.venv` (1 warm-up, 5 measured repeats; exact equality asserted on `source`, `kernel`, `quotient`, `image`, `tensor_bases`, `image.ambient_bases`, `g_matrices`, `inclusion`, `projection`, `realization`, `comparison`, and Betti tuples):

| Case | `_normalized_images` degrees (`BASE -> TESTED`) | `SparseTensor.normalize` calls (`BASE -> TESTED`) | Uninstrumented median (`BASE -> TESTED`, ms) | Outputs identical |
| --- | --- | ---: | ---: | --- |
| `p3_Q` | `[0,1,2,0,1,2] -> [0,1,2]` | `14 -> 7` | `66.90 -> 69.55` | Yes |
| `p3_F2` | `[0,1,2,0,1,2] -> [0,1,2]` | `14 -> 7` | `42.17 -> 84.77` | Yes |
| `dense_4x4_Q` | `[0,1,2,0,1,2] -> [0,1,2]` | `28 -> 14` | `129.45 -> 100.34` | Yes |
| `dense_4x4_F2` | `[0,1,2,0,1,2] -> [0,1,2]` | `28 -> 14` | `108.29 -> 112.43` | Yes |
| `sparse_deg3_ord3_Q` | `[0,1,2,3,0,1,2,3] -> [0,1,2,3]` | `30 -> 15` | `183.82 -> 96.99` | Yes |
| `sparse_deg4_ord3_Q` | `[0,1,2,3,0,1,2,3] -> [0,1,2,3]` | `60 -> 30` | `230.84 -> 182.54` | Yes |
| `zero_deg3_ord2_Q` | `[0,1,2,0,1,2] -> [0,1,2]` | `28 -> 14` | `155.60 -> 148.34` | Yes |
| `shifted_deg2_Q` | `[0,1,2,0,1,2] -> [0,1,2]` | `14 -> 7` | `70.23 -> 77.90` | Yes |

For $P_3$ (`0-1-2` adjacency matrix), `test_p3_path_adjacency_preserves_coordinates_zero_rows_and_homology` certifies degree-2 `tensor_bases[2] == image.ambient_bases[2] == ((1, 2), (2, 1))`, generator column $(2, 2)^t$ over $\mathbb Q$ and $2\times 1$ zero with $2\times 0$ lift over $\mathbb F_2$, Betti tuples `(0, 0, 0)` and `(0, 1, 0)`, and inclusion/realization/projection/comparison maps in every degree.

---

## 5. Typing, wheel/sdist metadata, CI, and entry points (§6)

1. **Typing (`120ba22`, `ac293d5`):** Cleared all 10 pre-existing mypy diagnostics (`rank_shifted.py` [3], `sphere_cuts.py` [1], `tensor_ops.py` [2], `homology.py` [2], `symbolic_tensor_ops.py` [2]) without ignores or exclusions, declared all 19 lazy exports under `TYPE_CHECKING` in `src/simplicial_tensors/__init__.py`, and verified `mypy --ignore-missing-imports src/simplicial_tensors` exits `0` (`Success: no issues found in 30 source files`), as does the legacy 8-file `--follow-imports=skip` check (`Success: no issues found in 8 source files`).
2. **Wheel, metadata, and sdist (`1a267e1`):** Expanded `tests/wheel_smoke.py` to compare installed distribution files against the independent 30-file expected package manifest, import all 30 modules under `python -I` verifying both `spec.origin` and `__file__` lie inside the wheel prefix and outside the checkout, include a negative control for an omitted expected file, verify package metadata (`SimplicialTensors 0.1.0`, `Requires-Python >=3.10`, core `numpy`/`sympy`/`scipy`, `dev` extra `pytest`/`ruff`/`mypy`/`bandit`), exercise all 19 lazy exports and unknown-name `AttributeError`, exercise both finite-difference greedy paths (third differences `4` and `-2`), and test core missing-Dask vs optional Dask coordinate sets `((2, 2), 1)` (size 3) and `((4, 4, 4), 0)` (size 6). Clean sdist built from detached `TESTED` worktree contained all 30 `src/simplicial_tensors/*.py` files, `pyproject.toml`, and 0 `.ipynb` files; a wheel rebuilt from that sdist installed and passed `pip check` and `tests/wheel_smoke.py`.
3. **CI and broader static checks (`eb35994`):** Updated `.github/workflows/ci.yml` with `permissions: contents: read`, Python `3.10–3.13` test matrix, full-package `mypy --ignore-missing-imports src/simplicial_tensors`, separate bounded `optional-tests` job (`dask[bag]` + `networkx` running the 7 optional tests), and out-of-checkout isolated core + optional wheel jobs. Status of proposed broader checks recorded separately (not enabled as blocking CI gates):
   - `ruff check src tests --select F,E9`: **0 findings in `src/`**, **5 `F401` unused imports in `tests/`** (`test_sagemath_compatible_tensor_ops.py:38`, `test_tensor_ops.py:28,34,35`, `test_tensor_ops_equivariance.py:2`).
   - `bandit -q -r src/simplicial_tensors -ll`: **0 findings** (exit 0).
4. **Module entry points & docs (`eb35994`):** Kept `python -m simplicial_tensors.symbolic_tensor_ops` default self-test small (shapes `(3, 3)`, `(4, 4, 4)`, `(3, 3, 3)`) with explicit `--large` / `include_large=True` opt-in for order-4 `(5, 5, 5, 5)` and order-5 `(6, 6, 6, 6, 6)` checks. Updated `README.md`, `docs/development/wsl2_development.md`, `docs/api/is_degen.md`, `docs/api/integral_tensor_complex.md`, `docs/api/sagemath_compatible_tensor_ops.md`, `docs/experiments/homotopy_constraint_verification.md`, and `docs/experiments/homotopy_constraint_verification_with_independence_test.md` (explicitly distinguishing core-only import of homotopy experiments from default `python -m` exit 1 without Dask).

---

## 6. Verification summary: `BASE` vs `TESTED` (§7)

All commands below were executed locally in WSL2 (`Python 3.13.5`). Working directory was `/home/flengyel/src/SimplicialTensors` except where noted.

| Check | `BASE` (`05d4cdc`) | `TESTED` (`ac293d5`) |
| --- | --- | --- |
| `.venv` `python -m pip check` | Exit `0` (`No broken requirements found.`) | Exit `0` (`No broken requirements found.`) |
| `.venv` `python -m pytest -o addopts='' -q -ra` | Exit `0`: `940 passed, 25 skipped, 171 subtests passed` (`229.30s`) | Exit `0`: `958 passed, 25 skipped, 186 subtests passed` (+18 tests, +15 subtests) |
| Skip breakdown in core `.venv` | 25 skips: 18 `sage.all`, 2 `dask`, 5 `networkx` | 25 skips: 18 `sage.all`, 2 `dask`, 5 `networkx` (unchanged) |
| `ruff check src tests --select E9,F821,F822,F823` | Exit `0` (`All checks passed!`) | Exit `0` (`All checks passed!`) |
| Legacy 8-file `mypy --ignore-missing-imports --follow-imports=skip ...` | Exit `0` (`Success: no issues found in 8 source files`) | Exit `0` (`Success: no issues found in 8 source files`) |
| `bandit -q -r src/simplicial_tensors -lll` | Exit `0` (0 findings) | Exit `0` (0 findings) |
| Full-package `mypy --ignore-missing-imports src/simplicial_tensors` | Exit `1`: `Found 10 errors in 5 files (checked 30 source files)` | Exit `0`: **`Success: no issues found in 30 source files`** |
| Optional dev env (`-e '.[dev]' 'dask[bag]' networkx`) bounded pytest | Exit `0`: `60 passed, 2 deselected` (0 skips, `140.83s`) | Exit `0`: `60 passed, 2 deselected` (0 skips, `225.84s` solo; an earlier concurrent run under heavy parallel load hit the 120s subprocess timeout) |
| Fresh wheel artifact (`pip wheel --no-deps`) | `114,605` bytes, SHA-256 `4fdf036381473a67d9ace94c4334cf18628c4eaaf8b2d7319059bcc37367c251` | `116,461` bytes, SHA-256 `e6deccbd1bb10bc9e80a9a5dedbf047e49429110abea894cd0a2313f7a31d268` |
| Isolated core wheel (`cd /tmp/...`, `pip check`, `python -I tests/wheel_smoke.py`) | Exit `0` (+ external 30-module & missing-Dask probe passed) | Exit `0` (all 30 modules, 19 lazy exports, metadata, negative control, greedy `d3=4,-2`, missing-Dask error) |
| Isolated optional wheel (`'dask[bag]' networkx`, `wheel_smoke.py`, `horn_map_reduce`) | Exit `0` (+ external probe `((2,2),1)->3`, `((4,4,4),0)->6`) | Exit `0` (`wheel_smoke.py` + `horn_map_reduce` verified `((2,2),1)->3`, `((4,4,4),0)->6`) |
| Clean sdist + wheel rebuilt from sdist (`TESTED` worktree) | Not run on `BASE` | Sdist `215,669` B (SHA-256 `ae16ff5aaa994fc189543aa5578a4d5b2092366ea7dec2c1bc9fa50a79f74f02`, 30 src `.py`, 0 `.ipynb`); rebuilt wheel `116,461` B (SHA-256 `93890cb642fc243d130557bc361760a4e8592b640ca1fb2ae3601c6512e1d4aa`) passed `pip check` & `wheel_smoke.py` |
| `python -m experiments.arithmetic_tensor_geometry.run_atg --json` | Exit `0`: 33 records, `boundary_orbit=True`, `quadratic_transfer` (`6728`, `6727`, `0`) | Exit `0`: 33 records, `boundary_orbit=True`, `quadratic_transfer` (`6728`, `6727`, `0`) |
| Clean detached git worktree replay at `TESTED` (`/tmp/simplicial-batch4-tested-wt`, fresh `-e '.[dev]'`) | N/A | `CLEAN_BEFORE=true`, `CLEAN_AFTER=true`, `IMPORT_ORIGIN_OK` inside worktree, `pip check` OK, `958 passed, 25 skipped, 186 subtests passed` (`255.43s`), `ruff`, 8-file `mypy`, `bandit`, and 30-file `mypy` all exit `0` |

---

## 7. Execution scope, limits, and open questions for Batch 5

- **WSL2 vs hosted CI vs unavailable checks:** All tests above executed locally in WSL2 on Python `3.13.5`. Hosted GitHub Actions CI covers Python `3.10`, `3.11`, `3.12`, and `3.13` upon push to `origin/main` (pending at commit time). Actual **SageMath** execution (18 skipped tests) remains unverified in WSL2 because `sage.all` is not installed locally.
- **Open questions for coordinator review before Batch 5:**
  1. Should Batch 5 clean up the 5 remaining `F401` unused imports in `tests/` and promote `ruff check src tests --select F,E9` and `bandit -q -r src/simplicial_tensors -ll` into CI?
  2. For `smith_normal_form`, where min-abs initial pivoting alone regressed seed `20261219` (`3838 -> 7388` bits), should Batch 5 investigate a separate Euclidean quotient/reduction experiment (e.g. centered/nearest-integer division or full row/column reduction inside the Smith loop), or keep the current verified incremental-inverse Smith implementation as sufficient for the project's integral homology workloads?
