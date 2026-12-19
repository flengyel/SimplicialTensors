# Gemini 4 Nano · Batch 1 Evidence Report · 19 December 2026

Execution and verification report for [SimplicialTensors-Gemini4-Nano-Batch1-2026-12-19.md](SimplicialTensors-Gemini4-Nano-Batch1-2026-12-19.md) on [flengyel/SimplicialTensors](https://github.com/flengyel/SimplicialTensors) (`main`).

---

## 1. Revision and Environment Setup

### Git revisions

| Milestone | SHA | Notes |
| --- | --- | --- |
| Reference audit commit (`$REF`) | `4725f8f876155386bd5cac209974cb91e6738334` | Initial clean `main` audited in [CODE_AUDIT_2026-12-19.md](CODE_AUDIT_2026-12-19.md) |
| Audit report commit | `3c0c792` | Added `docs/development/CODE_AUDIT_2026-12-19.md` |
| Fetched Batch 1 baseline (`$BASE`) | `5331d8e7dd19548abca57392de0b5c6295ebb308` | Revised `AGENTS.md` and Batch 1 assignment; `git rev-list --left-right --count $REF...$BASE` = `0 3` |
| Tested implementation SHA | `49cb9b2c2dd5a65ac14c3f1588c0f3a176922b60` | 5 reviewable commits (`302c984`, `9a8594a`, `ddb0c08`, `483c58b`, `49cb9b2`); zero uncommitted delta before writing this report |

### WSL2 host and interpreter inventory

- **OS / WSL2:** `Debian GNU/Linux 13 (trixie)`, kernel `6.6.87.2-microsoft-standard-WSL2 #1 SMP PREEMPT_DYNAMIC` (`x86_64`)
- **Available Python interpreters:** `/usr/bin/python3` -> `/usr/bin/python3.13` (`Python 3.13.5 [GCC 14.2.0]`). `python3.10`, `python3.11`, and `python3.12` are not installed on this host (`command -v` returned not found).
- **Project `.venv`:** `/home/flengyel/src/SimplicialTensors/.venv` (`include-system-site-packages = false`, `.gitignore:124:.venv` verified by `git check-ignore -v .venv/bin/python`).
- **Bootstrap commands:**
  - `python3 -m venv .venv`
  - `.venv/bin/python -m pip install -e . pytest ruff mypy bandit`
- **Verified launcher paths:** `/home/flengyel/src/SimplicialTensors/.venv/bin/{python,pytest,ruff,mypy,bandit}`
- **Verified isolated import (`python -I`):** `simplicial_tensors.__file__ == /home/flengyel/src/SimplicialTensors/src/simplicial_tensors/__init__.py` (`sys.prefix == .venv != /usr`).
- **Installed versions (`pip check` -> `No broken requirements found.`):**
  - `SimplicialTensors 0.1.0` (editable), `numpy 2.5.5`, `scipy 1.18.1`, `sympy 1.14.0`, `mpmath 1.3.0`, `pytest 9.2.0`, `ruff 0.17.8`, `mypy 2.5.0`, `bandit 1.9.4`, `pip 25.1.1`.

### Clean developer installation (`-e '.[dev]'`) verification

1. **Pre-library-edit §4 verification (`/tmp/simplicial-dev-check/env`, at `302c984`):**
   - `python3 -m venv /tmp/simplicial-dev-check/env`
   - `/tmp/simplicial-dev-check/env/bin/python -m pip install -e '.[dev]'` (exit `0`; resolved identical versions to `.venv`)
   - `pip check` exit `0`, isolated `python -I` prefix and `src/` editable check exit `0`, `ruff` exit `0`, CI `mypy` exit `0`, `bandit -lll` exit `0`
   - `python -m pytest -o addopts="" -q -ra`: **787 passed, 19 skipped, 159 subtests passed** (exit `0`, 122.11s).
2. **Post-Batch-1 verification (`/tmp/simplicial-dev-final/env`, at `49cb9b2`):**
   - `python3 -m venv /tmp/simplicial-dev-final/env`
   - `/tmp/simplicial-dev-final/env/bin/python -m pip install -e '.[dev]'` (exit `0`; identical resolved package versions)
   - `pip check` exit `0`, isolated `python -I` check exit `0`, `ruff` exit `0`, CI `mypy` exit `0`, `bandit -lll` exit `0`, focused + doc/metadata tests exit `0` (**143 passed, 3 skipped, 118 subtests passed**, 13.64s).

---

## 2. Before and After Verification

### Test suite and CI checks (`Python 3.13.5`)

| Check | Command | Baseline (`5331d8e`) | Final (`49cb9b2`) |
| --- | --- | --- | --- |
| Full pytest (`.venv`) | `python -m pytest -o addopts="" -q -ra` | Exit `0`: **787 passed, 19 skipped**, 0 failed | Exit `0`: **848 passed, 19 skipped, 159 subtests passed**, 0 failed (135.45s) |
| Focused 5 test files | `python -m pytest -o addopts="" -q -ra tests/test_{chain_maps,symbolic_tensor_ops,sphere_cuts,lie_boundary_probes,integral_tensor_complex}.py` | — (new regressions failed as expected before fixes) | Exit `0`: **136 passed, 3 skipped, 118 subtests passed**, 0 failed (14.66s) |
| Ruff (CI rules) | `ruff check src tests --select E9,F821,F822,F823` | Exit `0` (`All checks passed!`) | Exit `0` (`All checks passed!`) |
| Mypy (CI 8 files) | `mypy --ignore-missing-imports --follow-imports=skip src/simplicial_tensors/{__init__,tensor_ops,cyclic_tensor_ops,chain_complex,hypergraph_homology,tensor_chain_complex,chain_maps,kernel_sequences}.py` | Exit `0` (`Success: no issues found in 8 source files`) | Exit `0` (`Success: no issues found in 8 source files`) |
| Bandit (CI rules) | `bandit -q -r src/simplicial_tensors -lll` | Exit `0` (0 findings) | Exit `0` (0 findings) |
| Doc link & metadata tests | `python -m pytest -q tests/test_documentation_links.py tests/test_package_metadata.py` | Exit `0` (7 passed) | Exit `0` (7 passed) |
| Python 3.10 / 3.11 / 3.12 matrix | `python3.10`, `python3.11`, `python3.12` | Unavailable on WSL2 host (not run) | Unavailable on WSL2 host (not run) |

**Skip reasons (unchanged across baseline and final — 19 total):**
- 18 skipped due to missing `sage.all` (`test_sage_graph_reference.py` [1], `test_sage_homology_reference.py` [1], `test_sage_kernel_reference.py` [1], `test_sage_petersen_cosets.py` [1], `test_sagemath_compatible_tensor_ops.py` [1], `test_chain_maps.py` [3], `test_dendroidal_reference.py` [3], `test_homology.py` [1], `test_kernel_sequences.py` [6]).
- 1 skipped due to missing optional `dask` (`test_horn_experiment_validation.py:33` [1]).

### Isolated wheel checks (`Python 3.13.5`, outside checkout)

| Metric | Baseline wheel (`5331d8e`) | Final wheel (`49cb9b2`) |
| --- | --- | --- |
| Temp directory | `/tmp/simplicial-wheel-base` | `/tmp/simplicial-wheel-final` |
| Wheel filename | `simplicialtensors-0.1.0-py3-none-any.whl` (105,747 bytes) | `simplicialtensors-0.1.0-py3-none-any.whl` (107,216 bytes) |
| SHA-256 | `d7f27a99e9511c38ad8d619c27c8c25c7315e5421c9fd589d8dc90058362b033` | `76c7a705b4b87b9f11661759fa5bf9cfe31096e7a44bf5b45122284a70d91953` |
| Installed packages | `SimplicialTensors 0.1.0`, `numpy 2.5.5`, `scipy 1.18.1`, `sympy 1.14.0`, `mpmath 1.3.0`, `pip 25.1.1` | Identical |
| `pip check` | Exit `0` | Exit `0` |
| `dask` absence check | Exit `0` | Exit `0` |
| `tests/wheel_smoke.py` | Exit `0` (30 Python source files verified) | Exit `0` (30 Python source files verified) |

**Per-module isolated imports (`python -I`, identical on baseline and final):**

| Module (`simplicial_tensors.notebooks.<name>`) | Exit | Result / Traceback |
| --- | --- | --- |
| `cocalc_compatible_tensor_ops` | `0` | Loaded from wheel `site-packages` |
| `homology_basis_dask` | `0` | Loaded from wheel `site-packages` |
| `homology_basis_with_degeneracy_check_dask` | `0` | Loaded from wheel `site-packages` |
| `finite_difference_analysis` | `1` | `ModuleNotFoundError: No module named 'dask'` at `finite_difference_analysis.py:9` (`import dask.bag as db`) — deferred to Batch 2 |
| `finite_difference_analysis_horn_invariance` | `1` | `ModuleNotFoundError: No module named 'dask'` transitively via `from .horn_map_reduce import ...` -> `horn_map_reduce.py:1` — deferred to Batch 2 |
| `horn_map_reduce` | `1` | `ModuleNotFoundError: No module named 'dask'` at `horn_map_reduce.py:1` (`import dask.bag as db`) — deferred to Batch 2 |

---

## 3. Finding-by-Finding Evidence

### 5.1 Quotient lifts with trailing zero degrees (`chain_maps.lift_quotient_isomorphism`)

- **Classification:** Reproduced defect.
- **Function:** `simplicial_tensors.chain_maps.lift_quotient_isomorphism`
- **Smallest executable input:** `C = ChainComplex((2, 0), (sp.zeros(0, 2), sp.zeros(2, 0)), modulus=m)`, `D = ChainComplex((2,), (sp.zeros(0, 2),), modulus=m)`, `Q = ChainComplex((1,), (sp.zeros(0, 1),), modulus=m)`, projections `(sp.Matrix([[1, 0]]),)` from `C -> Q` (left) and `D -> Q` (right), `phi = identity_chain_map(Q)`, both automatic and singular lifts `sp.diag(1, 0)`, for `m in (None, 2)`.
- **Expected result:** Invertible commuting chain automorphism `alpha` satisfying chain equations, both inverse identities, and $\pi_R \alpha = \phi \pi_L$ through degree `1` via `.matrix(q)`.
- **Baseline (`5331d8e`) observation:** All 4 cases with `C` on the left (`reverse=False`) crashed with `IndexError: tuple index out of range` at `chain_maps.py:325`; the 4 `reverse=True` cases succeeded.
- **Cause:** `u_power` and `v_power` iterated over `u.matrices` / `v.matrices`, whose stored tuple length can be shorter than `len(source.dimensions)` when `left_projection.source` has trailing zero degrees, while subsequent loops indexed `v_image[q]` and `v_kernel[q]` over `range(len(source.dimensions))`.
- **Disposition:** Fixed in commit `9a8594a` by computing `u_power` and `v_power` over `degrees = range(len(source.dimensions))` using zero-extended `u.matrix(q)` and `v.matrix(q)`.
- **Changed paths:** [`src/simplicial_tensors/chain_maps.py`](../../src/simplicial_tensors/chain_maps.py), [`tests/test_chain_maps.py`](../../tests/test_chain_maps.py), [`docs/api/kernel_sequences.md`](../api/kernel_sequences.md).
- **Regression test:** `test_lift_quotient_isomorphism_trailing_zero_presentations` (all 8 parametrized combinations) — failed 4/8 before fix, passed 8/8 after fix.
- **Docs & examples:** Updated `docs/api/kernel_sequences.md`; all examples executed and passed.

### 5.2 Symbolic horn comparisons with exact numeric entries (`SymbolicTensor.n_hypergroupoid_comparison`)

- **Classification:** Reproduced defect.
- **Function:** `simplicial_tensors.symbolic_tensor_ops.SymbolicTensor.n_hypergroupoid_comparison`
- **Smallest executable input:** `SymbolicTensor((2,), tensor=(1, 2)).n_hypergroupoid_comparison(outer_horns=True, allow_degen=True, verbose=False)` and the same with `(Fraction(1, 2), Fraction(3, 2))` (for both `verbose=False` and `verbose=True`).
- **Expected result:** `False` (for `(1, 2)`, `(Fraction(1, 2), Fraction(3, 2))`, `(sp.Rational(1, 2), sp.Rational(3, 2))`, `(sp.Integer(1), sp.Integer(2))`, `(1, 1)`) and `True` (for `(1, 2, 3)`), with zero stdout in quiet mode.
- **Baseline (`5331d8e`) observation:** Python `int` raised `AttributeError: 'int' object has no attribute 'as_ordered_terms'` and Python `Fraction` raised `AttributeError: 'Fraction' object has no attribute 'as_ordered_terms'` in both quiet and verbose modes; SymPy entries and `(1, 1)` / `(1, 2, 3)` controls returned expected Booleans.
- **Cause:** `monomial_count = lambda expr: len(expr.as_ordered_terms()) ...` ran unconditionally on raw Python numeric objects stored in the `object` ndarray, even when `verbose=False`.
- **Disposition:** Fixed in commit `ddb0c08` by returning `False` immediately on the first difference when `verbose=False`, converting coefficients via `sp.sympify` before term counting and `sp.pretty` formatting when `verbose=True`, removing duplicate `dim`/`horn_range` assignments, and updating the method docstring.
- **Changed paths:** [`src/simplicial_tensors/symbolic_tensor_ops.py`](../../src/simplicial_tensors/symbolic_tensor_ops.py), [`tests/test_symbolic_tensor_ops.py`](../../tests/test_symbolic_tensor_ops.py), [`docs/experiments/n_hypergroupoid_conjecture.md`](../experiments/n_hypergroupoid_conjecture.md).
- **Regression tests:** `test_n_hypergroupoid_comparison_exact_numeric_entries` (12 parametrized cases) and `test_n_hypergroupoid_comparison_preserves_filters_and_invalid_filler_error` — failed 4 cases before fix, passed all after fix.
- **Docs & examples:** Updated `docs/experiments/n_hypergroupoid_conjecture.md`; all examples executed and passed.

### 5.3 Ordered sphere cuts and Lie boundary probes (`sphere_cuts.py`, `lie_boundary_probes.py`)

- **Classification:** Reproduced defects + additional input validation.
- **Functions:** `cut_face`, `cut_degeneracy`, `cut_face_preimages`, `cut_word_face`, `normalized_word_boundary`, `contraction_preimages`, `LieBoundaryProbes.__init__`, `LieBoundaryProbes.from_words`, `LieBoundaryProbes.evaluate`, `LieBoundaryProbes.random_row`.
- **Smallest executable inputs & baseline (`5331d8e`) observations:**
  - `list(contraction_preimages(((0,), (1,)), 2))` -> expected `ValueError`; baseline silently returned `[(((1,), (1,)), -1)]` (negative-index wraparound on `masks[cut - 1]`).
  - `list(contraction_preimages(((1, 1), (2,)), 2))` -> expected `ValueError`; baseline crashed with `RuntimeError: generator raised StopIteration`.
  - `list(cut_face_preimages((-1,), 3, 0))` -> expected `ValueError`; baseline silently returned `[(3,)]`.
  - `list(cut_face_preimages((3,), 3, 0))` -> expected `ValueError`; baseline raised `IndexError: tuple index out of range`.
  - `cut_word_face(((1,), (0,)), 2, 0)` -> expected `ValueError`; baseline returned `None` before validating the second factor.
  - `normalized_word_boundary(((2, 1), ()), 3)` -> expected `ValueError`; baseline returned `{}` before validating factors.
  - Warmed-cache `cut_face((1,), 2, True)` and `cut_face((1,), 2, 1.0)` -> expected `TypeError`; baseline returned `(1,)` via `lru_cache` equality (`True == 1 == 1.0`).
  - `LieBoundaryProbes([(((1,), (True,)),)], 2)` -> expected `TypeError`; baseline accepted `(True,)` because set deduplication collapsed `(True,)` with `(1,)`.
  - `P.evaluate(iter(big_int_rows), 5)` with `x = 2**100 + 3, y = -7` -> expected `(3,)` (and `(21,)` mod 128); baseline raised `TypeError: assignment values must be integers` (`dtype=object`).
  - `P.evaluate(iter(int8_rows), 128)` with `x = 3, y = -7` -> expected `(21,)`; baseline crashed under NumPy 2.5.5 (NEP 50) with `OverflowError: Python integer 128 out of bounds for int8` at `lie_boundary_probes.py:78`.
- **Cause:** Missing shared exact-integer and cut/word validation before cache lookup, basepoint/degeneracy shortcuts, and set deduplication; narrow `np.int8 % 128` overflow and rejection of `dtype=object` exact integers in `evaluate`; missing exact row-count / 1D-shape checks on `assignments`.
- **Disposition:** Fixed in commit `483c58b`: added shared `_exact_int` / `_validate_cuts` / `_validate_word` validators in `sphere_cuts.py`, updated `_covers_degree` to `set().union(*word) == set(range(1, degree + 1))`, validated all probe choices before deduplication in `LieBoundaryProbes`, widened signed/unsigned integer rows and reduced exact Python integers modulo `modulus` before narrowing to `int16`, and enforced exact row counts (with at most one extra iterator read) and 1D row shapes. Verified compatibility with `experiments/curtis_stem38_group_probes.py`.
- **Changed paths:** [`src/simplicial_tensors/sphere_cuts.py`](../../src/simplicial_tensors/sphere_cuts.py), [`src/simplicial_tensors/lie_boundary_probes.py`](../../src/simplicial_tensors/lie_boundary_probes.py), [`tests/test_sphere_cuts.py`](../../tests/test_sphere_cuts.py), [`tests/test_lie_boundary_probes.py`](../../tests/test_lie_boundary_probes.py), [`docs/api/rank_shifted.md`](../api/rank_shifted.md).
- **Regression tests:** `test_sphere_cuts_controls`, `test_sphere_cuts_accept_numpy_and_sympy_integers`, `test_sphere_cuts_reject_invalid_ranges_order_and_multiplicity` (31 cases), `test_sphere_cuts_reject_bool_and_float_even_with_warmed_cache`, `test_normalized_boundary_squares_to_zero_exhaustively_degrees_2_to_4` (all 364 one- and two-factor words in degrees 2–4, verifying canceling nonzero terms), `test_lie_boundary_probes_exact_large_and_int8_evaluations`, `test_lie_boundary_probes_seeded_random_row_is_deterministic`, `test_lie_boundary_probes_constructor_validation`, `test_lie_boundary_probes_evaluate_validation` — 23 failed before fix, all 45 tests in both modules passed after fix.
- **Docs & examples:** Updated `docs/api/rank_shifted.md`; all examples executed and passed.

### 5.4 Compatibility diagnostic for custom lattice lifts (`IntegralComplex.base_change`)

- **Classification:** Improved diagnostic (existing API already required lift compatibility modulo $p$).
- **Function:** `simplicial_tensors.integral_tensor_complex.IntegralComplex.base_change`
- **Smallest executable inputs & baseline (`5331d8e`) observations:**
  - `IntegralComplex((1, 1), (sp.zeros(0, 1), sp.Matrix([[1]])), lifts=(sp.Matrix([[1]]), sp.Matrix([[2]]))).base_change(2)` -> baseline raised generic `ValueError: Targets lie outside the basis column span.` inside the kernel coordinate solve.
  - `IntegralComplex((2, 1), (sp.zeros(0, 2), e2), relations=(e1, sp.zeros(1, 0)), lifts=(sp.eye(2), sp.Matrix([[2]]))).base_change(2)` -> baseline raised the same generic `ValueError: Targets lie outside the basis column span.`.
  - Compatible controls (`p=3` on case 1; `d1=e1` with `R=e1` at `p=2`; `h0=h1=diag(2, 1)` with `d1=I_2` at `p=2`; `integral_generated_complex([1, 3])` at `p=2`) all passed.
- **Cause:** `base_change` constructed the candidate fresh differential $b_q$ from an RREF preimage section and proceeded directly to kernel coordinate solving without checking the descent identity $b_q f_q = f_{q-1} a_q$ (equivalent to $a_q(\ker f_q) \subseteq \ker f_{q-1}$ and $h_{q-1} d_q(\ker h_q) \subseteq \operatorname{im}(h_{q-1} R_{q-1})$).
- **Disposition:** Improved in commit `49cb9b2` by checking `field.matmul(fds[q], comparisons[q]) != field.matmul(comparisons[q - 1], ads[q])` in degree $q > 0$ (no extra elimination, no blanket exception handling) and raising `ValueError("Custom lifts fail to descend the differential in degree {q} modulo {p}.")`.
- **Changed paths:** [`src/simplicial_tensors/integral_tensor_complex.py`](../../src/simplicial_tensors/integral_tensor_complex.py), [`tests/test_integral_tensor_complex.py`](../../tests/test_integral_tensor_complex.py), [`docs/api/integral_tensor_complex.md`](../api/integral_tensor_complex.md).
- **Regression test:** `IntegralTensorRegression.test_custom_lattice_lift_base_change_descent_and_diagnostics` (covering all 5 table cases plus independent verification of `verify()`, $a_q i_q = i_{q-1} k_q$, $b_q f_q = f_{q-1} a_q$, injectivity of $i_q$, surjectivity of $f_q$, $f_q i_q = 0$, dimension additivity, and $h_q U_q - V_q f_q \in \operatorname{im}(h_q R_q)$) — failed on generic message before fix, passed after fix.
- **Docs & examples:** Updated `docs/api/integral_tensor_complex.md`; all examples executed and passed.

---

## 4. Review Material and Comparison with Code Audit

### Implementation commits on `main` (above `5331d8e`)

1. `302c984` — `Add dev optional dependencies and WSL2 development setup guide`
   - `pyproject.toml`, `README.md`, `docs/README.md`, `docs/development/wsl2_development.md`
2. `9a8594a` — `Fix lift_quotient_isomorphism for trailing-zero source presentations`
   - `src/simplicial_tensors/chain_maps.py`, `tests/test_chain_maps.py`, `docs/api/kernel_sequences.md`
3. `ddb0c08` — `Handle exact numeric entries in SymbolicTensor.n_hypergroupoid_comparison`
   - `src/simplicial_tensors/symbolic_tensor_ops.py`, `tests/test_symbolic_tensor_ops.py`, `docs/experiments/n_hypergroupoid_conjecture.md`
4. `483c58b` — `Validate ordered cuts and exact integer inputs in sphere_cuts and lie_boundary_probes`
   - `src/simplicial_tensors/sphere_cuts.py`, `src/simplicial_tensors/lie_boundary_probes.py`, `tests/test_sphere_cuts.py`, `tests/test_lie_boundary_probes.py`, `docs/api/rank_shifted.md`
5. `49cb9b2` — `Add explicit descent diagnostic in IntegralComplex.base_change`
   - `src/simplicial_tensors/integral_tensor_complex.py`, `tests/test_integral_tensor_complex.py`, `docs/api/integral_tensor_complex.md`

### Comparison with [CODE_AUDIT_2026-12-19.md](CODE_AUDIT_2026-12-19.md)

- **Verified and resolved in Batch 1:** H1 (`sphere_cuts.py`), H2 (`IntegralComplex.base_change` descent diagnostic), H4 (`chain_maps.lift_quotient_isomorphism`), H5 (`SymbolicTensor.n_hypergroupoid_comparison`), M4 (`lie_boundary_probes.py` validation and exact-integer handling), and adding `[project.optional-dependencies] dev` to `pyproject.toml`.
- **Additional defect uncovered during Batch 1 witness testing:** `LieBoundaryProbes.evaluate` raised `OverflowError: Python integer 128 out of bounds for int8` on `np.int8` rows at `modulus=128` under NumPy 2.5.5 (NEP 50); fixed and covered by regression tests in `483c58b`.
- **Audit correction already recorded in `3c0c792`:** `SaturationResult.verify()` does reject `sp.Float` matrices under SymPy's `ImmutableMatrix.__eq__` (its only gap is raising `AttributeError` on non-matrix types, deferred to Batch 3).
- **Intentionally deferred per §6:** Dask notebook imports (`finite_difference_analysis*.py`, `horn_map_reduce.py`) and `generate_greedy_path` tie-breaking (Batch 2); broader verification/experiments/docs cleanup (Batch 3); `integer_linalg.py` benchmarks/optimizations and CI policy expansion (Batch 4).

### Residual failures, scope departures, and open questions

- **Residual test failures:** None (0 failures across `.venv` full suite, focused suite, and clean `.[dev]` reinstall).
- **Unrun checks due to host availability:** Python 3.10, 3.11, and 3.12 test matrix jobs (only Python 3.13.5 is installed in this WSL2 image), SageMath tests (18 skips), and optional Dask test (1 skip).
- **Scope departures:** None.
- **Open mathematical questions:** None blocking Batch 1; ready for coordinator review and Batch 2 assignment.
