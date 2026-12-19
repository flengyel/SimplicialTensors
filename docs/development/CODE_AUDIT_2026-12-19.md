# Code Audit Report — SimplicialTensors (2026-12-19)

**Scope:** Full static review of all 30 modules in `src/simplicial_tensors/` (7,172 lines), `tests/` (51 files, 7,720 lines), `experiments/` (131 Python scripts), `pyproject.toml`, `.github/workflows/ci.yml`, `scripts/maintenance/`, and documentation consistency.
**Commit audited:** `4725f8f` (`main`, clean working tree).
**Method:** Complete source inspection, AST checks, and live verification in `.venv` (`Python 3.13.5`, `numpy 2.5.5`, `scipy 1.18.1`, `sympy 1.14.0`, `pytest 9.2.0`, `ruff 0.17.8`, `mypy 2.5.0`, `bandit 1.9.4`).
**Baseline tool runs:**
- `pytest -q -ra`: **787 passed, 19 skipped** (18 missing `sage`, 1 missing `dask`), **0 failed** (83s).
- `ruff check src tests --select E9,F821,F822,F823`: passed; `--select F,E9`: **15 errors** (14 `F401` unused imports, 1 `F541`).
- `mypy` (CI 8-file subset with `--follow-imports=skip`): passed; full `mypy --ignore-missing-imports src/simplicial_tensors`: **16 errors across 8 files**.
- `bandit -q -r src/simplicial_tensors`: **0 findings** at both `-lll` and `-ll`.
- Live reproducers confirmed H1, H2, H4, H5, H6, M1 (`integer_matrix`), and M4.

---

## Executive Summary

The mathematical core of `SimplicialTensors` is compact and generally high quality. The following modules were read in full and found clean or well-validated with no high-severity defects:

- `src/simplicial_tensors/adjoint_ops.py`
- `src/simplicial_tensors/introspection_ops.py`
- `src/simplicial_tensors/tensor_geometry.py`
- `src/simplicial_tensors/architecture_ops.py`
- `src/simplicial_tensors/hypergraph_homology.py`
- `src/simplicial_tensors/fiber_compression.py`
- `src/simplicial_tensors/_symbolic_validation.py`
- `src/simplicial_tensors/chain_complex.py`
- `src/simplicial_tensors/notebooks/homology_basis_dask.py`

The actionable findings below are grouped by severity (`High`, `Medium`, `Low`) with exact file paths, line numbers, reproduction triggers, and recommended fixes.

---

## High Severity

### H1. Unvalidated cut indices cause silent negative-index wraparound and `RuntimeError` in `sphere_cuts.py`

- **Location:** [`src/simplicial_tensors/sphere_cuts.py`](../../src/simplicial_tensors/sphere_cuts.py) (lines 40–73, 115–163)
- **Details:**
  - `cut_face`, `cut_degeneracy`, `cut_face_preimages`, `normalized_word_boundary`, and `contraction_preimages` do not validate that cut sets contain strictly increasing exact integers in `1..degree`.
  - In `contraction_preimages` (line 148), `masks[cut - 1] |= 1 << i` wraps negative indices silently when `cut <= 0`. For example, `list(contraction_preimages(((0,), (1,)), 2))` silently returns `[(((1,), (1,)), -1)]`.
  - In `cut_face_preimages` (line 67), `range(vertices[cut - 1], vertices[cut])` wraps on `cut <= 0`: `list(cut_face_preimages((-1,), 3, 0))` silently returns `[(3,)]`.
  - Duplicate cuts in a probe (e.g. `list(contraction_preimages(((1, 1), (2,)), 2))`) produce more entries in `standard` than occurrences of the bit in `upper`, exhausting `_pivot`'s `next(...)` generator (line 118) and crashing with `RuntimeError: generator raised StopIteration`.
  - `_covers_degree` (line 73) checks `len(set().union(*word)) == degree` rather than `set().union(*word) == set(range(1, degree + 1))`, accepting out-of-range cuts such as `0`.
- **Recommended fix:** Add a `_validate_cuts(cuts, max_cut)` helper rejecting booleans, non-integers, unsorted/duplicate cuts, and values outside `1..max_cut`; apply it in all public functions; update `_covers_degree` to compare against `set(range(1, degree + 1))`.

### H2. `IntegralComplex.base_change()` can produce ill-defined differentials and crash on valid `IntegralComplex` instances

- **Location:** [`src/simplicial_tensors/integral_tensor_complex.py`](../../src/simplicial_tensors/integral_tensor_complex.py) (lines 494–553)
- **Details:**
  - `IntegralComplex.__post_init__` accepts any full-column-rank integer `lifts` without requiring `h_{q-1} * d_q` to vanish on `ker_{F_p}(h_q)`.
  - `base_change(modulus)` builds the reduced differential `fds[q]` by selecting an arbitrary RREF pivot preimage `fresh_preimages[q]` (lines 510–514) and evaluating `h_{q-1} * d_q * fresh_preimages[q]` (line 536).
  - **Triggers:**
    1. `IntegralComplex((1, 1), (sp.zeros(0, 1), sp.eye(1)), lifts=(sp.eye(1), sp.Matrix([[2]]))).base_change(2)` — `comparisons` does not commute with the differentials, crashing at `field.coordinates(kernels[q - 1], ...)` with `ValueError`.
    2. `IntegralComplex((1, 2, 1), (sp.zeros(0, 1), sp.Matrix([[1, 0]]), sp.Matrix([[0], [1]])), lifts=(sp.eye(1), sp.Matrix([[1, 1], [1, 3]]), sp.eye(1))).base_change(2)` — `fds[1] * fds[2] != 0 (mod 2)`, crashing `ChainComplex` construction.
- **Recommended fix:** Verify for every `q >= 1` that `h_{q-1} * d_q` maps `ker_{F_p}(h_q)` into `im_{F_p}(h_{q-1} * r_{q-1})`, raising a clear `ValueError` when the supplied lifts do not induce a well-defined mod-`p` ambient complex.

### H3. Severe intermediate coefficient blowup and redundant symbolic matrix inversions in `integer_linalg.py`

- **Location:** [`src/simplicial_tensors/integer_linalg.py`](../../src/simplicial_tensors/integer_linalg.py) (lines 85–87, 147–189, 250–322)
- **Details:**
  - `smith_normal_form` picks the *first* nonzero entry (`next(...)`, line 279) instead of the smallest-magnitude nonzero pivot, and `column_hnf` eliminates without pivot-magnitude selection or intermediate reduction.
  - Benchmarked on random dense integer matrices with entries in `[-5, 5]`:
    - `column_hnf`: 25×25 reaches ~40,208-bit intermediate integers; 30×30 reaches ~227,408-bit (~68,450-digit) integers before SymPy conversion.
    - `smith_normal_form`: 20×20 inflates `U` and `V` to ~2,903-bit entries.
  - Both routines discard inverse elementary operations and instead compute `_inverse_unimodular(matrix)` via SymPy's dense symbolic `matrix.inv()` (lines 87, 187, 311–312).
  - `integral_kernel` (lines 319–322) computes full two-sided `smith_normal_form` (including `U` and `U.inv()`) when one-sided `column_hnf` already yields the full integral kernel `V[:, :n - r]`.
- **Recommended fix:** Maintain inverse unimodular transforms incrementally during elementary integer operations, adopt minimum-magnitude nonzero pivot selection (and intermediate reduction / nearest-integer quotients), and implement `integral_kernel` via `column_hnf`.

### H4. `IndexError` in `lift_quotient_isomorphism` when equivalent source complexes differ in trailing zero degrees

- **Location:** [`src/simplicial_tensors/chain_maps.py`](../../src/simplicial_tensors/chain_maps.py) (lines 317–337)
- **Details:**
  - `_same_complex` treats chain complexes differing only by trailing zero degrees as equal, but `u_power` and `v_power` iterate over `u.matrices` and `v.matrices` (lines 318–319), while lines 327 and 336 index `u_image[q]`, `v_image[q]`, and `v_kernel[q]` over `range(len(source.dimensions))`.
  - When `left_projection.source` has trailing zero degrees (e.g. `(2, 1, 0)`) and `right_projection.source` or a supplied lift omits them (`(2, 1)`), a singular initial lift crashes with `IndexError: tuple index out of range`.
- **Recommended fix:** Construct `u_power` and `v_power` over `range(len(source.dimensions))` using `u.matrix(q)` and `v.matrix(q)`.

### H5. `AttributeError` crash in `SymbolicTensor.n_hypergroupoid_comparison` on non-SymPy numeric entries

- **Location:** [`src/simplicial_tensors/symbolic_tensor_ops.py`](../../src/simplicial_tensors/symbolic_tensor_ops.py) (lines 162–171)
- **Details:**
  - `_symbolic_validation.symbolic_tensor_arguments` preserves Python `int`/`Fraction` entries in the `object` array without converting them to SymPy expressions.
  - `monomial_count = lambda expr: len(expr.as_ordered_terms()) if expr != 0 else 0` is called unconditionally even when `verbose=False`, crashing with `AttributeError: 'int' object has no attribute 'as_ordered_terms'` whenever a filler differs from an integer-initialized `SymbolicTensor` at a nonzero entry.
- **Recommended fix:** Use `sp.sympify(expr).as_ordered_terms()` (and `sp.simplify(expr) != 0`), or compute `monomial_count` only when `verbose=True`.

### H6. Packaged `simplicial_tensors.notebooks` Dask modules fail to import in an installed wheel, and `generate_greedy_path` is non-deterministic

- **Location:**
  - [`pyproject.toml`](../../pyproject.toml) (lines 9–18)
  - [`src/simplicial_tensors/notebooks/horn_map_reduce.py`](../../src/simplicial_tensors/notebooks/horn_map_reduce.py) (lines 1–39, 92–99)
  - [`src/simplicial_tensors/notebooks/finite_difference_analysis.py`](../../src/simplicial_tensors/notebooks/finite_difference_analysis.py) (lines 9–12, 62–81)
  - [`src/simplicial_tensors/notebooks/finite_difference_analysis_horn_invariance.py`](../../src/simplicial_tensors/notebooks/finite_difference_analysis_horn_invariance.py) (lines 11, 62–91)
  - [`tests/wheel_smoke.py`](../../tests/wheel_smoke.py) (lines 11–50)
- **Details:**
  - `horn_map_reduce.py` and `finite_difference_analysis.py` perform unconditional top-level `import dask.bag as db` (`db` is unused in `finite_difference_analysis.py`), while `dask` is not declared in `pyproject.toml`. `tests/wheel_smoke.py` only calls `util.find_spec` on these modules, so wheel installs pass smoke checks even though importing them raises `ModuleNotFoundError`.
  - `horn_map_reduce.py` returns `set()` for `order_k < dim_n` *before* validating `0 <= horn_j <= dim_n` (silently accepting `horn_j=999` or `-5`), eagerly materializes `itertools.product` inside `db.from_sequence` ($O(\prod \text{shape})$ RAM), overwrites `shapes` on line 92, lacks `if __name__ == "__main__":`, and has diverged from the duplicate [`experiments/horn_map_reduce.py`](../../experiments/horn_map_reduce.py).
  - `generate_greedy_path` in both `finite_difference_analysis*.py` modules breaks ties across an unordered `set` (`PYTHONHASHSEED`), producing different paths and different `D3` finite-difference tables (`[-2]` vs `[4]`) on `(5, 4, 3, 3)` across runs.
- **Recommended fix:** Lazy-import `dask` (or replace counting calls with the exact $O(Nk)$ inclusion–exclusion formula), make `src/simplicial_tensors/notebooks/horn_map_reduce.py` the single source of truth, validate `shape` and `horn_j` before early returns, declare `[project.optional-dependencies]`, and sort tie-breaking deterministically (`key=lambda c: (candidate_counts[c], c)`).

### H7. Import-time `FileNotFoundError` and global logging mutation in `experiments/verify_injective_face_map.py`

- **Location:** [`experiments/verify_injective_face_map.py`](../../experiments/verify_injective_face_map.py) (lines 8–19)
- **Details:** Configures `logging.basicConfig(filename='logs/injectivity_verification.log', ...)` at module import time without creating `logs/`. Both importing the module and running it from the repository root fail immediately with `FileNotFoundError`, violating `GUIDELINES.md`.
- **Recommended fix:** Move logging setup into `main()`, default to `experiments/results/verify_injective_face_map/runs/logs/injectivity_verification.log`, and call `.parent.mkdir(parents=True, exist_ok=True)`.

### H8. Duplicated `face` / `bdry` implementations in graph experiments (`AGENTS.md` / `GUIDELINES.md` violation)

- **Location:**
  - [`experiments/g115_g117_full_enumeration.py`](../../experiments/g115_g117_full_enumeration.py) (lines 33–56)
  - [`experiments/atlas_cospectral_scan.py`](../../experiments/atlas_cospectral_scan.py) (lines 57–69)
  - [`experiments/cospectral_proof.py`](../../experiments/cospectral_proof.py) (lines 11–28)
- **Details:** All three scripts reimplement diagonal face deletion and mod-2 boundary (plus GF(2) rank) instead of importing `simplicial_tensors.tensor_ops.bdry` (Boolean dtype) and `simplicial_tensors.graph_ops`.
- **Recommended fix:** Replace local `face_map_adj` / `boundary_mod2` / `boundary_rank_mod2` / `rank_gf2` implementations with library imports.

### H9. Required dense Moore–Penrose reference tests missing from `tests/test_introspection_ops.py`

- **Location:**
  - [`AGENTS.md`](../../AGENTS.md) (lines 38–44)
  - [`docs/api/boundary_homeostasis.md`](../api/boundary_homeostasis.md) (lines 97–99)
  - [`tests/test_introspection_ops.py`](../../tests/test_introspection_ops.py) (lines 1–247)
- **Details:**
  - Both `AGENTS.md` and `docs/api/boundary_homeostasis.md` state that `tests/test_introspection_ops.py` compares the finite matrix implementation against dense Moore–Penrose references on small shapes, yet `test_introspection_ops.py` has no dense reference tests at all (only `test_adjoint_ops.py` does).
  - `test_controller_reaches_returned_realizable_target` (lines 81–93) does not assert `bdry(bdry(updated)) == 0` (the next-boundary metacheck), cycle-channel preservation, or mutation isolation of the `syndrome` passed to the controller.
- **Recommended fix:** Add parametrized dense-reference tests (`B`, `np.linalg.pinv(B)`, `np.linalg.eigh(B.T @ B)`) covering `boundary_analyze`, `project_boundary_signal`, `boundary_synthesize`, `boundary_target_update`, and `boundary_projector_feedback`, and add the missing controller assertions.

### H10. CI `mypy` excludes 21 of 29 package files and uses `--follow-imports=skip`

- **Location:**
  - [`.github/workflows/ci.yml`](../../.github/workflows/ci.yml) (lines 22–23)
  - [`src/simplicial_tensors/__init__.py`](../../src/simplicial_tensors/__init__.py) (lines 29–31)
- **Details:**
  - CI runs `mypy --ignore-missing-imports --follow-imports=skip` on only 8 files, skipping 15 top-level library modules (`adjoint_ops`, `architecture_ops`, `fiber_compression`, `graph_ops`, `homology`, `integer_linalg`, `integral_tensor_complex`, `introspection_ops`, `lie_boundary_probes`, `rank_shifted`, `sagemath_compatible_tensor_ops`, `sphere_cuts`, `symbolic_tensor_ops`, `_symbolic_validation`, `tensor_geometry`) and all 7 files in `notebooks/`.
  - Running `mypy --ignore-missing-imports src/simplicial_tensors` reports **16 errors across 8 files**: `rank_shifted.py` (lines 296, 304, 322), `sphere_cuts.py` (line 30), `tensor_ops.py` (lines 170, 173), `lie_boundary_probes.py` (line 91), `homology.py` (lines 46, 58), `symbolic_tensor_ops.py` (line 97, `np.arange(start=0, ...)`), `notebooks/finite_difference_analysis.py` (lines 15, 16), and `notebooks/finite_difference_analysis_horn_invariance.py` (lines 14, 15, 88).
  - `__init__.py` only declares `tensor_ops` and `symbolic_tensor_ops` under `if TYPE_CHECKING:`, although `__all__` lazily exports 19 submodules.
- **Recommended fix:** Expand `mypy` to check all of `src/simplicial_tensors` (with per-module overrides in `pyproject.toml` if needed) and declare all `__all__` modules under `if TYPE_CHECKING:`.

---

## Medium Severity

### M1. Verification methods raising unhandled exceptions or accepting forged floats

- [`src/simplicial_tensors/integral_tensor_complex.py`](../../src/simplicial_tensors/integral_tensor_complex.py) (lines 572–667): `IntegralComplex.verify()` lets `coordinates(...)`, `_columns(...)`, `h * self.relation_generators[q]`, and `set(...).issubset(label)` raise `ValueError`/`TypeError`/`ShapeError` on tampered metadata instead of returning `False`.
- [`src/simplicial_tensors/integer_linalg.py`](../../src/simplicial_tensors/integer_linalg.py) (lines 601–612): `SaturationResult.verify()` omits `integer_matrix(...)` type guards (unlike the other result dataclasses), so tampering `coordinates` to a non-matrix (e.g. a Python `list`) raises `AttributeError` instead of returning `False`. *(SymPy's `ImmutableMatrix.__eq__` does reject `sp.Float` matrices.)*
- [`src/simplicial_tensors/integer_linalg.py`](../../src/simplicial_tensors/integer_linalg.py) (lines 38–49): `integer_matrix([np.array(["2"])])` skips `.tolist()` at the outer list and does not recurse into nested `np.ndarray`s, allowing string coefficients through to SymPy.

### M2. `tensor_ops.py` & `cyclic_tensor_ops.py` semantic conflicts and validation gaps

- **Conflicting `cyclic()` definitions:** [`tensor_ops.py`](../../src/simplicial_tensors/tensor_ops.py) (lines 651–676) transposes tensor axes (`permute_tensor`), while [`cyclic_tensor_ops.py`](../../src/simplicial_tensors/cyclic_tensor_ops.py) (lines 63–84) rolls entries along a chosen axis (`np.roll`). `cyclic_tensor_ops` is also absent from `__init__.__all__`.
- [`tensor_ops.py`](../../src/simplicial_tensors/tensor_ops.py) (lines 266–276): `decompose_degen` calls `a.ravel().tolist()`, converting `np.floating` to Python `float` so `isinstance(v, np.floating)` is dead code; degenerate complex arrays silently return `None`.
- [`tensor_ops.py`](../../src/simplicial_tensors/tensor_ops.py) (lines 382–389): `kan_condition(w, k)` does not validate `w.ndim`, horn length, or `0 <= k < len(w)`.
- [`tensor_ops.py`](../../src/simplicial_tensors/tensor_ops.py) (lines 116–146) and [`cyclic_tensor_ops.py`](../../src/simplicial_tensors/cyclic_tensor_ops.py) (lines 6–60): `hface`, `vface`, `hdegen`, `vdegen`, `face_axis`, and `degen_axis` do not reject negative indices, silently wrapping around in NumPy.
- [`tensor_ops.py`](../../src/simplicial_tensors/tensor_ops.py) (lines 543, 588): `check_horn` skips faces equal to `z` instead of `face_idx == i`, and `reconstruct_range_tensor_from_horn` starts at `range(1, s + 1)`, skipping horn `0`.

### M3. Non-finite / non-integer parameter edge cases in numerical modules

- [`src/simplicial_tensors/adjoint_ops.py`](../../src/simplicial_tensors/adjoint_ops.py) (lines 45, 132–135, 278–285): `_validate_original_shape` uses `int(size)` instead of `operator.index` (silently truncating floats and accepting booleans); `boundary_sobolev_filter` produces `NaN` on `mu=float("inf")` (`inf * 0`) or `mu=float("nan")`; `boundary_homeostasis_feedback` accepts `nan` for `alpha`/`eps`.
- [`src/simplicial_tensors/architecture_ops.py`](../../src/simplicial_tensors/architecture_ops.py) (lines 29–53, 195): `_validate_network` does not reject `dtype=object` arrays (unlike `adjoint_ops._as_inexact_array`); `path_diamond_energy` produces `NaN` with a `RuntimeWarning` when hidden width is `0`.

### M4. Symbolic, exact-field, and probe API inconsistencies

- [`src/simplicial_tensors/tensor_chain_complex.py`](../../src/simplicial_tensors/tensor_chain_complex.py) (lines 90–95): `generated_chain_complex` and `kernel_sequence` retain coordinates whose normalized value is nonzero in $\mathbb Q$ but $0 \pmod p$ in `ambient_bases`, `lifts`, and `g_matrices` (e.g., $P_3$ adjacency matrix with `modulus=2` produces two dead zero rows in degree 2).
- [`src/simplicial_tensors/homology.py`](../../src/simplicial_tensors/homology.py) (lines 30–32, 88–92): rejects `sp.Integer`/`sage.Integer` moduli and `numbers.Rational` entries accepted by `ExactField` and `tensor_chain_complex`.
- [`src/simplicial_tensors/symbolic_tensor_ops.py`](../../src/simplicial_tensors/symbolic_tensor_ops.py) (lines 191–230, 336–399) and [`src/simplicial_tensors/sagemath_compatible_tensor_ops.py`](../../src/simplicial_tensors/sagemath_compatible_tensor_ops.py) (lines 259–307):
  - `to_latex()` silently returns `""` for 1D and $\ge 4$D tensors.
  - `simplify()` and `subs()` mutate `self.tensor` in place, inconsistent with other tensor operations.
  - `check_missing_symbols` and `check_symbolic_corrections` compare stringified expressions rather than multi-indices (producing false negatives on zeros, unsimplified zeros, or repeated entries), print unconditionally, and crash on documented NumPy array input.
- [`src/simplicial_tensors/rank_shifted.py`](../../src/simplicial_tensors/rank_shifted.py) (lines 150–166): `SparseTensor.__mul__`, `__rmul__`, and `__truediv__` raise `TypeError` directly instead of returning `NotImplemented`, breaking reflected dispatch for custom scalar types.
- [`src/simplicial_tensors/lie_boundary_probes.py`](../../src/simplicial_tensors/lie_boundary_probes.py) (lines 27–35, 67–71): accepts `bool`/`float` cuts in `__init__` (crashing later on tuple indexing), rejects `dtype=object` integer assignments in `evaluate`, and raises `TypeError`/raw `StopIteration` on non-iterator or short `assignments`.

### M5. Additional notebook adapter defects

- [`src/simplicial_tensors/notebooks/finite_difference_analysis_horn_invariance.py`](../../src/simplicial_tensors/notebooks/finite_difference_analysis_horn_invariance.py) (lines 62, 86, 113): `generate_greedy_path` hardcodes `horn_j=0` instead of forwarding the requested `horn_j`.
- [`src/simplicial_tensors/notebooks/finite_difference_analysis.py`](../../src/simplicial_tensors/notebooks/finite_difference_analysis.py) (lines 18–38, 86, 102) and `finite_difference_analysis_horn_invariance.py` (lines 17–37, 99):
  - `np.diff(current_seq).astype(int)` overflows `int64` on counts $\ge 2^{63}$.
  - `setup_logger` reuses global logger `'calculus_analyzer'` and ignores new `log_dir`/`logfile_name` on subsequent calls while leaking open file handles.
  - `if k >= N else 0` calls `math.factorial(-1)` on shapes containing `0`.
  - ~150 lines are duplicated across both files and hardcode experiment output paths inside `src/`.
- [`src/simplicial_tensors/notebooks/cocalc_compatible_tensor_ops.py`](../../src/simplicial_tensors/notebooks/cocalc_compatible_tensor_ops.py) (lines 72–75): `tuple(map(int, shape))` silently coerces `bool`, `float`, and `str`, bypassing `_symbolic_validation`.
- [`src/simplicial_tensors/notebooks/homology_basis_with_degeneracy_check_dask.py`](../../src/simplicial_tensors/notebooks/homology_basis_with_degeneracy_check_dask.py) (lines 11–15): `standard_basis_tensor([0, 1], (2, 2))` triggers NumPy list indexing and sets all 4 entries to `1` instead of `(0, 1)`.

### M6. CI, packaging, documentation, and experiment import consistency

- [`.github/workflows/ci.yml`](../../.github/workflows/ci.yml) (lines 1–64): missing top-level `permissions: contents: read`; Ruff checks only `E9,F821,F822,F823` (skipping unused imports/variables and `experiments/`); Bandit checks only `-lll` (HIGH); test matrix omits Python 3.13; no sdist/metadata check.
- [`tests/wheel_smoke.py`](../../tests/wheel_smoke.py) (lines 49–96): does not verify or import 10 top-level modules (`tensor_ops`, `symbolic_tensor_ops`, `sagemath_compatible_tensor_ops`, `cyclic_tensor_ops`, `architecture_ops`, `homology`, `tensor_geometry`, `sphere_cuts`, `lie_boundary_probes`, `_symbolic_validation`).
- [`pyproject.toml`](../../pyproject.toml) (lines 5–24): lists `scipy` as a core dependency although zero files in `src/simplicial_tensors/` import it (only 3 experiment scripts do); omits `description`, `readme`, `license`, and `[project.optional-dependencies]`.
- **Documentation drift:**
  - [`README.md`](../../README.md) (lines 110–137) omits `sphere_cuts` and `lie_boundary_probes` from the module table and has a stale lazy-export description (lists 8 modules instead of the 19 in `__init__.__all__`).
  - [`docs/README.md`](../README.md) (lines 8–45) omits API docs for `sphere_cuts`, `lie_boundary_probes`, `cyclic_tensor_ops`, and `architecture_ops`, and omits 5 of 13 research notes (`composite_weight_tensor_lie_homology.md`, `curtis_moore_lifts_at_five.md`, `curtis_one_cut_at_five.md`, `prime_weight_tensor_lie_homology.md`, `unstable_sphere_groups_at_two.md`).
  - [`docs/experiments_catalog.md`](../experiments_catalog.md) (line 71) has a nonstandard bullet without a script path under `## Scripts and notebooks`, and [`tests/test_package_metadata.py`](../../tests/test_package_metadata.py) (lines 89–95) matches experiment scripts to docs only by global lowercased basename.
- **Inconsistent experiment import modes:** [`experiments/arithmetic_tensor_geometry/run_atg.py`](../../experiments/arithmetic_tensor_geometry/run_atg.py) (line 32) and [`experiments/integral_tensor_homology/occupancy/occupancy_6_4.py`](../../experiments/integral_tensor_homology/occupancy/occupancy_6_4.py) / [`occupancy_compression.py`](../../experiments/integral_tensor_homology/occupancy/occupancy_compression.py) fail when invoked directly as scripts (relative-only imports), whereas 66 scripts use bare sibling imports and fail under `python -m experiments.<name>`.

---

## Low Severity

- [`src/simplicial_tensors/chain_complex.py`](../../src/simplicial_tensors/chain_complex.py) (lines 124–126): `ExactField.matmul` leaks SymPy's internal `DMShapeError` instead of raising `ValueError`.
- [`src/simplicial_tensors/rank_shifted.py`](../../src/simplicial_tensors/rank_shifted.py) (lines 32–37): `_nonnegative_integer` rejects `np.int64`/`sp.Integer` instead of using `operator.index`.
- [`src/simplicial_tensors/graph_ops.py`](../../src/simplicial_tensors/graph_ops.py) (lines 171–183, 214): `_binary_basis` uses `int(row)` (accepting floats/strings/bools); `deletion_homology_mod2` swaps `incoming`/`outgoing` loop variable names; module defines no `__all__`.
- [`src/simplicial_tensors/kernel_sequences.py`](../../src/simplicial_tensors/kernel_sequences.py) (lines 104–111): computes `_normalized_images(tensor, q)` twice per degree (once inside `generated_chain_complex`, once directly).
- [`src/simplicial_tensors/symbolic_tensor_ops.py`](../../src/simplicial_tensors/symbolic_tensor_ops.py) (lines 34–51, 139–140, 402–450) and [`src/simplicial_tensors/sagemath_compatible_tensor_ops.py`](../../src/simplicial_tensors/sagemath_compatible_tensor_ops.py) (lines 66–81, 155–156): invalid `init_type` is silently ignored on empty shapes; duplicate `dim`/`horn_range` assignments in `n_hypergroupoid_comparison`; `sagemath_compatible_tensor_ops.SymbolicTensor` lacks `order()`, `decompose_degen()`, and `to_latex()`; `symbolic_tensor_ops.main()` runs heavy `(6,6,6,6,6)` symbolic sweeps and lacks a main guard.
- [`src/simplicial_tensors/tensor_ops.py`](../../src/simplicial_tensors/tensor_ops.py) (lines 24, 639, 682–830): unused `Any` import; `random_axis_permutation` uses Python's global `random` instead of the module's private `rng`; `matrix_m`/`matrix_n` use redundant `np.ceil(n // 2)`; unguarded `main()` repeats `seed=123` inside loops.
- [`src/simplicial_tensors/notebooks/cocalc_compatible_tensor_ops.py`](../../src/simplicial_tensors/notebooks/cocalc_compatible_tensor_ops.py) (lines 34, 58): re-exported `test_symbolic_n_hypergroupoid` returns the base `SymbolicTensor` without adapter methods.
- [`tests/test_adjoint_ops.py`](../../tests/test_adjoint_ops.py) (lines 65–87): omits `target_boundary` descent, cycle/zero-gradient branch, and invalid `alpha`/`eps` tests for `boundary_homeostasis_feedback`; [`tests/test_introspection_ops.py`](../../tests/test_introspection_ops.py) omits `(0, 1)` gate eigenvalue check, 3D/4D gate tests, and degree-0/1 boundary cases.
- [`tests/test_experiment_entrypoints.py`](../../tests/test_experiment_entrypoints.py) (lines 21–28): import-safety check covers only 5 of 131 Python experiments; [`tests/test_documentation_links.py`](../../tests/test_documentation_links.py) (lines 32–46) ignores `#anchor` fragments.
- [`scripts/maintenance/repair_package_layout.sh`](../../scripts/maintenance/repair_package_layout.sh) (lines 20–34): obsolete completed migration script referencing files no longer in `src/`.
- Minor unused imports: `Any` in `tensor_ops.py`, `symbolic_tensor_ops.py`, `cyclic_tensor_ops.py`; `itertools`, `reduce`, `db` in `notebooks/finite_difference_analysis.py`; `itertools` in `notebooks/finite_difference_analysis_horn_invariance.py`.
- Minor experiment items: import-time `PermutationGroup` construction in [`experiments/petersen_brd_right_cosets.py`](../../experiments/petersen_brd_right_cosets.py) (lines 234–239); top-level `assert` in [`experiments/curtis_drinfeld_at_five.py`](../../experiments/curtis_drinfeld_at_five.py) (line 26); usage docstrings omitting `experiments/` prefix in `g115_g117_full_enumeration.py` and `atlas_cospectral_scan.py`.

---

## Suggested Cleanup Batches

1. **Core library correctness (PR 1):** H1 (`sphere_cuts.py`), H2 + M1 (`integral_tensor_complex.py`, `integer_linalg.py`), H4 (`chain_maps.py`), H5 (`symbolic_tensor_ops.py`), M4 (`tensor_chain_complex.py`, `homology.py`, `rank_shifted.py`, `lie_boundary_probes.py`).
2. **Integer linear algebra performance (PR 2):** H3 (`integer_linalg.py` incremental inverse witnesses, pivot selection, HNF-based `integral_kernel`).
3. **Notebooks & packaging/CI (PR 3):** H6 + M5 (lazy/optional Dask, deterministic `generate_greedy_path`, single `horn_map_reduce.py`), H10 + M6 (`ci.yml`, `pyproject.toml`, `wheel_smoke.py`, `__init__.py`).
4. **Tests, experiments, and documentation (PR 4):** H7 (`verify_injective_face_map.py`), H8 (deduplicate graph `face`/`bdry`), H9 (`test_introspection_ops.py` dense references & `test_adjoint_ops.py` coverage), M2/M3/M6 (`README.md`, `docs/README.md`, `docs/api/`, `docs/experiments_catalog.md`).
