# Gemini 4 · Batch 3 Verification Report

19 December 2026 · WSL2 · `flengyel/SimplicialTensors` · `main`

References: [AGENTS.md](../../AGENTS.md) · [GUIDELINES.md](../../GUIDELINES.md) · [Batch 2 Review](Gemini4-Nano-Batch2-Review.md) · [Batch 3 Assignment](Gemini4-Nano-Batch3.md) · [Code Audit](CODE_AUDIT_2026-12-19.md)

---

## 1. Revision summary and commit log

- **Starting baseline (`BASE`):** `a902c57158a7d724df52a0b7c1611c109d5543bd`
  - Verified `BASE == origin/main` after `git pull --ff-only origin main` on clean `main`.
  - Verified `8517700e8b477e70747b97c7abc8ab16a9d03ea6` (Batch 2 report) is an ancestor of `BASE`, with intervening diff containing only `docs/development/Gemini4-Nano-Batch2-Review.md` (66 lines) and `docs/development/Gemini4-Nano-Batch3.md` (180 lines).
- **Tested implementation (`TESTED`):** `26314031c10fc0cfbf834d74e865f908b8435e3c` (seven small reviewable commits above `BASE`; 44 files changed; `git diff --check BASE TESTED` exited `0`).
- **Protected paths untouched (`0` changed files):** `experiments/results/`, `experiments/notebooks/`, `.github/workflows/ci.yml`, `pyproject.toml`, `tex/`, and `scripts/maintenance/repair_package_layout.sh`.

### Implementation commits (`BASE..TESTED`)

| # | Commit SHA | Purpose | Changed paths |
|---|---|---|---|
| 1 | `ef577f8` | §2 Stronger prescribed coordinate-basis bijection check, strict positive-shape & index validation, elimination of bare sibling imports, nonzero CLI exit on failure, and updated guides/tests | `experiments/verify_injective_face_map.py`, `experiments/homotopy_constraint_verification.py`, `experiments/homotopy_constraint_verification_with_independence_test.py`, `docs/experiments/{verify_injective_face_map,homotopy_constraint_verification,homotopy_constraint_verification_with_independence_test}.md`, `tests/test_face_and_horn_experiments.py` |
| 2 | `6a20a2c` | §3 Independent dense C-order boundary & Moore–Penrose references (including `(5,5,5,5)`), eigenspace `eigh` spectral gate checks, controller mutation isolation, strict integer shape / binary gate / finite parameter validation, and object/empty-hidden rejection in `architecture_ops` | `src/simplicial_tensors/{adjoint_ops,introspection_ops,architecture_ops}.py`, `tests/{test_adjoint_ops,test_introspection_ops,test_architecture_ops}.py`, `docs/api/boundary_homeostasis.md` |
| 3 | `05b52f8` | §4 Harden `integer_matrix` against nested arrays/strings/bools/floats/masked values and harden all 8 `verify()` methods across `integer_linalg.py` and `integral_tensor_complex.py` (including partial provenance and ill-shaped relation generators) | `src/simplicial_tensors/{integer_linalg,integral_tensor_complex}.py`, `tests/{test_integer_linalg,test_integral_tensor_complex}.py`, `docs/api/integral_tensor_complex.md` |
| 4 | `a50421f` | §5 Consolidate all three graph boundary-rank experiments around shared `graph_ops` (`pack_binary_rows`, `binary_boundary`, `boundary_rank_mod2`, `rank_binary_rows`), exact SymPy characteristic polynomial cospectrality checks, parity-before-bool reduction, and independent XOR-span verification | `src/simplicial_tensors/graph_ops.py`, `experiments/{g115_g117_full_enumeration,atlas_cospectral_scan,cospectral_proof}.py`, `docs/experiments/{g115_g117_full_enumeration,atlas_cospectral_scan,cospectral_proof}.md`, `tests/test_graph_boundary_experiments.py` |
| 5 | `bd359ae` | §6a Harden axis/index bounds (no negative wraparound), dense positive-degree horn validation (`kan_condition`, `filler`), `check_horn` & `reconstruct_range_tensor_from_horn` (`k=0`), exact complex `decompose_degen`, and `random_axis_permutation` private RNG | `src/simplicial_tensors/{cyclic_tensor_ops,tensor_ops}.py`, `tests/test_axes_horns_and_degeneracy.py` |
| 6 | `9c04cb3` | §6b Multi-index `M_k` horn filler validity (`check_horn_filler`) vs exact-change diagnostic, in-place `simplify`/`subs` docs & copy isolation, 1D–3D `to_latex` / 4D+ error, empty-shape `init_type` validation, `ExactField`-aligned `homology`, public `ExactField.matmul` `ValueError`, `SparseTensor` `NotImplemented` dispatch, and $P_3$ ambient coordinate verification | `src/simplicial_tensors/{symbolic_tensor_ops,sagemath_compatible_tensor_ops,chain_complex,homology,rank_shifted}.py`, `docs/api/sagemath_compatible_tensor_ops.md`, `tests/test_symbolic_and_exact_contracts.py` |
| 7 | `2631403` | §7 Reconcile `README.md` lazy-export list, `docs/README.md` (including 5 omitted research notes), exchange-proof link in `finite_difference_analysis.md`, `quadratic-transfer` link & cancellation note in `errors.md`, Markdown `#anchor` checks, full relative script-path metadata checks, and bounded experiment import checks | `README.md`, `docs/README.md`, `docs/experiments/finite_difference_analysis.md`, `docs/experiments/arithmetic_tensor_geometry/errors.md`, `tests/{test_documentation_links,test_package_metadata,test_experiment_entrypoints}.py` |

---

## 2. Environment and tool versions

All commands ran in WSL2 with `PYTHONPATH` and `PYTHONHOME` unset:

- **Host OS / Kernel:** `Debian GNU/Linux 13 (trixie)`, `Linux 6.6.87.2-microsoft-standard-WSL2 #1 SMP PREEMPT_DYNAMIC x86_64`
- **Available Python interpreters:** `/usr/bin/python3` -> `Python 3.13.5 (main, Aug 10 2026, 12:06:59) [GCC 14.2.0]`. Interpreters `python3.10`, `python3.11`, and `python3.12` are unavailable locally (covered by GitHub Actions).
- **Project `.venv` (core dev, free of Dask and NetworkX):**
  - Verified with `python -I`: `sys.prefix == /home/flengyel/src/SimplicialTensors/.venv`, `simplicial_tensors.__file__` under `src/simplicial_tensors/`, `find_spec("dask") is None`, `find_spec("networkx") is None`, `pip check` exit `0`.
  - Versions (identical at `BASE` and `TESTED`): `pip 25.1.1`, `numpy 2.5.5`, `scipy 1.18.1`, `sympy 1.14.0`, `pytest 9.2.0`, `ruff 0.17.8`, `mypy 2.5.0`, `bandit 1.9.4`, `SimplicialTensors 0.1.0`.
- **Separate optional dev environment (`/tmp/simplicial-batch3-optdev/env`, kept out of Git):** `-e '.[dev]' 'dask[bag]' networkx` -> `dask 2026.11.0`, `networkx 3.7`, `pip check` exit `0`.
- **SageMath:** not installed in this WSL2 Python environment (`sage.all` absent; accounts for all 18 SageMath skips).

---

## 3. Baseline vs. final verification matrix

| Check / Command | `BASE` (`a902c57`) | `TESTED` (`2631403`) |
|---|---|---|
| `python -m pip check` (`.venv`) | **exit 0** | **exit 0** |
| `python -m pytest -o addopts='' -q -ra` (`.venv`, no Dask/NetworkX) | **exit 0** · `880 passed, 19 skipped, 159 subtests passed` (`366.03s`, matches Batch 2 baseline) | **exit 0** · `940 passed, 25 skipped, 171 subtests passed` (`642.93s`; +60 new passing tests, +12 subtests) |
| Clean detached worktree at `TESTED` (`-e '.[dev]'`, no Dask/NetworkX) + `python -m pytest -o addopts='' -q -ra` | *(clean detached worktree kept at `a902c57` for comparisons)* | **exit 0** · `940 passed, 25 skipped, 171 subtests passed` (`406.01s`; `WT_PREFIX=/tmp/simplicial-batch3-wt-env`, `WT_PKG_FILE=/tmp/simplicial-batch3-wt/src/simplicial_tensors/__init__.py`, clean `git status` before & after, `pip check` exit `0`) |
| Separate optional dev env (`dask 2026.11.0`, `networkx 3.7`): `pytest -o addopts='' -q -ra tests/test_horn_experiment_validation.py tests/test_face_and_horn_experiments.py tests/test_graph_boundary_experiments.py tests/test_experiment_entrypoints.py -k "not test_weight_256"` | *(baseline Dask/NetworkX witnesses captured directly)* | **exit 0** · `60 passed, 0 skipped` (`419.51s`; all 2 Dask skips and all 5 NetworkX skips executed and passed) |
| `ruff check src tests --select E9,F821,F822,F823` | **exit 0** (`All checks passed!`) | **exit 0** (`All checks passed!`) |
| CI 8-file `mypy --ignore-missing-imports --follow-imports=skip ...` | **exit 0** (`Success: no issues found in 8 source files`) | **exit 0** (`Success: no issues found in 8 source files`) |
| `bandit -q -r src/simplicial_tensors -lll` | **exit 0** (`0` findings) | **exit 0** (`0` findings) |
| Full `mypy --ignore-missing-imports src/simplicial_tensors` | **exit 1** · `10 errors in 5 files` (30 files) | **exit 1** · `10 errors in 5 files` (30 files; **0 new diagnostics introduced**) |

### Skip reconciliation (25 skips in no-Dask / no-NetworkX `.venv` and detached worktree)

- **18 SageMath skips (`could not import 'sage.all'`):** identical to Batch 2 (`test_sage_*` [5], `test_chain_maps.py` [3], `test_dendroidal_reference.py` [3], `test_homology.py` [1], `test_kernel_sequences.py` [6]).
- **2 Dask skips (`could not import 'dask'`):** `test_horn_experiment_validation.py:117` (1), `test_face_and_horn_experiments.py:166` (1) — **both executed and passed in `optdev` (`dask 2026.11.0`)**.
- **5 NetworkX skips (`could not import 'networkx'`):** `test_graph_boundary_experiments.py:114,154` (2), `test_experiment_entrypoints.py:54` (3) — **all 5 executed and passed in `optdev` (`networkx 3.7`)**.

---

## 4. Executable witnesses, dispositions, and changed numerical outputs

| Issue / Area | Function / Script | Executable Witness (run from repo root) | Expected | Observed on `BASE` (`a902c57`) | Observed on `TESTED` (`2631403`) | Disposition & Tests |
|---|---|---|---|---|---|---|
| §2 Dependent pair & zero axis | `experiments.verify_injective_face_map.verify_face_map_injectivity` | `verify_face_map_injectivity((2,3), 0, face_fn=dep)` with `dep(u,0)=[u[1,1]+2*u[1,2], 0]`; `verify_face_map_injectivity((0,3), 0)` | `False` for dependent pair; `ValueError` for zero axis | Returned `True` for both | Returns `False` for dependent pair; raises `ValueError` for `(0,3)` | Fixed (`verify_face_map_coordinate_bijection`); `tests/test_face_and_horn_experiments.py` |
| §2 Out-of-bounds horn & sibling import | `experiments.homotopy_constraint_verification*.verify_constraints` | `python -m experiments.homotopy_constraint_verification`; `verify_constraints((2,3), 2)` | Module import succeeds without Dask; `verify_constraints((2,3), 2)` raises `ValueError` | `-m` crashed (`ModuleNotFoundError: horn_map_reduce`); returned `None` / `True` on `(2,3), 2` | `-m` imports cleanly without Dask; raises `ValueError("horn_j=2 is out of bounds...")` in both scripts; CLI exits `1` on forced failure | Fixed; `tests/test_face_and_horn_experiments.py` |
| §3 Truncated shapes, nonfinite params, string gates, empty hidden mean | `adjoint_ops`, `introspection_ops`, `architecture_ops` | `_validate_original_shape((True, 2.7))`; `boundary_sobolev_filter(w, mu=inf/nan)`; `boundary_homeostasis_feedback(w, alpha=nan)`; `boundary_projector_feedback(w, ("1",))`; `path_diamond_energy(zeros((0,2)), zeros((3,0)))` | All raise `ValueError` (or `TypeError` for object arrays) without empty-mean warnings | Returned `(1,2)`, nonfinite outputs, `nan`, shape `(2,2)`, and `0.0` with `Mean of empty slice` / `invalid value encountered in divide` warnings | All raise explicit `ValueError`/`TypeError` before arithmetic; zero warnings | Fixed; `tests/test_{adjoint,introspection,architecture}_ops.py` |
| §4 Nested array & verifier crashes/partial provenance | `integer_linalg.integer_matrix`, `SaturationResult.verify`, `IntegralComplex.verify` | `integer_matrix([np.array(["2"])])`; `replace(saturation([[2]]), coordinates=[[2]]).verify()`; `replace(C, generation_witnesses=1).verify()`; `replace(C, input_tensor=None).verify()` | Reject nested string array (`TypeError`); all tampered `verify()` return `False` | Accepted `Matrix([[2]])`; raised `AttributeError`; raised `TypeError`; returned `True` for `input_tensor=None` | Raises `TypeError`; all tampered verifiers return `False` while genuine custom complexes return `True` | Fixed; `tests/test_{integer_linalg,integral_tensor_complex}.py` |
| §5 Duplicated `face`/`bdry` & lossy binary masks | `graph_ops.rank_binary_rows`, `experiments/{g115_g117_full_enumeration,atlas_cospectral_scan,cospectral_proof}.py` | `rank_binary_rows([1.9, "2", True])`; symmetric $3\times 3$ with `c=2` | Reject non-int masks (`TypeError`); `c=2` reduces mod 2 to rank `0` | Returned `2` on `[1.9, "2", True]`; scripts duplicated `face`/`bdry`/GF(2) rank locally | Raises `TypeError`; shared `pack_binary_rows`/`binary_boundary`/`boundary_rank_mod2` give exact ranks `2,0,2,2` for `c=1,2,3,-3` | Fixed; `tests/test_graph_boundary_experiments.py` |
| §6a Wraparound, `kan_condition`, `k=0`, complex `decompose_degen` | `tensor_ops`, `cyclic_tensor_ops` | `hface(m, -1)`, `face_axis(m, 0, -1)`, `kan_condition(zeros((2,2,2)), 99)`, `decompose_degen(np.array([1+1j, 1+1j]))`, `reconstruct_range_tensor_from_horn((5,5,6), proceed_anyway=True)` | `IndexError` on negative indices; `ValueError` on `kan_condition`; exact complex decomposition; `k=0..4` all checked | Wrapped silently (`(2,3)`); returned `True`; returned `None`; skipped `k=0` | Raises `IndexError`/`ValueError`; decomposes `(1+1j, 1+1j)` exactly; spy confirms `k=[0,1,2,3,4]` | Fixed; `tests/test_axes_horns_and_degeneracy.py` |
| §6b Symbolic horn support, `to_latex`, empty `init_type`, `ExactField`, `homology`, `rank_shifted` | `symbolic_tensor_ops`, `sagemath_compatible_tensor_ops`, `chain_complex`, `homology`, `rank_shifted` | `SymbolicTensor((2,)).to_latex()`, `SymbolicTensor((0,2), init_type="bogus")`, `ExactField(None).matmul(...)` mismatch, `relative_horn_homology(..., modulus=sp.Integer(2))`, `SparseTensor.__mul__(custom)` | 1D LaTeX / 4D+ `ValueError`; `ValueError` on empty bad `init_type`; `ValueError` on matmul; accepts `sp.Integer`; returns `NotImplemented` | Returned `''`; accepted `(0,2)`; leaked `DMShapeError`; raised `ValueError`; raised `TypeError` | All match expected public contracts; `check_horn_filler` distinguishes containment from exact support | Fixed; `tests/test_symbolic_and_exact_contracts.py` |

No numerical outputs of valid mathematical computations changed; previously silent invalid inputs (e.g. `path_diamond_energy((0,2),(3,0))` returning `0.0` with warnings, `boundary_sobolev_filter(..., mu=inf)` returning `nan`) now raise explicit errors, and `decompose_degen` now decomposes finite complex degenerate tensors instead of returning `None`.

---

## 5. Independent mathematical references, tolerances, and benchmarks

### 5.1 Independent dense boundary & Moore–Penrose references (`tests/test_introspection_ops.py`, `tests/test_adjoint_ops.py`)

- **Independent construction:** Direct C-order coface-insertion matrix $B$ built from $u_r = v_r + \mathbf{1}_{\{v_r \ge i\}}$ with signs $(-1)^i$, using zero package face, boundary, adjoint, spectral, or projection code.
- **Rank & cutoff convention:** `rcond = 64 * max(B.shape) * np.finfo(float).eps` on nonempty matrices (explicit zero map for empty $0\times 3$ degree-zero matrix). All four Moore–Penrose identities verified within `128 * max(B.shape) * eps * max(1, ||B||_F)`. Random real and complex trials use deterministic seed `20261219` with tolerance `2e-11 * scale` (and `5e-11 * scale` for `eigh` whole-eigenspace gate comparisons).
- **Verified fixtures:** `(1,3)` ($0\times 3$, rank 0, `{0:3}`), `(2,3)` ($2\times 6$, rank 2, `{0:4, 2:2}`), `(3,4)` ($6\times 12$, rank 4, `{0:8, 2:2, 3:2}`), `(4,5)` ($12\times 20$, rank 8, `{0:12, 2:4, 3:4}`), `(4,4,4)` ($27\times 64$, rank 20, `{0:44, 2:2, 3:12, 4:6}`), `(3,3,3,3)` ($16\times 81$, rank 15, `{0:66, 2:1, 3:14}`).
- **Supplementary `(5,5,5,5)` check:** $B$ has shape $256\times 625$, verified rank **`190`**, all four Moore–Penrose residuals `< 1e-11` with the scaled cutoff, matching `exact_cycle_projection` and `boundary_pseudoinverse` to `< 1e-10` on seed `20261219`.

### 5.2 Independent binary graph reference, exact characteristic polynomials, and matched benchmark

- **Independent reference:** Direct coface insertion mod 2 + exact XOR-span rank $\log_2 |\operatorname{span}_{\mathbb F_2}(\text{rows})|$ (starting from `{0}`), compared across all **2,880** labelings ($4 \times 6!$) of Graph Atlas entries G63, G64, G115, and G117 (`networkx 3.7`, ordering convention $A^p_{ij} = A_{p(i), p(j)}$):
  - **G63:** `{0: 64, 2: 336, 4: 320}` (total 720), exact charpoly $x^4(x-2)(x+2)$
  - **G64:** `{2: 432, 4: 288}` (total 720), exact charpoly $x^4(x-2)(x+2)$
  - **G115:** `{0: 12, 2: 244, 4: 464}` (total 720), exact charpoly $(x-1)(x+1)^2(x^3-x^2-5x+1)$
  - **G117:** `{2: 224, 4: 496}` (total 720), exact charpoly $(x-1)(x+1)^2(x^3-x^2-5x+1)$
- **Matched benchmark** (WSL2, Python 3.13.5, NumPy 2.5.5, NetworkX 3.7; same 2,880 matrices, `repeats=3`, identical rank checksum `8744` on every run):
  - `g115_g117_full_enumeration` (`boundary_mod2` + `rank_gf2`): `BASE` min `1.2893s` (avg `1.7891s`) -> `NEW` min `1.7129s` (avg `2.5402s`)
  - `atlas_cospectral_scan.boundary_rank_mod2`: `BASE` min `0.8945s` (avg `1.0314s`) -> `NEW` min `3.0210s` (avg `3.2873s`)
  - `cospectral_proof.boundary_rank_mod2`: `BASE` min `1.3017s` (avg `1.6330s`) -> `NEW` min `1.3711s` (avg `1.7993s`)
  - Note: the consolidated implementation trades small per-call generic `bdry`/validation overhead (~1.3–3.0s for 2,880 matrices) for a single verified library implementation; any future speedups belong to Batch 4 performance work.
- **Labeled Petersen sample** (`experiments/cospectral_proof.py --petersen-samples 500 --seed 20261219`, ordering $A^p_{ij}=A_{p(i),p(j)}$): `{4: 7, 6: 140, 8: 353}` in `0.839s` (explicitly labeled as a 500-permutation sample, not an exhaustive $10!$ proof).

### 5.3 Arithmetic Tensor Geometry & Occupancy checks

- `python -m experiments.arithmetic_tensor_geometry.run_atg --json` (from checkout root): exited `0`, returned **33** JSON records including `boundary_orbit`; `quadratic_transfer` returned exact `trace_coefficient=6728`, `V_coefficient=6727`, `combined_error_coefficient=0`, `relative_error_at_each_embedding=0.0001486767799739496`.
- Chapter selections `--chapter 8 --chapter 9 --chapter 10` and `--chapter 11`: both exited `0`.
- `python -m experiments.integral_tensor_homology.occupancy.occupancy_compression --m 6 --n 4 --output /tmp/simplicial-occ-test.json`: exited `0` and produced a non-empty JSON report; `occupancy_6_4` and `occupancy_compression` import cleanly via `python -m`.

---

## 6. Single-wheel verification (`core` and `optional` with `dask[bag]`)

| Revision | Wheel filename | Size (bytes) | SHA-256 |
|---|---|---:|---|
| `BASE` (`a902c57`) | `simplicialtensors-0.1.0-py3-none-any.whl` | `108,418` | `744590a6f891d9561eaf8c8a70afe7872103a39a3802f8f0d53be848c4499430` |
| `TESTED` (`2631403`) | `simplicialtensors-0.1.0-py3-none-any.whl` | `114,605` | `9d58ff9680fc9dde969ba9a2bd20ef165c02e36eee07acfa42a14abc43324b17` |

At both `BASE` and `TESTED`, the single wheel was installed twice into fresh temporary venvs (`core` without Dask; `optional` with `'dask[bag]'`, `dask 2026.11.0`) and tested outside the checkout with `python -I`:

- `pip check`: exit `0` on `core` and `optional` (both revisions).
- `dask` absence in `core`: exit `0` (both revisions).
- `tests/wheel_smoke.py`: exit `0` on `core` and `optional` (both revisions).
- **All 12/12 isolated `-I` notebook adapter import probes** (`cocalc_compatible_tensor_ops`, `homology_basis_dask`, `homology_basis_with_degeneracy_check_dask`, `finite_difference_analysis`, `finite_difference_analysis_horn_invariance`, `horn_map_reduce` in both `core` and `optional`): **all 12 exited `0`** with every `__file__` verified inside `/tmp/simplicial-batch3-final/{core,optional}/lib/python3.13/site-packages/simplicial_tensors/` and outside `/home/flengyel/src/SimplicialTensors`.
- **Core exercises (`TESTED`):** both `finite_difference_analysis` and `finite_difference_analysis_horn_invariance` exited `0` (canonical tables verified: `(4,4,5,7,9)` step 7 count `870`, `(5,4,3,3)` `D3=4` for `horn_j=0` and `horn_j=1`); `compute_missing_indices_dask((2,2), 1)` raised the actionable `ModuleNotFoundError` pointing to `'dask[bag]'` and `count_missing_indices`.
- **Optional exercises (`TESTED`, `dask 2026.11.0`):** synchronous-scheduler nontrivial sets `(2,2), 1` and `(4,4,4), 0` verified exact; `python -I -m simplicial_tensors.notebooks.horn_map_reduce` exited `0`.

---

## 7. Remaining audit dispositions & Batch 4 deferrals

Every remaining item in [CODE_AUDIT_2026-12-19.md](CODE_AUDIT_2026-12-19.md) has an explicit disposition:

| Audit Item | Disposition | Evidence / Notes |
|---|---|---|
| H3 (`integer_linalg.py` blowup / incremental inverses / HNF kernel) | **Deferred to Batch 4** (per Batch 3 §4) | Left current kernel implementation in place; matched benchmarks with separate working/witness bit lengths deferred to Batch 4. |
| H10 & M6 CI/packaging (`ci.yml`, `pyproject.toml`, `scipy`, `__init__.py` `TYPE_CHECKING`, `wheel_smoke.py` top-level coverage) | **Deferred to Batch 4** (per Batch 3 §7) | `.github/workflows/ci.yml` and `pyproject.toml` untouched; 10 pre-existing mypy diagnostics tracked below. |
| `kernel_sequences.py` duplicate `_normalized_images` call | **Deferred to Batch 4** (per Batch 3 §6) | Verified exact behavior preserved on $P_3$; performance deduplication deferred to Batch 4. |
| `experiments/petersen_brd_right_cosets.py` import-time `PermutationGroup` | **Retained / documented** | Defines module constant `AUT_P` (order 120, fast construction on 10 vertices) used by `tests/test_sage_petersen_cosets.py`; does not run heavy sweeps on import. |
| `experiments/curtis_drinfeld_at_five.py` top-level `assert` (line 26) | **Retained / documented** | Pure arithmetic sanity check `pow(5, 128, 512) == 1 and pow(5, 64, 512) != 1` documenting constant `FIELD_DEGREE = 128`; no I/O or heavy sweep. |
| Script usage docstrings (`g115_g117_full_enumeration.py`, `atlas_cospectral_scan.py`) | **Fixed** | Updated to `python experiments/...py` from checkout root. |
| Module `main` guards (`tensor_ops.py`, `symbolic_tensor_ops.py`) & repeated `seed=123` / global `random` | **Fixed** | Added `if __name__ == "__main__": main()` guards, incremented loop seeds `123 + trial`, and switched `random_axis_permutation` to the module's private `rng`. |
| Unused imports (`Any` in `tensor_ops.py`, `cyclic_tensor_ops.py`, `symbolic_tensor_ops.py`) | **Fixed** | Removed unused `Any` (and unused `random` in `tensor_ops.py`). |
| `scripts/maintenance/repair_package_layout.sh` | **Checked read-only; retained untouched** | Inspected lines 1–60: completed one-time migration helper whose listed scripts are already in `experiments/`; neither executed nor deleted per §7. |
| Package-relative imports in `run_atg.py` and `occupancy_*.py` | **Retained as `python -m` modules** | Verified advertised `python -m` commands work from checkout root; left relative imports intact per §7. |
| `docs/experiments_catalog.md` line 71 (`baer_fiber_species.md`) | **Retained** | Verified no `experiments/baer_fiber_species.py` exists (`baer_fiber_species.md` is a legitimate overview page); all 132 tracked scripts now verified by full relative path in `test_package_metadata.py`. |

### Remaining 10 pre-existing full-package `mypy` diagnostics (deferred to Batch 4, 0 new diagnostics)

- `src/simplicial_tensors/rank_shifted.py`: lines `329` (`assignment`), `337` (`assignment`), `355` (`arg-type`) — 3 errors.
- `src/simplicial_tensors/sphere_cuts.py`: line `75` (`misc`) — 1 error.
- `src/simplicial_tensors/tensor_ops.py`: lines `206`, `209` (`type-var`) — 2 errors.
- `src/simplicial_tensors/homology.py`: lines `30`, `42` (`var-annotated`) — 2 errors.
- `src/simplicial_tensors/symbolic_tensor_ops.py`: line `97` (`call-overload` ×2) — 2 errors.

---

## 8. Limits and open questions before Batch 4

- **Environment limits:** Python `3.10`–`3.12` are not installed on this WSL2 host (checked by GitHub Actions on push); SageMath is unavailable in this WSL2 Python environment (18 SageMath skips locally).
- **Open questions for coordinator review before Batch 4:**
  1. For Batch 4's `integer_linalg.py` H3 benchmarks (incremental unimodular inverses, minimum-magnitude pivot selection, HNF-based `integral_kernel`), should the benchmark matrix suite live as a dedicated script under `experiments/` (with fixed seeds and separate working-matrix vs. witness bit-length reporting) or inside `docs/development/`?
  2. When expanding CI `mypy` to all of `src/simplicial_tensors/` in Batch 4, should `tests/wheel_smoke.py` also be extended to import the remaining 10 top-level modules (`tensor_ops`, `symbolic_tensor_ops`, `sagemath_compatible_tensor_ops`, `cyclic_tensor_ops`, `architecture_ops`, `homology`, `tensor_geometry`, `sphere_cuts`, `lie_boundary_probes`, `_symbolic_validation`) in the same PR?
