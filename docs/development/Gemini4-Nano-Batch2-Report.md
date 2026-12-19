# Gemini 4 Nano · Batch 2 Verification Report

19 December 2026 · WSL2 · `flengyel/SimplicialTensors` · `main`

References: [AGENTS.md](../../AGENTS.md) · [Batch 1 Review](Gemini4-Nano-Batch1-Review.md) · [Batch 2 Assignment](Gemini4-Nano-Batch2.md) · [Code Audit](CODE_AUDIT_2026-12-19.md)

---

## 1. Revision summary and commit log

- **Starting baseline (`BASE`):** `8a9b048b2dd871fc2e5f6efe6f9f9a9b31a584ae`
  - Verified `BASE == origin/main` after `git pull --ff-only origin main` on clean `main`.
  - Verified `9c1bed8bcf0538dcd36c489b79d9215340cacd40` (Batch 1 report) is an ancestor of `BASE`, with intervening diff containing only `docs/development/Gemini4-Nano-Batch1-Review.md` (76 lines) and `docs/development/Gemini4-Nano-Batch2.md` (195 lines).
- **Tested implementation (`TESTED`):** `b858718c5c95b8cdba9c6ab1af3641d9bf1c45ad` (five commits above `BASE`; clean working tree; `git diff --check BASE TESTED` exited `0`).
- **Protected paths untouched between `BASE` and `TESTED`:** `0` changed files across `experiments/results/finite_difference_analysis/logs/`, `experiments/notebooks/`, `.github/workflows/ci.yml`, `pyproject.toml`, `src/simplicial_tensors/integer_linalg.py`, and `src/simplicial_tensors/integral_tensor_complex.py`.

### Implementation commits (`BASE..TESTED`)

| # | Commit SHA | Purpose | Changed paths |
|---|---|---|---|
| 1 | `5713a281b6158442abdcd7d70a15d3a18f555524` | §2 Review follow-up: reject unordered containers and masked rows, replace dense `set(range(degree))` coverage allocation, remove all 4 Batch 1 mypy diagnostics without `type: ignore`, and define $d_q, R_q, h_q, a_q, f_q$ in API docs | `src/simplicial_tensors/sphere_cuts.py`, `src/simplicial_tensors/lie_boundary_probes.py`, `tests/test_sphere_cuts.py`, `tests/test_lie_boundary_probes.py`, `docs/api/rank_shifted.md`, `docs/api/integral_tensor_complex.md` |
| 2 | `001926163d253e7433dd8ff5751c1dd3ca7a6919` | §3 Consolidate horn coordinate logic into `simplicial_tensors.notebooks.horn_map_reduce`, add exact Python-integer inclusion–exclusion `count_missing_indices`, strictly validate inputs before shortcuts/Dask, lazily import `dask.bag` with first-axis partitioning, make `experiments/horn_map_reduce.py` a thin wrapper | `src/simplicial_tensors/notebooks/horn_map_reduce.py`, `experiments/horn_map_reduce.py`, `tests/test_horn_experiment_validation.py` |
| 3 | `136c5a4f483f601651797b71ed6b79adcc557dfe` | §4 Share exact counts, canonical `(N(candidate, horn_j), candidate)` greedy path, arbitrary-precision Python `int` finite differences, and isolated unique-file logging across both finite-difference modules without Dask | `src/simplicial_tensors/notebooks/finite_difference_analysis.py`, `src/simplicial_tensors/notebooks/finite_difference_analysis_horn_invariance.py`, `tests/test_finite_difference_analysis.py` |
| 4 | `715d3c1aef0c194dc8bdc1a97132765be3f831f9` | §5 Remove lossy `map(int, shape)` from CoCalc `SymbolicTensor`, harden `standard_basis_tensor` in homology adapters, make `experiments/verify_injective_face_map.py` import-safe and fix vacuous/zero-map failure handling, extend `tests/wheel_smoke.py` to import all 6 notebook adapters and execute both finite-difference modules | `src/simplicial_tensors/notebooks/cocalc_compatible_tensor_ops.py`, `src/simplicial_tensors/notebooks/homology_basis_with_degeneracy_check_dask.py`, `experiments/verify_injective_face_map.py`, `tests/wheel_smoke.py`, `tests/test_notebook_adapters_and_face_injectivity.py` |
| 5 | `b858718c5c95b8cdba9c6ab1af3641d9bf1c45ad` | §6 Update root README, WSL2 workflow guide, API docs, and experiment guides with accurate dependency boundaries, tie-breaking examples, logging, and commands | `README.md`, `docs/api/homology.md`, `docs/api/sagemath_compatible_tensor_ops.md`, `docs/development/wsl2_development.md`, `docs/experiments/finite_difference_analysis.md`, `docs/experiments/horn_map_reduce.md`, `docs/experiments/verify_injective_face_map.md` |

---

## 2. Environment and tool versions

Executed in WSL2 with `PYTHONPATH` and `PYTHONHOME` unset:

- **Host OS / Kernel:** `Debian GNU/Linux 13 (trixie)`, `Linux 6.6.87.2-microsoft-standard-WSL2 #1 SMP PREEMPT_DYNAMIC x86_64`
- **Available Python interpreters:** `/usr/bin/python3` -> `Python 3.13.5 (main, Aug 10 2026, 12:06:59) [GCC 14.2.0]`. Interpreters `python3.10`, `python3.11`, and `python3.12` are not installed on this host.
- **Editable project `.venv` (no Dask):**
  - Verified with `python -I`: `sys.prefix == /home/flengyel/src/SimplicialTensors/.venv`, `simplicial_tensors.__file__` resolves under `src/simplicial_tensors/`, `importlib.util.find_spec("dask") is None`, `pip check` exit `0` (`No broken requirements found.`).
  - Exact versions (identical for `BASE` and `TESTED`): `pip 25.1.1`, `numpy 2.5.5`, `scipy 1.18.1`, `sympy 1.14.0`, `pytest 9.2.0`, `ruff 0.17.8`, `mypy 2.5.0`, `bandit 1.9.4`, `SimplicialTensors 0.1.0`.
- **Optional Dask environments (temporary under `/tmp`, kept outside `.venv` and Git):** `dask 2026.11.0` (installed via `dask[bag]`).
- **SageMath:** not installed in this WSL2 Python environment (`sage.all` unavailable; accounts for all 18 SageMath skips).

---

## 3. Baseline vs. final verification matrix

All commands below were executed on both `BASE` (`8a9b048`) and `TESTED` (`b858718`) using the same tool versions:

| Check / Command | `BASE` (`8a9b048`) | `TESTED` (`b858718`) |
|---|---|---|
| `python -m pytest -o addopts='' -q -ra` (`.venv`, no Dask) | **exit 0** · `848 passed, 19 skipped, 159 subtests passed` (`193.72s`; in clean detached worktree at `8a9b048`) | **exit 0** · `880 passed, 19 skipped, 159 subtests passed` (`218.18s`; +32 new tests) |
| Clean detached worktree fresh `-e '.[dev]'` + `python -m pytest -o addopts='' -q -ra` | *(covered above)* | **exit 0** · `880 passed, 19 skipped, 159 subtests passed` (`155.39s`; `WT_PREFIX=/tmp/simplicial-batch2-wt-env`, `WT_PKG_FILE=/tmp/simplicial-batch2-wt/src/simplicial_tensors/__init__.py`, `pip check` exit 0, `dask` absent) |
| Focused Batch 2 tests + doc links + package metadata (`.venv`, no Dask) | *(new regression tests failed before fixes — see §4)* | **exit 0** · `93 passed, 1 skipped` (`12.79s`; only skip is `test_horn_coordinate_examples` without Dask) |
| Separate Dask-enabled dev venv (`-e '.[dev]' 'dask[bag]'`, `dask 2026.11.0`): `pytest -o addopts='' -q -ra tests/test_horn_experiment_validation.py tests/test_finite_difference_analysis.py` | *(not run at baseline)* | **exit 0** · `34 passed, 0 skipped` (`5.03s`; `test_horn_coordinate_examples` executed and passed) |
| `ruff check src tests --select E9,F821,F822,F823` | **exit 0** (`All checks passed!`) | **exit 0** (`All checks passed!`) |
| CI 8-file `mypy --ignore-missing-imports --follow-imports=skip ...` | **exit 0** (`Success: no issues found in 8 source files`) | **exit 0** (`Success: no issues found in 8 source files`) |
| `bandit -q -r src/simplicial_tensors -lll` | **exit 0** (`0` findings) | **exit 0** (`0` findings) |
| Full `mypy --ignore-missing-imports src/simplicial_tensors` | **exit 1** · `19 errors in 8 files` (30 files checked) | **exit 1** · `10 errors in 5 files` (30 files checked; all 4 Batch 1 diagnostics and 5 pre-existing finite-difference diagnostics removed; 0 new errors) |

### Skip breakdown (in no-Dask environments)

All 19 skips in both `.venv` and the clean detached worktree are expected optional-dependency skips:
- **18 SageMath skips (`could not import 'sage.all'`):** `test_sage_graph_reference.py` (1), `test_sage_homology_reference.py` (1), `test_sage_kernel_reference.py` (1), `test_sage_petersen_cosets.py` (1), `test_sagemath_compatible_tensor_ops.py` (1), `test_chain_maps.py` (3), `test_dendroidal_reference.py` (3), `test_homology.py` (1), `test_kernel_sequences.py` (6).
- **1 Dask skip (`could not import 'dask'`):** `tests/test_horn_experiment_validation.py:117` (`test_horn_coordinate_examples`), which was separately executed and passed in the Dask-enabled dev environment (`34 passed, 0 skipped`).

---

## 4. Reproduced baseline witnesses vs. post-fix results

Every defect targeted by Batch 2 was reproduced directly on `BASE` (`8a9b048`) before editing and re-checked on `TESTED` (`b858718`):

| Witness | Expected after Batch 2 | Observed on `BASE` (`8a9b048`) | Observed on `TESTED` (`b858718`) |
|---|---|---|---|
| `cut_face({1: "bad"}, 2, 1)` | `TypeError` | Returned `(1,)` | `TypeError: cuts must be an ordered positional sequence or iterator` |
| `LieBoundaryProbes.evaluate({0: 1}, modulus=3)` | `TypeError` | Returned `(1,)` | `TypeError: assignments must be an ordered positional sequence or iterator` |
| `LieBoundaryProbes.evaluate({0}, modulus=3)` | `TypeError` | Returned `(1,)` | `TypeError: assignments must be an ordered positional sequence or iterator` |
| `LieBoundaryProbes.evaluate(np.ma.array([1, 2], mask=[True, False]), modulus=3)` | `ValueError` | Returned `(1,)` | `ValueError: assignment rows must not contain masked or missing values` |
| `normalized_word_boundary(((),), 100000)` peak traced memory | `{}`, no dense $O(\text{degree})$ set allocation | `{}` with **`8,800,592` bytes** peak traced memory | `{}` with **`1,160` bytes** peak traced memory (~7,587× reduction) |
| `cocalc_compatible_tensor_ops.SymbolicTensor` on `(True, 2)`, `(2.4, 3)`, `("2", 3)` | `TypeError` via shared validator | Silently coerced to `(1, 2)`, `(2, 3)`, `(2, 3)` | `TypeError: Shape entries must be integers.` for all three |
| `homology_basis_with_degeneracy_check_dask.standard_basis_tensor([0, 1], (2, 2))` | Matches tuple `(0, 1)`: `[[0, 1], [0, 0]]` | Broadcasted to `[[1, 1], [1, 1]]` | `[[0, 1], [0, 0]]` (matches `(0, 1)` exactly) |
| `python -B -c "import experiments.verify_injective_face_map"` from `/tmp` | Exit `0`, no I/O, no stderr, root logger unchanged | Exit `1` (`FileNotFoundError: '.../logs/injectivity_verification.log'`) | Exit `0`, `stderr == ''`, no files created |
| Core wheel imports of `finite_difference_analysis`, `finite_difference_analysis_horn_invariance`, `horn_map_reduce` (no Dask) | All exit `0` | All 3 failed with exit `1` (`ModuleNotFoundError: No module named 'dask'`) | All 3 exited `0` (all 12/12 core + optional probes passed) |

---

## 5. Independent oracles and mathematical checks

All mathematical invariants verified in the new tests use independent reference calculations (without reusing the production routines):

1. **Horn missing-index count oracle (`tests/test_horn_experiment_validation.py` & `tests/test_finite_difference_analysis.py`):**
   - Independently enumerated every tuple in $\prod_i \{0,\ldots,a_i-1\}$ and counted tuples containing all labels in $\{0,\ldots,n\}\setminus\{h\}$ across **1,274** `(shape, horn_j)` cases (covering 1–5 axes, degree 0, $k<n$, non-square shapes, and all valid $0\le h\le n$). Every case matched `count_missing_indices(shape, horn_j)` exactly.
   - Exact big-integer test: `count_missing_indices((2, 2**100 + 3), 1) == 2**100 + 4` (Python `int`, no float/int64 truncation).
   - Coordinate-set oracle under `dask 2026.11.0` (`scheduler="synchronous"`): matched brute-force coordinate sets for `(2, 2)` (`h=0, 1`), `(4, 4, 4)` (`h=0`), `(2, 4)` vs `(4, 2)` (confirming original axis order is preserved), and confirmed `len(set) == count_missing_indices`.

2. **Canonical greedy path & step-wise minimality oracle (`tests/test_finite_difference_analysis.py`):**
   - Independently enumerated all **36,530** feasible intermediate shapes across **3,562** `(target, step)` pairs and verified that the canonical path `generate_greedy_path(target, horn_j)` achieves the global minimum count at every fixed total step among all feasible shapes between $(m,\ldots,m)$ and $\operatorname{sorted}(t)$.
   - Verified the tie witness `(5, 4, 3, 3)`: canonical path `[(3,3,3,3), (3,3,3,4), (3,3,3,5), (3,3,4,5)]` gives counts `[50, 62, 74, 90]` and third difference **`[4]`**; alternative greedy path `[(3,3,3,3), (3,3,4,3), (3,3,4,4), (3,3,4,5)]` gives counts `[50, 62, 76, 90]` and third difference **`[-2]`**.
   - Verified `horn_j` validation even when no moves occur, spy-confirmed `horn_j=1` forwarding across both modules, verified exact arbitrary-precision `compute_finite_differences` on values exceeding `int64` (`2**63`, `2**100`, `np.uint64`), and verified rapid repeated `setup_logger` calls across changing directories produce unique files with isolated loggers (`propagate=False`).

3. **Surviving-coordinate face injectivity oracle (`tests/test_notebook_adapters_and_face_injectivity.py`):**
   - On shape `(3, 4, 5)` deleting label `1`, independently checked all 60 coordinate units: exactly **36** are killed ($d_1(E_m)=0$) and the **24** survivors map bijectively onto the 24 coordinate units of shape `(2, 3, 4)`.
   - Verified `verify_face_map_injectivity` returns `True` vacuously on genuinely empty surviving domains (e.g. `(1, 3)`, `face_index=0`), and returns `False` on nonempty surviving domains when a survivor is killed, images collide, or an all-zero substitute map is supplied.

---

## 6. Independent archived-logs audit (read-only)

All 12 historical log files under `experiments/results/finite_difference_analysis/logs/` were audited read-only and left completely untouched.

### Reproducible read-only audit script

```python
import ast
from pathlib import Path
import re
from simplicial_tensors.notebooks.finite_difference_analysis import (
    compute_finite_differences,
    generate_greedy_path,
)
from simplicial_tensors.notebooks.horn_map_reduce import count_missing_indices

log_dir = Path("experiments/results/finite_difference_analysis/logs")
row_re = re.compile(r"^\s*(\([^)]+\))\s*\|\s*(\d+)\s*\|[^|]*(?:\|(.*))?$")

totals = dict(tables=0, counts=0, diffs=0, exact=0, shape_only=0, count_diff=0, non_unit=0, unit_min=0, unit_steps=0)
for path in sorted(log_dir.glob("*.txt")):
    tables, cur = [], []
    for line in path.read_text(encoding="utf-8").splitlines():
        m = row_re.match(line)
        if m:
            cur.append((ast.literal_eval(m.group(1)), int(m.group(2)),
                        [int(tok) for tok in (m.group(3) or "").replace("|", " ").split()]))
        elif cur:
            tables.append(cur); cur = []
    if cur:
        tables.append(cur)
    for idx, rows in enumerate(tables, 1):
        totals["tables"] += 1
        shapes, counts = [r[0] for r in rows], [r[1] for r in rows]
        totals["counts"] += len(counts)
        assert all(count_missing_indices(s) == c for s, c in zip(shapes, counts))
        exp = compute_finite_differences(counts)
        for i, (_, _, rd) in enumerate(rows):
            assert rd == [exp[o][i] for o in range(len(exp)) if i < len(exp[o])]
            totals["diffs"] += len(rd)
        target = shapes[-1]
        canon = generate_greedy_path(target)
        canon_counts = [count_missing_indices(s) for s in canon]
        is_unit = all(sum(b - a for a, b in zip(s1, s2)) == 1 and all(b >= a for a, b in zip(s1, s2))
                      for s1, s2 in zip(shapes, shapes[1:]))
        if is_unit:
            for s1, s2 in zip(shapes, shapes[1:]):
                totals["unit_steps"] += 1
                cands = [s1[:k] + (s1[k] + 1,) + s1[k + 1:] for k in range(len(s1)) if s1[k] < target[k]]
                if count_missing_indices(s2) == min(count_missing_indices(c) for c in cands):
                    totals["unit_min"] += 1
        if not is_unit:
            totals["non_unit"] += 1
            print("NON_UNIT", path.name, idx, target, len(rows), len(canon))
        elif shapes == canon:
            totals["exact"] += 1
        elif counts == canon_counts:
            totals["shape_only"] += 1
        else:
            totals["count_diff"] += 1
            step = next(i for i, (a, b) in enumerate(zip(counts, canon_counts)) if a != b)
            print("COUNT_DIFF", path.name, idx, target, step, (shapes[step], counts[step]), (canon[step], canon_counts[step]))
print(totals)
```

### Observed audit totals

- **Exactness of recorded arithmetic:** All **24** tables, **250** counts, and **1,677** finite differences across all 12 archived logs match exact inclusion–exclusion and exact forward differences with **0** discrepancies.
- **Unit-step greedy optimality:** Across all **195/195** unit-step transitions in the 23 unit-step tables, the archived transition achieves the minimum next-step count.
- **Classification against canonical `generate_greedy_path`:**
  - **6** tables match the canonical path identically (both shapes and counts).
  - **13** tables differ in shape order only (identical counts and differences; e.g., `(3, 4, 3)` vs canonical `(3, 3, 4)` on `(3, 4, 6)` and `(3, 5, 8)`, `(17, 18, 19)` vs `(17, 17, 20)` on `(17, 19, 23)`, and `(4, 4, 5, 4)` vs `(4, 4, 4, 5)` on `(4, 7, 11, 13)`, `(4, 4, 5, 5)`, `(4, 4, 5, 7)`).
  - **4** tables diverge in counts due to earlier tied greedy moves:

| Archived log filename | Table ordinal | Target shape | First divergent step | Archived `(shape, count)` | Canonical `(shape, count)` |
|---|---:|---|---:|---|---|
| `analysis_log_2025-06-24_21-41-12.txt` | 2 | `(4, 4, 4, 5, 5, 7, 8)` | 2 | `((4, 4, 4, 5, 5, 4, 4), 14796)` | `((4, 4, 4, 4, 4, 4, 6), 14406)` |
| `analysis_log_2025-06-24_21-55-05.txt` | 4 | `(3, 5, 7, 11)` | 11 | `((3, 5, 4, 11), 234)` | `((3, 3, 6, 11), 230)` |
| `analysis_log_2025-06-28_13-48-00.txt` | 2 | `(4, 4, 5, 7, 9)` | 7 | `((4, 4, 5, 5, 9), 876)` | `((4, 4, 4, 6, 9), 870)` |
| `analysis_log_2025-06-28_19-36-46.txt` | 2 | `(4, 4, 5, 7, 9)` | 7 | `((4, 4, 5, 5, 9), 876)` | `((4, 4, 4, 6, 9), 870)` |

  - **1** table uses a historical non-unit enumeration rather than a unit-step path:
    - `analysis_log_2025-06-24_21-18-47.txt`, table **2**, target `(4, 4, 4, 5, 5, 7, 8)` (`32` rows vs `10` rows on the canonical unit-step path).

---

## 7. Single-wheel verification (`core` and `optional` with `dask[bag]`)

For each revision, one wheel was built with `python -m pip wheel --no-deps --wheel-dir "$W/dist" .` and that exact wheel was installed twice: into `$W/core` (core dependencies only) and into `$W/optional` (same wheel + `'dask[bag]'`, installing `dask 2026.11.0`). All checks ran outside the checkout with `python -I`.

### Wheel artifacts

| Revision | Wheel filename | Size (bytes) | SHA-256 |
|---|---|---:|---|
| `BASE` (`8a9b048`) | `simplicialtensors-0.1.0-py3-none-any.whl` | `107,216` | `61ab48d8ef7ffee4ce2a6ca575a4dff511f505c9a2792ac2bc81402763ed28e1` |
| `TESTED` (`b858718`) | `simplicialtensors-0.1.0-py3-none-any.whl` | `108,418` | `51b3ff13234c15634172b043c95c02c2baa507795a28abb7865ec8bff2bf81ae` |

### Environment integrity, smoke script, and 12 isolated import probes

| Probe (all run from `$W` with `-I`) | `BASE` (`8a9b048`) | `TESTED` (`b858718`) |
|---|---|---|
| `core`: `pip check` / `dask` absence / `tests/wheel_smoke.py` | exit `0` / exit `0` / exit `0` | exit `0` / exit `0` / exit `0` (imports all 6 adapters + runs 5 core runnable modules) |
| `optional`: `pip check` / `tests/wheel_smoke.py` | exit `0` / exit `0` | exit `0` / exit `0` |
| `core` import `cocalc_compatible_tensor_ops` | exit `0` | exit `0` (`.../core/lib/python3.13/site-packages/simplicial_tensors/notebooks/cocalc_compatible_tensor_ops.py`) |
| `core` import `homology_basis_dask` | exit `0` | exit `0` (`.../core/lib/python3.13/site-packages/simplicial_tensors/notebooks/homology_basis_dask.py`) |
| `core` import `homology_basis_with_degeneracy_check_dask` | exit `0` | exit `0` (`.../core/lib/python3.13/site-packages/simplicial_tensors/notebooks/homology_basis_with_degeneracy_check_dask.py`) |
| `core` import `finite_difference_analysis` | **exit `1`** (`ModuleNotFoundError: No module named 'dask'`) | **exit `0`** (`.../core/lib/python3.13/site-packages/simplicial_tensors/notebooks/finite_difference_analysis.py`) |
| `core` import `finite_difference_analysis_horn_invariance` | **exit `1`** (`ModuleNotFoundError: No module named 'dask'`) | **exit `0`** (`.../core/lib/python3.13/site-packages/simplicial_tensors/notebooks/finite_difference_analysis_horn_invariance.py`) |
| `core` import `horn_map_reduce` | **exit `1`** (`ModuleNotFoundError: No module named 'dask'`) | **exit `0`** (`.../core/lib/python3.13/site-packages/simplicial_tensors/notebooks/horn_map_reduce.py`) |
| `optional` import `cocalc_compatible_tensor_ops` | exit `0` | exit `0` (`.../optional/lib/python3.13/site-packages/simplicial_tensors/notebooks/cocalc_compatible_tensor_ops.py`) |
| `optional` import `homology_basis_dask` | exit `0` | exit `0` (`.../optional/lib/python3.13/site-packages/simplicial_tensors/notebooks/homology_basis_dask.py`) |
| `optional` import `homology_basis_with_degeneracy_check_dask` | exit `0` | exit `0` (`.../optional/lib/python3.13/site-packages/simplicial_tensors/notebooks/homology_basis_with_degeneracy_check_dask.py`) |
| `optional` import `finite_difference_analysis` | exit `0` | exit `0` (`.../optional/lib/python3.13/site-packages/simplicial_tensors/notebooks/finite_difference_analysis.py`) |
| `optional` import `finite_difference_analysis_horn_invariance` | exit `0` | exit `0` (`.../optional/lib/python3.13/site-packages/simplicial_tensors/notebooks/finite_difference_analysis_horn_invariance.py`) |
| `optional` import `horn_map_reduce` | exit `0` | exit `0` (`.../optional/lib/python3.13/site-packages/simplicial_tensors/notebooks/horn_map_reduce.py`) |

Every loaded `simplicial_tensors` and `simplicial_tensors.notebooks.*` `__file__` path resolved under `/tmp/simplicial-batch2-final/{core,optional}/lib/python3.13/site-packages/simplicial_tensors/` and outside `/home/flengyel/src/SimplicialTensors`.

### Isolated wheel runtime exercises (`TESTED`, outside checkout with `-I`)

- **Core installation (no Dask):**
  - Exact counts: `count_missing_indices((2, 2), 1) == 3`, `count_missing_indices((4, 4, 4), 0) == 6`, `count_missing_indices((2, 2**100 + 3), 1) == 2**100 + 4`.
  - Canonical path & differences: `generate_greedy_path((5, 4, 3, 3))` -> `[(3,3,3,3), (3,3,3,4), (3,3,3,5), (3,3,4,5)]`, counts `[50, 62, 74, 90]`, differences `[[12, 12, 16], [0, 4], [4]]`.
  - Trivial coordinate sets without Dask: `compute_missing_indices_dask((), 0) == set()`, `compute_missing_indices_dask((1, 3), 0) == {(0, 0), (0, 1), (0, 2)}`, `compute_missing_indices_dask((10, 10), 0) == set()`.
  - Missing-Dask error on valid nontrivial set: `compute_missing_indices_dask((2, 2), 1)` raised `ModuleNotFoundError`: `"Enumerating nontrivial horn coordinate sets requires the optional dependency 'dask'. Install it with \`python -m pip install 'dask[bag]'\`, or call \`count_missing_indices(shape, horn_j)\` for exact counts without Dask."`.
  - Guarded module runs: both `"$C" -I -m simplicial_tensors.notebooks.finite_difference_analysis` and `"$C" -I -m simplicial_tensors.notebooks.finite_difference_analysis_horn_invariance` exited `0`, emitting canonical tables (`(4, 4, 5, 7, 9)` step 7 count `870`, `(5, 4, 3, 3)` third difference `4` for both `horn_j=0` and `horn_j=1`) and creating two distinct log files under `experiments/results/finite_difference_analysis/runs/logs/` (`analysis_log_2026-12-19_18-35-10_595840_0001.txt` and `analysis_log_2026-12-19_18-35-11_290516_0001.txt`).
- **Optional installation (`dask 2026.11.0`):**
  - Synchronous scheduler (`dask.config.set(scheduler="synchronous")`): verified exact sets for `(2, 2), 1`, `(2, 2), 0`, `(4, 4, 4), 0`, `(2, 4), 1`, and `(4, 2), 1` (confirming axis transposition between `(2, 4)` and `(4, 2)`).
  - Guarded module run: `"$D" -I -m simplicial_tensors.notebooks.horn_map_reduce` exited `0` and passed all embedded example checks (`(2, 2)`, `(4, 4, 4)`, `(10, 10, 10)`, `(3, 3, 3)`, `(3, 3, 3, 3)`, `(3, 4, 5, 6)`).

---

## 8. Full-package `mypy` before-and-after breakdown

Command: `mypy --ignore-missing-imports src/simplicial_tensors` (`mypy 2.5.0`, 30 source files).

- **`BASE` (`8a9b048`):** **19 errors in 8 files** (exit `1`).
- **`TESTED` (`b858718`):** **10 errors in 5 files** (exit `1`) — **all 4 Batch 1 diagnostics removed**, **5 pre-existing finite-difference diagnostics removed**, **0 new diagnostics introduced**.

### Removed diagnostics (9 total)

1. `src/simplicial_tensors/sphere_cuts.py:32` (`arg-type` on `operator.index` — Batch 1) — removed.
2. `src/simplicial_tensors/sphere_cuts.py:55` (`call-overload` on `iter` — Batch 1) — removed.
3. `src/simplicial_tensors/sphere_cuts.py:70` (`call-overload` on `iter` — Batch 1) — removed.
4. `src/simplicial_tensors/lie_boundary_probes.py:29` (`call-overload` on `list` — Batch 1) — removed.
5. `src/simplicial_tensors/notebooks/finite_difference_analysis.py:15` (`var-annotated` `_wrapper_cache` — pre-existing) — removed.
6. `src/simplicial_tensors/notebooks/finite_difference_analysis.py:16` (`var-annotated` `_stirling_cache` — pre-existing) — removed.
7. `src/simplicial_tensors/notebooks/finite_difference_analysis_horn_invariance.py:14` (`var-annotated` `_wrapper_cache` — pre-existing) — removed.
8. `src/simplicial_tensors/notebooks/finite_difference_analysis_horn_invariance.py:15` (`var-annotated` `_stirling_cache` — pre-existing) — removed.
9. `src/simplicial_tensors/notebooks/finite_difference_analysis_horn_invariance.py:88` (`arg-type` `min(..., key=...)` — pre-existing) — removed.

### Remaining older pre-existing diagnostics (10 in 5 files, out of Batch 2 scope)

- `src/simplicial_tensors/rank_shifted.py`: lines `296` (`assignment`), `304` (`assignment`), `322` (`arg-type`) — 3 errors.
- `src/simplicial_tensors/sphere_cuts.py`: line `75` (formerly `79`, `misc`: dict comprehension `int` value for `Fraction` type) — 1 error.
- `src/simplicial_tensors/tensor_ops.py`: lines `170`, `173` (`type-var` on `np.zeros` shape) — 2 errors.
- `src/simplicial_tensors/homology.py`: lines `46`, `58` (`var-annotated` on `distinct`, `rows`) — 2 errors.
- `src/simplicial_tensors/symbolic_tensor_ops.py`: line `97` (`call-overload` ×2 on `np.arange(start=0, ...)`) — 2 errors.

---

## 9. Deviations, limits, and open questions

- **Deviations from Batch 2 specification:** None. CI policy (`.github/workflows/ci.yml`), `pyproject.toml`, stored tables, notebooks, historical logs, `integer_linalg.py`, and `integral_tensor_complex.py` were left unchanged; Dask was kept out of `.venv` and core dependencies.
- **Environment limits (reproduced facts, not conjectures):**
  - Local WSL2 has only Python `3.13.5`; Python `3.10`, `3.11`, and `3.12` compatibility will be checked by GitHub Actions on push.
  - SageMath is not installed in this WSL2 Python environment (18 SageMath tests skipped locally).
- **Open questions for coordinator review before Batch 3:**
  1. Should the single remaining pre-existing `sphere_cuts.py:75` `Fraction` comprehension mypy error and the other 9 pre-existing mypy diagnostics (`rank_shifted.py`, `tensor_ops.py`, `homology.py`, `symbolic_tensor_ops.py`) be folded into Batch 3 (where graph/verifier/adjoint work lives) or deferred to Batch 4 alongside CI typing policy updates?
  2. In `docs/experiments/homotopy_constraint_verification.md` and `docs/experiments/homotopy_constraint_verification_with_independence_test.md`, both guides still recommend `python -m pip install dask` rather than `'dask[bag]'`; should those experiment scripts and guides be brought into Batch 3's broader verifier cleanup?
