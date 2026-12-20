# Gemini 4 Neon · Batch 4 · Exact arithmetic, benchmarks and CI

19 December 2026 · WSL2 · [flengyel/SimplicialTensors](https://github.com/flengyel/SimplicialTensors) · `main`

**Begin Batch 4. Correct the Batch 3 counterexamples before performance work.** Read [the coordinator review](Gemini4-Neon-Batch3-Review.md), [AGENTS.md](../../AGENTS.md), [GUIDELINES.md](../../GUIDELINES.md), the [WSL2 guide](wsl2_development.md), [Batch 3 report](Gemini4-Nano-Batch3-Report.md) and [audit](CODE_AUDIT_2026-12-19.md) H3, H10 and M6. This assignment sets the mathematical requirements and scope. Gemini 4 Neon implements, tests, audits, documents and pushes the evidence. Florian relays commit links and questions. The coordinator reviews the remote revisions.

## 1. Establish the baseline before editing

Use a clean local `main` in WSL2. Confirm the repository and preserve any local work. Stop a Git sequence on failure. Do not reset, force-push or overwrite another contributor's commits.

```bash
git status --short --branch
git remote get-url origin
test "$(git branch --show-current)" = main
test -z "$(git status --porcelain)"
git fetch origin main
git pull --ff-only origin main
ROOT=$(git rev-parse --show-toplevel)
cd "$ROOT"
BASE=$(git rev-parse HEAD)
test "$BASE" = "$(git rev-parse origin/main)"
test -z "$(git status --porcelain)"
git merge-base --is-ancestor 138160615c81fdfb026878f5f9551dc0877dafed "$BASE"
git diff --stat 138160615c81fdfb026878f5f9551dc0877dafed "$BASE"
unset PYTHONPATH PYTHONHOME
```

Keep `BASE` fixed. Inspect any intervening changes. Retain a clean detached worktree of `BASE` for comparisons. Follow the WSL2 guide to create or verify the ignored `.venv` using `python3 -m venv .venv`, activation, `python -m pip install -e '.[dev]'` and `python -m pip check`. Confirm `python -I` resolves the intended prefix, source tree and numerical packages. Check every tool launcher. Record Python, OS, package and tool versions. Keep Dask and NetworkX out of core. Use a second environment with `python -m pip install -e '.[dev]' 'dask[bag]' networkx`.

Run §7 on the untouched revision, including both isolated wheel installations. Record the existing ten full-package mypy diagnostics separately from the passing checks. Reproduce §2 before fixing each case. Separate corrections, benchmarks, algorithm changes, reuse of normalized images, typing, wheel coverage and CI into reviewable commits. Keep tests and corresponding guides with the changes. Preserve historical assignments and reports, archived results, notebooks, `tex/` and migration scripts.

## 2. Close the exactness and validation failures

### Degeneracies

For a one-axis tensor of length two, $s_0(c)=(c,c)$. Membership in the degeneracy image is equality of the two entries in the coefficient field. On platforms with a wider mantissa the following test detects an incorrect conversion to binary64.

```python
import numpy as np
from simplicial_tensors.tensor_ops import decompose_degen, is_degen

x = np.longdouble(1)
y = np.nextafter(x, np.longdouble(2))
a = np.array([x, y])
b = np.zeros(2, dtype=np.clongdouble)
b.imag[:] = a
assert x != y
for v in (a, b, a.astype(object), b.astype(object)):
    assert decompose_degen(v) is None
    assert is_degen(v) is False
```

Where `longdouble` has extra precision, verify the collision `float(x) == float(y)` explicitly. Record the mantissa width. Run the unequal-pair tests on every platform. For $(y,y)$ and $(iy,iy)$ require exact reconstruction with the scalar's own `as_integer_ratio()` as the oracle. Use the original precision on each real and imaginary part, including object arrays. Check a finite value beyond binary64 range where supported. Keep the existing integer, rational, Boolean, binary64, constant complex, degree-zero and nonfinite tests. No tolerance is appropriate here.

### Exact integer inputs and masked data

- `integer_matrix(np.matrix([[2]]))` must return the exact immutable one-by-one matrix. Normalize NumPy subclasses without recursively iterating two-dimensional matrix rows. Preserve explicit empty rectangles, nested integer rows, integer-valued rationals, large integers and the existing vector convention. Reject hidden string, float, Boolean and nonintegral data. Limit any suppression of the legacy constructor warning to the test fixture.
- Reject actual masked entries before coercion can expose backing data. Cover `integer_matrix`, integral tensor and relation inputs, and `decompose_degen`. Exercise the three masked examples in the review, a masked nested row, and an object container with a masked scalar. Vary the hidden value. Expect a specific validation error in both runs. Accept the corresponding fully specified controls, including an all-false mask. Document these domains and errors.

### Integral certificates

For `C = integral_generated_complex([1,3], missing_face=1)` use the three `dataclasses.replace` cases in the review and a tuple containing a nonscalar array. Require `verify() is False` on the existing objects. Check structure and scalar types before equality. In degree $q$ require exactly the ordered $(q+1)$-tuples of retained vertices in $\{0,\ldots,n\}$ given by the generating faces. Boolean and floating aliases of labels are invalid.

For generated tensors of shifts $s_j$, validate **every** degree-$q$ ambient row label by $0\le i_j<q+1+s_j$, even when its lift row vanishes. Reject the out-of-range zero-row certificate in the review while its standalone Hermite witness still verifies. Preserve genuine zero rows, distinct valid labels, explicit shifts, empty matrices and custom complexes with arbitrary ambient names. Retain all eight verifiers' positive and tampering controls. Catch expected validation failures locally. A constructor exception does not test `verify()`.

Rerun the focused and core regressions. Record the last corrected revision before starting the algorithm comparisons. If a correction remains unresolved, report it and continue independent verification. Do not adopt a new algorithm on a failing mathematical baseline.

## 3. Measure coefficient growth before choosing algorithms

Use `experiments/integer_linalg_benchmarks.py` with a main guard, a dedicated `docs/experiments/integer_linalg_benchmarks.md` page and a link by full script path in the experiment catalog. Write new runs only under `experiments/results/integer_linalg_benchmarks/runs/`. Commit the driver, bounded tests, guide and compact evidence in the report. Leave raw run directories untracked. Give runnable commands for the same inputs on each revision. Import the actual implementation from its environment. Do not duplicate a normal-form routine in the driver.

1. Start with a tiny deterministic smoke suite. Include zero and empty matrices, tall, wide, dependent and full-rank cases, a large-entry example, and at least one generator or relation matrix from integral tensor homology. Include nontrivial kernels when comparing kernel routines.
2. For dense cases draw `np.random.default_rng(seed).integers(-5, 6, size=(n,n), dtype=np.int64)` with a fresh generator per size. Include seed `20261219` at $n=8,12,16,20$ and additional declared seeds. Reproduce the $20\times20$ digest and peak table in the review on the original algorithm. Investigate discrepancies. Attempt the audit's $25\times25$ and $30\times30$ Hermite cases only in bounded subprocesses. Set time, memory and coefficient limits before running. Stop a case safely and report the last completed step and observed lower bound if a limit intervenes. The original audit matrices are unknown.
3. Record revision, environment, parameters, input or generator and digest, shape, exact rank or explicit unknown, operation counts, and maximum `abs(int(x)).bit_length()` (zero for empty data). Include the initial state and each elementary update. A private observer may record these in the instrumented runs. Verify that enabling it leaves results unchanged. Report working matrix, $U,V,U^{-1},V^{-1}$ separately where applicable, and final sizes separately from peaks. State what is observable inside a library inverse. Mark unavailable internal peaks as unknown. Never report a final size as a peak without evidence.
4. Separate instrumented growth measurements from uninstrumented timings. Validate the outputs of both. Use matched inputs and resources, one warm-up and at least three measured repetitions for completed comparisons. Record individual wall times, median, peak process RSS with units in fresh processes, and whether import, verification or allocation time is included. Record failed and censored runs. Keep timing thresholds out of CI.
5. Compare one change at a time against a named control. Test incremental inverses, minimum-absolute-value pivot choice and the Hermite kernel independently before combining candidates. For Hermite choose within the active row, for Smith within the active submatrix. Specify deterministic ties and preserve termination and the final residue convention. Treat any change in the Euclidean quotient rule as a separate experiment. Keep the simpler verified code when benefits are unsupported or costs outweigh them. Report negative results and regressions. No universal speed or growth bound follows from these measurements.

## 4. Require exact lattice certificates for every candidate

For an $m\times n$ integer matrix $A$ with column generators, retain the existing public objects, return types, aliases and verification identities in `integer_linalg.py`. Check callers, tests and documentation before changing any returned basis.

**Transformations.** In $W=UAV$, left multiplication by $E$ updates $U$ to $EU$ and $U^{-1}$ to $U^{-1}E^{-1}$. Right multiplication by $F$ updates $V$ to $VF$ and $V^{-1}$ to $F^{-1}V^{-1}$. Thus adding $k$ times row $j$ to row $i$ subtracts $k$ times column $i$ from column $j$ of $U^{-1}$. Adding $k$ times column $j$ to column $i$ subtracts $k$ times row $i$ from row $j$ of $V^{-1}$. Include swaps and sign changes. Check both inverse products, all shapes and integrality. Test short operation sequences against independently computed inverses, including negative multipliers.

**Hermite.** Write $r=\operatorname{rank} A$, $z=n-r$ and $AV=[0\ H]$. The bottommost nonzero pivot in each column of $H$ is positive, the pivot rows increase strictly, and entries to the right in a pivot row lie in $[0,p)$ for pivot $p$. For $X$ the last $r$ columns of $V$ and $Y$ the last $r$ rows of $V^{-1}$, require $AX=H$, $HY=A$ and $YX=I_r$. Compare the canonical $H$ with SymPy over the integers.

**Kernel.** With $V$ integral unimodular, each $x\in\mathbb Z^n$ has unique coordinates $x=V(u,v)$. Then $Ax=Hv$, and the pivot conditions imply $Hv=0$ exactly when $v=0$. Consequently the first $z$ columns of $V$ form a basis of the full integral kernel. Denote this basis matrix by $K$. Test this candidate for `integral_kernel`. The proof gives no speed estimate. Let $L$ be the Smith kernel from the last $n-r$ right columns. Exhibit integral $P,Q$ with $KP=L$, $LQ=K$, $PQ=QP=I_z$. Use the two inverse transforms to obtain coordinates independently. Rational span, zero product and matching rank alone miss a finite index.

**Smith.** Require $UAV=D$ diagonal with positive nonzero entries first and $d_i\mid d_{i+1}$ among them. Check rank, invariant factors and both unimodular inverses. Compare with SymPy over $\mathbb Z$ up to sign normalization. On small cases compare products of the first $j$ invariant factors with gcds of $j$-rowed minors. Keep the exhaustive small tests. In particular $\operatorname{diag}(2,3)$ gives $(1,6)$ and $\operatorname{diag}(6,10)$ gives $(2,30)$.

**Homology.** Preserve `cycle_smith` in `free_homology` and `precycle_smith` in `relative_homology`. Both are part of the returned evidence. Changing the standalone kernel need not affect either computation. Keep integral membership, saturation defects, quotient coordinates, cycle completeness, representative orders and bounding chains. Verify transported classes and witnesses if a basis changes. Do not replace a relation lattice by its saturation.

- Test $0\times0$, $0\times n$, $m\times0$, zero, full-column-rank and dependent cases. Preserve identity kernel bases on zero maps. Include entries beyond 64 bits and integer nonmembership of $1$ in $2\mathbb Z$.
- For $A=(2,1,1)$ the columns $(-1,2,0)^t,(-1,0,2)^t$ miss $w=(-1,1,1)^t$. A complete basis is $w,(0,1,-1)^t$ since the last two coordinates must have the same parity. With incoming column $2w$ require $H\cong\mathbb Z\oplus\mathbb Z/2$. Certify that $w$ does not bound and $2w$ does. Keep the $(2,3,5)$ regression.
- Preserve the $(1,3)$ differential, torsion, both mod-two homologies and the mod-three negative comparison in the review. Descent requires $b_q f_q=f_{q-1}a_q$. Keep the degree-and-prime diagnostic on incompatible lifts and the compatible noninjective case. Verify the ambient map separately from exactness.

## 5. Reuse normalized images without changing coordinates

In `kernel_sequences.kernel_sequence`, share the records computed for `tensor_chain_complex.generated_chain_complex` within a single call. Use a private helper if needed. Avoid a global cache or public signature change. Count actual normalizations through a common dependency, including any imported aliases. Require one evaluation of the normalized images for each degree through $\min(n,\text{order})$. Compare outputs on the same dense, sparse, shifted, zero and above-order cases over $\mathbb Q$ and prime fields. Preserve the ordered source vertex subsets, labels, matrices, differentials, representatives and maps, including zero rows and trailing degrees.

For the adjacency matrix of the ordered path $0$–$1$–$2$, require degree-two `tensor_bases` and image `ambient_bases` equal to `((1,2),(2,1))`. The generator column is $(2,2)^t$ over $\mathbb Q$. Over $\mathbb F_2$ the generator matrix is $2\times1$ zero and the lift is $2\times0$. Require Betti tuples `(0,0,0)` and `(0,1,0)`, respectively. Check kernel inclusion, realization, projection and quotient comparison in each degree. Report call counts and matched timings separately.

## 6. Extend coverage in separate commits

1. **Typing.** Clear the ten diagnostics in `rank_shifted.py` (3), `sphere_cuts.py` (1), `tensor_ops.py` (2), `homology.py` (2) and `symbolic_tensor_ops.py` (2). Preserve exact types and arithmetic. Use separate list and tuple variables for edges, integral shape products, correct domain-matrix annotations and an accepted `arange` signature. Declare all 19 lazy exports under `TYPE_CHECKING` and test the runtime list, lazy resolution and unknown names. Keep the current public surface. Run full-package mypy with normal import following before changing CI. No blanket ignores, new exclusions or weakened checks.
2. **Wheel and metadata.** In `tests/wheel_smoke.py` compare installed distribution files with an independently obtained expected package manifest, currently 30 Python files including both package initializers, private modules and all six notebook adapters. A loop over installed files alone cannot detect an omitted module. Actually import every module under isolated Python. Verify both the spec and loaded paths lie inside the fresh environment and outside the checkout. Keep notebook documents out. Exercise lazy exports, optional paths and current examples. Include a negative control for a missing expected file. Verify name, version, Python requirement, core requirements and the `dev` extra. Test that a clean build from tracked files supplies the same metadata. Build and inspect an sdist in a disposable build environment and test a wheel rebuilt from it. Keep `numpy`, `sympy` and `scipy` as core requirements. The arithmetic tensor geometry plane study imports `scipy.integrate.quad`. Keep Dask, NetworkX and SageMath optional. Leave licensing, supported Python floor and dependency reclassification unchanged.
3. **CI.** After local checks pass, update `.github/workflows/ci.yml`. Retain Python 3.10, 3.11 and 3.12 and add 3.13. Keep Ruff, Bandit and isolated wheel coverage. Replace the eight-file mypy command with `mypy --ignore-missing-imports src/simplicial_tensors`. Limit workflow token permissions to `contents: read`. Keep a clean core run and a separate bounded Dask/NetworkX run covering the seven optional tests. Run installed-wheel checks outside the checkout. Keep heavyweight benchmarks and exhaustive Petersen enumeration out of CI. Record the status of any proposed broader Ruff or Bandit checks separately. Update the WSL2 guide, README and relevant API and experiment pages. Run the metadata, catalog and link checks with the new script tracked.
4. **Module entry points.** Keep import tests silent. The newly activated `python -m simplicial_tensors.symbolic_tensor_ops` default reaches four generic $(6,6,6,6,6)$ horn computations. Keep the default self-test small per the repository guidelines. Preserve access to the larger examples by an explicit opt-in and document it. Distinguish importing the homotopy experiments without Dask from executing their nontrivial default enumerations.

## 7. Verification and delivery through GitHub

Run these commands at `BASE` and at the final implementation. Record commands, versions, exit status, pass and skip totals, skip reasons and any changes from the reported WSL2 baseline of 940 passes, 25 skips and 171 passing subtests. Keep the old eight-file check for comparison. The full-package check must pass at the final revision.

```bash
python -VV
python -m pip check
python -m pytest -o addopts='' -q -ra
ruff check src tests --select E9,F821,F822,F823
mypy --ignore-missing-imports --follow-imports=skip \
  src/simplicial_tensors/{__init__,tensor_ops,cyclic_tensor_ops,chain_complex,hypergraph_homology,tensor_chain_complex,chain_maps,kernel_sequences}.py
bandit -q -r src/simplicial_tensors -lll
mypy --ignore-missing-imports src/simplicial_tensors
```

In the optional development environment run the following and any new optional tests. Confirm that the selected tests actually ran.

```bash
python -m pytest -o addopts='' -q -ra \
  tests/test_horn_experiment_validation.py tests/test_face_and_horn_experiments.py \
  tests/test_graph_boundary_experiments.py tests/test_experiment_entrypoints.py \
  -k 'not test_weight_256'
```

For each revision build a fresh wheel with `python -m pip wheel --no-deps --wheel-dir "$W/dist" .` in the guide's temporary directory layout. Record byte size and SHA-256. Install the same archive into two fresh environments outside the checkout, core alone and optional with `'dask[bag]' networkx`. Run `pip check` and `python -I "$ROOT/tests/wheel_smoke.py"` from outside the checkout in each. On the baseline use an external probe for missing coverage. Verify core absence of the optional packages, both finite-difference examples, missing-Dask error, optional coordinate sets for `((2,2), 1)` and `((4,4,4), 0)` against direct enumeration, and the optional `horn_map_reduce` command. Retain the two greedy paths with third differences $4$ (lexicographic tie rule) and $-2$ (alternate tie). Run `python -m experiments.arithmetic_tensor_geometry.run_atg --json` in the installed checkout. Check the 33 records and quadratic transfer (trace coefficient 6728, approximation coefficient 6727 and zero combined error). Verify every edited example and the documented benchmark commands. Distinguish WSL2 execution, hosted CI and unavailable checks, especially SageMath.

Commit implementation, tests and guides first. Set `TESTED=$(git rev-parse HEAD)`. Replay the full suite in a clean detached worktree at `TESTED` with a fresh editable `.[dev]` installation. Verify import origin, `pip check` and clean status before and after. Review `git diff "$BASE" "$TESTED"` against each acceptance criterion. Refresh `TESTED` and repeat affected verification and the clean replay if the candidate changes.

Write `docs/development/Gemini4-Neon-Batch4-Report.md`. Include full baseline and tested SHAs, command working directories, exact inputs or seeds, expected and observed results on both revisions, changed files, named tests, documentation impact and disposition of every issue. Give the comparison table for every variant, including rejected ones, all limits and unresolved questions. Explain any changed bases or numerical results. Distinguish mathematical proofs from measurements. Include enough information to repeat the checks without local logs. Commit only the report last.

```bash
git add docs/development/Gemini4-Neon-Batch4-Report.md
git diff --cached --stat
git commit -m "Report Batch 4 exact arithmetic, benchmark and CI evidence"
REPORT=$(git rev-parse HEAD)
test "$(git rev-parse HEAD^)" = "$TESTED"
git fetch origin main
git status --short --branch
git log --oneline origin/main..HEAD
git diff --stat origin/main HEAD
git diff --check origin/main HEAD
git merge-base --is-ancestor origin/main HEAD
git push origin HEAD:main
git fetch origin main
git merge-base --is-ancestor "$REPORT" origin/main
git rev-parse origin/main
git ls-remote origin refs/heads/main
git status --short --branch
```

Inspect the staged paths before committing and the log and diff before pushing. If upstream advances, preserve the commits, integrate safely, retest and refresh the report. Never force-push. If delivery fails, retain local commits and report the exact failure. Relay the full `BASE`, `TESTED`, `REPORT` and verified remote SHAs, GitHub links, post-push Actions status by revision, remaining failures and questions to Florian. Do not claim a pending job passed. **Stop for coordinator review before Batch 5. Pull the next assignment from remote `main`.**
