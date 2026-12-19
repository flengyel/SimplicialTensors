# Gemini 4 Nano · Batch 2 · Notebook calculations and reproducibility

19 December 2026 · WSL2 · [flengyel/SimplicialTensors](https://github.com/flengyel/SimplicialTensors) · `main`

**Begin Batch 2.** Implement, test, audit and document the work below. Pull instructions from GitHub. Commit and push the implementation and a separate evidence report to `origin/main`. Florian relays links and questions to the coordinator, who reviews the pushed commits and assigns the next batch. Follow [AGENTS.md](../../AGENTS.md) and the [Batch 1 review](Gemini4-Nano-Batch1-Review.md). The scope is the follow-up in §2 and [audit](CODE_AUDIT_2026-12-19.md) H6, H7 and M5.

## 1. Establish the baseline before editing

Start on clean `main` in the WSL2 checkout. Preserve any local work. Check that `origin` points to the repository above, then run the following commands, stopping on a failed prerequisite.

```bash
git status --short --branch
git fetch origin main
git pull --ff-only origin main
ROOT=$(git rev-parse --show-toplevel)
cd "$ROOT"
BASE=$(git rev-parse HEAD)
test "$BASE" = "$(git rev-parse origin/main)"
git merge-base --is-ancestor 9c1bed8bcf0538dcd36c489b79d9215340cacd40 "$BASE"
git diff --stat 9c1bed8bcf0538dcd36c489b79d9215340cacd40 "$BASE"
unset PYTHONPATH PYTHONHOME
```

Keep `BASE` fixed. Read this file again after pulling. If the only intervening changes are coordination documents, the expected WSL2 starting point is the [Batch 1 report](Gemini4-Nano-Batch1-Report.md). Investigate any discrepancies.

Verify the ignored `.venv` using the [WSL2 guide](wsl2_development.md). Use `python3 -m venv .venv` if needed, activate it, install `python -m pip install -e '.[dev]'` and run `python -m pip check`. Check the interpreter, prefix, launchers, numerical imports, editable path with `python -I` and resolved versions. Keep Dask out of this environment. Preserve existing environments if a clean replacement is needed.

Run §7 on the baseline, including both wheel installations. Capture each known failure before editing. For new tests, demonstrate the relevant failures against the unchanged source, using a temporary worktree or a test-only diff. Distinguish wrong results, exceptions, unavailable optional software and tests of newly specified behavior. Once recorded, proceed without waiting for another message.

## 2. First commit · Corrections from review

Use `sphere_cuts.py`, `lie_boundary_probes.py`, their tests and `docs/api/rank_shifted.md`. Keep this change separate from notebook work.

- Fix the four new mypy diagnostics listed in the review. Narrow the types before `operator.index`, `iter` and `list`. Remove ineffective ignores. Preserve exact Python, NumPy and SymPy integers and reject Booleans and floats even on a warm cache. Avoid blanket suppressions.
- Require positional inputs for ordered cuts, words, probe factors and assignment rows. Reject mappings and unordered sets where positions matter, including through `from_words`. Reject rows with missing masked entries before using the numeric array path. Turn the review's three bad rows and dictionary cut into negative tests. Use `TypeError` for invalid container types and a clear error for missing values. Keep ordered iterators, multiplicities, empty cut tuples, exact row counts and the one-extra-read limit. Check existing experiment callers.
- After full validation, use the cardinality of the union of cuts to check coverage. Avoid constructing `set(range(1, q + 1))` on sparse words. Test a high-degree degenerate word and an invalid final factor. Retain all 364 boundary-square checks and the modulus-128 and arbitrary-precision probe controls.
- In `docs/api/integral_tensor_complex.md` define $d_q,R_q,h_q,a_q,f_q$ at the descent criterion, following the review. Keep the distinction between abstract reduction and fresh generation. This clarification may accompany a documentation commit. Leave the base-change implementation unchanged.

## 3. Horn coordinates and counts

Make `src/simplicial_tensors/notebooks/horn_map_reduce.py` the shared implementation. Keep `experiments/horn_map_reduce.py` runnable and its existing function importable. Both `finite_difference_analysis` modules must share the mathematical routines while retaining their public names, existing calls and return types.

For a positive shape $a=(a_1,\ldots,a_k)$ put $n=\min_i a_i-1$. Omit face $h$, where $0\le h\le n$. A coordinate unit indexed by $u$, with $0\le u_i<a_i$, is killed by $d_r$ exactly when some $u_i=r$. Hence the missing indices are the tuples containing every label in $L=\{0,\ldots,n\}\setminus\{h\}$. Excluding $j$ specified labels leaves $a_i-j$ choices on axis $i$. Inclusion–exclusion gives

$$
N(a)=\sum_{j=0}^n(-1)^j\binom nj\prod_{i=1}^k(a_i-j).
$$

The cardinality is independent of $h$. The sets can differ. On the fundamental shape $(n+1,\ldots,n+1)$, check $N=n!\,S(k+1,n+1)$, where $S$ is a Stirling number of the second kind. Add a marker to the block for $h$ and label the other $n$ nonempty blocks. These are coordinate counts. Relative homology requires the normalized quotient complex.

- Keep `compute_missing_indices_dask(shape, horn_j)` set-valued in the original axis order. Keep `calculate_missing_indices_wrapper(shape, horn_j=0)` integer-valued. Compute counts exactly with Python integers without enumerating tuples or loading Dask. Share validated caches if useful.
- Preserve the empty-shape convention `set()`, count `0` and path `[]`. Every nonempty shape requires positive exact integer lengths. Validate the omitted face and the shape before caching, the $k<n$ shortcut or loading Dask. Reject Boolean, floating and string inputs, including `1.0` after a cached `1`. Accept integer index types. Preserve the existing `ValueError` tests and diagnostic names in `tests/test_horn_experiment_validation.py`.
- For $k<n$ return the empty set or zero immediately after validation. For $n=0$ every tuple qualifies. Only explicit nontrivial set enumeration needs Dask. Import it locally, give actionable installation guidance if absent and preserve unrelated import errors. Avoid eagerly copying the entire Cartesian product into a bag. Document the cost of materializing the return set.
- Compare both count wrappers against independent enumeration of all ordered shapes with 1–4 axes of lengths 1–5 and every valid omission (1,274 cases). Generate the oracle directly by testing membership of each required label in each tuple. Test representative sets through both module paths with Dask installed, including a nonsquare shape and an axis permutation.

| Input | Required result |
| --- | --- |
| `(2,2)`, $h=1$ | `{(0,0),(0,1),(1,0)}` |
| `(2,2)`, $h=0$ | `{(1,1),(0,1),(1,0)}` |
| `(4,4,4)`, $h=0$ | All six permutations of `(1,2,3)` |
| `(1,3)`, $h=0$ | All three tuples |
| `(10,10)` | Empty for $h=0$. Reject $h=-1,10$ even without Dask. |
| `(2, 2**100 + 3)`, $h=1$ | Count `2**100 + 4`. Exercise only the count here. |

## 4. Canonical path and exact differences

Sort the positive target into $t$. Set $m=t_1$ and start at $(m,\ldots,m)$. A candidate increments one coordinate without exceeding $t$. **Minimize the pair `(N(candidate), candidate)` in lexicographic order.** Compare the actual tuples, preserving their positions. Include both endpoints. The length in moves is $\sum_i(t_i-m)$. The first axis stays fixed, so $n=m-1$ throughout.

**Why the rule fills coordinates from right to left.** For two eligible axes $i,j$, let $M$ count assignments to the remaining axes covering the same fixed $L$. Do not recompute the degree after removing axes. By inclusion–exclusion the count as a function of $a_i,a_j$ has form $C+B(a_i+a_j)+Ma_ia_j$. Thus

$$
N(a+e_i)-N(a+e_j)=(a_j-a_i)M.
$$

Here $e_i$ is a unit increment. The rightmost unfinished axis starts tied for largest eligible size and stays largest until full. It wins lexicographic ties. Induction gives the right-to-left path, including the case $M=0$.

In fact its count is minimal **at every fixed step** among feasible shapes. Sort a competing shape increasingly. Its sorted entries still satisfy the sorted upper bounds, and symmetry preserves the count. Let $i$ be the first position above $m$ and $j$ the last below its bound. If $i<j$, transfer one unit from $i$ to $j$. The shape stays sorted and feasible. The change in count is $-(a_j-a_i+1)M\le0$. Each transfer increases $\sum_\ell \ell a_\ell$ in a finite set. When no transfer is possible, the shape has a full suffix, at most one partially filled axis and an initial segment at $m$, as prescribed. If either index is absent, the shape is already the start or the target. The one-axis case has no move.

Test the implementation against an independent right-to-left construction and the count minimum over feasible shapes grouped by step. A reproducible check over all sorted targets with 1–5 axes of lengths 1–6 visits 36,530 feasible shapes counted separately by target, in 3,562 target and step pairs. Include $k<n$, $n=0$, repeated entries, permuted targets and an already fundamental shape. No claim about hash seeds follows from a tie. Exercise reversed candidate order where possible.

| Target `(5,4,3,3)`, start `(3,3,3,3)` | First move | Second move | Counts through `(3,3,4,5)` | Third difference |
| --- | --- | --- | --- | ---: |
| Canonical | `(3,3,3,4)` | `(3,3,3,5)` | `50,62,74,90` | 4 |
| Other greedy choice | `(3,3,4,3)` | `(3,3,4,4)` | `50,62,76,90` | −2 |

Preserve `generate_greedy_path` as a list of tuples. Forward the requested `horn_j` through analysis, path selection and count calls in both adapters, defaulting to zero. Validate even when no move is made. Use a spy to demonstrate forwarding of $h=1$ where counts alone cannot distinguish it. If the path uses the proved direct construction, verify validation and all actual calls.

For `compute_finite_differences`, return the successive rows starting at order one. Use $\Delta c_i=c_{i+1}-c_i$ with exact Python integers before subtraction. Test empty and singleton sequences, fixed-width signed and unsigned values, `[0, 2**63, 0]` giving `[[2**63, -(2**63)], [-(2**64)]]`, and `[2**100, 2**100+3, 2**100+9]` giving `[[3,6],[3]]`.

## 5. Adapters, execution and logging

- In `cocalc_compatible_tensor_ops.SymbolicTensor` remove lossy `map(int, shape)` coercion. Use the shared symbolic validation. Preserve nonempty shapes with nonnegative dimensions, including `(0,3)`, exact index types, data shape checks, copy semantics and the mutually exclusive `tensor_data` and `tensor` keywords. Reject `(True,2)`, `(2.4,3)` and `("2",3)`. The positive-shape rule for horn calculations has a different domain.
- Through both homology adapters, `standard_basis_tensor([0,1], (2,2))` must agree with tuple indexing and give the object array `[[0,1],[0,0]]`. Require one exact in-range coordinate per axis. Reject negative, out-of-range, Boolean, floating, nested and wrong-length indices. Keep the top relative Betti numbers 0 and 1 for omitted faces 0 and 1 of `np.arange(8, dtype=object).reshape(2,2,2)` over $\mathbb Q$.
- Run the two finite-difference modules and the packaged horn example via guarded `main()` functions. Check actual tables, example assertions, counts and output paths in temporary directories. A zero exit status alone missed the previous no-op. Keep `setup_logger(log_dir=None)` returning a logger and its actual filename. Ensure rapid repeated calls across both modules honor directory changes, avoid duplicate messages and collisions, and close owned handlers after use. Test the default `experiments/results/finite_difference_analysis/runs/logs/` and explicit directories.
- Import `experiments/verify_injective_face_map.py` in fresh processes from an empty directory without `logs/`. Use `-B` and load the script by absolute path. Test both a bare root logger and a preinstalled sentinel handler. Require no files or directories, no console output, no execution of examples and no changes to root level, handlers or formatters. Configure execution output locally. Put any default file output under `experiments/results/verify_injective_face_map/runs/`. Add a bounded executable example. Avoid requiring the largest historical sweep for smoke tests.
- Use the package `face`. On shape $(3,4,5)$ deleting label 1 kills exactly 36 of the 60 units. The 24 survivors map bijectively to the units of shape $(2,3,4)$ by subtracting one from each component greater than 1. Check these images independently. Require a failed verification for a missing survivor and for duplicate images, including an all-zero substitute on this nonempty domain. Distinguish an actually empty surviving domain. State injectivity only on the surviving units or their span.

## 6. Documentation and scope

Update the root README, the WSL2 guide, relevant API pages and the guides `docs/experiments/{finite_difference_analysis,horn_map_reduce,verify_injective_face_map}.md`. Give working commands, dependency boundaries, logging behavior, return types and the count and path arguments above. Describe the tie with both third differences. Remove stale statements about Dask imports, counts computed via Dask, and creating `logs/` by hand.

Independently reproduce the review's comparison with the archived tables. Report filenames, table ordinals and the first divergent count where applicable. Distinguish changed paths, changed counts and the historical non-unit enumeration. Include a reproducible command or small read-only script. **Leave stored tables, notebooks and historical logs unchanged.** Run changed examples within their documented environments and keep generated outputs out of Git.

Defer broader verifier, graph and adjoint work to Batch 3 and integer linear algebra and CI policy changes to Batch 4. For integral unimodular $V$ with $AV=[0\ H]$ and $H$ of full column rank, writing $x=V(u,v)$ gives $Ax=Hv$. Thus the zero-block columns give a basis of the full integral kernel. This proves the Hermite method under those hypotheses. Claims about coefficient growth, runtime and memory still require matched benchmarks, including separate working-matrix and witness bit lengths. Leave the current kernel implementation in place.

## 7. Verification at baseline and at the final implementation

Record individual exit codes and complete totals. Use the same tool versions for before-and-after comparisons. Use these commands on each revision, following the fetched workflow if it changes.

```bash
python -m pytest -o addopts='' -q -ra
ruff check src tests --select E9,F821,F822,F823
mypy --ignore-missing-imports --follow-imports=skip \
  src/simplicial_tensors/{__init__,tensor_ops,cyclic_tensor_ops,chain_complex,hypergraph_homology,tensor_chain_complex,chain_maps,kernel_sequences}.py
bandit -q -r src/simplicial_tensors -lll
mypy --ignore-missing-imports src/simplicial_tensors
```

Track full-package mypy by diagnostic and file, including the four new Batch 1 diagnostics. Remove those four and introduce none. Record remaining older failures separately. Do not weaken tests or modify CI policy. Run focused regressions, documentation links and package metadata tests. Report unavailable interpreters and SageMath skips accurately.

For each revision build one wheel in a new temporary directory. Install that same wheel twice. Start at the checkout root with the verified environment active.

```bash
W=$(mktemp -d /tmp/simplicial-batch2.XXXXXXXX)
python -m pip wheel --no-deps --wheel-dir "$W/dist" .
sha256sum "$W"/dist/*.whl
python -m venv "$W/core"
python -m venv "$W/optional"
C="$W/core/bin/python"
D="$W/optional/bin/python"
"$C" -m pip install "$W"/dist/*.whl
"$D" -m pip install "$W"/dist/*.whl 'dask[bag]'
"$C" -m pip check
"$D" -m pip check
(
  set +e
  cd "$W" || exit 1
  "$C" -I -c 'import importlib.util as u; assert u.find_spec("dask") is None'
  echo "Dask absence exit $?"
  "$C" -I "$ROOT/tests/wheel_smoke.py"
  echo "core smoke exit $?"
  "$D" -I "$ROOT/tests/wheel_smoke.py"
  echo "optional smoke exit $?"
  for P in "$C" "$D"; do
    for name in cocalc_compatible_tensor_ops homology_basis_dask \
        homology_basis_with_degeneracy_check_dask finite_difference_analysis \
        finite_difference_analysis_horn_invariance horn_map_reduce; do
      "$P" -I - "$name" "$ROOT" <<'PY'
from importlib import import_module
from pathlib import Path
import sys
prefix = Path(sys.prefix).resolve()
checkout = Path(sys.argv[2]).resolve()
assert sys.flags.isolated and sys.prefix != sys.base_prefix
for name in ("simplicial_tensors", "simplicial_tensors.notebooks." + sys.argv[1]):
    path = Path(import_module(name).__file__).resolve()
    print(sys.executable, name, path)
    assert path.is_relative_to(prefix) and not path.is_relative_to(checkout)
PY
      echo "$P import $name exit $?"
    done
  done
)
```

Record each outcome even if an earlier probe fails. All twelve final import probes must pass. Keep the original wheel smoke script at its repository path. Extend it to **import all six adapters** and verify each actual `__file__` lies under the active environment outside the checkout. Preserve packaging, origin and existing execution checks. Keep all installed-wheel exercises outside the checkout with `-I`, without pytest path injection.

In the core installation run the counts, paths, both finite-difference examples, trivial set cases and the missing-Dask error for a valid nontrivial set. In the optional installation run real set computations under a synchronous scheduler and the guarded horn example. Record Dask's version. Run the optional pytest cases in a separate Dask-enabled development environment and report their execution, including the previously skipped horn example. Never count a skipped optional branch as tested.

Commit related code, tests and docs in small groups. Record `TESTED=$(git rev-parse HEAD)` on the clean implementation. Repeat the checks on that revision. Also perform a **fresh editable `.[dev]` installation and full suite** in a clean detached worktree at `TESTED`. Verify prefix and source paths there. Report its totals separately. Review `git diff "$BASE" "$TESTED"` and all changed examples. After any implementation edit, refresh `TESTED` and repeat the affected verification.

## 8. Report, push and hand off

Write `docs/development/Gemini4-Nano-Batch2-Report.md`. Include `BASE`, `TESTED`, commit purposes and paths, exact environment and commands, baseline witnesses, expected and actual results, independent oracles, archive comparison, wheel hashes and import paths, optional execution, full and focused totals, skips, typing changes, deviations and open questions. Separate reproduced behavior from conjectures. Keep credentials, environments and raw build output out of Git.

Commit the report alone after the implementation. Run the commands below one at a time, stopping on any failure. Inspect the outgoing changes before pushing. If upstream has advanced, preserve local work, integrate safely, retest the resulting implementation and update the report before pushing. Never force-push.

```bash
git add docs/development/Gemini4-Nano-Batch2-Report.md
git commit -m "Report Batch 2 notebook and wheel verification"
REPORT=$(git rev-parse HEAD)
git fetch origin main
git log --oneline origin/main..HEAD
git diff --stat origin/main HEAD
git diff --check origin/main HEAD
git merge-base --is-ancestor origin/main HEAD
git merge-base --is-ancestor "$TESTED" "$REPORT"
git push origin HEAD:main
git fetch origin main
git merge-base --is-ancestor "$REPORT" origin/main
git rev-parse origin/main
git status --short --branch
```

Send Florian the full starting, tested, report and verified remote SHAs, GitHub links for the implementation and report, a short result and any blockers. If a push fails, preserve the commits and report the failure. Stop after Batch 2. The next assignment follows the coordinator's review of the remote changes.
