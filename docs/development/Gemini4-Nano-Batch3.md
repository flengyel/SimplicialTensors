# Gemini 4 · Batch 3 · Verification, experiments and public contracts

19 December 2026 · WSL2 · [flengyel/SimplicialTensors](https://github.com/flengyel/SimplicialTensors) · `main`

**Begin Batch 3.** The coordinator accepts the Batch 2 implementation. Read [the review](Gemini4-Nano-Batch2-Review.md), [AGENTS.md](../../AGENTS.md), [GUIDELINES.md](../../GUIDELINES.md) and the [December audit](CODE_AUDIT_2026-12-19.md). Use the decisions below when an audit recommendation differs. Gemini implements, tests, audits and documents. The coordinator checks the pushed evidence and resolves mathematical questions. Florian relays links and questions.

Work in the order below, in small commits with the corresponding tests and documentation. Complete the batch and push it to `origin/main` with a separate report commit. No intermediate approval is needed. Preserve existing work and historical results.

## 1. Reproduce before changing code

Start on a clean WSL2 checkout of `main`. Verify the remote name and repository. Preserve any local changes. Stop a Git sequence on failure.

```bash
git status --short --branch
git fetch origin main
git pull --ff-only origin main
ROOT=$(git rev-parse --show-toplevel)
cd "$ROOT"
BASE=$(git rev-parse HEAD)
test "$BASE" = "$(git rev-parse origin/main)"
git merge-base --is-ancestor 8517700e8b477e70747b97c7abc8ab16a9d03ea6 "$BASE"
git diff --stat 8517700e8b477e70747b97c7abc8ab16a9d03ea6 "$BASE"
unset PYTHONPATH PYTHONHOME
```

Keep `BASE` fixed. Follow the [WSL2 guide](wsl2_development.md). Verify the ignored `.venv`, isolated interpreter prefix, editable source path, launchers and numerical and tool versions. Install with `python -m pip install -e '.[dev]'` and run `python -m pip check`. Keep the core environment free of Dask and NetworkX. Use a separate development environment for `python -m pip install -e '.[dev]' 'dask[bag]' networkx`. Use the current workflow as the CI baseline.

Before corrective edits, run the baseline tests, quality checks and both wheel installations in §8 on the unmodified revision. Keep a detached baseline worktree for comparisons. For each change record an executable witness on `BASE` and the candidate. A missing test, an untested input, an inaccurate description and a reproduced wrong answer require different dispositions. Retain passing controls. Do not edit archived tables, historical reports, notebooks, manuscript files or stored experiment results.

## 2. Verify the face and horn experiments

Update `experiments/verify_injective_face_map.py`, `homotopy_constraint_verification.py` and `homotopy_constraint_verification_with_independence_test.py`, their guides and tests. Use the package face and the installed notebook horn helper. Eliminate reliance on a bare sibling import. Test documented file invocations and module invocations from the checkout root. Imports must perform no experiment, logging setup or file output. Keep Dask optional. Give the tested `'dask[bag]'` command for explicit nontrivial set enumeration.

For a nonempty shape $a$ of positive integer lengths put $n=\min a-1$. Validate indices $0,\ldots,n$ before shortcuts. Reject negative, out-of-range, Boolean and nonintegral inputs. Reject zero lengths. Both constraint scripts must reject `verify_constraints((2,3), 2)`. A failed check must fail the CLI with nonzero status. Include a forced negative control, since printing a failure and exiting zero is misleading.

For a coordinate unit $E_u$, the face $d_i$ kills it exactly when $i$ occurs in $u$. Otherwise the image is the unit indexed by $v_r=u_r-\mathbf1_{\{u_r>i\}}$. The inverse on indices sends $v_r$ to $v_r+\mathbf1_{\{v_r\ge i\}}$. This proves the basis bijection over any coefficient ring. Check the shape, values and positions of images without lossy casts. Test vanishing on killed units as well as all $\prod_r(a_r-1)$ expected survivors. Use the formula as the independent expectation, and call the package face for the observation. Avoid storing full flattened images of every unit for large shapes.

- At $(3,4,5)$ with $i=1$, require 36 killed units and 24 distinct target units. At $(1,3)$ with $i=0$, the surviving family really is empty.
- Require failure for a dropped survivor, a collision, an all-zero map on a nonempty surviving domain, a wrong permutation of target units and the distinct but dependent pair $(1,0),(2,0)$ in the review. A test of the prescribed diagonal face is stronger than an injectivity-only predicate. Name and document the stronger check, retaining the existing entry points.
- Compare the combinatorial coordinate set with direct annihilation by all included faces, independently. Exercise every omission for $(2,2),(3,4,5),(4,4,4)$, a positive shape with fewer axes than $n$, and the degree-zero empty family of included faces. Compare actual sets. The two $(2,2)$ horns each miss three coordinates but miss different sets. Floating rank may remain a diagnostic. These experiments establish no homotopy or homology computation.

## 3. Independent dense references and numerical inputs · H9 and M3

Add tests in `tests/test_introspection_ops.py` and `tests/test_adjoint_ops.py`. Work in C-order coordinates with Hermitian adjoints. For positive shape $a$, let $B$ have $\prod_r(a_r-1)$ rows and $\prod_r a_r$ columns. For each output index $v$ and each $0\le i<\min a$, add $(-1)^i$ to the entry in row $v$ and column $u$ with $u_r=v_r+\mathbf1_{\{v_r\ge i\}}$. Accumulate repeated contributions. Build this reference directly without any package face, boundary, adjoint, spectral or projection routine. Degree zero has zero rows. For the next boundary use the zero map when its source is empty.

Let $G=B^\dagger$, $K=I-GB$ and $P=BG$. Verify all four Moore–Penrose identities first. Use a numerical rank threshold scaled to the matrix. For double precision, one tested relative cutoff for `np.linalg.pinv` is `64 * max(B.shape) * np.finfo(float).eps` on nonempty matrices. Check retained rank against an independent exact rank or the fixtures below. For the independent numerical and graph replays use seed 20261219 where random inputs are needed. Use explicit zero maps for empty matrices. Set deterministic seeds and document tolerances relative to the relevant nonzero data and machine precision. Retain the existing small-scale noncycle rejection tests.

| Shape | Dimensions of $B$ | Rank | Eigenvalues of $B^*B$ with multiplicities |
| --- | --- | ---: | --- |
| `(1,3)` | $0\times3$ | 0 | $0^{(3)}$ |
| `(2,3)` | $2\times6$ | 2 | $0^{(4)},2^{(2)}$ |
| `(3,4)` | $6\times12$ | 4 | $0^{(8)},2^{(2)},3^{(2)}$ |
| `(4,5)` | $12\times20$ | 8 | $0^{(12)},2^{(4)},3^{(4)}$ |
| `(4,4,4)` | $27\times64$ | 20 | $0^{(44)},2^{(2)},3^{(12)},4^{(6)}$ |
| `(3,3,3,3)` | $16\times81$ | 15 | $0^{(66)},2^{(1)},3^{(14)}$ |

Include a bounded supplementary check on `(5,5,5,5)`, with $B$ of size $256\times625$ and exact rank 190. With one OpenBLAS thread the coordinator measured $\|BGB-B\|_F$ near $0.0402$ with the default pseudoinverse and $5.14\times10^{-14}$ with the scaled cutoff on one NumPy 2.5.5 build. Require correct rank and residuals. The platform-specific failure need not recur. Record this case separately if too costly for ordinary CI.

For real and complex inputs $w$ and targets $h$, test the following independently.

- Analysis returns $(Kw,Bw)$, synthesis from these reconstructs $w$, signal projection returns $Ph$, and synthesis from $(Kw,h)$ or a fixed target update gives $Kw+Gh$. Check the adjoint and pseudoinverse themselves. Test $h=Bx$, a nonzero vector in $\ker B^*$ and a mixed target. Choose a nonsurjective fixture for the latter two. Verify $B_{\rm next}B=0$, $B_{\rm next}Ph=0$, preservation of $Kw$, exact attainment of realizable targets to tolerance and idempotence for fixed targets.
- Give the controller a mutation test. Capture the original analysis, let the callback overwrite its argument, and check that neither the input nor the original syndrome changes. Verify the projected output and cycle. For a fixed projector controller require idempotence when its action preserves the boundary range. An arbitrary controller need not be idempotent.
- Use `eigh` of $B^*B$. For each distinct eigenvalue $\lambda$ form $E_\lambda=U_\lambda U_\lambda^*$ from the **whole** eigenspace. Compare every binary gate pattern with $E_0w+\sum_{\lambda>0}g_\lambda E_\lambda w$ in increasing eigenvalue order. Include the empty gate tuple and the matrix gate `(0,1)` selecting eigenvalue 3 along with the cycle. Check self-adjointness and idempotence. Validate gate length and binary entries without accepting strings through `float`.
- With $g=B^*(Bw-h)$ test the gradient and the normalized feedback `-alpha * norm(w) * g / norm(g)` above the cutoff. Require zero feedback if $\|g\|\le\mathrm{eps}$. Check the zero target, a nonzero target, a cycle, a zero source and $h=Bw$. For $g\ne0$ and nonzero $w$, choose the step $-\eta g$ with $0<\eta<2/\|B\|_2^2$ and set $\alpha=\eta\|g\|/\|w\|$ to test strict descent. This bound does not promise descent for arbitrary normalized steps.

Validate exact positive original dimensions without truncation, including optional `original_shape` in synthesis. Reject Boolean and fractional lengths and nonfinite real parameters before arithmetic. Require $\alpha,\mu\ge0$ and $\mathrm{eps}>0$. Test NaN and both infinities, including zero-gradient and degree-zero branches. Keep signed arithmetic for Boolean and unsigned inputs and preserve complex data.

For `architecture_ops`, reject object arrays and nonnumeric network inputs before promotion, invalid adjacent widths, empty hidden layers in network validation and diamond energy, and nonfinite rescaling parameters. Validate integral nonnegative `max_sweeps`, nonnegative tolerance, positive epsilon and `max_scale >= 1`. Preserve the valid zero-sweep copy, complex bias and real ReLU rescaling tests. The baseline diamond energy on shapes `(0,2)` and `(3,0)` returned `0.0` with empty-mean warnings here. The reported NaN was not reproduced. Reject the undefined mean explicitly.

## 4. Exact certificates and integer inputs · M1

In `integer_linalg.py` cover `HermiteResult`, `SmithResult`, `QuotientResult`, `FreeHomologyResult` and `SaturationResult`. In `integral_tensor_complex.py` cover `IntegralComplex`, `RelativeHomology` and `BaseChangeComparison`. For an existing result, `verify()` must return a Boolean and reject malformed or false evidence with `False`. Constructors and computational APIs should continue raising specific errors for invalid inputs. Check types, dimensions, lengths and dependent witnesses before use. Catch expected validation or matrix errors locally. Do not hide unrelated programming errors. Do not weaken mathematical identities or use floating comparisons.

Use `dataclasses.replace` where possible. Distinguish a constructor rejection from an actual call to a verifier. Keep valid empty rectangles, dependent columns, nontrivial torsion, exact integer-valued rationals, large entries and existing bounding-chain tests. Include these controls.

1. `integer_matrix([np.array(["2"])])` currently gives an integer matrix. Check nested arrays and object containers before implicit conversion. Reject strings, bytes, Booleans, floats (also `1.0`), masked values and nonintegral rationals. Preserve shape and exact values for supported inputs.
2. For `saturation([[2]])`, replace `coordinates` separately by `[[2]]`, `None`, a wrong rectangle and a SymPy matrix containing `Float(2)`. The list currently raises `AttributeError`. The float already returns `False` under SymPy 1.14.0. Preserve both valid saturation and its index-two defect. Break a nested Smith witness and a quotient witness individually.
3. Let `C = integral_generated_complex([1,3], missing_face=1)`. Test `generation_witnesses=1`, an unhashable row label and a wrong generator shape. For a deeper failure replace the degree-zero relation generator matrix by `sp.Matrix([[1],[0]])` and its witness by the matching `column_hnf` result, retaining degree one. The witness alone checks, but the ambient product is ill-shaped. Reject the pair before multiplication. Also test `replace(C, input_tensor=None)` with its generation data still attached. It currently passes as a custom complex. Reject inconsistent partial provenance while preserving genuinely custom presentations without generation data.
4. Check both inverse identities for unimodular witnesses, generation in both directions, relation containment, $d^2=0$, cycle completeness, representative orders and bounding identities. A single valid chain identity does not prove a basis generates the whole lattice. For the absolute generator $(1,3)$ retain differential $2$ and $H_0\cong\mathbb Z/2$.
5. Preserve the [base-change contract](../api/integral_tensor_complex.md). For $f_q$ from abstract reduction to fresh generation, $a_q$ the abstract differential and $b_q$ the fresh differential, require $b_qf_q=f_{q-1}a_q$. The comparison verifies chain maps, kernel inclusion and exactness. Identifying the particular ambient map additionally requires the original lifts and relations. Over $\mathbb F_3$ replacing the comparison for $(1,3)$ by its negative still gives an exact sequence. Do not claim that exactness alone authenticates that map. Test origin against the generating data separately. Retain the incompatible-lift diagnostic, degree and prime, and compatible noninjective lifts.

Leave integer-kernel algorithms and benchmarks for Batch 4. If $AV=[0\ H]$, $V$ is integral unimodular and $H$ has full column rank, then $x=V(u,v)$ gives $Ax=Hv$. Hence the zero-block columns span the full integral kernel freely. This argument supplies no performance estimate. Preserve matched inputs, ranks, separate working and witness bit lengths, runtime and memory as requirements for later performance claims.

## 5. Graph experiments · H8

Consolidate `experiments/g115_g117_full_enumeration.py`, `atlas_cospectral_scan.py` and `cospectral_proof.py` around the shared package face, Boolean `bdry` and `graph_ops.rank_binary_rows`. Put any shared packing helper in the package. Preserve importable experiment entry points, ordering conventions, histogram types, sampling seeds and progress or early-exit behavior. Use $A^p_{ij}=A_{p(i),p(j)}$. Pack column $j$ into bit $j$ of each row. Keep adjacency validation for simple graphs separate from the arithmetic of general integer matrices.

Reduce integer entries modulo two **before** Boolean conversion. For the symmetric $3\times3$ matrix supported on $(0,1),(1,0)$ with common value $c$, the binary boundary has off-diagonal entries $c\bmod 2$ and zero diagonal. Require ranks 2, 0, 2 for $c=1,2,3$ and include a negative odd value. Preserve the actual deletion convention. Test a single vertex, edgeless graphs, asymmetric packing fixtures and masks beyond 64 bits. Reject negative masks and lossy conversion of fractions, floats, strings or Booleans in the packed-row interface. Match incoming and outgoing rank names to $H_q=\ker d_q/\operatorname{im}d_{q+1}$.

For a small independent reference, use the coface formula of §3 modulo two. Obtain rank as $\log_2$ of the size of the XOR span of the rows, starting with the zero vector. Compare matrices and ranks by labeling before and after consolidation. The coordinator independently obtained these exact counts using NetworkX 3.7. Count every permutation, including repeated matrices.

| Atlas graph | Rank 0 | Rank 2 | Rank 4 | Total |
| --- | ---: | ---: | ---: | ---: |
| G63 | 64 | 336 | 320 | 720 |
| G64 | 0 | 432 | 288 | 720 |
| G115 | 12 | 244 | 464 | 720 |
| G117 | 0 | 224 | 496 | 720 |

Rounded spectra select candidates. Check exact adjacency characteristic polynomials before asserting cospectrality. The first pair has $x^4(x-2)(x+2)$, the second $(x-1)(x+1)^2(x^3-x^2-5x+1)$. Keep boundary-matrix ranks distinct from homology dimensions. Benchmark the same fixed permutations on both revisions, including repeats and environment. Run the bounded six-vertex examples and a fixed Petersen sample with explicit seed, size and ordering convention. Label any sample explicitly. Only a completed exhaustive run warrants a new exhaustive Petersen claim.

## 6. Public mathematical APIs · M2, M4 and related low-severity findings

Keep these changes independently reviewable. In the finite-difference guide include or link the right-to-left exchange proof specified in the review. Check callers before changing a public contract. Add positive controls and a smallest negative case for each correction.

### Axes, horns and degeneracy

- Preserve `tensor_ops.cyclic` as a permutation of the first $\min(\min a,k)$ axes of a positive shape with $k$ axes and `cyclic_tensor_ops.cyclic` as a one-step right shift along one axis. On shape `(2,3,4)` the former swaps the first two axes, the latter preserves shape. Test both signed conventions, singletons, inverse or period identities and per-axis face and degeneracy identities. The transpose alone gives no general cyclic-module theorem. Check documented axis and index bounds before NumPy indexing in `hface`, `vface`, `hdegen`, `vdegen`, `degen_matrix`, `face_axis` and `degen_axis`. Avoid silent negative wraparound.
- For a dense positive-degree horn with slots $w_0,\ldots,w_n$ require $n\ge1$, common nonempty face shape of minimum length $n$, and exact $0\le k\le n$. In `kan_condition`, check $d_i w_j=d_{j-1}w_i$ for $i<j$, excluding the omitted position $k$. Reject malformed shape, length or index before a vacuous loop. Return `False` for incompatible validly shaped data. Test degree one, all three omissions in degree two, a modified retained face, an actual zero retained face and both outer horns. Keep generic additive filling separate from dense-shape validation.
- In `check_horn`, skip position $k$ only. In `reconstruct_range_tensor_from_horn`, include $k=0$. Trace the actual calls on `(5,5,6)` with `proceed_anyway=True`. Exercise retained zero data separately. Equality with Moore's chosen filler does not imply uniqueness.
- Preserve exact integer and rational normalization, Boolean arithmetic over $\mathbb F_2$ and finite real floating values interpreted as exact binary rationals. For finite complex arrays check real and imaginary parts separately and recombine their decompositions exactly. Reject unsupported coefficient types before testing degeneracy. Never infer nondegeneracy from failed coefficient conversion. Test a constant $(1+i,1+i)$, $0.1$ via its integer ratio, a sum of degeneracies, nonfinite data and degree zero. Verify reconstruction by summing the indicated degeneracies.

### Symbolic and exact coefficients

- For omission $k$, define $M_k$ as the coordinates containing every included label. A proposed filler $T'$ has the same retained faces as $T$ precisely when $\operatorname{supp}(T'-T)\subseteq M_k$. Equality of supports is a stronger diagnostic, justified for the Moore filler of a tensor of distinct independent indeterminates because unseen variables cannot occur in it. Preserve the documented exact-change diagnostic where promised. Distinguish it explicitly from filler validity on arbitrary data. Compare indices and simplified differences, never stringified values. Check the supplied retained faces too.
- For `(2,2)` and $k=1$, $M_1=\{(0,0),(0,1),(1,0)\}$. Starting with four copies of $x$, changing only $(0,0)$ preserves the horn but gives proper containment. Changing $(1,1)$ violates the horn. Test all three allowed positions changed, unchanged zero entries, expressions simplifying to zero, raw NumPy arrays and both symbolic wrappers. Keep quiet calls silent, expose optional diagnostics, and run the actual Sage paths when available.
- Document and test the existing in-place `simplify` and `subs` semantics, return value and copy isolation. Address silent empty LaTeX for vectors and higher orders using a documented representation or an explicit unsupported-rank error. Reject unknown initialization modes even on empty storage. Check which helpers return the CoCalc subclass and which belong to the base Sage interface. Preserve documented display methods and return types.
- Align `homology` with `ExactField` on exact integers, accepted rational inputs and prime moduli, including NumPy and SymPy integers and supported Sage types when available. Reject Boolean indices, composite moduli, invalid omitted faces, inexact coefficients and denominators divisible by the prime. Preserve Boolean tensor coefficients where documented. Give `ExactField.matmul` a public shape error. In `rank_shifted` normalize exact indices, preserve exact coefficients and zero-division errors, and return `NotImplemented` for unsupported scalar operations so reflected methods can run.
- Keep the public ambient coordinate system. For the path $0$–$1$–$2$ in that order, degree two has labels `((1,2),(2,1))`. The absolute generator column is $(2,2)^T$ over $\mathbb Q$ and zero modulo two. The latter lift has size $2\times0$ and the generator matrix $2\times1$. The rational Betti tuple is `(0,0,0)` and the binary tuple `(0,1,0)`. Check `ambient_bases`, `tensor_bases`, lifts, representatives, realization, kernel inclusion and quotient comparison. Do not delete zero rows. Record duplicate normalized-image evaluation for later performance work.

## 7. Documentation and remaining audit items

Update the guides with their corresponding changes. Reconcile the README export list with the actual lazy exports and full module paths. Cover cuts, probes, per-axis cyclic operations, network diagnostics and the five omitted research links identified in audit M6. Check the documentation index, experiment catalog, chapter guides, notebooks' documented invocation paths, anchors and the full relative script paths in metadata tests. Keep public surface changes separate from merely documenting a module.

- Run `python -m experiments.arithmetic_tensor_geometry.run_atg --json` from the installed checkout. I reproduced 33 records, comprising 32 computations plus `boundary_orbit`. Also test the documented chapter selections and occupancy module commands. A file using package-relative imports can legitimately require `python -m`. Verify the advertised command before changing imports.
- In `docs/experiments/arithmetic_tensor_geometry/errors.md` link to [quadratic transfer](../experiments/arithmetic_tensor_geometry/places.md#quadratic-transfer). For integral tensors $A,B$ let $T^\pm=A\pm\sqrt2 B$. If $T^+$ approximates $Y$ and $V$ approximates $T^-$, then

$$
Y=-V+2A+\big[(Y-T^+)+(V-T^-)\big].
$$

The trace $2A$ is even. The triangle inequality bounds the bracket by the sum of the two error norms. The example has trace $6728Y$, $V=6727Y$ and exactly cancelling residuals. Explain this special cancellation separately from the general bound. The Chapter 8 rank-one example illustrates the cost in denominators. Check theorem references and the stated divisibility hypotheses before generalizing.

- Give each remaining item in [the audit](CODE_AUDIT_2026-12-19.md) a disposition with evidence. Cover bounded imports of edited scripts, the Petersen permutation group, Curtis assertion, script usage paths, module entry points, repeated seed resets, global randomness, redundant calculations and unused imports. Distinguish a defined `main` from a call executed at import. Preserve reproducibility and avoid launching heavy sweeps in an import test. Check the migration script's status without running it or deleting it. Document deferred work and optional dependency limitations.
- **Batch 4 owns the ten pre-existing full-package mypy diagnostics, expanded CI policy, broad packaging and dependency changes, and performance work.** Track diagnostics by file and kind. Allow incidental fixes caused by the assigned functional work. Add no new errors or blanket ignores. Keep the current wheel checks. Record coverage gaps for top-level imports, metadata and optional integrations. Do not move SciPy or change CI in Batch 3.

## 8. Evidence, commits and remote handoff

At both `BASE` and the tested implementation run the WSL2 guide's installation, full test and quality commands, plus the following checks. Record each result individually, including expected baseline failures.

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

Run focused regressions, metadata and link tests, edited examples and the separate Dask and NetworkX checks. Rerun the full suite after library changes. Use fixed seeds and state what actually ran. Report unavailable Python versions or SageMath explicitly. Reconcile discrepancies with the Batch 2 baseline of 880 passes, 19 skips and 159 passing subtests on Python 3.13.5.

For each revision build a fresh wheel and test that same file in fresh core and Dask environments outside the checkout using the [isolated wheel procedure](wsl2_development.md). Verify `pip check`, wheel digest and size, Dask absence in core, actual `-I` imports and origins of all six adapters, both finite-difference examples, the core missing-Dask diagnostic and optional nontrivial sets. Run the optional example. Check the tables and results as well as exit codes. Use the [Batch 2 probes](Gemini4-Nano-Batch2.md#7-verification-at-baseline-and-at-the-final-implementation) as needed.

After committing the implementation, tests and docs, record `TESTED=$(git rev-parse HEAD)`. Replay the full suite from a clean detached worktree at `TESTED` with a fresh `-e '.[dev]'` installation. Verify the prefix, import path and clean status before and after. Review `git diff "$BASE" "$TESTED"` against each criterion. If the implementation changes, refresh `TESTED` and repeat verification.

Write `docs/development/Gemini4-Nano-Batch3-Report.md`. For each issue provide revision, function, exact witness, expected and observed behavior, disposition, changed files, test names and documentation impact. Include commands, versions, seeds, rank and tolerance choices, graph totals and timings, all test totals and skip reasons, wheel evidence, changed numerical outputs, remaining diagnostics and unresolved questions. Distinguish independent references from comparisons that share production code. Use complete runnable examples with working directories. Do not commit environments, credentials or raw run output.

Commit only the report in the last commit. Execute each command after the preceding one succeeds. Inspect the log, diff and status before pushing. If upstream advanced, preserve the local work, integrate safely, retest and update the report. Never force-push.

```bash
git add docs/development/Gemini4-Nano-Batch3-Report.md
git diff --cached --stat
git commit -m "Report Batch 3 mathematical and software verification"
REPORT=$(git rev-parse HEAD)
git fetch origin main
git status --short --branch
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

Send Florian the full baseline, tested, report and verified remote SHAs, GitHub links for both submitted revisions, a brief result and any blockers. If the push fails, retain the commits and explain the failure. Stop for coordinator review before Batch 4. Pull the next assignment from GitHub.
