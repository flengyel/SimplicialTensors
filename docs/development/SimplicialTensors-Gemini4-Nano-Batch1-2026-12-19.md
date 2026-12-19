# Gemini 4 Nano · SimplicialTensors · WSL2 · 19 December 2026

Establish a reproducible development environment, record the unmodified baseline, then implement and document the four Batch 1 items below. **Pull assignments from `origin/main`. Commit and push verified changes, tests, documentation and the evidence report to `main` in [flengyel/SimplicialTensors](https://github.com/flengyel/SimplicialTensors).** Florian relays the commit links and any open questions. The mathematical coordinator reviews the remote commits and pushes the review and next assignment under `docs/development/`.

**If Batch 1 is already in progress**, preserve the working tree and the original baseline SHA. Fetch `origin/main` and read this revision with `git show origin/main:docs/development/SimplicialTensors-Gemini4-Nano-Batch1-2026-12-19.md`. Continue from the last verified step. Integrate the updated instructions before the final checks and push.

Read the [code audit](CODE_AUDIT_2026-12-19.md) pushed in `3c0c792`. It now reports a Python 3.13.5 `.venv` run at `4725f8f` with 787 passes and 19 skips. Retain applicable evidence with its original SHA and complete any missing checks, including isolated wheel imports. This assignment governs scope, order and delivery where the audit suggests other batches or pull requests. **Complete §§1–3 on unchanged sources before any corrective edit, including packaging edits.** Run the §5 witnesses on that same baseline. Once recorded, proceed directly to §4 and the Batch 1 changes.

## 1. Identify the checkout and verify the interpreter

Use Bash in WSL2. Run setup commands in order, checking each exit status before relying on its result. From the repository root, record the starting branch, SHA, local changes and upstream state.

```bash
REF=4725f8f876155386bd5cac209974cb91e6738334
git status --short --branch
git rev-parse HEAD
git fetch origin main
BASE=$(git rev-parse origin/main)
test "$BASE" = "$(git rev-parse FETCH_HEAD)"
echo "$BASE"
git rev-list --left-right --count "$REF...$BASE"
git log --oneline "$REF..$BASE"
git diff --stat "$REF" "$BASE"
```

For a new run, use `git pull --ff-only origin main` on a clean local `main`. If there are local changes, unrelated commits or divergent histories, preserve them and start a separate worktree at `$BASE`. Record the worktree path and confirm `HEAD` equals `$BASE`. Read `AGENTS.md`, `GUIDELINES.md`, `README.md`, `pyproject.toml` and `.github/workflows/ci.yml` there. Inspect relevant intervening changes before proceeding. The original reference is the revision used for the coordinator’s spot checks. [GitHub Actions run 143](https://github.com/flengyel/SimplicialTensors/actions/runs/50534612375) passed quality, three Python test jobs and wheel testing. Report local results separately.

Inspect any existing `.venv/pyvenv.cfg`, `.venv/bin/python`, its version, prefixes and pip path before using it. Check for system packages and stale editable installs. Prefer a clean Linux Python 3.12, minimum 3.10. If an existing environment is broken, contaminated or points elsewhere, leave it intact and use a clean worktree. Do not install into system Python. If venv support is missing, identify the matching Debian/Ubuntu venv package and resolve the prerequisite within available permissions.

```bash
ROOT=$(git rev-parse --show-toplevel)
cd "$ROOT"
unset PYTHONPATH PYTHONHOME
git check-ignore -v .venv/bin/python
# Select python3.12 explicitly if appropriate.
if [[ ! -e .venv && ! -L .venv ]]; then
  python3 -m venv .venv
fi
. .venv/bin/activate
python -VV
python -I - <<'PY'
from pathlib import Path
import sys
print(sys.executable, sys.prefix, sys.base_prefix)
assert sys.version_info >= (3, 10) and sys.prefix != sys.base_prefix
assert Path(sys.prefix).resolve() == Path(".venv").resolve()
PY
python -m pip --version
python -m pip install --upgrade pip
python -m pip install -e . pytest ruff mypy bandit
python -m pip check
python -m pip list
python -m pip freeze --all
command -v python pytest ruff mypy bandit
python -I - <<'PY'
import sys
from pathlib import Path
from importlib.metadata import version
import numpy, scipy, sympy, pytest, simplicial_tensors
root = Path.cwd().resolve()
print(simplicial_tensors.__file__)
assert Path(simplicial_tensors.__file__).resolve().is_relative_to(root / "src")
for name in ("numpy", "scipy", "sympy", "pytest", "ruff", "mypy", "bandit", "SimplicialTensors"):
    print(name, version(name))
PY
```

Require pip and the four tool launchers to resolve inside that environment. Keep the version inventory with the report. Redact credentials from any logs. Use the verified interpreter for all development commands. Pytest adds `src` and the repository root to its search path, so passing tests alone cannot establish that installation worked.

## 2. Run the unmodified suite and CI checks

Record each command, interpreter, exit status and result independently. Capture pass, fail, error, skip and xfail counts with reasons. If quiet output hides totals, repeat with `python -m pytest -o addopts='' -q -ra`. Separate installation failures, collection errors, exceptions during tests, assertion failures and optional skips. Preserve the first failing traceback for each distinct cause.

```bash
python -m pytest -q
ruff check src tests --select E9,F821,F822,F823
mypy --ignore-missing-imports --follow-imports=skip \
  src/simplicial_tensors/{__init__,tensor_ops,cyclic_tensor_ops,chain_complex,hypergraph_homology,tensor_chain_complex,chain_maps,kernel_sequences}.py
bandit -q -r src/simplicial_tensors -lll
```

Follow the fetched workflow if it changed. Run the quality and wheel jobs on 3.12 where available. Replay the test matrix on 3.10, 3.11 and 3.12 in separate environments using each interpreter's `python -m pip install --upgrade pip`, `python -m pip install -e . pytest` and `pytest -q`. Identify unavailable versions, commands attempted and reasons. Claim only the versions actually run.

## 3. Test the installed wheel outside the checkout

Build into a new empty directory on every run. Use a fresh environment with only the wheel and its direct and transitive runtime dependencies, apart from bootstrap tools. Install the wheel with dependency resolution. Before installing Dask or other extras, run the existing smoke script and **actually import each of the six modules**, even if a previous check fails. Keep the smoke script at its original path so its checkout check remains meaningful.

```bash
W=$(mktemp -d /tmp/simplicial-wheel.XXXXXXXX)
python -m pip wheel --no-deps --wheel-dir "$W/dist" .
sha256sum "$W"/dist/*.whl
python -m venv "$W/env"
P="$W/env/bin/python"
"$P" -m pip install "$W"/dist/*.whl
"$P" -m pip check
"$P" -m pip list
```

After a successful installation, use a shell that continues through failed probes and records their exit codes. Run from the same shell as above.

```bash
(
  set +e
  cd "$W" || exit 1
  "$P" -I -c 'from importlib.util import find_spec; assert find_spec("dask") is None'
  echo "Dask absence check $?"
  "$P" -I "$ROOT/tests/wheel_smoke.py"
  echo "wheel smoke $?"
  for name in cocalc_compatible_tensor_ops homology_basis_dask \
      homology_basis_with_degeneracy_check_dask finite_difference_analysis \
      finite_difference_analysis_horn_invariance horn_map_reduce
  do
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
    echo "import $name $?"
  done
)
```

Read each status, since the final shell status does not summarize the checks. The first three adapters must import with core dependencies, despite two names ending in `_dask`. The last three analysis helpers can encounter direct or transitive Dask imports at this revision. Record the actual dependency and traceback per module for Batch 2. A missing optional dependency there does not invalidate an otherwise isolated baseline. Keep Dask out of the core installation.

**Decision to proceed.** Require a working project `.venv`, verified imports and pip consistency, an executed suite, CI results or explicit matrix gaps, a clean wheel installation, the smoke result and all six import attempts. Confirm the working tree has no source changes and run all §5 witnesses before editing. Resolve setup problems and repeat the affected checks. Preserve reproducible baseline failures as evidence. If setup prevents execution or collection, complete independent checks and return the exact blocker if it persists. Never count a blocked run as a pass.

## 4. Make development installation repeatable

If still absent, add this optional dependency group in `pyproject.toml`. Retain the existing runtime requirements and Python support.

```toml
[project.optional-dependencies]
dev = ["pytest", "ruff", "mypy", "bandit"]
```

Verify the following in a second, empty environment. Repeat the interpreter and import checks from §1 using the new prefix. Preserve the original baseline.

```bash
DEV=$(mktemp -d /tmp/simplicial-dev.XXXXXXXX)
python -m venv "$DEV/env"
(
  . "$DEV/env/bin/activate"
  python -m pip install --upgrade pip
  python -m pip install -e '.[dev]'
  python -m pip check
  python -m pip list
  python -m pytest -q
)
```

Run the quality commands there too. Require a successful clean `.[dev]` installation, pip check and tool verification before changing library code. Compare the results and resolved versions with the bootstrap run. Document both ordinary and developer installation in `README.md`. Put the WSL2 procedure, interpreter checks, CI commands, isolated wheel test and recovery steps in `docs/development/` and link them from `docs/README.md`. Verify the documented commands. Keep `.venv`, build products, caches and machine-specific inventories out of Git. The reference already ignores `.venv`.

## 5. Batch 1 corrections

Record the exact input and the before-and-after results for each witness. Add a focused regression that fails for the intended reason on the old code, then make the smallest justified change and rerun it. If the behavior already meets the contract, document that evidence and leave the implementation alone. Distinguish new validation requirements from defects in previously specified behavior.

The coordinator ran the following spot checks on selected source modules at `4725f8f` with Linux Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0 and SymPy 1.14.0. Reproduce them in WSL2 and investigate differences.

| Item | Independent observation before changes |
| --- | --- |
| 5.1 | Four of eight cases raised `IndexError`, all with the longer presentation on the left. |
| 5.2 | Python integers and fractions raised `AttributeError` at `as_ordered_terms` in both modes. SymPy entries and both matching controls gave the expected results. |
| 5.3 | Cut zero produced a spurious term, duplicate cuts caused `RuntimeError` and the negative inverse cut yielded `[(3,)]`. The valid large coefficient was rejected. |
| 5.4 | Both incompatible reductions raised `ValueError("Targets lie outside the basis column span.")`. The compatible controls passed. |

### 5.1 Quotient lifts with trailing zeros · finding 4

Use `lift_quotient_isomorphism` in `chain_maps.py`, `tests/test_chain_maps.py` and `docs/api/kernel_sequences.md`. Two based complexes that differ only in trailing zero degrees represent the same source. Exercise the singular Fitting branch with maps **between the two presentations**. Endomorphisms stored on just one side can hide the indexing problem.

```python
import sympy as sp
from simplicial_tensors.chain_complex import ChainComplex
from simplicial_tensors.chain_maps import (
    ChainMap, identity_chain_map, lift_quotient_isomorphism,
)

def lift_case(m, reverse, automatic):
    C = ChainComplex((2, 0), (sp.zeros(0, 2), sp.zeros(2, 0)), modulus=m)
    D = ChainComplex((2,), (sp.zeros(0, 2),), modulus=m)
    Q = ChainComplex((1,), (sp.zeros(0, 1),), modulus=m)
    L, R = (D, C) if reverse else (C, D)
    row = (sp.Matrix([[1, 0]]),)
    left, right = ChainMap(L, Q, row), ChainMap(R, Q, row)
    phi = identity_chain_map(Q)
    a = ChainMap(L, R, (sp.diag(1, 0),))
    b = ChainMap(R, L, (sp.diag(1, 0),))
    assert not a.is_isomorphism() and not b.is_isomorphism()
    kwargs = {} if automatic else dict(forward_lift=a, backward_lift=b)
    alpha = lift_quotient_isomorphism(left, right, phi, **kwargs)
    return L, R, left, right, phi, alpha
```

Run all eight combinations of `m in (None, 2)` and the two Boolean flags as separate tests. Check that both supplied lifts commute with their projections. For every result verify the chain equations, invertibility, both inverse identities and $\pi_R\alpha=\phi\pi_L$ over the declared field ($\mathbb Q$ for `None`, $\mathbb F_2$ for `2`). Compare `.matrix(q)` degreewise through the longer presentation, including the zero term. Any commuting automorphism is acceptable.

The products $ba$ and $ab$ can have different storage lengths. Use a common source range for powers, images, kernels, subcomplexes and correction, reading zero-extended components. Respect the allowed length of the returned source endomorphism. Preserve the existing nontrivial Fitting, empty-complex and rejection tests for mismatched sources, nonsurjections, invalid quotient maps, bad lifts and nonprojective sources.

### 5.2 Symbolic horn comparisons · finding 5

Use `symbolic_tensor_ops.py`, `tests/test_symbolic_tensor_ops.py` and `docs/experiments/n_hypergroupoid_conjecture.md`. Construct `T = SymbolicTensor((len(v),), tensor=v)`. Call `T.n_hypergroupoid_comparison(outer_horns=True, allow_degen=True, verbose=flag)` for both flags.

| Exact input | Expected result and reason |
| --- | --- |
| Python integers `(1, 2)` | `False`. Omitting $d_0$ retains the face $d_1T=(1)$ and gives the Moore filler $(1,1)$. |
| `(Fraction(1,2), Fraction(3,2))` and the same pair using `sp.Rational` | `False`. The selected filler repeats the first entry. |
| `(sp.Integer(1), sp.Integer(2))` | `False`, with the same witness as the Python integers. |
| `(1, 1)` | `False`. Both chosen fillers agree, but the degree-one horn kernel is nonzero. |
| `(1, 2, 3)` | `True`. There is one axis and the degree is two. |

Inspect the selected filler directly and verify each retained face. A different valid filler witnesses nonuniqueness. After agreement, the full-module test is `len(shape) < min(shape) - 1`. Preserve the vacuous `True` for inner horns alone in degree one, the default degenerate-boundary filter and the exception for a filler that violates a retained face. Keep computation exact. Count terms only for requested diagnostics after converting supported coefficients to SymPy. Quiet mode must emit nothing. Test the Boolean result directly and update the method docstring.

### 5.3 Ordered cuts and Lie boundary probes · finding 1 and related validation

Use `sphere_cuts.py`, `lie_boundary_probes.py`, their two test modules and the ordered-sphere section of `docs/api/rank_shifted.md`. Check existing callers, including `experiments/curtis_stem38_group_probes.py`.

In degree $q$, a factor is a strictly increasing tuple of cuts in $1,\ldots,q$. A word is an ordered tuple of factors. Empty cut tuples are valid. A cut may occur in several factors. Faces, inverse faces, normalized boundaries and contraction probes require $q\ge1$. Degeneracies allow $q=0$. Face and degeneracy indices run from 0 to $q$ inclusive. In `cut_face_preimages(cuts,q,i)` the input cuts describe a target of degree $q-1$, so the maximum cut is $q-1$.

For degrees, indices and cuts accept exact integers, including NumPy integers and SymPy integers. Reject Python and NumPy Booleans, floats including `1.0` and nonintegral values before conversion, cache lookup or deduplication. Use `TypeError` for invalid scalar types and `ValueError` for invalid ranges, order or multiplicity within a factor. Validate the **entire** word before returning a basepoint or discarding a degenerate input. Call `cut_face((1,),2,1)` first, then try `True` and `1.0` in place of the index. These must fail with or without a warmed cache. Consume iterators inside the exception assertion.

```python
# Each call must raise ValueError independently.
list(contraction_preimages(((0,), (1,)), 2))
list(contraction_preimages(((1, 1), (2,)), 2))
list(cut_face_preimages((-1,), 3, 0))
list(cut_face_preimages((3,), 3, 0))
cut_word_face(((1,), (0,)), 2, 0)
normalized_word_boundary(((2, 1), ()), 3)
```

Test upper endpoints, one beyond them, negative indices, cut zero, empty cuts, repeated and descending cuts and invalid late factors. Retain the following controls.

```python
assert cut_degeneracy((), 0, 0) == ()
assert list(cut_face_preimages((1,), 3, 1)) == [(1,), (2,)]
assert normalized_word_boundary(((1,), (1,)), 2) == {}
assert list(contraction_preimages(((1,), (1,)), 2)) == []
assert list(contraction_preimages(((2,), (1,)), 2)) == [(((1,), (1,)), -1)]
assert cut_word_face(((1,),), 2, 1, normalized=True) == ((1,),)
```

A word missing a common cut represents zero in normalized chains. An individual face can still have a nondegenerate image. Preserve the direct sparse-tensor comparisons and exhaustive inverse-face tests for $q=1,\ldots,5$. Check $\partial^2=0$ by accumulating signed integer coefficients for all one- and two-factor words in degrees 2 through 4, including empty cut tuples (364 words in total). Keep a case with nonzero intermediate terms that cancel.

The `LieBoundaryProbes` constructor takes target degree $q\ge0$, so the source has degree $q+1$. Apply the same cut rules to every choice before forming sets, including in `from_words`. Check a probe containing `(1,)` and `(True,)` as distinct choices. The invalid choice must be rejected even if it compares equal to the valid one. Retain nonempty probes, equal positive weight, nonempty choices and multiplicities. Preserve raw products whose degenerate contributions cancel in linear combinations. Keep the existing expanded-bracket and subtraction tests.

For an evaluator `P` of weight $w$ (the number of factors), require exactly $w$ assignment rows in position order, each of shape `(len(P.alphabet),)`. Test too few, extra, short, long and nested rows separately. Raise `ValueError` for wrong counts or shapes. Detect surplus iterator input with at most one extra read. Reject floats and Booleans even in mixed Python rows before NumPy promotion. Accept exact signed and arbitrary-precision integers, reducing modulo $m$ before narrowing. Keep $2\le m\le128$, including composite moduli. Test 1 and 129 as invalid moduli, and check a seeded `random_row`.

```python
P = LieBoundaryProbes.from_words((((1,), (1, 2)),), 2)
x, y = 2**100 + 3, -7
rows = [[x if c == (1,) else 0 for c in P.alphabet],
        [y if c == (2, 3) else 0 for c in P.alphabet]]
assert P.evaluate(iter(rows), 5) == (3,)
assert P.evaluate(iter(rows), 128) == (21,)
```

Only $d_1$ of the forward word contributes, so the coefficient is $-xy$ modulo $m$. Repeat with `x=3`, `y=-7` and rows of dtype `np.int8` at modulus 128. The result must be `(21,)`.

### 5.4 Compatibility of custom lattice lifts · finding 2

Use `IntegralComplex.base_change` in `integral_tensor_complex.py`, `tests/test_integral_tensor_complex.py` and `docs/api/integral_tensor_complex.md`. The API already requires compatibility at the chosen prime. The reported incompatible input calls for a diagnostic. It supplies no counterexample to tensor-generated homology.

Reduce all matrices modulo the prime $p$. Let $R_q$ be the relation columns in rank $r_q$, $h_q$ the ambient lift and $d_q$ the differential preserving relations. The surjection induced by the lift is

$$
f_q:A_q=\mathbb F_p^{r_q}/\operatorname{im}R_q
\longrightarrow F_q=\operatorname{im}h_q/\operatorname{im}(h_qR_q),
\qquad [x]\longmapsto[h_qx].
$$

Write $a_q$ for the induced differential on $A$. The rule $b_q(f_qx)=f_{q-1}a_qx$ defines the unique differential on $F$ making $f$ a chain map exactly when, for every $q>0$,

$$
a_q(\ker f_q)\subseteq\ker f_{q-1}.
$$

Two preimages differ by a kernel element, so the condition is necessary and sufficient. Surjectivity gives $b^2=0$. The preimage of $\ker f_q$ in the free coordinates is $\ker h_q+\operatorname{im} R_q$. Since $d_q$ preserves relations, the equivalent test on lifts is

$$
h_{q-1}d_q(\ker h_q)\subseteq\operatorname{im}(h_{q-1}R_{q-1}).
$$

Record what the existing kernel-coordinate solve reports. Reuse the exact field operations and the computed kernels. Localize the diagnostic to a failed descent test, for example by checking $b_q f_q=f_{q-1}a_q$ before the inclusion solve. Raise `ValueError` identifying the failed descent, source degree and prime. Preserve unrelated errors. Avoid a second elimination, blanket exception handling or a requirement that reduced lifts be injective.

Use `IntegralComplex(dimensions, (sp.zeros(0,r0), d1), relations=R, lifts=(h0,h1))`. Take `R=None` unless specified. Use explicitly shaped matrices. Write $e_1,e_2$ for the two coordinate columns of $I_2$.

| Data | Required result |
| --- | --- |
| Ranks $(1,1)$, $d_1=h_0=[1]$, $h_1=[2]$ | At 2, raise `ValueError` for failed descent in degree 1. At 3, the comparison is an isomorphism and both complexes are acyclic. |
| Ranks $(2,1)$, $h_0=I_2$, $h_1=[2]$, $R=(e_1,\mathrm{zeros}(1,0))$, $d_1=e_1$ | At 2, accept. The image is a relation. Abstract and fresh homology dimensions are $(1,1)$ and $(1,0)$, with defects $(0,1)$. |
| Same data except $d_1=e_2$ | At 2, raise `ValueError` for failed descent in degree 1. |
| Ranks $(2,2)$, $h_0=h_1=\operatorname{diag}(2,1)$, $d_1=I_2$ | At 2, accept. The kernel and fresh differentials in degree 1 both have rank one. Defects are $(1,1)$. |
| `integral_generated_complex([1,3])` | Retain $d_1=[2]$ and $H_0\cong\mathbb Z/2$. At 2, require abstract $(1,1)$, fresh $(1,0)$ and defects $(0,1)$. |

For each success require `.verify()` and independently check the returned maps over the prime field. Let $i_q$ be the inclusion from `kernel_complex.lifts`, $k_q$ its complex's differential and $f_q$ the actual `comparison[q]`. Check both chain equations $a_qi_q=i_{q-1}k_q$ and $b_qf_q=f_{q-1}a_q$. Check injectivity of $i_q$, surjectivity of $f_q$, $f_qi_q=0$ and addition of dimensions in each degree. With $U_q,V_q$ the abstract and fresh representative matrices, check that every column of $h_qU_q-V_qf_q$ lies in $\operatorname{im}(h_qR_q)$. This identifies the intended map independently of basis choices. Preserve invalid-prime diagnostics and the existing relative tests distinguishing ordinary quotient reduction, fresh generation and the free cone model.

## 6. Preserve these decisions for later batches

**Batch 2 covers notebooks and reproducibility.** Keep the wheel observations. For target `(5,4,3,3)`, use the sorted target `(3,3,4,5)` and start at `(3,3,3,3)`. For a positive shape $a=(a_1,\ldots,a_k)$ with $n=\min_i a_i-1$, a horn misses precisely the coordinates containing all $n$ retained face labels. Inclusion–exclusion gives the count

$$
N(a)=\sum_{j=0}^n(-1)^j\binom nj\prod_i(a_i-j).
$$

The two first moves tie at 62. Increasing coordinate three first gives counts `(50,62,76,90)` and third difference $-2$. Increasing coordinate four first gives `(50,62,74,90)` and $4$. Minimizing `(count, candidate_tuple)` lexicographically selects `(3,3,3,4)` first and gives $4$. The tie is established. A hash-seed explanation requires a controlled reproduction. Leave paths and stored tables unchanged in Batch 1.

**Batch 3 covers broader verification, experiments and documentation. Batch 4 covers performance and CI policy.** Keep the Smith-based kernel implementation unchanged here. If $AV=[0\ H]$ with $V$ integral unimodular and $H$ of full column rank, the columns of $V$ corresponding to the zero block form an integral kernel basis. Indeed, writing $x=V(u,v)$ gives $Ax=Hv$, so a kernel vector has $v=0$ and integral $u$. This proves the algorithmic principle. Any claim about coefficient growth, speed or memory requires matched benchmarks with inputs or seeds, sizes, ranks, timings, peak memory and separate peak bit lengths for working matrices and witnesses. Future acceptance requires both inverse identities, exact equality of lattices, canonical Hermite and Smith conditions and valid homology representatives. Allow different bases.

## 7. Verify and report

Keep setup and each correction separately reviewable. Follow the repository layout. Reuse existing operations and avoid module moves, unrelated rewrites, CI expansion and changes to stored computations. Update public contracts and examples with each fix. Use deterministic inputs. Run the corresponding test file after each change and the full `python -m pytest -q` after library changes. Run all five focused files together at the end.

```bash
python -m pytest -q tests/test_{chain_maps,symbolic_tensor_ops,sphere_cuts,lie_boundary_probes,integral_tensor_complex}.py
git diff --check "$BASE"
git diff --stat "$BASE"
git status --short --branch
```

Keep the original `$BASE` fixed. Repeat the interpreter checks, full suite, CI checks, fresh developer installation and wheel tests on the final tree, using a **new** wheel build and environment. Run every changed documentation example. Inspect the whole diff, including new files, independently against §5. Explain any changed numerical output. Do not weaken tests, suppress failures or silently add optional dependencies. Write the Batch 1 evidence report in `docs/development/Gemini4-Nano-Batch1-Report.md`. Include the following evidence.

1. **Revision and setup.** Give the starting, fetched and tested implementation SHAs, any uncommitted delta, WSL distribution, interpreter paths, package and tool versions, installation commands and the clean dev reinstall result.
2. **Before and after.** Tabulate commands, Python versions, exit codes, counts and skip reasons for the suite, focused tests and CI checks. Give both wheel filenames and hashes, installation paths, pip checks, smoke results and a separate import result for each module. Identify what was blocked, skipped or never run.
3. **One entry per finding.** Give function, smallest executable input, expected result, observed baseline value or exact exception, cause, disposition, changed paths, regression test names and outcomes, documentation and example results. Distinguish reproduced defects, improved diagnostics, additional validation, unreproduced claims and open questions.
4. **Review material.** Identify the implementation commits and changed paths, including tests and documentation. List residual failures, departures from scope and any mathematical questions. Compare with `docs/development/CODE_AUDIT_2026-12-19.md` and account for discrepancies. Distinguish reported findings from verified results.

## 8. Commit, push and verify on GitHub

1. Commit the setup and verified Batch 1 changes in small, reviewable commits, including the corresponding tests and documentation. Stage only intended files. Record the tested implementation SHA in the report. Make a separate report commit with `git add docs/development/Gemini4-Nano-Batch1-Report.md` and `git commit -m "Report the WSL2 baseline and Batch 1 verification"`. The report commit SHA belongs in the handoff message.
2. Fetch `origin/main` again. Inspect `git log --oneline origin/main..HEAD` and `git diff --stat origin/main HEAD`. Confirm that `git merge-base --is-ancestor origin/main HEAD` succeeds and that the outgoing commits contain only the assigned work. If upstream advanced, integrate its changes without losing local work, repeat affected checks and update the report. Never force-push.
3. Push the reviewed commits to remote `main` and verify that the remote contains the report and its implementation ancestors. Run each command only after the preceding one succeeds.

```bash
REPORT=$(git rev-parse HEAD)
git diff --check origin/main HEAD
git push origin HEAD:main
git fetch origin main
git merge-base --is-ancestor "$REPORT" origin/main
git rev-parse origin/main
git status --short --branch
```

Send Florian the GitHub links for the tested implementation and report commits, the verified remote SHA and a brief result with any blockers. If a push fails, preserve the commits and report the error and local SHAs. A local commit alone does not complete the handoff. The coordinator will fetch the remote changes, check the report against the diff and push the review and follow-up assignment. Pull that assignment before beginning another batch.
