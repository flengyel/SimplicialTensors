# Gemini 4 Neon · Batch 5 · Integral kernel verification, benchmark evidence and CI

20 December 2026 · WSL2 · [flengyel/SimplicialTensors](https://github.com/flengyel/SimplicialTensors) · `main`

**Begin Batch 5. Keep the submitted Hermite and Smith algorithms.** Strengthen the independent checks, correct the wheel example and promote both proposed quality checks after a clean baseline. Read the [coordinator review](Gemini4-Neon-Batch4-Review.md), [report](Gemini4-Neon-Batch4-Report.md), [AGENTS.md](../../AGENTS.md), [GUIDELINES.md](../../GUIDELINES.md) and [WSL2 guide](wsl2_development.md).

The coordinator tested centered Smith division separately. It increased the largest bit length across the five tracked matrices in 21 of 40 additional cases. No new pivot or quotient experiment, public API change or change to `src/` is called for. If a library error emerges, isolate the smallest case, preserve it in the evidence and refer the mathematical decision to the coordinator. Continue independent work.

## 1. Reproduce on the unmodified revision

Use a clean WSL2 checkout. Verify the remote URL. Preserve existing local changes and stop a Git sequence on failure.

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
git merge-base --is-ancestor d71a9e3995477dab47b808fffcc2a2256fe235f1 "$BASE"
git diff --stat d71a9e3995477dab47b808fffcc2a2256fe235f1 "$BASE"
unset PYTHONPATH PYTHONHOME
```

Keep `BASE` fixed. Follow the WSL2 guide to verify or create the ignored `.venv`, activate it, install `python -m pip install -e '.[dev]'` and run `python -m pip check`. Confirm the prefix, editable source path with `python -I`, launchers and exact versions. Keep core free of Dask and NetworkX. Install `-e '.[dev]' 'dask[bag]' networkx` in a separate environment. Run §6 before corrective edits and reproduce the review's counterexamples. Preserve the original reports, archived results, notebooks and manuscript.

## 2. Verify the entire integral kernel

Change `experiments/integer_linalg_benchmarks.py`, its [guide](../experiments/integer_linalg_benchmarks.md) and `tests/test_integer_linalg_benchmarks.py` together. Keep the check independent of the algorithm being measured.

Let $A\in\mathbb Z^{m\times n}$, $r=\operatorname{rank}_{\mathbb Q}A$ and $z=n-r$. A candidate $K$ passes precisely when the following checks succeed.

1. Compute $r$ independently in exact arithmetic. Require an exact integer matrix $K$ of shape $n\times z$ and $AK=0$. Reject inexact entries before any coercion. Return a failed check on malformed candidates. Report the input rank independently of the candidate width.
2. Require an integral left inverse, equivalently $\operatorname{im}_{\mathbb Z} K^t=\mathbb Z^z$. One independent test uses SymPy's `hermite_normal_form(K.T) == sp.eye(z)` after the type and shape checks. An equivalent test uses all $z$ Smith factors equal to one over $\mathbb Z$. For $z=0$ require exactly $n\times0$. The empty inverse condition is then automatic.
3. Explain sufficiency in the guide. If $BK=I_z$, the columns are independent and span the rational kernel by dimension. For any integral $x$ killed by $A$, write $x=Kc$ over $\mathbb Q$. Then $c=Bx$ is integral. Conversely a full integral kernel is a direct summand since the quotient is isomorphic to the free abelian group $\operatorname{im} A$. Its basis admits an integral left inverse.

For measured Hermite and Smith results require a valid certificate **for the actual input**. For an input row $(1,0)$ reject the Hermite and Smith certificates of $(0,1)$, even though both rows have the same rank and dimensions. Apply the same checks to every instrumented and timed result outside the timed intervals. Treat observational equality and mathematical correctness separately.

Required tests include the following.

- For $A=(1,0)$ accept $\pm(0,1)^t$. Reject $(0,2)^t$, $(0,1/2)^t$, a floating substitute, $(1,0)^t$, dependent, empty and wrong-sized outputs. The first two bad candidates currently pass.
- For $A=(2,1,1)$ accept $K=[w\ v]$ with $w=(-1,1,1)^t$, $v=(0,1,-1)^t$ and a nontrivial unimodular change of columns. Reject $[(-1,2,0)^t\ (-1,0,2)^t]$, which misses $w$. Include the $(2,3,5)$ example. Preserve the case with incoming column $2w$ and homology $\mathbb Z\oplus\mathbb Z/2$.
- Cover empty rectangles, zero maps, full column rank, tall and wide inputs, exact entries beyond 64 bits and malformed objects. Test a full-rank proper sublattice of a zero map. Keep the existing mutual basis and tampering tests. Check both directions of the comparison without prescribing a particular basis for the benchmark verifier.

## 3. Make the measurements auditable

Keep growth, elapsed time of a bounded probe, uninstrumented routine time and process peak memory distinct. Record the supported platform and units. Do not add timing thresholds to CI.

- For positive rank the kernel basis $K$ has fewer columns than the right transform $V$. Label the kernel's final size separately. Only report final transform sizes actually observed. Use null or an explained unknown otherwise. Preserve separate working, transform and inverse peaks. Test the full-rank seed `20261219` at size 20, where $K$ is empty and the final Hermite right transform has maximum bit length 61. Include all zero-dimensional shapes. Use both shape and digest to identify an input.
- Report whether each verification and observer comparison ran, passed, failed or was skipped. The bounded probe currently sets `check_observer_invariance=False`. Either run the comparison within the limits or state that it was skipped. Mark uncomputed ranks and unavailable peaks as unknown. Report the completed step and first excess when a bit limit is reached. Never relabel an arbitrary worker error as a memory limit. Record whether each requested resource limit was actually applied. Avoid claiming a bound if its installation failed.
- Reject invalid controls before execution, including negative warm-up counts, zero repetitions, nonpositive or nonfinite limits, unknown or empty routine selections and requests that silently perform no work. For example the review's `--repeats 0` invocation must fail clearly. Test the actual process exit status. Fail the CLI on worker or certificate failure or observer disagreement, retaining diagnostic evidence. Distinguish intentional censoring from success and failure in the JSON and document the exit policy. Use tiny fixtures to exercise failure paths.
- Separate generator construction, conversion of an already assembled input, verification and any second observer run. Record the actual scope of the timer. Sample process peak RSS before post-run verification or disclose its inclusion. Retain individual times, medians and units. Run each case and routine in a fresh worker. Check the worker's loaded source revision against the intended revision. A tag alone cannot identify the implementation. Record the driver and implementation paths, revisions, relevant source digests and dirty status. A clean detached worktree is preferable for each measured implementation.

### Matched replay

Use the corrected driver for both [the original benchmark control](https://github.com/flengyel/SimplicialTensors/commit/b6b3bb2ad93ae8e8d7921828f23765fa1a6a261f) and [the adopted implementation](https://github.com/flengyel/SimplicialTensors/commit/ac293d5b2cfb453e8af587beee4f6e9b45a76728). Use separate editable environments. Record how the worker imports were verified. Run the smoke suite, the three reported dense seeds at size 20 and a small matched selection with nonzero nullity. Include the degree-one generator fixture and a wide dependent case. For each completed timing comparison use one warm-up and at least three repetitions. Check the recorded results against the review's bit lengths. On the submitted algorithm replay the bounded 25 and 30 Hermite probes with the earlier seed and limits. Do not run an unrestricted large control.

Report effects on each input, including regressions. The two endpoints compare a combination of changes. Do not infer an isolated timing effect from them. The earlier intermediate timings remain historical observations unless their exact implementations are available. Leave raw outputs under `experiments/results/integer_linalg_benchmarks/runs/`, untracked. Include the exact replay commands and small evidence tables in the report.

## 4. Correct the isolated wheel checks

In `tests/wheel_smoke.py` test these two paths to $(3,3,4,5)$ starting from $(3,3,3,3)$.

| Rule | First step | Second step | Counts | Third difference |
| --- | --- | --- | --- | ---: |
| Minimum of `(count, candidate)` | `(3,3,3,4)` | `(3,3,3,5)` | 50, 62, 74, 90 | 4 |
| Other first-step minimum | `(3,3,4,3)` | `(3,3,4,4)` | 50, 62, 76, 90 | −2 |

Check each path as well as its counts. For each step enumerate all feasible single-coordinate increments toward the sorted target. Verify minimality by directly counting coordinate tuples containing every retained label, here 1 and 2 for omission zero. Require the lexicographic tie rule only on the canonical path. As a negative control reject the old wheel step `(3,3,3,4)` to `(3,3,4,4)`, since 74 is attainable. Preserve the installed examples and both modules' canonical behavior.

Check the requested environment explicitly. The isolated core environment must lack Dask and NetworkX. The optional run must find both. On a nontrivial case require the missing-Dask diagnostic to name the optional dependency and the count-only alternative. Retain direct enumeration of both optional coordinate sets, all 30 manifest and origin checks, missing-file controls, metadata and the 19 lazy exports. Check laziness in a fresh interpreter before importing the full module list. Update the guide and CI invocation together if the test interface changes.

## 5. Promote the clean quality checks

Address exactly the following unused imports. Preserve useful coverage where importing a public symbol is intentional.

- `tests/test_sagemath_compatible_tensor_ops.py` imports `SimplicialException`.
- `tests/test_tensor_ops.py` imports `assert_array_equal`, `permute_tensor` and `random_axis_permutation`.
- `tests/test_tensor_ops_equivariance.py` imports `Tuple`.

Keep the cleanup separate from the workflow change. Once both commands pass, promote `ruff check src tests --select F,E9` and `bandit -q -r src/simplicial_tensors -ll` in `.github/workflows/ci.yml`. Update the WSL2 instructions. Keep full-package mypy, Python 3.10–3.13, optional tests, both isolated wheel environments and read-only contents permission. No broad reformatting, suppressions or dependency changes.

## 6. Verification and GitHub handoff

At `BASE` and the final implementation run the following from the checkout in the verified core environment. Record the five expected baseline Ruff diagnostics. Both broader commands must pass on the submitted revision.

```bash
python -VV
python -m pip check
python -m pytest -o addopts='' -q -ra
ruff check src tests --select E9,F821,F822,F823
bandit -q -r src/simplicial_tensors -lll
mypy --ignore-missing-imports src/simplicial_tensors
ruff check src tests --select F,E9
bandit -q -r src/simplicial_tensors -ll
```

In the optional environment run the bounded CI selection and all new optional tests.

```bash
python -m pytest -o addopts='' -q -ra \
  tests/test_horn_experiment_validation.py tests/test_face_and_horn_experiments.py \
  tests/test_graph_boundary_experiments.py tests/test_experiment_entrypoints.py \
  -k 'not test_weight_256'
```

At both revisions follow the [WSL2 wheel procedure](wsl2_development.md). Build a fresh wheel, record its size and SHA-256, and install that same file in separate fresh core and optional environments outside the checkout. Use `pip check` and isolated `python -I` from outside the checkout. Include the optional `horn_map_reduce` run. Verify edited examples, catalog and links. Reconcile all changes from 958 passes, 25 skips, 186 passing subtests and 60 optional passes on WSL2. State actual SageMath and Python availability. Keep the integral $(1,3)$ and compatible and incompatible lift tests. Chain descent requires $b_qf_q=f_{q-1}a_q$ and exactness alone cannot identify the original ambient map.

Commit tests, driver, guides and CI changes by topic. Set `TESTED=$(git rev-parse HEAD)`. Replay the full suite in a clean detached worktree at `TESTED` with fresh `-e '.[dev]'` installation. Check prefix, import origin, `pip check` and clean status before and after. Review the actual diff. If the implementation changes, refresh `TESTED` and the evidence.

Write `docs/development/Gemini4-Neon-Batch5-Report.md`. Give full baseline, control and tested SHAs. For each issue include function, smallest witness, expected and observed behavior on both revisions, changed paths, test names, disposition and documentation impact. Record commands, versions, measured quantities, individual timings, limits, skipped checks, failures, corrected claims and remaining questions. Distinguish local evidence from hosted CI. Leave past reports unchanged.

Commit the report alone. Inspect the staged paths before committing and the full log and diff before pushing. Stop on Git failures. If upstream advances, preserve local commits, integrate safely, retest and update the report. Never force-push.

```bash
git add docs/development/Gemini4-Neon-Batch5-Report.md
git diff --cached --stat
git commit -m "Report Batch 5 lattice verification, benchmark and CI results"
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

Relay the full `BASE`, `TESTED`, `REPORT` and verified remote SHAs, GitHub links, Actions status by revision, blockers and open questions to Florian. Preserve local commits if the push fails. **Stop for coordinator review before Batch 6. Pull the next assignment from remote `main`.**
