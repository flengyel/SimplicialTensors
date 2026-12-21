# Gemini 4 Nano · Batch 8 · Lambda-algebra cycles and benchmark bounds

**Verify the low-filtration classes used in the sphere comparison, and close the specific gap in the benchmark evidence identified in the [Batch 7 review](Gemini4-Neon-Batch7-Review.md).** Make separate topic commits. Work through testing, documentation, report, push and remote verification. Stop before Batch 9.

The [previous assignment](Gemini4-Neon-Batch7.md) and [report](Gemini4-Neon-Batch7-Report.md) retain their historical filenames. Use the same GitHub handoff for Nano. Read [AGENTS.md](../../AGENTS.md), [GUIDELINES.md](../../GUIDELINES.md), the [WSL2 guide](wsl2_development.md) and [CI](../../.github/workflows/ci.yml).

## 1. Pin a working baseline in WSL2

Use Bash at the root of `flengyel/SimplicialTensors`. Inspect the origin URL first. Preserve any work in progress. Run the blocks in order with failures visible. On a dirty, diverged or unexpected branch, stop before changing it. Resolve the cause or use a clean checkout of the same remote.

```bash
set -euo pipefail
ROOT=$(git rev-parse --show-toplevel)
cd "$ROOT"
git remote get-url origin
git status --short --branch
test -z "$(git status --porcelain)"
test "$(git branch --show-current)" = main
git fetch origin main
git pull --ff-only origin main
BASE=$(git rev-parse HEAD)
test "$BASE" = "$(git rev-parse origin/main)"
git merge-base --is-ancestor 97471ec9a7e3a0b41a4d14528e37cedf921f6008 "$BASE"
git log --oneline 97471ec9a7e3a0b41a4d14528e37cedf921f6008..HEAD
git rev-parse HEAD
```

Confirm that this assignment is present at `BASE`. Account for intervening changes. Check any existing ignored `.venv` per the guide. If absent, create it with `python3 -m venv .venv`. Activate it with `. .venv/bin/activate`, run `python -m pip install -e '.[dev]'` and verify the prefix, executable, tool launchers, versions, import origins and `pip check`. Keep Dask, NetworkX and SageMath outside the core environment. **Before editing**, run §4 at `BASE`, reproduce the §2 examples, and run the original chart comparison with the pinned data. The baseline is a measurement. Investigate discrepancies instead of changing expected totals.

## 2. Check what a measured peak must dominate

Limit this change to the [driver](../../experiments/integer_linalg_benchmarks.py), its [tests](../../tests/test_integer_linalg_benchmarks.py) and [guide](../experiments/integer_linalg_benchmarks.md). Keep the algorithms, observer, measurement windows, worker protocol and result schema intact.

Use `build_dense_cases((3,), (1,))[0]`, which gives $A=(3)$. Call `measure_growth` with the observer comparison enabled. Confirm the original record passes, then deep-copy it for each single-field mutation. First reproduce the accepted contradictions on `BASE`. Use a disposable local worker for CLI tests.

| Routine | One change at a time | Reason to reject |
| --- | --- | --- |
| `integral_kernel` | `peaks.working` set to 0 or 1 | The input already needs 2 bits |
| `integral_kernel` | `peaks.right` set to 0 | The initial transform is $(1)$ |
| `column_hnf`, `smith_normal_form` | `finals.form` or `finals.right_transform` set to 99 | The measured working and right peaks are 2 and 1 |
| Either applicable transform | A measured inverse final above its measured peak | The observer includes its last value |

For a matrix $X$, let $b(X)$ be the maximum bit length of its absolute entries, zero for an empty or zero matrix. Use the requested input and shape, including when a matrix has zero rows. For a matrix of shape $m\times n$ let the left and right transform dimensions be $m$ and $n$, respectively. Apply the following checks to completed growth and probe records.

- The working peak is at least $b(A)$. A zero input stays zero. Every observed transform or inverse starts at an identity. Its peak is positive in positive dimension and zero in dimension zero.
- The Hermite or Smith form fits the working peak. Every available transform or inverse final fits its own observed peak. A returned unimodular matrix in positive dimension has positive bit length. The form is nonzero exactly when the rank is positive.
- In both historical kernel algorithms the returned columns belong to the right transform $V$. Require `finals.form == finals.kernel` and $b(K)\leq\mathrm{peak}(V)$. This length is positive exactly when $z=n-\operatorname{rank}_{\mathbb Q}A>0$. For $0_{3\times4}$ and the $0\times3$ input, a kernel basis needs one bit while the working peak is zero. Keep both valid. Cover $3\times0$, $0\times0$, full column rank and positive nullity.
- Keep `null`, `"unknown"` and 0 distinct. Compare only observed quantities. Preserve the older Smith kernel's left transform and unavailable inverse peaks. With a bit limit, a completed observed peak cannot exceed it. At a genuine bit stop preserve the first excess and the partial observations, including an input stop before any identity is sampled. Retain timeout, memory and arithmetic-failure semantics. Never infer a missing verification.

Require `worker_reply_validation`, `worker_error`, no positive verdict, correct totals and exit 1 on a contradictory reply. Cover a mixed run with good siblings, an actual probe reply, saved output and `--no-write`. Keep existing timing, observer, primitive-kernel and source-identity tests passing. Correct the guide's distinction between a UTF-8/JSON parse error and a valid decimal $10^{400}$ rejected during timing validation. Document the inequalities and the limit of these checks. A parent cannot reconstruct an entire unreported execution from peak values.

## 3. Compute the low-filtration classes independently of the CSV labels

The [sphere comparison](../../experiments/sphere_adams_comparison.py) checks finite inputs to the [five-group calculation](../research/unstable_sphere_groups_at_two.md). A chart label can omit terms of a cycle. Give the reader a reproducible check of that distinction. Keep the current command, pinned hashes and five output decompositions working. Add an offline calculation callable from tests, and run it as part of the chart comparison. No new installed API, dependencies or network access from tests.

### Chain calculation

Use the full mod-two lambda complex for $S^n$. A word $(i_1,\ldots,i_f)$ indexes an ordered monomial of stem $s=\sum i_j$ and filtration $f$. All indices are nonnegative, $i_1\le n-1$ and $i_{j+1}\le2i_j$. Include even and zero endings. The empty word occurs only at $(s,f)=(0,0)$. Reuse `admissible`, `reduce_word` and `d1` in [baer_integral_lambda.py](../../experiments/baer_integral_lambda.py). Its `ordinary_basis` restricts the last index and is inappropriate for this calculation. Preserve both file and module invocation and import safety. Avoid path mutations and broad import exceptions.

For each row below form the two differentials
$$
C_n(s+1,f-1)\xrightarrow{D_-} C_n(s,f)\xrightarrow{D_+} C_n(s-1,f+1).
$$
Use the derivation
$$
d\lambda_i=\sum_{j=1}^{\lfloor i/2\rfloor}
\binom{i-j}{j}\lambda_{i-j}\lambda_{j-1}.
$$
For $e\ge0$ straighten $(a,2a+1+e)$ to the sum of $(a+e-k,2a+1+k)$ with coefficients $\binom{e-k-1}{k}$ for $0\le 2k<e$. The empty sum for $e=0$ is zero. Combine equal terms by XOR before encoding coordinates. Verify membership in the stated bases, $D_+D_-=0$ on every incoming basis word, and both ranks by exact elimination over $\mathbb F_2$. Keep expected values in tests or checks separate from the computation.

| $n$ | $s$ | $f$ | Source | Middle | Target | Rank $D_-$ | Rank $D_+$ | $\dim E_2$ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 29, 30, 31 each | 19 | 3 | 14 | 80 | 272 | 13 | 66 | 1 |
| 27 | 21 | 3 | 15 | 97 | 362 | 14 | 82 | 1 |
| 10 | 34 | 4 | 27 | 470 | 3367 | 27 | 443 | 0 |
| 11 | 34 | 4 | 39 | 587 | 3894 | 39 | 548 | 0 |
| 14 | 34 | 4 | 85 | 902 | 5138 | 83 | 818 | 1 |
| 15 | 34 | 4 | 100 | 990 | 5451 | 97 | 892 | 1 |
| 16 | 34 | 4 | 114 | 1070 | 5723 | 110 | 958 | 2 |

Also check that stem 34 has zero $E_2$ dimension in filtrations 1 through 3 on all five indicated spheres. Bound the work to these degrees and the adjacent groups required for the differentials.

### Representatives and maps

Write $u=(5,7,7)$, $v=(7,7,7)$, $a=(13,7,7,7)$, $b=(7,9,11,7)$, $z=a+b$ and $t=(15,5,7,7)$. Compute the following identities and prove nonvanishing modulo the incoming image by rank increase.

- $du=dv=dt=0$ and $da=db=(7,5,7,7,7)\ne0$. Thus $dz=0$. The single word $a$ must fail the cycle test.
- $u$ generates the indicated quotient for $n=29,30,31$, and $v$ for $n=27$. The class of $z$ generates the indicated quotient for $n=14,15$. Adjoining $z,t$ together must raise the incoming rank on $S^{16}$ from 110 to 112. Test that a boundary and a repeated generator fail as extra independent classes.
- Suspension includes words by increasing the first-index bound. The algebraic Hopf map $H_n$ removes a leading $n-1$ and annihilates the other admissible words. Its target has sphere index $2n-1$, stem $s-(n-1)$ and filtration $f-1$. Check compatibility with the differential on the relevant source and middle bases and compute the images modulo boundaries. Require $H_{14}z=v$, $H_{15}Ez=0$, $H_{16}E^2z=0$ and $H_{16}t=u$. At $S^{16}$ verify that the image of suspension is the one-dimensional kernel of $H_{16}$ in this bidegree.

### Comparison and documentation

Follow the [chart guide](../experiments/sphere_adams_comparison.md) to fetch the seven files from [the pinned revision](https://github.com/jfbaer/adams-ehp/tree/765bf2f13b8022a7e3c016ba419d778b9a8901df/charts/data) into a temporary directory. Verify the existing blob IDs before consuming rows. The present `read_chart` filter omits stem 21. Include the necessary $S^{27}$ data and verify the actual target row. Keep the existing readers compatible.

- Compare the computed $E_2$ dimensions with chart multiplicities. On each of pages 2 through 8 check `14_34_4` suspends to `15_34_4` and then `16_34_4_0`. Check the Hopf targets `27_21_3` from `14_34_4` and `31_19_3` from `16_34_4_1`, and the empty Hopf entries on `15_34_4` and `16_34_4_0`.
- Check the $E_8$ stem-34 minima for spheres 10, 11, 15, 16 are respectively 6, 6, 4, 4. Retain the $S^{29}$ stem-19 filtration list $3,9,10,11$ and the existing late-differential checks. Explain why source filtration at least 4 and page at least 9 require target filtration at least 13. The remaining target possibilities use the stem-33 table and suspension comparisons.
- Include small, synthetic, offline regressions that change a map, omit a target, collapse two classes or change a minimum. Exercise the hash rejection on a temporary file. A disabled assertion must never produce a success message. Test `python -O`. Run both `python experiments/sphere_adams_comparison.py "$charts"` and `python -m experiments.sphere_adams_comparison "$charts"` with the real data outside pytest.
- Update the chart guide with the definitions, rank table, representatives, proof of the map statements and commands. Link the [first differential conventions](../experiments/baer_integral_lambda.md) and original sources. Explain that $H_{16}$ determines the nonzero coset of $t$ modulo the suspended line. The same Hopf image occurs for $t+E^2z$. Avoid attributing a particular chain representative to the exporter without further evidence. Distinguish an $E_2$ computation, later chart data and the separate topological extension proof. Do not infer survival, a homotopy order or a new sphere-group result from the word calculation alone.

Prefer extending the existing experiment and [tests](../../tests/test_sphere_adams_comparison.py). Keep the [catalog](../experiments_catalog.md) accurate. If a separate experiment is needed, include its own guide and catalog entry. Keep downloads, generated matrices and raw runs out of Git. Leave `src/`, packaging, CI, notebooks, archived results, manuscripts, research notes and earlier assignments, reviews and reports untouched.

## 4. Verify the actual revisions

At `BASE` and at the final committed implementation `TESTED`, log `git rev-parse HEAD` and clean status immediately before and after each run. Run the following in the core environment.

```bash
python -VV
python -m pip check
python -m pytest -o addopts='' -q -ra
ruff check src tests --select F,E9
ruff check experiments/integer_linalg_benchmarks.py experiments/sphere_adams_comparison.py --select F,E9
mypy --ignore-missing-imports src/simplicial_tensors
bandit -q -r src/simplicial_tensors -ll
```

At each revision follow the WSL2 guide's bounded Dask/NetworkX selection in a separate environment. Build one fresh wheel per revision, record size and SHA-256, and install the same wheel into two new environments. Outside the checkout run `pip check`, `python -I` wheel smoke in matching core and optional modes, opposite-mode negative controls and optional `horn_map_reduce`. Compare with the previous core 1,025 passes, 25 skips and 186 subtests, and optional 60 passes and two deselections. Explain the new counts and every changed skip.

Commit tests, implementation and guides by topic. Set `TESTED=$(git rev-parse HEAD)` on clean `main` before final verification. Repeat the full core tests, quality checks and both chart commands in a fresh detached worktree at that exact SHA with its own editable dev environment. Check prefix, import origins and cleanliness. If SagePod is running, repeat the [nine-file archive procedure](wsl2_development.md#optional-sagemath-replay-with-sagepod) at `TESTED` with `REV="$TESTED"`, `export PYTHONPATH="$work/src:$work"` inside the container, and `/sage/sage -python` with pytest's `-p no:faulthandler`. Otherwise record unavailability. Keep Sage counts separate.

For the benchmark change, use the clean `TESTED` driver and the [Batch 6 historical worktree procedure](Gemini4-Neon-Batch6.md#5-verify-the-changes-and-repeat-the-matched-comparison). Keep the two pinned implementation IDs, distinct environments, `--expected-impl-rev`, sizes, seeds and observer checks. Use fresh paths and `b8_` tags. For smoke, nullity and dense use `--skip-timing` in place of `--warmup 1 --repeats 3`. Run the two adopted bounded Hermite probes unchanged. Verify all 120 growth records and both probes, including provenance, limits and the inequalities in §2. Compare deterministic results with Batch 7. Check the ordinary timing path through the tests. No speed claims, new algorithm trials or large control probes.

## 5. Commit the evidence and verify the handoff

Generate each full SHA from Git. Match topic subjects and paths with `git log --reverse --format='%H %s' "$BASE..$TESTED"` and `git diff --stat "$BASE" "$TESTED"`. Use the revision actually tested. After any implementation amendment, repin and repeat final verification. Do not attribute an earlier run to a later commit.

Write `docs/development/Gemini4-Nano-Batch8-Report.md`. Include the baseline and tested SHAs, topic commits, versions and exact commands, before/after witnesses and test names, computed ranks and map images, chart revision and hashes, regression controls, benchmark and wheel evidence, separate test counts, deviations and open questions. Distinguish facts checked locally, values taken from the literature and hosted results. The report's own commit ID belongs in the relay after the commit.

```bash
report=docs/development/Gemini4-Nano-Batch8-Report.md
test "$(git rev-parse HEAD)" = "$TESTED"
python -m pytest -q tests/test_documentation_links.py tests/test_package_metadata.py
git add -- "$report"
test "$(git diff --cached --name-only)" = "$report"
git diff --cached --check
git commit -m "Report Batch 8 sphere and benchmark verification"
REPORT=$(git rev-parse HEAD)
test "$(git rev-parse HEAD^)" = "$TESTED"
test "$(git diff --name-only "$TESTED" "$REPORT")" = "$report"
git diff --check "$BASE" "$REPORT"
git diff --stat "$BASE" "$REPORT"
test -z "$(git status --porcelain)"
git fetch origin main
test "$(git rev-parse origin/main)" = "$BASE"
git push origin HEAD:main
git fetch origin main
git merge-base --is-ancestor "$REPORT" origin/main
git rev-parse HEAD origin/main
git ls-remote origin refs/heads/main
git show "origin/main:$report" | cmp - "$report"
sha256sum "$report"
git status --short --branch
```

If upstream advances before push, inspect the new commits, integrate safely, update SHAs and refresh the affected evidence. Never force-push. Clean up only temporary resources created for this assignment. Relay full commit and comparison links, verified remote SHA, report hash, test outcomes, limitations and decisions needed. Check Actions by exact SHA where available. Distinguish a queued or running job, no separate run and an unchecked status. Stop for coordinator review.
