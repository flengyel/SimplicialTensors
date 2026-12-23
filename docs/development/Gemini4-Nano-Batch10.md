# Gemini 4 Nano · Batch 10 · The obstruction to lifting $h_0$-torsion on the 15-sphere

**Prove that on $E_2$ no section of the algebraic Hopf map $H_{15}$ over the line spanned by $[(5,7,7)]$ commutes with right multiplication by $h_0$.** Both lifts of the generator have nonzero first product. One lift has zero second product. Identify the obstruction on the 14-sphere and distinguish it from the connecting class killed by suspension.

Use the full unstable mod-two lambda complex and give exact witnesses. Compare the results with the seven pinned charts only after the calculation. Address the [Batch 9 review](Gemini4-Nano-Batch9-Review.md) findings on chart coordinates, witness inputs and a censored benchmark record. Work in Debian WSL2 through push and remote readback. Stop for coordinator review.

## 1. Baseline and scope

Read [AGENTS.md](../../AGENTS.md), [GUIDELINES.md](../../GUIDELINES.md), [README.md](../../README.md), [pyproject.toml](../../pyproject.toml), [CI](../../.github/workflows/ci.yml), the [WSL2 guide](wsl2_development.md), the [Batch 9 assignment](Gemini4-Nano-Batch9.md), [report](Gemini4-Nano-Batch9-Report.md) and review. Use Bash on clean `main` of `flengyel/SimplicialTensors`. Preserve work in progress in place. Use a separate clean checkout if needed.

```bash
set -euo pipefail
ROOT=$(git rev-parse --show-toplevel)
cd "$ROOT"
git remote get-url origin
git status --short --branch
test "$(git branch --show-current)" = main
test -z "$(git status --porcelain)"
git fetch origin main
git pull --ff-only origin main
BASE=$(git rev-parse HEAD)
test "$BASE" = "$(git rev-parse origin/main)"
prior=e3e51cb0251661728e793d60e2d0eea2880670df
assignment=docs/development/Gemini4-Nano-Batch10.md
report=docs/development/Gemini4-Nano-Batch10-Report.md
git merge-base --is-ancestor "$prior" "$BASE"
git log --reverse --format='%H %P %s' "$prior..$BASE"
git show "$BASE:$assignment" | cmp - "$assignment"
test ! -e "$report"
unset PYTHONPATH PYTHONHOME
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
git check-ignore -v .venv/bin/python
if ! test -d .venv; then python3 -m venv .venv; fi
. .venv/bin/activate
python -m pip install -e '.[dev]'
python -m pip check
```

Inspect intervening commits first. If a submission or a later handoff exists, avoid duplicate work. Check the ignored environment before reuse and follow the [interpreter and launcher checks](wsl2_development.md#interpreter-and-installation-verification). Keep Dask, NetworkX and Sage outside the core environment. **Before editing**, fetch the charts, reproduce the failures in sections 4–5 below and run the baseline checks in section 6.

Limit changes to the [sphere script](../../experiments/sphere_adams_comparison.py), [tests](../../tests/test_sphere_adams_comparison.py) and [guide](../experiments/sphere_adams_comparison.md), the [benchmark driver](../../experiments/integer_linalg_benchmarks.py), [tests](../../tests/test_integer_linalg_benchmarks.py) and [guide](../experiments/integer_linalg_benchmarks.md), then the new report alone. Preserve `src/`, all other experiments, packaging, dependencies, CI, manuscripts, research notes, notebooks, generated results and earlier handoffs. Keep the sphere experiment importable on Python 3.10+ with the standard library. No network in tests.

## 2. The obstruction on a cyclic submodule

Use the [basis and differential conventions](../experiments/baer_integral_lambda.md) and cite [Baer's algebraic EHP sequence and composition convention](https://github.com/jfbaer/adams-ehp/blob/765bf2f13b8022a7e3c016ba419d778b9a8901df/paper/lambda.tex#L238-L285). In $C_n(s,f)$ take all length-$f$ words with nonnegative indices summing to $s$, first index below $n$ and $i_{j+1}\le 2i_j$. Include even and zero endings, and the empty word in $(0,0)$. Use zero spaces in negative degrees. The differential has degree $(-1,1)$. Write $E_2^{s,f}(S^n)$ for the homology. Write $R$ for appending zero on the right and for the induced action of $h_0=[\lambda_0]$. Use the graded polynomial ring $\mathbb F_2[r]$ with $r$ of degree one acting by $R$.

Suspension $E$ includes words. The chain map $H=H_{15}$ removes an initial 14 and kills all other words, including the empty word. The linear section $S=S_{15}$ prefixes 14. All three commute with $R$, but $dS\ne Sd$. From the short exact sequence of complexes

$$
0\longrightarrow C_{14}(s,f)\xrightarrow{E} C_{15}(s,f)
 \xrightarrow{H} C_{29}(s-14,f-1)\longrightarrow0
$$

obtain the following graded modules in stem 33. Set $M_f=E_2^{33,f}(S^{15})$, $N_f=E_2^{19,f-1}(S^{29})$, $K=\ker(H:M\to N)=\operatorname{im}E$ and $I=\operatorname{im}H$. Use the exact sequence $0\to K\to M\to I\to0$.

For a homogeneous $y\in I_f$ with $R^k y=0$, $k\ge1$, choose any lift $x\in M_f$. Prove that

$$
\partial_k(y)= R^k x + R^k K_f \quad\in K_{f+k}/R^kK_f
$$

is independent of $x$ and linear on $\ker(R^k\colon I_f\to I_{f+k})$. Show directly that its vanishing is equivalent to the existence of a lift killed by $R^k$. If $y\ne0$ and $k$ is the **least** such exponent, deduce that vanishing is equivalent to a graded module section over $\mathbb F_2[r]y$. Explain why the distinct degrees of $y,Ry,\ldots,R^{k-1}y$ leave precisely the relation $r^k y=0$ and its consequences. A larger exponent can miss the obstruction.

Use the following representatives, suppressing inclusions.

$$
\begin{aligned}
u&=(5,7,7),\\
A&=(12,7,7,7)+(8,7,11,7),\\
B&=(6,9,11,7)+(10,9,7,7)+(14,5,7,7),\\
T&=(5,8,7)+(5,7,8)+(6,7,7)\in C_{29}(20,3).
\end{aligned}
$$

Recheck $HA=0$, $HB=u$, $dT=Ru$ and the Batch 9 bases $[A],[B]$ of $M_4$ and $[RA],[RB]$ of $M_5$. Then $K_4=\langle[A]\rangle$ and $K_5=M_5$. Exhibit a functional that kills all incoming boundaries and $RA$ and takes value one on $RB$. Compute the quotient for both lifts $[B]$ and $[B+A]$. Prove

$$
\partial_1([u])=[RB]+\langle[RA]\rangle\ne0,\qquad
\partial_2([u])=0.
$$

For the second equality verify $dW=R^2B$ with the exact 69-term $W$ in the Batch 9 report. Check separately that $[R^2A]\ne0$. Thus only $[B]$ is killed by $R^2$. The first equality excludes even an ungraded section on this line, by taking the degree-four component of a putative lift. Contrast this with the chain section for $H_{16}$. Failure of the prefix to commute with $d$ alone would not prove this result on homology.

## 3. Desuspend the obstruction and compute the connecting map

Use the following calculation as acceptance data. Derive it from the differential and the two adjacent maps. Keep $S=S_{15}$ throughout this section.

1. Put $Z=RB+d(ST)$. Show that $HZ=0$ as a chain, so $Z$ belongs to $C_{14}(33,5)$. Verify $dZ=0$ and $E[Z]=[RB]$. Its six terms are

   $$
   \begin{aligned}
   Z={}&(6,9,11,7,0)+(7,6,5,7,8)+(7,6,5,8,7)\\
       &+(7,6,6,7,7)+(10,9,7,7,0)+(11,3,5,7,7).
   \end{aligned}
   $$

   Prove that $[RA],[Z]$ form a basis and that $E$ is an isomorphism in this bidegree. The class of $Z$ is independent of the primitive $T$ for fixed $[B]$. Check $T'=T+d(15,6)$ by giving a primitive on $S^{14}$ of the difference between the resulting cycles. Replacing $B$ by $B+A$ instead changes $[Z]$ by $[RA]$.

2. Distinguish a boundary from a nonzero connecting class. Set

   $$
   \begin{aligned}
   L&=(5,7,9)+(5,8,8)+(6,7,8)+(6,8,7)\in C_{29}(21,3),\\
   G&=(3,5,9,3)+(5,3,5,7)+(5,9,3,3)+(6,6,5,3)\in C_{29}(20,4).
   \end{aligned}
   $$

   For the specified $W$ verify $dL=HW+RT$. Form $V=W+S(RT)+d(SL)$ in $C_{15}(34,5)$. Prove $HV=0$ and verify all 59 terms in $C_{14}(34,5)$ and $dV=RZ$. Derive this without moving $d$ through $S$. Check the 62-term choice $W'=W+d(SL)$, for which $HW'+RT=0$ as a chain. A fixed $L$ need not work for every primitive.

3. For a cycle $g\in C_{29}(20,4)$ define $P[g]=[d(Sg)]$ on $S^{14}$. Prove that the differential lies in $C_{14}(33,6)$ and that this is the well-defined connecting homomorphism, independent of lift and of representative. Verify $dG=0$ and show that $[G]$ generates this one-dimensional source. Write $p=d(SG)$ and check its 13 terms. The class $[p]$ is nonzero on $S^{14}$ and $Ep$ is a boundary on $S^{15}$. Prove by exactness that $\ker E$ in $(33,6)$ on $S^{14}$ is precisely $\langle[p]\rangle$. Moreover $P[HW+RT]=[RZ]$ for any primitive of $R^2B$. Deduce from injectivity of $P$ and the verified $V$ that $HW+RT$ is always a boundary. Do not infer that $[p]$ and $[R^2A]$ span the whole group.

### Detect the connecting class by a second Hopf map

There is a short check of the nonzero class $[p]$. For $n\ge3$ let $m=n-1$, let $g$ be a word on $S^{2n-3}$ and include it twice by $E^2$. Write $L_0g$ for **left** multiplication by $\lambda_0$ followed by straightening. Prove the chain identity

$$
H_{n-1}\big((dS_n+S_n d)E^2g\big)=((m-1)\bmod 2)\,L_0g.
$$

Check that the sum lies in the domain of $H_{n-1}$ before applying that map. The two terms separately can lie outside it. Expand the sum as $(d\lambda_m)g$. For $j\ge2$ the pair $(m-j,j-1)$ and its tail satisfy the [review's straightening bounds](Gemini4-Nano-Batch9-Review.md#2-the-chain-section) with $N=m-1$. These terms have zero image. The $j=1$ coefficient is $m-1$ modulo two. Reduce $(0)g$ first. Show that every term of $L_0g$ starts at most at $2m-2$, so prefixing $m-1$ requires no further reduction. Test $3\le n\le16$, stems 0 through 8 and filtrations 0 through 3 (1,355 words), then all 362 words of $C_{27}(20,4)$ at $n=15$.

Regard $G$ first on $S^{27}$ and use $E^2G$ on $S^{29}$. The sum of the coordinates at $(2,3,6,9)$ and $(3,5,9,3)$ detects $G$ in both spaces. Verify that each occurs in exactly one incoming column, the differential of $(4,6,11)$. Verify

$$
H_{14}p=L_0G\ne RG,\qquad [H_{14}p]=[RG]\ne0\quad\text{on }S^{27}.
$$

Find and verify a primitive in $C_{27}(21,4)$ for $L_0G+RG$. I found one with 16 terms. Any valid primitive suffices. Verify the functional on $C_{27}(20,5)$ given by the sum of these eight coordinates.

```text
(1,2,3,5,9)  (2,3,5,7,3)  (2,3,5,8,2)  (2,3,6,9,0)
(3,4,7,3,3)  (3,4,7,4,2)  (3,5,9,2,1)  (3,5,9,3,0)
```

It kills all 414 incoming columns and takes value one on each product. Pull it back along $H_{14}$ to separate $p$ from $R^2A$, whose Hopf image is zero. Check that replacing the left product by the right one in the chain identity fails on $G$. The equality in homology here uses the primitive.

### Rank and witness checks

For each full row compute $C_n(s+1,f-1)\xrightarrow{D_-}C_n(s,f)\xrightarrow{D_+}C_n(s-1,f+1)$. Check membership and $D_+D_-=0$ on every source word. The augmented rank uses the named cycles after all columns of $D_-$.

| $(n,s,f)$ | Three dimensions | Two ranks | Homology dimension | Cycles and augmented rank |
| --- | --- | --- | ---: | --- |
| $(27,20,4)$ | 97, 362, 937 | 82, 279 | 1 | $G$ gives 83 |
| $(27,20,5)$ | 414, 1124, 2305 | 324, 799 | 1 | $RG$ gives 325, then $H_{14}p$ leaves 325 |
| $(29,19,3)$ | 14, 80, 272 | 13, 66 | 1 | $u$ gives 14 |
| $(29,19,4)$ | 88, 313, 776 | 74, 239 | 0 | $Ru$ leaves 74 |
| $(29,20,4)$ | 97, 362, 937 | 82, 279 | 1 | $HW+RT$ leaves 82, then $G$ gives 83 |
| $(14,33,5)$ | 902, 5138, 19788 | 818, 4318 | 2 | $RA,Z$ give 819, 820 |

In filtration six compute incoming columns only and differentiate named cycles directly. Check these successive ranks in the indicated order.

| $(n,s,f)$ | Source, middle | Incoming | Append $p$ | Append $R^2 A$ | Append $RZ$ |
| --- | --- | ---: | ---: | ---: | ---: |
| $(14,33,6)$ | 5590, 22378 | 4727 | 4728 | 4729 | 4729 |
| $(15,33,6)$ | 5952, 23315 | 5007 | 5007 | 5008 | 5008 |

Return exact functionals for $u$, $G$, the pairs $(RA,Z)$, $(p,R^2A)$ on the 14-sphere and the indicated independent classes on the 15-sphere. Reuse existing data. Pair them against every original incoming column and check the identity matrix on each ordered family. Recompute all primitives from words. Add an offline option `--print-lifting-witnesses` that prints the new primitives and requested functional supports deterministically. Give a short Python excerpt for regenerating the Batch 9 supports if the option omits them. Keep the existing `--print-witnesses` behavior available. Use sparse sets or bitsets and reuse bases. No stored matrices or generated dumps in Git.

## 4. Regression tests, chart comparison and exposition

Run the new algebra both offline and in the real comparison. Include negative tests for a changed primitive, a detector pairing correctly on the chosen classes but nontrivially on a boundary, a dependent pair, a noncycle, an inadmissible word repeated twice and a wrong sphere. For example the lone coordinate $(15,11,7)$ detects $\xi$ but fails on $d(15,19)$. Test both lifts and both exponents. In particular a calculation using only $R^2$ must not certify a section. Validate raw witness words and section tails before cancellation, including nonnegative integer coordinates with `type(i) is int`. Check `(-1,)`, `(11,7,False)` and `(15.0,11,7)` and preserve legitimate repeated words, zeros and the empty word in their proper spaces.

Fetch `E2_76.csv` through `E8_76.csv` into an absolute temporary `charts` directory following the [sphere guide](../experiments/sphere_adams_comparison.md) at [the pinned revision](https://github.com/jfbaer/adams-ehp/tree/765bf2f13b8022a7e3c016ba419d778b9a8901df/charts/data). Retain all seven blob IDs. Hash before parsing and parse those same bytes. Before filtering or inserting rows, reject duplicate names and require the numeric `n`, `stem` and `Adams filtration` fields to agree with the first three components of the name. Cross-check retained rows, including sources and targets, at comparison time too. Count page-two dimensions from the numeric fields, including all six full rows above and the zero count. Keep previous checks, the five output decompositions, both entry points and the rejection of `-O`.

Check the following fields on every page, including existence and degree of each named target. The product column is `h0target`. “Blank” describes an empty exported field.

| Source | Field | Page 2 | Pages 3–8 |
| --- | --- | --- | --- |
| `27_20_4` | `E` | `28_20_4` | same |
| `28_20_4` | `E` | `29_20_4` | same |
| `27_20_4` | product | `27_20_5` | same |
| `14_33_6_0` | `H` | `27_20_5` | same |
| `29_19_3` | product | blank | blank |
| `14_33_4` | product | `14_33_5_0` | same |
| `14_33_5_0` | product | `14_33_6_1` | same |
| `14_33_5_1` | product | blank | blank |
| `14_33_5_0` | `E` | `15_33_5_0` | same |
| `14_33_5_1` | `E` | `15_33_5_1` | same |
| `29_20_4` | `P` | `14_33_6_0` | same |
| `14_33_6_0` | `E` | blank | blank |
| `14_33_6_1` | `E` | `15_33_6_0` | `15_33_6` |

Use offline fixtures to change each numeric coordinate with the name fixed, duplicate a key, omit or interchange targets, fill a blank and reuse the page-two suffix later. Ensure a mismatched coordinate cannot hide a row by changing the filter. Test parsing with the correct blob hash for the synthetic bytes so the semantic tests reach their intended checks.

Apply the [review corrections](Gemini4-Nano-Batch9-Review.md) to the experiment guides. In the one-letter test include the empty target word and its zero incoming space $C_{2n-1}(1,-1)$. Distinguish the degrees of primitives and their differentials and state which bases the program checks. Tabulate changing suffixes. Separate the $E_8$ bounds from checks on every page. Explain why a blank does not prove vanishing. Distinguish the algebraic $E_2$ results, finite exported maps, survival and the [topological extension argument](../research/unstable_sphere_groups_at_two.md#splitting-the-extension-on-the-16-sphere). No identification of a chain from a label, topological order or priority claim follows here.

## 5. Keep the zero-bit correction small

Use clean, separate editable worktrees at `CONTROL=b6b3bb2ad93ae8e8d7921828f23765fa1a6a261f` and `ADOPTED=ac293d5b2cfb453e8af587beee4f6e9b45a76728`. At both `BASE` and `TESTED` use the [Batch 9 historical setup and positive probes](Gemini4-Nano-Batch9.md#5-reject-impossible-samples-at-an-input-stop), with a fresh temporary directory each time. Preserve the seed-3 scalar cap-1 stop and cap-2 completion, the three forgery rejections, later-operation stops, empty inputs and inverse markers. Keep `--max-bits` positive on the public CLI.

For `empty_0x3` in `build_smoke_cases()` call `measure_growth_subprocess` with `max_bits=0`, `check_observer_invariance=True` and the historical `impl_python` and `expected_impl_rev`. Inspect both Smith implementations, both kernels and the HNF control cases. The right identity stops initialization. Working peak 0, right peak 1 and lower bound 1 are exact integers. The sampled left peak in Smith and the Smith-based kernel is the integer 0. The HNF-based kernel and column HNF have no left sample. Preserve their `null`. Keep the genuine inverse markers for each version.

- Reproduce the defect by changing only `peaks.left` to `False` or `0.0` in disposable copies of the Smith and kernel replies. Return them via a temporary worker to the capped parent. Both variants currently pass as censored on all four paths, including the adopted kernel. Record the genuine and altered outcomes before and after. Require `worker_error` at `worker_reply_validation` with no positive verification for either impostor. Require the unmodified replies to remain `censored_bits` with skipped verification.
- In `_validate_peaks` require an exact nonnegative integer before comparing a present left sample with zero in both branches. Preserve the alternative legitimate kernel layouts. Inverse observability alone does not identify the kernel algorithm. Avoid revision-specific logic. Test a genuine integer zero, an absent sample, the two impostors, and a nonzero left sample on the empty side.
- Add a **capped** growth subprocess regression for the positive-limit input stop in Smith and kernel. Feed the genuine reply and a single impossible identity sample. Require acceptance of the first and rejection of the second for the intended reason. The uncapped dense CLI test should check its own no-limit diagnostic. Clarify the guide's distinction among growth, probes and timings.

Preserve the schema, provenance, historical implementations, exact integral lattice and inverse checks, observer comparisons, per-call verification, resource limits and error classifications. No new timings, algorithm or harness redesign.

## 6. Verification by exact revision

Run serially, recording versions, clean status, exact revision, commands and results. Use an absolute `charts` path outside the checkout. Define this function in the same Bash session. Run it with `"$BASE"` before editing. Commit implementation, regression tests and guides by topic. Then set `TESTED=$(git rev-parse HEAD)` and run it with `"$TESTED"`. Keep the new offline witness command in the tested and detached runs. Check exit status and the content of each negative control.

```bash
verify_batch10_core() (
    set -euo pipefail
    test "$(git rev-parse HEAD)" = "$1"
    test -z "$(git status --porcelain)"
    git rev-parse HEAD
    python -VV
    command -v python pytest ruff mypy bandit
    python -I - <<'PYTHON'
from pathlib import Path
import sys
import simplicial_tensors
root = Path.cwd().resolve()
assert Path(sys.prefix).resolve() == root / ".venv"
assert Path(simplicial_tensors.__file__).resolve().is_relative_to(root / "src")
print(sys.prefix, sys.executable, simplicial_tensors.__file__)
PYTHON
    python -m pip check
    python -m pytest -o addopts='' -q -ra
    ruff check src tests --select F,E9
    ruff check experiments/integer_linalg_benchmarks.py experiments/sphere_adams_comparison.py --select F,E9
    mypy --ignore-missing-imports src/simplicial_tensors
    bandit -q -r src/simplicial_tensors -ll
    python -m experiments.sphere_adams_comparison --print-witnesses
    if test "$1" != "$BASE"; then
        python -m experiments.sphere_adams_comparison --print-lifting-witnesses
    fi
    for entry in file module; do
        call=(experiments/sphere_adams_comparison.py)
        if test "$entry" = module; then call=(-m experiments.sphere_adams_comparison); fi
        python "${call[@]}" "$charts"
        rc=0
        msg=$(python -O "${call[@]}" "$charts" 2>&1) || rc=$?
        printf '%s\n' "$rc" "$msg"
        test "$rc" -ne 0
        grep -Fq 'needs assertions' <<< "$msg"
        if grep -Fq 'Verified chart inputs' <<< "$msg"; then exit 1; fi
    done
    test "$(git rev-parse HEAD)" = "$1"
    test -z "$(git status --porcelain)"
)
```

At each revision also use a fresh `python -m pip install -e '.[dev]' 'dask[bag]' networkx` environment for the [four-file selection](wsl2_development.md#test-suite-and-ci-commands). Follow both [isolated wheel blocks](wsl2_development.md#isolated-wheel-test) outside the source tree with a single newly built wheel per revision. Record its size and SHA-256, both `pip check` results, the two successful `python -I` smoke checks, both opposite modes failing for the expected dependency reasons, and optional `horn_map_reduce`. The previous counts are 1,056 passes, 25 skips and 186 subtests in core, 60 passes and two deselections separately in optional, and 144 missing horn indices. Explain changes and skips.

Repeat the tested core and witness checks in a clean detached worktree with its own installation.

```bash
replay=$(mktemp -d)
git worktree add --detach "$replay/tree" "$TESTED"
(
    cd "$replay/tree"
    python3 -m venv .venv
    . .venv/bin/activate
    python -m pip install -e '.[dev]'
    verify_batch10_core "$TESTED"
)
```

If the separate [SagePod](https://github.com/flengyel/sagepod) is running, use the [nine-file archive recipe](wsl2_development.md#optional-sagemath-replay-with-sagepod) with `REV="$TESTED"` in place of its first assignment. Only inside the container unset `PYTHONFAULTHANDLER`, export `PYTHONPATH="$work/src:$work"` and use `/sage/sage -python -m pytest -p no:faulthandler` with the listed flags and files. Record unavailability separately from failure. Never add overlapping totals.

## 7. Evidence and publication

Review `git log --reverse --format='%H %P %s' "$BASE..$TESTED"`, `git diff --stat "$BASE" "$TESTED"`, `git diff --check "$BASE" "$TESTED"` and each topic's paths. Repin and repeat verification after any implementation amendment.

Write `docs/development/Gemini4-Nano-Batch10-Report.md`. Lead with the obstruction, the distinction between the two exponents and the connecting map. Include full SHAs and parents, files, dimensions, ranks, complete primitives or exact reproducible commands, detector supports or regeneration instructions, pairings, negative controls, pinned chart comparisons, worker evidence, versions, commands, wheel hashes, outcomes and limitations. Distinguish mathematical deductions, finite computations, reported observations and hosted jobs. Record interruptions and resolutions. Give the report SHA in the relay after committing it.

```bash
cd "$ROOT"
test "$(git rev-parse HEAD)" = "$TESTED"
python -m pytest -o addopts='' -q tests/test_documentation_links.py tests/test_package_metadata.py
git add -- "$report"
test "$(git diff --cached --name-only)" = "$report"
git diff --cached --check
git commit -m "Report Batch 10 Hopf lifting obstruction and verification"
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
git diff --name-only -z "$BASE" "$REPORT" |
    while IFS= read -r -d '' path; do
        git show "$REPORT:$path" | cmp - "$path"
        git show "origin/main:$path" | cmp - "$path"
    done
sha256sum "$report"
git status --short --branch
```

If upstream moves, inspect and preserve concurrent work. Before pushing, integrate safely, refresh the SHAs and repeat affected verification and reporting. After pushing, identify later commits separately. Never force-push. Clean up only temporary resources created for this batch. Relay the commit, comparison and report links, actual remote head, readback results, report hash, checks, deviations and open questions. Check Actions by exact SHA where available. Distinguish pending, absent and unchecked runs. **Stop for coordinator review before Batch 11.**
