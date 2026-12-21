# Gemini 4 Nano · Batch 9 · The algebraic Hopf map and doubling in stem 33

**Prove and verify the cancellation of the third $h_0$ product on $S^{16}$ directly in the mod-two lambda algebra.** Explain why the algebraic Hopf map splits here, identify the suspended summand from $S^{15}$ and show how the two nonzero contributions in filtration six cancel. Give witnesses for boundaries and independence modulo boundaries. Compare with the seven pinned pages only after the calculation.

The [Batch 8 review](Gemini4-Nano-Batch8-Review.md) also identifies a reproducible error at the first benchmark sample. Correct that case in a separate topic. Work in Debian WSL2 through remote verification and stop for coordinator review.

## 1. Pin the baseline

Read [AGENTS.md](../../AGENTS.md), [GUIDELINES.md](../../GUIDELINES.md), [README.md](../../README.md), [pyproject.toml](../../pyproject.toml), [CI](../../.github/workflows/ci.yml), the [WSL2 guide](wsl2_development.md), the [Batch 8 assignment](Gemini4-Nano-Batch8.md), [report](Gemini4-Nano-Batch8-Report.md) and review. Check that `origin` is `flengyel/SimplicialTensors`. Preserve work in progress. Use a separate clean checkout if necessary. Start on clean `main` in Bash.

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
prior=b5db1c6de62284c1b4731f51df41c86e9cd3d361
assignment=docs/development/Gemini4-Nano-Batch9.md
report=docs/development/Gemini4-Nano-Batch9-Report.md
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

Account for intervening commits. If a submission or later handoff exists, inspect it first and avoid a duplicate batch. Check the ignored environment before reuse. Run the guide's [isolated prefix, launcher and import checks](wsl2_development.md#interpreter-and-installation-verification). Keep Dask, NetworkX and Sage outside the core environment. **Before editing**, fetch the charts as in section 4, run section 6 at `BASE` and reproduce the input stop in section 5.

## 2. When does the chain sequence split?

Use [the sphere experiment](../../experiments/sphere_adams_comparison.py), [tests](../../tests/test_sphere_adams_comparison.py) and [guide](../experiments/sphere_adams_comparison.md). Retain the [differential and straightening rules](../experiments/baer_integral_lambda.md). Cite [Baer's basis, algebraic EHP sequence and composition conventions](https://github.com/jfbaer/adams-ehp/blob/765bf2f13b8022a7e3c016ba419d778b9a8901df/paper/lambda.tex#L238-L285). Give the following argument in the guide.

In $C_n(s,f)$ a basis word has $f$ nonnegative indices summing to $s$, with $i_1<n$ and $i_{k+1}\le2i_k$. Include zero and even endings. The empty word occurs only in $(0,0)$. Negative stem or filtration gives zero. The differential has degree $(-1,1)$. Work over $\mathbb F_2$. Write $E_2^{s,f}(S^n)$ for the homology. Let $R$ append a zero on the right. It represents right composition with $h_0=[\lambda_0]$ and commutes with $d$ since $d\lambda_0=0$.

**Claim.** For $n\ge2$ put $m=n-1$. The following short exact sequence admits a bigraded chain section of $H_n$ in all degrees, with the indicated shift, exactly when $n$ is a power of two.

$$
0\longrightarrow C_{n-1}(s,f)\xrightarrow{E} C_n(s,f)
 \xrightarrow{H_n} C_{2n-1}(s-m,f-1)\longrightarrow0.
$$

Here $E$ includes words. The map $H_n$ removes a leading $m$ and kills the other words. Prefixing $m$ defines a linear section $S$ since the tail starts at most at $2m$. The two parts of the basis give exactness. For the chain-map assertion one may use algebraic EHP. A direct check follows.

- For any positive $N$, consider the bounds $i_k\le N-1+\sum_{j<k}(i_j+1)$. Every admissible word starting below $N$ satisfies them. Straightening preserves them. Indeed, if $a,b$ violate admissibility and the bound on $a$ is $L$, then $b\le L+a+1$. Each replacement starts with $c=b-a-1-k\le L$ for a summation index $k\ge0$. Its second index is at most $2c\le L+c+1$, and later bounds are unchanged.
- Every summand of $(d\lambda_m)w$ for a tail $w$ on $S^{2n-1}$ satisfies these bounds with $N=m$. Its first pair is $(m-j,j-1)$ with $1\le j\le m/2$. The bound on the first tail index is $m-1+(m+1)=2m$. Thus these terms straighten into $C_{n-1}$, and $d(Sw)=(d\lambda_m)w+S(dw)$ gives $H_nd=dH_n$.
- If $n$ is a power of two, $m$ has only ones in binary. For $1\le j\le m/2$, $m-j$ is the bitwise complement of $j$ within those digits. Hence $\binom{m-j}{j}$ is even and $d\lambda_m=0$. Thus $S$ is a chain section and $RS=SR$. The direct sum passes to homology and respects $R$.
- Otherwise put $j=2^{v_2(n)}$, the largest power of two dividing $n$. Since $n/j\ge3$ is odd, $j\le m/2$ and the bit of value $j$ is set in $m-j$. Thus $\binom{m-j}{j}$ is odd. The pairs in $d\lambda_m$ are admissible and distinct. The empty word has a unique lift in $C_n(m,1)$, namely $(m)$, and this lift is not a cycle. The empty class has no incoming boundary. Even surjectivity on all $E_2$ groups fails.

Explain the parity test by factoring $(1+T)^a$ over $\mathbb F_2$ into factors $1+T^{2^i}$ for the set bits of $a$. The assertion concerns the algebraic complexes and their homology. It supplies no topological section.

**Tests.** Check the one-letter criterion directly for $2\le n\le65$, including the empty target word. On the stem-33 source and middle bases below check the chain identities for $E,H_{16},S,R$ where defined, the disjoint decomposition by first index, $H_{16}S=1$, $H_{16}E=0$ and compatibility with $R$. Include an actual failure of $dS=Sd$ at $n=15$. Check $H_{15}$ on the bases used below.

## 3. Certify the products

Use the full basis and exact elimination from Batch 8. Check basis membership, combine repetitions by XOR and verify $D_+D_-=0$ on every incoming basis word. Here $D_-$ and $D_+$ are the adjacent differentials

$$
C_n(s+1,f-1)\longrightarrow C_n(s,f)\longrightarrow C_n(s-1,f+1).
$$

Compute the entries from words. Compare separately with these independent coordinator values.

| $n$ | $s$ | $f$ | Source | Middle | Target | Rank $D_-$ | Rank $D_+$ | $\dim E_2$ |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 31 | 18 | 2 | 1 | 13 | 65 | 1 | 11 | 1 |
| 31 | 18 | 3 | 13 | 73 | 233 | 12 | 60 | 1 |
| 31 | 18 | 4 | 80 | 272 | 636 | 66 | 204 | 2 |
| 31 | 18 | 5 | 313 | 776 | 1438 | 239 | 536 | 1 |
| 14 | 33 | 4 | 86 | 865 | 4700 | 84 | 780 | 1 |
| 15 | 33 | 4 | 100 | 945 | 4972 | 97 | 846 | 2 |
| 15 | 33 | 5 | 990 | 5451 | 20564 | 892 | 4557 | 2 |
| 16 | 33 | 3 | 4 | 113 | 962 | 4 | 108 | 1 |
| 16 | 33 | 4 | 113 | 1018 | 5205 | 109 | 906 | 3 |
| 16 | 33 | 5 | 1070 | 5723 | 21200 | 958 | 4761 | 4 |

In filtration six only incoming matrices and the cycles $A,B$ defined below are needed. Check their differentials directly. Avoid constructing a large outgoing matrix merely to obtain a total dimension.

| $(n,s,f)$ | Source | Middle | Rank $D_-$ | With $R^2A$ | With $R^2A,R^2B$ |
| --- | ---: | ---: | ---: | ---: | ---: |
| (15,33,6) | 5952 | 23315 | 5007 | 5008 | 5008 |
| (16,33,6) | 6265 | 24091 | 5246 | 5247 | 5247 |

### Representatives and conclusions

Let $\eta=(11,7)$ on $S^{31}$, $\xi=S\eta=(15,11,7)$ on $S^{16}$ and $X=R\xi$. Let $A$ on $S^{14}$ and $B$ on $S^{15}$ be the following chains. Suppress inclusions into higher spheres.

$$
\begin{aligned}
 A&=(12,7,7,7)+(8,7,11,7),\\
 B&=(6,9,11,7)+(10,9,7,7)+(14,5,7,7).
\end{aligned}
$$

1. Check that $\eta,\xi,A,B$ are cycles and $H_{16}\xi=\eta$, $H_{15}A=0$, $H_{15}B=u=(5,7,7)$ with $[u]\ne0$ from Batch 8. Check that $\eta,R\eta,R^2\eta$ are nonzero modulo incoming boundaries. So are their images under $S$. Verify $dY=R^3\eta$ and $d(SY)=R^3\xi$ term by term, where

   $$
   Y=(15,1,1,2)+(15,2,2,0)+(15,4,0,0)+(19,0,0,0)\in C_{31}(19,4).
   $$

   The nonzero group in filtration five on $S^{31}$ does not make $R^3\eta$ nonzero in homology.
2. On $S^{14}$, $[A]$ generates in filtration four. On $S^{15}$, $[A],[B]$ form a basis there and $[RA],[RB]$ form one in filtration five. Find $W\in C_{15}(34,5)$ with $dW=R^2B$ and certify $[R^2A]\ne0$. Hence $[B]$ is the unique class over $[u]$ killed by $R^2$. The other class is $[B+A]$.
3. On $S^{16}$ use the ordered basis $[X+A],[A],[B]$. The incoming rank rises from 109 to 112. The three first products raise 958 to 961, spanning three of the four dimensions. Show

   $$
   X=(X+A)+A,\qquad [R^2(X+A)]=[R^2A]\ne0,\qquad [R^2X]=0.
   $$

   Thus the two nonzero second products cancel in the third product of $\xi$. This is one basis compatible with the graded maps. A chart label does not specify a chain.

### Checkable witnesses

Track source combinations during elimination. Return actual admissible words for a primitive of each asserted boundary, and recompute the differential from those words. Verify the four-term $Y$ above even if elimination gives another answer. Include a complete $W$ in the guide or report. The coordinator found a 22-term choice. No minimality or particular pivot order is required.

For independent cycles $c_1,\ldots,c_k$ give linear functionals $\ell_i$ on the middle space with $\ell_iD_-=0$ and $\ell_i(c_j)=\delta_{ij}$. One method is to reduce the rows of $[D_-\ c_1\ \cdots\ c_k]$ while tracking row combinations. Verify each functional against **every original incoming column** and each cycle, separately from rank computation. Regenerate large witnesses deterministically on demand. Give the command and one small example in the guide. For instance the sum of the coordinates at $(15,11,7)$ and $(15,15,3)$ detects $\xi$.

Test corrupted primitives, a functional with a wrong coefficient that changes a pairing, a genuine boundary, repeated or dependent classes and a noncycle. Reject a word outside the specified space. Check witness membership before cancellation can hide malformed inputs. Reuse computed bases within a run. Avoid dense square matrices and storing generated matrices in Git.

## 4. Compare the graded maps with the charts

Use the [chart guide](../experiments/sphere_adams_comparison.md) to fetch `E2_76.csv` through `E8_76.csv` into a temporary `charts` directory from [revision 765bf2f13b8022a7e3c016ba419d778b9a8901df](https://github.com/jfbaer/adams-ehp/tree/765bf2f13b8022a7e3c016ba419d778b9a8901df/charts/data). Keep all seven pinned Git blob IDs. Check each hash before consuming rows. Count the ten full bidegrees in section 3 on page two. On **every** page verify the following entries, including the presence and bidegree of each named target. A sum in `h0target` is over $\mathbb F_2$.

- `16_33_3` has `H` target `31_18_2` and product `16_33_4_0` plus `16_33_4_1`. For $i=0,1$, `16_33_4_i` has product `16_33_5_i`. Both next products have the same target in the first row below.
- `14_33_4` suspends to `15_33_4_0`. The `H` target of `15_33_4_1` is `29_19_3`. For $i=0,1$, `15_33_4_i` has product `15_33_5_i` and suspends to `16_33_4_(i+1)`, with the indicated integer substituted.
- `31_18_2` has product `31_18_3`. Its next product is also the `H` target of `16_33_5_0`. The `H` target of `16_33_4_0` is `31_18_3`.

| Source and operation | Page 2 | Pages 3–8 |
| --- | --- | --- |
| `16_33_5_0` and `16_33_5_1`, product | `16_33_6_1` | `16_33_6` |
| `31_18_3`, product | `31_18_4_1` | `31_18_4` |
| `15_33_5_0`, product | `15_33_6_0` | `15_33_6` |
| `15_33_5_1`, suspension, also product of `16_33_4_2` | `16_33_5_3` | `16_33_5_2` |

Check the empty product entry on `15_33_5_1`. Cite the exporter locations in the review and explain why the boundary $dW$ matters. Synthetic offline tests must detect a changed branch, an omitted target, a collapsed pair and a page-two suffix used on a later page. Keep hash, import, optimization and previous mathematical tests. Preserve both command forms and the five output decompositions. Run the new calculation from the real comparison as well as offline. No network during tests.

In the guide distinguish the calculation on $E_2$, the maps in the later finite tables, survival and the separate [extension argument](../research/unstable_sphere_groups_at_two.md#splitting-the-extension-on-the-16-sphere). Define the topological lift $x$ before use. Once the graded calculation holds at $E_\infty$, it gives $8x\in F^7$. The vanishing of $8x$ uses further topology. Do not infer an order, a hidden extension, an exporter's chosen representative or priority from the word calculation.

## 5. Reject impossible samples at an input stop

Keep this correction in the [benchmark driver](../../experiments/integer_linalg_benchmarks.py), [tests](../../tests/test_integer_linalg_benchmarks.py) and [guide](../experiments/integer_linalg_benchmarks.md). Use the two historical implementations with separate clean worktrees and editable environments. At `BASE` and `TESTED` run the following from the corresponding clean driver checkout. Use fresh temporary names each time.

```bash
CONTROL=b6b3bb2ad93ae8e8d7921828f23765fa1a6a261f
ADOPTED=ac293d5b2cfb453e8af587beee4f6e9b45a76728
bench=$(mktemp -d)
for rev in "$CONTROL" "$ADOPTED"; do
    wt="$bench/src-$rev"
    git worktree add --detach "$wt" "$rev"
    python -m venv "$bench/env-$rev"
    interp="$bench/env-$rev/bin/python"
    "$interp" -m pip install -e "$wt"
    "$interp" -m pip check
    "$interp" -I -c 'from simplicial_tensors import integer_linalg as a; print(a.__file__)'
    test "$(git -C "$wt" rev-parse HEAD)" = "$rev"
    test -z "$(git -C "$wt" status --porcelain)"
    for cap in 1 2; do
        python -m experiments.integer_linalg_benchmarks --suite probe \
          --probe-seed 3 --probe-sizes 1 --max-bits "$cap" --probe-check-observer \
          --impl-python "$interp" --expected-impl-rev "$rev" --no-write \
          > "$bench/$rev-$cap.json"
    done
    test -z "$(git -C "$wt" status --porcelain)"
done
```

Check the driver and implementation identities, status, counts and fields in the JSON. Use copies of the individual worker replies for the following tests. Preserve the real implementations and inputs.

- Seed 3, size 1 gives $(3)$. At cap 1, `on_init` stops on `work` before observing any identity. Both step counters and the completed operation count are zero. The working peak and `observed_lower_bound_bits` are exactly 2. Left, right and left inverse are `null`. Right inverse is `null` when observable and `"unknown"` for the historical control. Preserve `censored_bits`, skipped verification, `verified=null` and exit 0. Cap 2 must complete and pass verification and observer comparison.
- Independently set only `peaks.right=1`, or set both `peaks.working` and `observed_lower_bound_bits` to 7. A disposable worker returning either alteration passes as censored on `BASE`. Require exit 1, `worker_error`, `worker_reply_validation`, correct totals and no positive verdict at `TESTED`. Check saved output and `--no-write`. Include a forged initialization stop when the input fits.
- For **positive** limits the only possible bit stop during initialization is on the actual input, precisely when its bit length exceeds the cap. No numeric transform or inverse sample can precede that stop. Enforce this for the relevant probe and direct growth records, including the Smith and kernel cases. Preserve genuine later operation stops, empty shapes, zero limits where supported by the API, timeouts, memory limits and arithmetic errors. Retain all completed-record bounds, lattice checks, source identity and per-call verification.

Make the four wording corrections in section 3 of the review. No schema, observer, algorithm or timing changes. The small controls above and the existing suite suffice. No further timings are requested.

## 6. Verify each revision

Limit implementation commits to the two experiments, their two test files and their two guides named above. Keep the standard-library sphere calculation importable on Python 3.10+. Leave `src/`, other experiments, dependencies, CI, notebooks, generated results, manuscripts, research notes and previous handoffs untouched. Keep downloads and raw runs out of Git.

At clean `BASE`, then at clean `TESTED` after committing by topic, record the exact SHA and status before and after each run. Run serially. Use `TESTED=$(git rev-parse HEAD)` after the last implementation, test or guide commit. Use an absolute `charts` path. Define the function once and call it with the revision under test. Capture status and output of the negative controls and confirm the explicit optimization diagnostic and absence of success output.

```bash
verify_batch9_core() (
set -euo pipefail
git rev-parse HEAD
test "$(git rev-parse HEAD)" = "$1"
test -z "$(git status --porcelain)"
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
python experiments/sphere_adams_comparison.py "$charts"
python -m experiments.sphere_adams_comparison "$charts"
for entry in file module; do
    invocation=(experiments/sphere_adams_comparison.py)
    if test "$entry" = module; then invocation=(-m experiments.sphere_adams_comparison); fi
    rc=0
    msg=$(python -O "${invocation[@]}" "$charts" 2>&1) || rc=$?
    printf '%s\n' "$rc" "$msg"
    test "$rc" -ne 0
    grep -Fq 'needs assertions' <<< "$msg"
    if grep -Fq 'Verified chart inputs' <<< "$msg"; then exit 1; fi
done
git rev-parse HEAD
test "$(git rev-parse HEAD)" = "$1"
test -z "$(git status --porcelain)"
)
verify_batch9_core "$BASE"  # At the baseline only. Later run verify_batch9_core "$TESTED".
```

At both revisions also run the [bounded optional selection](wsl2_development.md#test-suite-and-ci-commands) in a separate fresh environment installed with `python -m pip install -e '.[dev]' 'dask[bag]' networkx`. Run both [isolated wheel blocks](wsl2_development.md#isolated-wheel-test) with one fresh wheel per revision. Log size, SHA-256 and both `pip check` results. Outside the checkout use `python -I` in both matching modes, require both swapped modes to fail for the expected dependency reasons and run optional `horn_map_reduce`. The previous counts were 1,049 core passes, 25 skips and 186 passing subtests, 60 optional passes and two deselections, and 144 missing horn indices. Explain changes and all skips.

At `TESTED` repeat the core block above in a fresh worktree with its own verified editable environment. Keep the function defined above in the same shell. Use a subshell to keep the original activation intact.

```bash
replay=$(mktemp -d)
git worktree add --detach "$replay/tree" "$TESTED"
(
    cd "$replay/tree"
    test "$(git rev-parse HEAD)" = "$TESTED"
    test -z "$(git status --porcelain)"
    python3 -m venv .venv
    . .venv/bin/activate
    python -m pip install -e '.[dev]'
    verify_batch9_core "$TESTED"
    test "$(git rev-parse HEAD)" = "$TESTED"
    test -z "$(git status --porcelain)"
)
```

Use the [nine-file archive recipe](wsl2_development.md#optional-sagemath-replay-with-sagepod) if the separate [SagePod](https://github.com/flengyel/sagepod) is running. Substitute `REV="$TESTED"` for the recipe's first assignment of `REV`. Inside the container alone, unset `PYTHONFAULTHANDLER`, export `PYTHONPATH="$work/src:$work"` and run `/sage/sage -python -m pytest -p no:faulthandler` with the listed options and files. Record genuine unavailability separately from failure. Keep the overlapping counts separate.

## 7. Commit the evidence, push and stop

Run `git log --reverse --format='%H %P %s' "$BASE..$TESTED"`, `git diff --stat "$BASE" "$TESTED"` and `git diff --check "$BASE" "$TESTED"`. Compare every topic's files with the allowed paths. After any implementation amendment, repin and repeat final verification.

Write `docs/development/Gemini4-Nano-Batch9-Report.md`. Lead with the mathematical result and its scope. Include full baseline and tested SHAs, each topic's parent and files, versions, exact commands or immutable command blocks with substitutions, rank and pairing tables, primitives, chart IDs and checks, named regressions, before/after worker evidence, environment results, wheel hashes, deviations and open questions. Separate theorems, computations, external inputs and hosted runs. Identify any interrupted runs. Put the report commit SHA in the relay after committing it.

```bash
cd "$ROOT"
test "$(git rev-parse HEAD)" = "$TESTED"
python -m pytest -o addopts='' -q tests/test_documentation_links.py tests/test_package_metadata.py
git add -- "$report"
test "$(git diff --cached --name-only)" = "$report"
git diff --cached --check
git commit -m "Report Batch 9 lambda-algebra witnesses and input-stop verification"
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
git diff --stat "$BASE" origin/main
git status --short --branch
```

If upstream moves, inspect and preserve concurrent changes. Before pushing, integrate safely and refresh the affected SHAs, tests and report. After pushing, distinguish later commits from the submitted range. Never force-push. Remove only temporary resources created for this assignment. Relay commit, comparison and report links, the remote tip, report hash, outcomes, limitations and questions. Check Actions by exact SHA where available. Distinguish a pending run, no separate run and an unchecked status. **Stop for coordinator review before Batch 10.**
