# Gemini 4 Nano · Batch 14 · Separate and simultaneous Hopf sections

**Determine exactly when a Hopf quotient has a right section. Classify the left-split extensions up to isomorphism of exact sequences and realize the obstruction to a common section on smaller spheres.** In particular compare a five-dimensional submodule in stem 10 on $S^8$ with the summand found in stem 33 on $S^{14}$.

Work over $F=\mathbb F_2$ on the algebraic second page. Implement, test, document and audit in Debian WSL2. Start with the [Batch 13 review](Gemini4-Nano-Batch13-Review.md). The values below are independent acceptance checks. Derive them from the operators and cycles before comparing. If a check disagrees, isolate the first discrepancy and supply the exact counterexample. Do not change a mathematical answer to fit a table.

## 1. Starting revision and scope

Read [AGENTS.md](../../AGENTS.md), [GUIDELINES.md](../../GUIDELINES.md), [README.md](../../README.md), [pyproject.toml](../../pyproject.toml), [CI](../../.github/workflows/ci.yml), the [WSL2 guide](wsl2_development.md), the [Batch 13 assignment](Gemini4-Nano-Batch13.md), [report](Gemini4-Nano-Batch13-Report.md) and review. Use clean `main` in `flengyel/SimplicialTensors`. Leave work in progress intact, using a separate clean checkout if necessary.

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
prior=3f17b6bd98d751ddb7b5b4d29bf35339d6d107f2
assignment=docs/development/Gemini4-Nano-Batch14.md
report=docs/development/Gemini4-Nano-Batch14-Report.md
assigned=$(git log -1 --format=%H --diff-filter=A "$BASE" -- "$assignment")
test -n "$assigned"
git merge-base --is-ancestor "$assigned" "$BASE"
git merge-base --is-ancestor "$prior" "$BASE"
git log --reverse --format='%H %P %s' "$prior..$BASE"
git show "$assigned:$assignment" | cmp - "$assignment"
git show "$BASE:$assignment" | cmp - "$assignment"
review=docs/development/Gemini4-Nano-Batch13-Review.md
git show "$assigned:$review" | cmp - "$review"
test ! -e "$report"
test ! -e docs/development/Gemini4-Nano-Batch14-Review.md
# Inspect the log and any changed instructions before proceeding.
unset PYTHONPATH PYTHONHOME
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
git check-ignore -v .venv/bin/python
# Check the existing environment and launchers before running pip.
if ! test -d .venv; then python3 -m venv .venv; fi
. .venv/bin/activate
python -m pip install -e '.[dev]'
python -m pip check
# Repeat the editable install to check that it is reproducible.
python -m pip install -e '.[dev]'
python -m pip check
charts=$(mktemp -d /tmp/adams14.XXXXXXXX)
pin=765bf2f13b8022a7e3c016ba419d778b9a8901df
blobs=(
    e14fb9862794945c71242f22db114e81b6cf2840
    7569cddf674257fdd9b9416178168b1fba1a2598
    bbef9836e79739a0664116dcf99d814048159ce8
    4e45a070a3d382450898d21d40081cba9ef5be3a
    5c2041c2360353159a937eb8fe9ce83fb4abad0a
    2a611295b88519455abbcd97768f2d9e009d923e
    dcc02e07eb5a5b6e501a201a9f950832398ae406
)
for page in 2 3 4 5 6 7 8; do
    file="E${page}_76.csv"
    curl -fsSL "https://raw.githubusercontent.com/jfbaer/adams-ehp/$pin/charts/data/$file" -o "$charts/$file"
    test "$(git hash-object "$charts/$file")" = "${blobs[page-2]}"
done
```

Inspect intervening commits first. If another submission or handoff exists, avoid duplicate work. Check the ignored environment before reuse, verify launchers and imports as in the WSL2 guide and keep optional dependencies separate. Before editing, run the baseline in section 7 and reproduce the deficiencies in section 2.

Limit implementation to [sphere script](../../experiments/sphere_adams_comparison.py), [tests](../../tests/test_sphere_adams_comparison.py) and [guide](../experiments/sphere_adams_comparison.md). Add the report alone afterwards. Preserve `src/`, other experiments and tests, benchmark code, historical implementations, packaging, dependencies, CI, manuscripts, notebooks, research notes, generated data and earlier handoffs. Keep standard-library Python 3.10+ for the experiment. No network in tests, no new timings or stored matrices.

## 2. Complete the Batch 13 requirements

Make these repairs a first, separately reviewable topic. Reproduce the defects on BASE. Keep the regressions bounded and offline.

1. Give a self-contained proof in the guide of the fixed-end classification in §2 of the review, including the two changes of vector-space section, naturality, addition, the graded version and the finite string argument with one common kernel. Distinguish a stable subspace from a graded one. Repair the lowering bound and the exposition identified in the review. In particular $H_{14}(R^2p)$ is a seven-term boundary and the closure primitives for $LC,RC$ are in filtration $f+1$. Keep earlier reports intact.
2. Validate the matrices and grading **before** enumerating. Require exact integer degrees (allow shifts), paired degree lists of the right lengths, a surjective $q$ of degree zero, and degree one for every nonzero entry of $\ell_V,r_V,r_I$. Check commutation, $\ell^2=\ell r$, $q\ell=0$, $qr_V=r_Iq$ and $\ell=r$ on the kernel. Use a common validator if useful. Keep section counting independent of the classification formulas. When grading data are absent check the ungraded extension relations. Test the degree-preserving $\ell w=k$ counterexample from the review, wrong shifts for each map separately, booleans, floats, wrong shapes and a nonsurjection. Require a specific input diagnostic rather than an incidental lookup failure. Retain the zero quotient, zero spaces and the zero-dimensional intermediate product.
3. In the four small examples derive the action coefficients by verified detector evaluation on $LW,RW$ and derive the obstruction on $\Theta_{N+1}(H_NW)$. Form the matrices and returned results from measured values. Check expectations separately as exact integer bits. Force through the real verifier a false action, a false $\beta$, a false $\gamma$, `(False,0)` and `(0,0.0)`. At $(6,7,3)$ remove $(2,2,4)$ from the printed primitive of $RW+C$ and require redifferentiation against the actual target to fail. If the solver changes representatives, retain the submitted primitive as a regression fixture. Preserve the false-section and wrong-detector tests. Assert the intended reason for each failure.
4. For nested cancellation use `[{2},{2,1},{2,0},{1,0}]` with maximum pivots. Check immediate dependencies `[(),(0,),(0,),(1,2)]`, the dependency `(3,(1,2))` and the expansion of creators 1 and 2 to `[2,1]`. Creator zero must enter twice and cancel. Preserve the source swap after tracing.
5. Complete the `--verify-module` inventory. Keep its existing ordered output and add full sorted supports for the 69-term $W$, $Q$, the two-term primitive of $DG+Q$, $R DG$, $R DA$, $R^2 DA$, $R Dc$, $Db+\mathrm{prim}_{Rb}$, $DZ+V$ and $R^2DA+\mathrm{prim}_{R^3A}$. Identify the sphere, bidegree and boundary of each and verify every printed support by differentiation. Reuse existing computations. Keep the ten cycles, duals, matrices and eight lift tests. Distinguish the two uses of $Y$ and the roles of $V$ and $K$.

## 3. A criterion for a right section

Use $\mathcal A=F[\ell,r]/(\ell^2+\ell r)$ and $T=\ell+r$. Take a degree-zero exact sequence
$$
0\longrightarrow K\longrightarrow V\xrightarrow{q}I\longrightarrow0,
\qquad \ell|_K=r_K,\qquad \ell_I=0.
$$
Here the ends are finite-dimensional graded $F[r]$-modules with nilpotent $r$. Also give the ungraded version. Write $J[r^d]=\ker r_J^d$. For $qw=v$ set $\beta(\bar v)=\overline{\ell w}$ on $I/rI$ and $\gamma(v)=Tw$ on $I[r]$. The latter values lie in $K[r]$. Use the induced zero left action on $I$ throughout the section tests.

On the top $J/rJ$ and socle $J[r]$ define, for $d\ge1$,
$$
P_d(J)=(J[r^d]+rJ)/rJ,\qquad
S_d(J)=J[r]\cap r^{d-1}J,\qquad P_0(J)=0.
$$
In §§3–4, $P_d,S_d$ denote subspaces, distinct from connecting maps and chain sections. Prove that choosing a representative in $J[r^d]$ and applying $r^{d-1}$ induces a canonical isomorphism
$$
\delta_d^J:P_d(J)/P_{d-1}(J)\longrightarrow S_d(J)/S_{d+1}(J)
$$
of degree $d-1$. In particular check the ambiguity of a representative differing by an element of $rJ$.

**Prove the criterion.** A right section exists exactly when $\beta P_d(I)\subseteq P_d(K)$ and $\gamma S_d(I)\subseteq S_d(K)$ for all $d$, and the induced maps on the corresponding quotients satisfy
$$
\delta_d^K\beta_d=\gamma_d\delta_d^I
$$
for every $d$. Compute these tests on actual subspaces and quotient maps. Checking equal ranks of the two maps is insufficient.

A right section $s$ gives an $r$-linear map $b=\ell s:I\to K$ of degree one, inducing $\beta$ and $\gamma$ on the two ends of the strings. Conversely construct such a $b$. From a source generator of length $d$ to a target of length $e\le d$ use the top coefficient on the target generator. For $e>d$ use the socle coefficient on $r^{e-d}$ times the target generator. Prove that all nonzero entries have the required degree, with agreement for equal lengths. On $K\oplus I$ take diagonal $r$ and $\ell(k,i)=(r_Kk+b i,0)$. Apply the fixed-end classification to prove the criterion. Exhibit a right section in the original sequence whenever the tests pass, for instance by solving and checking its linear equations.

A left section exists exactly when $\beta=0$. Under this hypothesis right splitting is equivalent to the **strict** condition $\gamma S_d(I)\subseteq S_{d+1}(K)$ for all $d$. A common section then exists precisely when $\gamma=0$. Justify the degree-zero projection argument for each type of section. In a fixed string basis show why simply comparing diagonal blocks cannot replace either flag test. Use a top coefficient from length one to two and, separately, a socle coefficient from two to one. For the agreement test use distinct equal-rank matrices on repeated strings of the same length.

## 4. Normal form when the left action splits

Now let $\beta=0$ and **allow isomorphisms of both ends**. Classify exact sequences up to commuting diagrams of isomorphisms. Do not infer a classification of all middle modules with the maps forgotten. In the graded case work separately for each source socle degree $h$ and target degree $h+1$.

Prove that $\gamma$ reduces to a partial matching of string endpoints. For $d,e\ge1$ put
$$
\rho_{d,e}=\operatorname{rank}\big(S_d(I)\xrightarrow{\gamma}
S_1(K)\longrightarrow S_1(K)/S_{e+1}(K)\big),\qquad \rho_{d,0}=0.
$$
Use the zero ranks beyond the maximum source length. Show that the number of matches from length $d$ to length $e$ is
$$
\rho_{d,e}-\rho_{d+1,e}-\rho_{d,e-1}+\rho_{d+1,e-1}.
$$
Here $d$ is the source length and $e$ the target length. The end modules supply the unmatched strings. Give an effective proof.

- Lift any invertible socle map preserving the descending flag to an $r$-automorphism. A coefficient from length $d$ to $e\ge d$ uses $r^{e-d}$ on the new generator. A nonzero kernel would meet the socle.
- Use allowed row and column operations. Choose a longest remaining source with nonzero image and then a shortest target in its support. Clear the other entries of that column and row. Justify the directions of the operations and the treatment of repeated lengths and graded shifts. Record the actual two changes of basis, verify their inverses and recover $\gamma$ from the matching. Prove completeness of the rank data.
- Each matched pair gives a block $M_{d,e}$ with kernel generated by $y$ of length $e$ and quotient generated by $qw$ of length $d$. Use
  $$
  \ell y=ry,\qquad \ell w=0,\qquad r^dw=r^{e-1}y.
  $$
  The $d$ translates starting at $w$ and $e$ starting at $y$ form a basis. Align degrees by $|w|+d=|y|+e-1$. Show that the block is the linear dual of $F[\ell,T]/(\ell T,\ell^e,T^{d+1})$ with the transpose multiplication actions. Take $w=(T^d)^*$ and $y=(\ell^{e-1})^*$, giving a dual monomial the terminal degree minus its ordinary degree. Include $e=1$. Prove indecomposability even ungraded via the one-dimensional common socle and nilpotence. Show that precisely $e>d$ gives a right section, with lift $w+r^{e-1-d}y$. No matched block has a common section.

**Bounded independent checks.** Put $J_d=F[r]/(r^d)$. Compute the following ungraded examples over $F$. Also include repeated-length, shifted graded and empty-end tests. Reject a degree-changing matching and an operation in the forbidden flag direction.

1. For $I=K=J_1\oplus J_2$ build all 256 pairs of top and socle matrices and actual extensions. Recover both invariants from each sequence. Independently test all 512 linear sections of each underlying vector-space sequence. In order (left, right, common) the histogram of section counts is

| Counts | Number of pairs |
| --- | ---: |
| $(0,0,0)$ | 226 |
| $(64,0,0)$ | 14 |
| $(0,32,0)$ | 14 |
| $(64,32,0)$ | 1 |
| $(64,32,16)$ | 1 |

2. For $I=K=J_1\oplus J_2\oplus J_3$, $\beta=0$, enumerate all 512 socle matrices. Independently form the orbits under the two groups of eight flag automorphisms on the socles. Compare actual sets with fibers of the rank data. There are 34 orbits, one partial permutation matrix per orbit. The orbit sizes $1,2,4,8,16,32,64$ occur $2,3,6,8,8,5,2$ times. Exactly eight matrices in five orbits satisfy the strict condition, including zero. Check the dual actions and the section tests on the individual matched blocks. Avoid enumerating all vector-space sections of the large direct sums.

## 5. Hopf submodules on three spheres

Use the full admissible lambda basis in $C_N(s,f)$, including the unit and zero and even endings. Use the adjacent differentials
$$
C_N(s+1,f-1)\xrightarrow{D_-} C_N(s,f)
\xrightarrow{D_+} C_N(s-1,f+1).
$$
For $N=4,8,16$ set $m=N/2-1$, $s=N-1+m$, $A_N=(N-1,m)$, $Y_N=LA_N$ and $v_N=(m)$ on $S^{2N-1}$. Write $a=[A_N]$, $y=[Y_N]$, $v=[v_N]$, regrading $v$ to degree 2. Here $D$ is the common **length** to be verified. Keep the derivation of Batch 11 distinct.

| $N$ | $s$ | Straightened $Y_N$ | $D$ |
| ---: | ---: | --- | ---: |
| 4 | 4 | $(2,1,1)$ | 1 |
| 8 | 10 | $(4,3,3)$ | 3 |
| 16 | 22 | $(8,7,7)+(14,5,3)$ | 4 |

Compute all rows below. Each entry gives the three chain dimensions, the two ranks, and the homology dimension. Check $D_+D_-=0$ on **every** original incoming column. Use exact reduction and verify each detector against the original columns.

| $(N,s)$ | $f$ | Chain dimensions | Ranks | Dimension |
| --- | ---: | --- | --- | ---: |
| $(4,4)$ | 2 | 0, 2, 4 | 0, 1 | 1 |
| | 3 | 2, 5, 4 | 2, 2 | 1 |
| | 4 | 6, 6, 4 | 4, 2 | 0 |
| $(7,1)$ | 1 | 0, 1, 1 | 0, 0 | 1 |
| | 2 | 1, 1, 1 | 1, 0 | 0 |
| $(8,10)$ | 2 | 0, 4, 19 | 0, 3 | 1 |
| | 3 | 4, 21, 44 | 4, 15 | 2 |
| | 4 | 23, 54, 77 | 18, 34 | 2 |
| | 5 | 67, 105, 108 | 45, 59 | 1 |
| | 6 | 139, 162, 130 | 81, 80 | 1 |
| $(15,3)$ | 1 | 0, 1, 2 | 0, 0 | 1 |
| | 2 | 1, 3, 2 | 1, 1 | 1 |
| | 3 | 3, 4, 2 | 2, 1 | 1 |
| | 4 | 6, 4, 2 | 3, 1 | 0 |
| $(16,22)$ | 2 | 0, 8, 83 | 0, 7 | 1 |
| | 3 | 8, 86, 392 | 8, 76 | 2 |
| | 4 | 90, 435, 1311 | 80, 351 | 4 |
| | 5 | 484, 1534, 3529 | 394, 1138 | 2 |
| | 6 | 1784, 4305, 8105 | 1340, 2964 | 1 |
| | 7 | 5215, 10277, 16354 | 3646, 6631 | 0 |
| $(31,7)$ | 1 | 0, 1, 5 | 0, 0 | 1 |
| | 2 | 1, 5, 11 | 1, 3 | 1 |
| | 3 | 6, 14, 18 | 4, 9 | 1 |
| | 4 | 17, 25, 23 | 10, 14 | 1 |
| | 5 | 35, 36, 24 | 21, 15 | 0 |

Prove and certify the following statements with explicit chains.

1. All three cycles $A_N,Y_N,v_N$ have exact right length $D$ in homology. Verify $H_N A_N=v_N$ and $H_NY_N=0$ on chains. In every row give the augmented ranks, ordered supports and separating functionals for the selected nonzero translates, including independence in overlapping degrees. In particular the class of $R^3Y_8$ vanishes although the group has dimension one. The two chosen classes on $S^{16}$ in filtration four occupy only two of four dimensions.
2. Find $Z$ with $dZ=R^D v_N$. Use the chain section $S_N$ for the power of two $N$ to verify $d(S_NZ)=R^D A_N$ and $d(LS_NZ)=R^D Y_N$. Give primitives for $LY_N+RY_N$ and for
   $$
   \Theta_{N+1}(R^{D-1}v_N)+R^{D-1}Y_N,
   \qquad \Theta_{N+1}=(dS_{N+1}+S_{N+1}d)E^2.
   $$
   Here $S_{N+1}$ means the prefix lift, which need not commute with $d$. Check all degrees, sphere bounds and differentials. Explain the translates using $LR=RL$. On $S^8$ verify the independent controls
   $$
   LY_8+RY_8=d\big((4,3,4)+(4,4,3)\big),\qquad
   R^3(3)=d\big((1,1,2)+(2,2,0)+(4,0,0)\big)
   $$
   with the second equation on $S^{15}$. Reject a shortened string, a corrupted primitive, a modified detector and the omission of either term of $Y_{16}$ for the appropriate reason.
3. In $W=F[r]a\oplus F[r]y$ the sum is direct as right modules. One has $\ell a=y,\ \ell y=ry$, and the image and kernel of $q=H_N|_W$ are $I=F[r]v$ and $F[r]y$. Compute the actions, quotient, invariants and section counts from the cycles. The full sequence has $\beta(\bar v)=\bar y$ and $\gamma(r^{D-1}v)=r^{D-1}y$. It has a right section via $a$, and no left section.
4. For $1\le j<D$ take the inverse image of $r^j I$ **inside $W$**. Its kernel still has length $D$. It is $M_{D-j,D}$ with left lift $w=r^ja+r^{j-1}y$ and right lift $r^ja$. Check the two maps on every translate. Compute $\beta=0$ and the unchanged nonzero $\gamma$ at the endpoint. Explain why $U=P_{N+1}E^2$ excludes a common section even on enlarging the source to the ambient inverse image. The five proper tails have lengths $(d,e)=(2,3),(1,3),(3,4),(2,4),(1,4)$. No proper nonzero tail occurs for $N=4$.
5. For $N=8,j=1$ identify the exact sequence with the stem-33 summand $M$ on $S^{14}$ after raising all degrees by three. Send $w$ to $x=[p]$, $y$ to the earlier $[c]$, and $r^2y$ to $t$. Check both operators, the kernel, quotient and shifts using the computed stem-33 data in the combined run. Identify also $M_{2,3}^*$ with the earlier quotient algebra $F[\ell,r]/(\ell^2+\ell r,r^3,\ell r^2)$ by changing variables. This is an isomorphism of algebraic extensions. No geometric identification is asserted.

For each sequence enumerate actual linear maps with $qs=1$ and compare with the formulas below. Derive the formulas from the spaces of lifts. Order the quotient basis from its generator. Test the right relation at the last translate as well.

| Sequence | Grading | First images | All maps | Left | Right | Common |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Full | graded | 1 | $2^{D-1}$ | 0 | 1 | 0 |
| Full | ungraded | $2^D$ | $2^{D^2}$ | 0 | $2^D$ | 0 |
| Tail $d=D-j$ | graded | 2 | $2^d$ | 1 | 1 | 0 |
| Tail $d=D-j$ | ungraded | $2^D$ | $2^{Dd}$ | $2^d$ | $2^d$ | 0 |

## 6. Implementation and limits

Add deterministic offline `python -m experiments.sphere_adams_comparison --verify-flags`. Print the algebraic checks, ranks, ordered cycles, detector and primitive supports, matrices, matching data, flags, section counts and the explicit small isomorphism. Use the established matrix and lambda machinery where appropriate. Represent the flags in the original spaces or explicit quotient bases. Derive results without using the expected matching, chart names or tables as computational input. Include bounded tests for the proofs' finite checks, the small spheres, all diagnostics, CLI composition and the graded isomorphism. Keep costly runs opt-in. The standalone flag run should avoid the large stem-33 solve. A small explicit stem-33 matrix fixture may be used there, with comparison to the actual computed module when combined.

Keep the existing modes, their checks and the optimized-interpreter refusal. Accept the optional chart directory. If multiple flags run together, reuse the large module calculation, perform all requested verifications and print their output in the order in §7 before the chart comparison. Preserve all seven pinned pages and existing chart checks. Add no chart-dependent basis choice or further chart assertions. Do not extrapolate from the three sphere sizes, identify algebraic extensions with hidden extensions, or claim a new topological differential, priority or speedup.

## 7. Verify by revision

Use Bash in the same session with `ROOT`, `BASE`, `report` and absolute `charts` as above. Run serially. Record versions, full SHAs and clean status. Define the following function before editing and run `verify_batch14_core "$BASE"`. After topic commits with regressions and documentation, set `TESTED=$(git rev-parse HEAD)` and run `verify_batch14_core "$TESTED"`. Keep the complete offline output outside Git.

```bash
verify_batch14_core() (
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
    python -m experiments.sphere_adams_comparison --print-lifting-witnesses
    python -m experiments.sphere_adams_comparison --verify-products
    python -m experiments.sphere_adams_comparison --verify-module
    python -m experiments.sphere_adams_comparison --verify-extensions
    modes=(--verify-products --verify-module --verify-extensions)
    if test "$1" != "$BASE"; then
        python -m experiments.sphere_adams_comparison --verify-flags
        modes+=(--verify-flags)
    fi
    for flag in "${modes[@]}"; do
        rc=0
        msg=$(python -O -m experiments.sphere_adams_comparison "$flag" 2>&1) || rc=$?
        test "$rc" -ne 0
        grep -Fq 'needs assertions' <<< "$msg"
        if grep -Fq 'Verified' <<< "$msg"; then exit 1; fi
    done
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

At `BASE` and `TESTED` use a separate fresh `python -m pip install -e '.[dev]' 'dask[bag]' networkx` environment for the [four-file optional selection](wsl2_development.md#test-suite-and-ci-commands). Follow both [isolated wheel blocks](wsl2_development.md#isolated-wheel-test) from that revision with a fresh directory and one newly built wheel per revision. Record its size and SHA-256. Check `pip check`, isolated `python -I` smoke tests outside the source tree in both modes, both opposite modes failing for the expected dependency reasons and optional `horn_map_reduce`. In the guide’s wheel directory run `"$P" -I "$ROOT/tests/wheel_smoke.py" --mode optional` and `"$D" -I "$ROOT/tests/wheel_smoke.py" --mode core` as negative controls, capturing nonzero exits and the expected `RuntimeError` without aborting the outer script. Expect 1,079 passes, 25 skips and 186 subtests in the baseline core, 60 passes and two deselections separately in optional, and 144 missing horn indices. Explain changes and skips.

Repeat in a clean detached worktree with a fresh installation, including the combined invocation. Capture the four standalone verification outputs at TESTED and in replay. Compare them byte for byte. Verify the algebraic prefix of the combined run against their concatenation in flag order. Count calls to both sparse solver entry points in the real combined run and verify exactly one solve of $(14,33,8)$. Log counts separately from stdout.

```bash
replay=$(mktemp -d)
git worktree add --detach "$replay/tree" "$TESTED"
(
    cd "$replay/tree"
    python3 -m venv .venv
    . .venv/bin/activate
    python -m pip install -e '.[dev]'
    python -m pip install -e '.[dev]'
    verify_batch14_core "$TESTED"
    python -m experiments.sphere_adams_comparison --verify-products --verify-module --verify-extensions --verify-flags "$charts"
    test -z "$(git status --porcelain)"
)
```

Check the separate [SagePod](https://github.com/flengyel/sagepod) container. When running, replay the [nine files](wsl2_development.md#optional-sagemath-replay-with-sagepod) from a clean `git archive` with `REV="$TESTED"` replacing the first revision assignment in the recipe. Use `/sage/sage -python -m pytest -p no:faulthandler -o addopts="" -q -ra` with the listed files. Only inside the container unset `PYTHONFAULTHANDLER` and export `PYTHONPATH="$work/src:$work"`. Record the actual container, versions, revision, exit and counts. Distinguish an unavailable container from a failed run. Never combine overlapping totals.

## 8. Evidence and publication

Inspect `git log --reverse --format='%H %P %s' "$BASE..$TESTED"`, each topic's paths, `git diff --stat "$BASE" "$TESTED"` and `git diff --check "$BASE" "$TESTED"`. Repin and repeat affected checks after any amendment.

Write `docs/development/Gemini4-Nano-Batch14-Report.md`. Lead with the flag criterion, the normal form for left-split extensions and the five proper tails. Give the proofs in the guide. Include a concise proof summary, shifts, ranks, actual witnesses, orbit and section counts, the comparison with the stem-33 summand, precise failures and a correction table in the report. Supply regeneration commands and hashes for long output. Compare the report against captured final output, including command names, test names, degrees and literal fields. State when a result concerns a submodule, the full group, a chain or a homology class.

Report full parent SHAs and topic paths, exact commands, versions, result counts, wheel hashes, interruptions, retries, unresolved checks and limitations. Separate hosted jobs, WSL2 and SagePod by SHA. With the draft present run the two tests below, record their outcome and rerun on the final text. Relay the report SHA after commit. Use the final publication block only after the draft check and edit are complete.

```bash
cd "$ROOT"
test "$(git rev-parse HEAD)" = "$TESTED"
python -m pytest -o addopts='' -q tests/test_documentation_links.py tests/test_package_metadata.py
git add -- "$report"
test "$(git diff --cached --name-only)" = "$report"
git diff --cached --check
git commit -m "Report Batch 14 section criteria and Hopf submodules"
REPORT=$(git rev-parse HEAD)
test "$(git rev-parse HEAD^)" = "$TESTED"
test "$(git diff --name-only "$TESTED" "$REPORT")" = "$report"
git diff --check "$BASE" "$REPORT"
git diff --stat "$BASE" "$REPORT"
test -z "$(git status --porcelain)"
git fetch origin main
test "$(git rev-parse origin/main)" = "$BASE"
test "$(git ls-remote origin refs/heads/main | cut -f1)" = "$BASE"
git push origin HEAD:main
git fetch origin main
git merge-base --is-ancestor "$REPORT" origin/main
git rev-parse HEAD origin/main
REMOTE=$(git ls-remote origin refs/heads/main | cut -f1)
printf 'REMOTE=%s\n' "$REMOTE"
test "$(git rev-parse origin/main)" = "$REMOTE"
git diff --name-only -z "$BASE" "$REPORT" |
    while IFS= read -r -d '' path; do
        git show "$REPORT:$path" | cmp - "$path"
        git show "origin/main:$path" | cmp - "$path"
    done
sha256sum "$report"
git status --short --branch
```

If the remote moves, inspect and preserve the intervening work. Integrate safely before pushing, refreshing evidence and rerunning affected checks. If a later commit appears after the push, identify it separately. Never force-push. Remove only temporary resources created for this assignment. Relay links to the commits, comparisons and report, actual remote head, readback, report hash, checks, deviations and open questions. Check Actions by exact SHA when available. Distinguish absent, pending and unchecked runs. **Stop for coordinator review before Batch 15.**
