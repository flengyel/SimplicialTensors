# Gemini 4 Nano · Batch 13 · Two obstructions to a Hopf section

**Classify the extensions that govern simultaneous left and right sections. Realize all four cases with one-dimensional kernel and quotient by actual lambda cycles on $S^4$ and $S^6$.** Then decide whether the obstruction on $S^{14}$ persists when a lift can use any summand or any filtration. Work at algebraic $E_2$ over $F=\mathbb F_2$.

Implement, test, document and audit in Debian WSL2. Use the [Batch 12 review](Gemini4-Nano-Batch12-Review.md) for corrections to the historical report. Push ordinary fast-forward topic commits and a separate evidence commit. Stop for review.

## 1. Starting revision and scope

Read [AGENTS.md](../../AGENTS.md), [GUIDELINES.md](../../GUIDELINES.md), [README.md](../../README.md), [pyproject.toml](../../pyproject.toml), [CI](../../.github/workflows/ci.yml), the [WSL2 guide](wsl2_development.md), the [Batch 12 assignment](Gemini4-Nano-Batch12.md), [report](Gemini4-Nano-Batch12-Report.md) and review. Use clean `main` in `flengyel/SimplicialTensors`. Leave work in progress intact, using a separate clean checkout if necessary.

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
prior=c14411fd279fb1b0143ea353a98eef8adc5476af
assignment=docs/development/Gemini4-Nano-Batch13.md
report=docs/development/Gemini4-Nano-Batch13-Report.md
assigned=$(git log -1 --format=%H --diff-filter=A "$BASE" -- "$assignment")
test -n "$assigned"
git merge-base --is-ancestor "$assigned" "$BASE"
git merge-base --is-ancestor "$prior" "$BASE"
git log --reverse --format='%H %P %s' "$prior..$BASE"
git show "$BASE:$assignment" | cmp - "$assignment"
review=docs/development/Gemini4-Nano-Batch12-Review.md
git show "$assigned:$review" | cmp - "$review"
test ! -e "$report"
# Inspect the log and any changed instructions before proceeding.
unset PYTHONPATH PYTHONHOME
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
git check-ignore -v .venv/bin/python
if ! test -d .venv; then python3 -m venv .venv; fi
. .venv/bin/activate
python -m pip install -e '.[dev]'
python -m pip check
# Repeat the editable install to check that it is reproducible.
python -m pip install -e '.[dev]'
python -m pip check
charts=$(mktemp -d /tmp/adams13.XXXXXXXX)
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

Inspect intervening commits first. If another submission or handoff exists, avoid duplicate work. Check the ignored environment before reuse, verify launchers and imports as in the WSL2 guide and keep optional dependencies separate. Before editing, run the baseline in section 7 and reproduce the deficiencies in section 2. Use the chart pin above even where the Batch 12 report disagrees.

Limit implementation to [sphere script](../../experiments/sphere_adams_comparison.py), [tests](../../tests/test_sphere_adams_comparison.py) and [guide](../experiments/sphere_adams_comparison.md). Add the report alone afterwards. Preserve `src/`, other experiments and tests, benchmark code, historical implementations, packaging, dependencies, CI, manuscripts, notebooks, research notes, generated data and earlier handoffs. Keep standard-library Python 3.10+ for the experiment. No network in tests, no new timings or stored matrices.

## 2. Close the outstanding evidence requirements

Reproduce the following at BASE and add bounded, offline regressions. Keep the existing CLI modes and their output. Additional lines are welcome. Do not rerun the large sparse calculation in default tests.

1. `--verify-module` must emit all ten ordered basis supports from the computed rows and all verified primitives, including $V,DG,Y,R^2DG+Y$, the three chains $R^iJ_{15}G$ for $0\le i\le2$, and $K$ from Batch 11. Retain the ten duals, pairings, ranks and matrices. Verify the order $p,c,R^2A$ in filtration six. Print $\ell w$ and $r^2w$ on each of the eight lifts $w$. Compute both tests directly. An arbitrary caught assertion cannot certify nonsplitting. Exercise the formatter on a bounded fixture and compare the real output on replay.
2. Keep `15_33_7` and add `15_33_7_1` with its own matching key and degree on page three. Require the unmodified arrow to pass with both targets present. Change only `14_33_7_1.E` to the stale target and require the map diagnostic. Preserve the missing-row test separately. Check the precise failure of the mutated `14_33_6_2.drtarget`.
3. The 41-coordinate functional pulled back along $H_{14}$ takes values zero and one on $Lp,Rp$ respectively. Verify both and force each wrong bit through the detector. Separately check $LG\ne RG$ but $dDG=LG+RG$. For a traced primitive, the source words $(1,1,2),(1,2,1)$ on $S^2$ have differentials $(1,1,1,0),0$. Solve for the nonzero target, swap the source list **after** building the trace and demand failure at redifferentiation. Exercise nested cancellation in a trace.
4. Keep completed checks in the earlier modes. Share the filtration-eight calculation when both expensive flags are requested. Test the call count with a bounded fixture. Preserve all checks for each requested mode including the original detectors and the derivation and homotopy checks. The full module calculation must continue to verify all original incoming columns.
5. In the guide distinguish $D(1)=0$ on the unit from $D\lambda_1=\lambda_2$. Define $G$ before use. Write $p=\Theta_{15}G$ and $Ep=d(S_{15}E^2G)$. Specify the exact nonnegative integer `power` of `right_h0`. Only the single detector takes an expected pairing bit. The dual verifier checks the supplied families and the caller checks completeness by dimension. State that name uniqueness is per file. The aggregate rechecks retained page/name pairs. Preserve all pinned comparisons and distinguish the exporter's `name` and `label` fields.

## 3. Left multiplication lowers the sphere bound

Let $C_N(s,f)$ have the admissible basis of all nonnegative words of sum $s$ and length $f$ starting below $N$, with $i_{j+1}\le 2i_j$. Include the empty unit in $(0,0)$ and zero and even endings. Use the differential, straightening and algebraic EHP conventions in the sphere guide. Left multiplication $L$ prepends zero and straightens. Right multiplication $R$ appends zero. They induce commuting degree-one operators $\ell,r$ at fixed stem.

Prove the following for every $N\ge2$.

1. Under the inclusion $E$, one has $LC_N\subseteq C_{N-1}$. Give the full argument. For a word in $C_N$ prove the bounds $i_k\le N-1+\sum_{j<k}(i_j+1)$. Prefixing zero compensates for decreasing $N$ by one. Show directly that every Adem replacement preserves these bounds, including subsequent positions. Treat the unit. The bound is sharp already at $L(2)=(1,1)$ on $S^3$.
2. Hence $H_N L=0$ on chains. Use $H_N R=R H_N$, the homology identity $T=\ell+r=U H_N$ for $U=P_{N+1}E^2$, and $H_N U=((N-1)\bmod2)\ell_{2N-1}$. Keep the double suspension. Derive
   $$
   \ell T=T\ell=0,\qquad \ell^2=\ell r,\qquad T^2=rT
   $$
   for both parities. For odd $N$ prove also $rH_N=0$, $rT=0$ and $\ell^2=r^2$. For even $N$ prove $\ell_{2N-1}v=rv$ on the Hopf image. Distinguish the ordinary target action from the induced zero left action in every section statement.
3. Test lowering, $H_N L=0$ and $H_N R=RH_N$ on chains in the 1,205-word range $2\le N\le15$, $0\le s\le8$, $0\le f\le3$, including noncycles. Separately test $H_N\Theta_{N+1}=((N-1)\bmod 2)L$ on all 1,355 input words in $C_{2N-1}$ for $2\le N\le15$, $0\le s\le8$, $0\le f\le3$. Here $\Theta_{N+1}=(dS_{N+1}+S_{N+1}d)E^2$ represents $U$ on cycles. Check the homology statements on the 30 nonzero sources for $2\le N\le5$, $0\le s\le6$, $0\le f\le2$, with incoming and outgoing ranks, composites and reductions modulo boundaries. Include $[(0,0)]\ne0$, $L(2,4)=(1,2,3)$ on $S^3$, and $H_2 P_3 E^2[()]=[(0)]\ne0$ on $S^3$. Explain why the last example rules out $H_NP_{N+1}=0$.

## 4. Classify the extensions

Fix a stem and grade by filtration. Regrade a Hopf image class in bidegree $(s-N+1,f-1)$ on $S^{2N-1}$ into degree $f$ when its source has stem $s$. On a simultaneous submodule $V$ of the source put $q=H_N|_V$, $K=\ker q$ and $I=qV$. Consider the exact sequence
$$
0\longrightarrow K\longrightarrow V\xrightarrow{q} I\longrightarrow0
$$
over $\mathcal A=F[\ell,r]/(\ell^2+\ell r)$, with $\ell=r$ on $K$ and **induced** $\ell=0$ on $I$. Prove each assertion. Distinguish the kernel $K$ here from the earlier primitive of the same name.

**Theorem to prove.** Let $K,I$ be graded $F[r]$-modules with these two actions of $\ell$. Suppose $I$ is finite dimensional with nilpotent $r$. Write $J[r]=\ker(r:J\to J)$. For extensions over $\mathcal A$ up to equivalence fixing both ends, the following two maps classify the extension. Given $q(w)=v$, set
$$
\beta:I/rI\longrightarrow K/rK,\qquad \beta(\bar v)=\overline{\ell w},
\qquad
\gamma:I[r]\longrightarrow K[r],\qquad \gamma(v)=(\ell+r)w.
$$
Both have degree one for a graded extension. Prove that these formulas give a natural isomorphism of ungraded extension groups
$$
\operatorname{Ext}^1_{\mathcal A}(I,K)
\cong
\operatorname{Hom}_F(I/rI,K/rK)
\oplus
\operatorname{Hom}_F(I[r],K[r]).
$$
In the graded category take exact sequences and equivalences of degree zero and the two spaces of degree-one maps on the right. State precisely where finiteness is used. No claim of a preferred set of lifts or of a splitting for all extensions is intended.

Give a self-contained proof.

- Prove well-definedness, including change of lift and of representative modulo $rI$. Check naturality under pushout in $K$ and pullback in $I$. Prove additivity under Baer sum by taking pairs over $I$ and adding the two copies of $K$.
- For a homogeneous cyclic generator $v$ of exact length $d\ge1$, set $a=r^dw$, $b=\ell w$ in $K$. Show $ra=r^db$, and that changing $w$ by $h\in K$ changes $(a,b)$ by $(r^dh,rh)$. The two coordinates are $b\bmod rK$ and $a+r^{d-1}b$ evaluated on the generator and its last nonzero translate.
- Conversely choose $b$ lifting the first coordinate and put $a=\gamma(r^{d-1}v)+r^{d-1}b$. On the direct sum of $K$ and $d$ new vector-space basis elements corresponding to $w,rw,\ldots,r^{d-1}w$, construct both actions, check their relations at the last element and prove exactness. Treat $d=1$. Extend to a homogeneous cyclic decomposition of $I$, justifying its existence. One way is to choose homogeneous bases adapted to the descending filtration $I[r]\cap r^jI$ and lift the basis vectors to the beginnings of strings. Show independence of choices through the intrinsic maps.
- A simultaneous section exists exactly when both maps vanish. Prove that an ungraded simultaneous section gives a graded one by projection to the required homogeneous components. A left-only section exists exactly when $\beta=0$. A right-only section exists exactly when $a\in r^dK$ for every chosen cyclic generator. Recover the Batch 10 obstruction, using the least exponent. If a simultaneous section exists, show that the differences from a fixed one are exactly $\operatorname{Hom}_F(I/rI,K[r])$, with degree zero in the graded case. On Hopf quotients identify $\gamma(v)=Uv$ for $v\in I[r]$. Explain why a nonzero value persists on enlarging the source while keeping the same quotient line or string in the image.

For an independent finite test take $K=F[r]/(r^3)\oplus F[r]/(r)$ and one ungraded cyclic quotient of length $d=1,2,3,4$ in turn. Enumerate **all** compatible pairs and changes of lift using the matrices. For each $d$ expect 64 pairs, 16 orbits of size four, four orbits admitting right sections, four admitting left sections and one admitting simultaneous sections. Check the invariant fibers equal the orbits. Test an incompatible pair, a nonminimal exponent and a nonzero change of lift. Use a direct section search independent of the formulas.

## 5. Realize the four classes on small spheres

In each row use the **full** two groups in stem $s$ and filtrations $f,f+1$. Write $w=[W]$, $k=[C]$ and $v=q(w)$. The two groups must each be one-dimensional. Prove closure by exhibiting actual primitives for $LC,RC$ in the next filtration. Verify $H_N C=0$ and $v\ne0$, $rv=0$ in the regraded target. Identify $K=Fk$ and $I=Fv$ with the corresponding one-dimensional modules, with degrees shifted together. Thus the first and second coordinates in the last column are coefficients of $k$ in $\ell w$ and $Tw$.

| $(N,s,f)$ | $W$ | $C$ | $H_NW$ | $(\ell w,rw)$ | $(\beta,\gamma)$ |
| --- | --- | --- | --- | --- | --- |
| $(4,9,3)$ | $(3,3,3)$ | $(1,2,3,3)$ | $(3,3)$ | $(0,0)$ | $(0,0)$ |
| $(6,7,3)$ | $(2,2,3)+(4,2,1)+(5,1,1)$ | $(1,1,2,3)+(2,2,2,1)+(4,1,1,1)$ | $(1,1)$ | $(k,k)$ | $(1,0)$ |
| $(6,11,3)$ | $(5,3,3)$ | $(3,2,3,3)$ | $(3,3)$ | $(0,k)$ | $(0,1)$ |
| $(4,4,2)$ | $(3,1)$ | $(2,1,1)$ | $(1)$ | $(k,0)$ | $(1,1)$ |

Check all raw words before cancellation. Compute adjacent dimensions and ranks from the differential. The table gives the expected source, middle and target sizes, followed by the two ranks. For each of the eight rows verify zero composite on every incoming column, closedness, and augmented rank one above the incoming rank. Compute the groups containing $v$ and $rv$ on $S^{2N-1}$ as well. In each case their dimensions are one and zero respectively.

| $(N,s)$ | At $f$ | At $f+1$ |
| --- | --- | --- |
| $(4,9)$ | $(0,7,21),\ (0,6)$ | $(6,24,39),\ (5,18)$ |
| $(6,7)$ | $(3,12,17),\ (2,9)$ | $(13,23,22),\ (8,14)$ |
| $(6,11)$ | $(2,16,44),\ (2,13)$ | $(16,53,94),\ (14,38)$ |
| $(4,4)$ | $(0,2,4),\ (0,1)$ | $(2,5,4),\ (2,2)$ |

Print exact supports for each detector and primitive. For each claimed equation $\ell w=i k$ and $rw=j k$ solve for the differentials $LW+iC$ and $RW+jC$. Verify all primitives by redifferentiation and all detectors against every original column. Use the zero chain when equality holds on chains. Also compare $\Theta_{N+1}(H_N W)$ to the predicted $\gamma$ by an explicit boundary. Check the maps in §4 against direct searches for sections.

For example, in $(6,7,3)$ the difference $LW+C$ is $d(3,2,3)$ and $RW+C$ is $d((2,2,4)+(4,2,2)+(5,1,2))$. In $(4,4,2)$ one has $RW=d(3,2)$ but $LW=C$ detects a nonzero class. The right section in this last example exists although $\gamma$ is nonzero. The four examples realize all four equivalence classes with the specified ends after regrading. Make no minimality or priority claim.

## 6. Apply the theorem in stem 33

Use the Batch 12 notation $a,z,x,y,u,t$ and the verified matrices, with $v=[RG]$ on $S^{27}$. Work first on $M$, then on the full ten-dimensional submodule $V$ from the review. Compute the map on **all** displayed basis elements. Use $H_{14}p=LG$, $dDG=LG+RG$ and the earlier certificates. Check $H_{14}x=v$, $H_{14}rx=rv$ and zero on the other eight classes. The shift puts $v,rv$ in degrees six and seven. In $V$ the kernel has basis $a,ra,z,y,r^2a,ry,u,t$.

- The generator has length two. From $x$ compute $\beta=0$ and $\gamma(rv)=rTx=t\ne0$. Check the same class from $x+y$ and from every ungraded lift. Compute $U(rv)$ by the connecting representative and certify it. Exhibit a right section on $x+y$ and a left-only section with images $x,rx$ for the induced action. Prove that enlarging the source even to the entire inverse image of this string cannot produce a simultaneous section. A proof by the fixed nonzero $\gamma$ needs no assertion about uncomputed dimensions.
- For the ordinary left action on the target use $\ell v=rv\ne0$ and $H_{14}\ell=0$. Explain why the map fails left linearity and why no left-linear right inverse is possible either.
- Enumerate pairs of images of $v,rv$ with the prescribed Hopf values. Count **maps**, not just possible images of $v$. The tests for a pair $(w_0,w_1)$ are $\ell w_0=\ell w_1=0$ on the left and $rw_0=w_1,\ rw_1=0$ on the right. Count the two properties separately and their intersection. Retain the direct enumeration as an independent check of the extension calculation.

| Source | Grading required | Possible first images | All pairs | Left linear | Right linear | Both |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| $M$ | yes | 2 | 4 | 1 | 1 | 0 |
| $M$ | no | 8 | 64 | 4 | 4 | 0 |
| $V$ | yes | 4 | 16 | 4 | 2 | 0 |
| $V$ | no | 256 | 65536 | 256 | 64 | 0 |

As a short odd-sphere check, revisit the Batch 10 quotient generated by $[(5,7,7)]$ under $H_{15}$ from the submodule generated by $[A],[B]$ in stem 33 on $S^{15}$. Here $B=(6,9,11,7)+(10,9,7,7)+(14,5,7,7)$. Use the chain section for $H_{16}$ to deduce $P_{16}=0$ and $\ell=r$ on the source. Check $\gamma=0$ and $\beta(\bar v)=[RB]\bmod rK\ne0$ for this new generator $v$. Verify the independent columns $RA,RB$, the boundary $R^2B$ and the nonzero $R^2A$. The module generated by $[A],[B]$ need not exhaust higher filtrations. Do not confuse this $v$ with the class on $S^{27}$.

**Implementation.** Add `python -m experiments.sphere_adams_comparison --verify-extensions` with deterministic, offline output, optional chart directory and the existing `-O` refusal. Base the full calculation on the verified module result, sharing it in combined invocations. Compute the invariants from actual matrices and witnesses before comparing with the expected values. Preserve the other CLI modes. Keep every new small realization and the finite orbit and section checks in bounded tests, using verified small computations and explicit matrix fixtures. Keep the large sparse run opt-in. Reject wrong degrees, non-bits, a changed coefficient, a corrupted witness, a wrong obstruction and a false section for their intended reasons. Compare charts only after the algebra. The new flag with charts must check the existing comparisons using the computed module. No new chart-based identification, higher differential, hidden extension or performance claim is assigned.

## 7. Verify by revision

Use Bash in the same session with `ROOT`, `BASE`, `report` and absolute `charts` as above. Run serially. Record versions, full SHAs and clean status. Define the following function before editing and run `verify_batch13_core "$BASE"`. After topic commits with regressions and documentation, set `TESTED=$(git rev-parse HEAD)` and run `verify_batch13_core "$TESTED"`. Keep the complete offline output outside Git.

```bash
verify_batch13_core() (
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
    modes=(--verify-products --verify-module)
    if test "$1" != "$BASE"; then
        python -m experiments.sphere_adams_comparison --verify-extensions
        modes+=(--verify-extensions)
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

At `BASE` and `TESTED` use a separate fresh `python -m pip install -e '.[dev]' 'dask[bag]' networkx` environment for the [four-file optional selection](wsl2_development.md#test-suite-and-ci-commands). Follow both [isolated wheel blocks](wsl2_development.md#isolated-wheel-test) from that revision with a fresh directory and one newly built wheel per revision. Record its size and SHA-256. Check `pip check`, isolated `python -I` smoke tests outside the source tree in both modes, both opposite modes failing for the expected dependency reasons and optional `horn_map_reduce`. Expect 1,073 passes, 25 skips and 186 subtests in the baseline core, 60 passes and two deselections separately in optional, and 144 missing horn indices. Explain changes and skips.

Repeat in a clean detached worktree with a fresh installation, including the combined invocation. Compare the regenerated algebraic results with those at TESTED. Verify that the combined invocation solves the largest row once.

```bash
replay=$(mktemp -d)
git worktree add --detach "$replay/tree" "$TESTED"
(
    cd "$replay/tree"
    python3 -m venv .venv
    . .venv/bin/activate
    python -m pip install -e '.[dev]'
    python -m pip install -e '.[dev]'
    verify_batch13_core "$TESTED"
    python -m experiments.sphere_adams_comparison --verify-products --verify-module --verify-extensions "$charts"
    test -z "$(git status --porcelain)"
)
```

Check the separate [SagePod](https://github.com/flengyel/sagepod) container. When running, replay the [nine files](wsl2_development.md#optional-sagemath-replay-with-sagepod) from a clean `git archive` with `REV="$TESTED"` replacing the first revision assignment in the recipe. Use `/sage/sage -python -m pytest -p no:faulthandler -o addopts="" -q -ra` with the listed files. Only inside the container unset `PYTHONFAULTHANDLER` and export `PYTHONPATH="$work/src:$work"`. Record the actual container, versions, revision, exit and counts. Distinguish an unavailable container from a failed run. Never combine overlapping totals.

## 8. Evidence and publication

Inspect `git log --reverse --format='%H %P %s' "$BASE..$TESTED"`, each topic's paths, `git diff --stat "$BASE" "$TESTED"` and `git diff --check "$BASE" "$TESTED"`. Repin and repeat affected checks after any amendment.

Write `docs/development/Gemini4-Nano-Batch13-Report.md`. Lead with the classification and the four realizations. Include the lowering proof, shifts, equivalence and addition of extensions, explicit operators, ranks, representatives, primitives, detectors, all section counts and negative controls. Give the command to regenerate long supports. Compare the report against captured final output before committing. Check each formula, literal field, degree range, order, command and test name against its source. Supply a short table of corrections to the earlier evidence without editing earlier handoffs. Preserve distinctions between the two left actions and between chains and classes.

Report full parent SHAs and topic paths, exact commands, versions, result counts, wheel hashes, interruptions, retries, unresolved checks and limitations. Separate hosted jobs, WSL2 and SagePod by SHA. With the draft present run the two tests below, record their outcome and rerun on the final text. Relay the report SHA after commit. Use the final publication block only after the draft check and edit are complete.

```bash
cd "$ROOT"
test "$(git rev-parse HEAD)" = "$TESTED"
python -m pytest -o addopts='' -q tests/test_documentation_links.py tests/test_package_metadata.py
git add -- "$report"
test "$(git diff --cached --name-only)" = "$report"
git diff --cached --check
git commit -m "Report Batch 13 Hopf extensions and four realizations"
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

If the remote moves, inspect and preserve the intervening work. Integrate safely before pushing, refreshing evidence and rerunning affected checks. If a later commit appears after the push, identify it separately. Never force-push. Remove only temporary resources created for this assignment. Relay links to the commits, comparisons and report, actual remote head, readback, report hash, checks, deviations and open questions. Check Actions by exact SHA when available. Distinguish absent, pending and unchecked runs. **Stop for coordinator review before Batch 14.**
