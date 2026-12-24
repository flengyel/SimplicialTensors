# Gemini 4 Nano · Batch 12 · The two actions in stem 33 on the 14-sphere

**Determine the simultaneous action of left and right multiplication by $h_0$ on the full groups in filtrations four through eight.** Exhibit a five-dimensional indecomposable summand. Prove that its Hopf quotient splits for the right action alone and admits no section for the two actions together, even after forgetting the grading. Work at algebraic $E_2$ over $\mathbb F_2$.

Close the two defects and the wording issues in the [Batch 11 review](Gemini4-Nano-Batch11-Review.md). Implement, test, document and audit in Debian WSL2. Push topic commits and a separate evidence commit to `main` by ordinary fast-forward. Stop for review.

## 1. Starting revision and scope

Read [AGENTS.md](../../AGENTS.md), [GUIDELINES.md](../../GUIDELINES.md), [README.md](../../README.md), [pyproject.toml](../../pyproject.toml), [CI](../../.github/workflows/ci.yml), the [WSL2 guide](wsl2_development.md), the [Batch 11 assignment](Gemini4-Nano-Batch11.md), [report](Gemini4-Nano-Batch11-Report.md) and review. Use clean `main` in `flengyel/SimplicialTensors`. Leave work in progress intact, using a separate clean checkout if necessary.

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
prior=a697cdf2d42a5f96c9547dc7d0b6ab320501c540
assignment=docs/development/Gemini4-Nano-Batch12.md
report=docs/development/Gemini4-Nano-Batch12-Report.md
assigned=$(git log -1 --format=%H --diff-filter=A "$BASE" -- "$assignment")
test -n "$assigned"
git merge-base --is-ancestor "$assigned" "$BASE"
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
# Repeat the editable install to check that it is reproducible.
python -m pip install -e '.[dev]'
python -m pip check
charts=$(mktemp -d /tmp/adams12.XXXXXXXX)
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

Inspect intervening commits first. If another submission or handoff exists, avoid duplicate work. Check the ignored environment before reuse, verify launchers and imports as in the WSL2 guide and keep optional dependencies separate. Before editing, reproduce section 2 and run the baseline in section 7.

Limit implementation to [sphere script](../../experiments/sphere_adams_comparison.py), [tests](../../tests/test_sphere_adams_comparison.py) and [guide](../experiments/sphere_adams_comparison.md), plus the probe-field clarification to the [benchmark guide](../experiments/integer_linalg_benchmarks.md). Add the report alone afterwards. Preserve `src/`, other experiments and tests, benchmark code, historical implementations, packaging, dependencies, CI, manuscripts, notebooks, research notes, generated data and earlier handoffs. Keep standard-library Python 3.10+ for the experiment. No network in tests, no new timings or stored matrices.

## 2. Correct the evidence checks first

1. Reproduce the [two failures](Gemini4-Nano-Batch11-Review.md#4-corrections-and-scope) at BASE. For `verify_sparse_detector` require a positive integer sphere, nonnegative integer stem and filtration and a bit of exact type `int`. Check length, sum, exact nonnegative letters, first bound and adjacency on **each** raw word in both arguments before XOR. Accept iterators, the unit in its degree, zero chains and valid repetitions. Test the two doubled wrong-degree examples separately in each slot, one bad copy, wrong bound, inadmissible pairs, booleans and floats. Preserve the intended empty source in filtration zero. Avoid a full basis allocation for membership.
2. In the lift test change only the second choice of $h$ to $(15,6,0)\in C_{29}(21,3)$. Check the changed representative in $C_{29}(20,4)$, the changed lift in $C_{15}(34,5)$, the two Hopf identities and $dU'=RZ$ for both choices of $W$. Show explicitly why the old test mixed degrees. Keep the valid earlier change of $T$.
3. Make the incoming-column negative control decisive. In the 41-coordinate detector for $R^2G$ delete $(2,4,5,3,3,3)$. It still pairs to one but hits $d(2,4,5,4,6)$. Require an incoming-column failure. A different detector needs an equally explicit mutation.
4. Correct the guides. Distinguish the unit, $\lambda_1$, the free derivation and the quotient commutator. Restrict the polynomial substitution to the finite span used. State the preconditions of formal appending and free differentiation, the composite-check option, the two chain identities on noncycles and the scope of the aggregate chart scan. Give the differential of each primitive $T,L,V,W,W',Q$ and distinguish $Ep$ from $p$. In the benchmark guide distinguish the probe validator from the parent-added fields exactly as in the review. Leave all reports and benchmark code intact.

## 3. Prove the relations in every degree

Write $C_N(s,f)$ for the span of admissible words of length $f$ and sum $s$ with first index below $N$. Use the [existing conventions](../experiments/sphere_adams_comparison.md) for the differential, suspension $E$, Hopf map $H_N$, connecting map $P_n$, derivation $D$ and homotopy $J_n$. Left multiplication by $\lambda_0$ followed by straightening is $L=L_0$. Appending a zero is $R$. On homology write $\ell,r$ for the corresponding operators, each raising filtration by one at fixed stem. They commute by associativity and are defined on cycles and boundaries because $d\lambda_0=0$.

For $N\ge2$ put $T=\ell+r$. Using $T=P_{N+1}E^2H_N$ and the two formulas for $\ell P_n E^2$, prove
$$
\begin{array}{c|ccc}
 &\ell T & \ell^2 & T^2\\ \hline
 N\ \text{even} & 0 & \ell r & rT\\
 N\ \text{odd} & rT & r^2 & 0 .
\end{array}
$$
In particular $\ell=r$ on $\ker H_N$. Distinguish this conclusion on homology from the chain assertion $dD+Dd=E(L+R)$. On a cycle $v$ from $C_{N-1}$ the primitive $Dv$ already lies in $C_N$. Preserve the $E^2$ restriction. Verify both parities on small computed homology groups, including a nonzero $T$ at $N=2$. Test commutation directly on all 1,205 words of the range $2\le N\le15$, $0\le s\le8$, $0\le f\le3$.

## 4. Construct the bases and certificates

Use $A=(12,7,7,7)+(8,7,11,7)$, $Z=RB+d(S_{15}T_{29})$ with the existing three-term primitive $T_{29}$, and $p=\Theta_{15}G$ from Batches 10 and 11. Here $T_{29}$ is a chain. Reserve $T$ above for the sum of the operators. Compute the two missing cycles $c,b$ without using chart labels, constants containing their supports or a preselected list of quotient classes.

### Reproducible choice of $c,b$

Use all admissible words, including zero and even endings. For each of $f=6,7$ form the adjacent columns of $C_{14}(34,f-1)\to C_{14}(33,f)\to C_{14}(32,f+1)$.

1. Process source words in increasing lexicographic order. Reduce each incoming column over $\mathbb F_2$ by its largest remaining word. Save the first nonzero pivot at each unused leading word.
2. The **nonpivot** middle words represent a basis modulo the incoming image. Prove this by triangular elimination. Check the composite on every source word. This makes the outgoing map well defined on the quotient.
3. Process just the nonpivot middle words in increasing lexicographic order. Reduce their outgoing columns with largest pivots, retaining the combinations of original middle words. Each zero remainder supplies a cycle. Verify the cycle in the original complex. To save space record the earlier source indices used at each reduction and expand a dependency in decreasing **source** index order, with parity cancellation. Avoid a dense change-of-basis matrix.
4. Each filtration gives three dependencies. Take $c$ from the second in filtration six and $b$ from the first in filtration seven. The respective supports have 45 and 44 words, largest words $(12,3,5,7,3,3)$ and $(5,5,3,6,6,5,3)$. Verify both in $C_{13}$. If internal elimination differs, reproduce this ordered choice independently or give explicit boundary comparisons.

### Acceptance table

Every row has $N=14$ and stem 33. The last column appends the basis columns successively to the original incoming matrix.

| $f$ | Source, middle, target | Ranks in, out | Ordered representatives | Augmented ranks |
| ---: | --- | --- | --- | --- |
| 4 | 86, 865, 4700 | 84, 780 | $A$ | 85 |
| 5 | 902, 5138, 19788 | 818, 4318 | $RA,Z$ | 819, 820 |
| 6 | 5590, 22378, 67513 | 4727, 17648 | $p,c,R^2A$ | 4728, 4729, 4730 |
| 7 | 25193, 78774, 197074 | 20031, 58740 | $Rp,Rc,b$ | 20032, 20033, 20034 |
| 8 | 91441, 236584, 507692 | 68798, 167785 | $R^2p$ | 68799 |

Compute both ranks and every composite. Reuse the verified filtration-eight calculation within one run. Output a dual basis of functionals in each row. For each chosen column, adjoining the other basis columns before solving for a detector suffices. Check each raw support, the full identity pairing matrix and annihilation of **all original incoming columns**, including those that reduced to zero. Check every left and right product by evaluation and by the following boundary identities.

- Recheck $dV=RZ$, $dJ_{15}G=Lp$, $dK=R^3p$, $d(DG)=L G+RG$, $dY=R^3G$ and $H_{14}R^2p=d(R^2DG+Y)$ with the previous witnesses.
- Recover homogeneous primitives in $C_{14}(34,6)$ for $R^3A$ and in $C_{14}(34,7)$ for $R^2c+R^2p$ and $Rb$. My lexicographic incoming reduction gave 322, 835 and 235 terms respectively. Lengths depend on pivots. Redifferentiate every witness. For the large systems, trace only the requested dependencies.
- For $v=A,Z,c,b$ verify $v\in C_{13}$, $Dv\in C_{14}$ and $dDv=Lv+Rv$. I obtained 8, 24, 220 and 237 terms in $Dv$. Use commutation to handle translates. Verify both products on the last class by primitives in the original complex. There is no truncation assumption at filtration nine.

## 5. Determine the simultaneous module and the section obstruction

Let $F=\mathbb F_2$, $a=[A]$, $z=[Z]$, $x=[p]$, $y=[c]$, $u=[b]$, $t=r^2x=r^2y$. The direct sum of the five displayed groups is stable under both actions. Determine it as a graded $F[\ell,r]$-module with degree-one operators.

1. The $a$ string has length three with $\ell=r$. The lines $Fz,Fu$ are killed by both. On $M=\langle x,y,rx,ry,t\rangle$ one has $\ell x=0$, $\ell y=ry$ and $rt=\ell t=0$. Exhibit the full two matrices on the ten basis vectors. Verify commutation and the even-sphere relation. Exclude any claim about additional groups outside the displayed range.
2. As a right module $M$ splits into a length-three string on $x$ and a length-two string on $x+y$. Its simultaneous socle $\ker\ell\cap\ker r$ is just $Ft$. Every nonzero submodule meets it, by applying maximal nonvanishing powers first of $r$ and then of $\ell$. Prove indecomposability even without the grading.
3. Identify $M$ with the vector-space dual of
   $$
   B=F[\ell,r]/(\ell^2+\ell r,\ r^3,\ \ell r^2)
   $$
   with action $(b\varphi)(v)=\varphi(bv)$. Show that $1,\ell,r,\ell r,r^2$ span $B$. Pair these with the displayed basis of $M$ by taking the $t$ coefficient of the product. Check rank five and compatibility with both actions. Deduce independence, the exact annihilator and the reversed grading, with $B_i^*$ in filtration $8-i$.
4. Restrict $H_{14}$ to $M$, denoting the image by $I$. Check $H_{14}x=[RG]$, $H_{14}rx=[R^2G]\ne0$, $H_{14}t=0$ and $H_{14}y=H_{14}ry=0$. The map lowers stem by 13 and filtration by one. Account for the shift when taking sections. Show $\ker(H_{14}|_M)=F[r]y$. The right section sends $[RG]$ to $x+y$. The induced left action on the quotient is zero. For the usual target action $\ell[RG]=[R^2G]\ne0$, so the map is **not** left linear into that target. Prove that for the induced action the quotient admits no simultaneous section, even ungraded. In a lift of $[RG]$ the $y$ coefficient must be zero to kill $\ell$ and one to kill $r^2$. Confirm by checking every lift, without assuming homogeneity.

## 6. Implementation and chart comparison

Provide `python -m experiments.sphere_adams_comparison --verify-module`, offline by default, with an optional chart directory. Print the basis supports, verified primitives, dual supports, pairings, ranks, both action matrices, the perfect pairing and section tests deterministically. Keep expensive elimination opt-in and sparse. Preserve the existing modes and their output contracts, including refusal under `-O`. Add bounded offline regressions for basis recovery, a nontrivial dependency trace, incorrect degrees, dependent basis columns, corrupted detectors and primitives, a wrong product and a purported simultaneous section. Test failure for the intended reason. Use real computed examples as well as small fixtures.

After the algebra succeeds, compare all five dimensions with the pinned $E_2$ multiplicities. Preserve earlier checks. Check each page's literal fields, with “blank” denoting the empty string. All four listed rows have blank `H`.

| Page | Name | `label` | `h0target` | `E` | `drinfo` and `drtarget` |
| --- | --- | --- | --- | --- | --- |
| 2 | `14_33_6_2` | `12 3 5 7 3 3` | `14_33_7_1` | `15_33_6_1` | `2` and `14_32_8_0` |
| 2 | `14_33_7_1` | `10 2 3 5 7 3 3` | `14_33_8` | `15_33_7_0` | `2` and `14_32_9_0` |
| 2 | `14_33_7_2` | `5 5 3 6 6 5 3` | blank | `15_33_7_1` | both blank |
| 3–8 | `14_33_7_1` | `5 5 3 6 6 5 3` | blank | `15_33_7` | both blank |

Check absence of `14_33_6_2` and `14_33_7_2` on pages 3–8. Check `14_33_6_1` has blank product and Hopf fields on every page. Test a stale suffix and a changed differential target. Explain why the repeated suffix does not identify a class across pages. Use neither labels nor suffixes as chain certificates. The exported arrows do not establish an independent differential calculation or a topological extension.

## 7. Verify by revision

Use Bash in the same session with `ROOT`, `BASE`, `report` and absolute `charts` as above. Run serially. Record versions, full SHAs and clean status. Define the following function before editing and run `verify_batch12_core "$BASE"`. After topic commits with regressions and documentation, set `TESTED=$(git rev-parse HEAD)` and run `verify_batch12_core "$TESTED"`. Keep the complete offline output outside Git.

```bash
verify_batch12_core() (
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
    if test "$1" != "$BASE"; then
        python -m experiments.sphere_adams_comparison --verify-module
        rc=0
        msg=$(python -O -m experiments.sphere_adams_comparison --verify-module 2>&1) || rc=$?
        test "$rc" -ne 0
        grep -Fq 'needs assertions' <<< "$msg"
        if grep -Fq 'Verified' <<< "$msg"; then exit 1; fi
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

At `BASE` and `TESTED` use a separate fresh `python -m pip install -e '.[dev]' 'dask[bag]' networkx` environment for the [four-file optional selection](wsl2_development.md#test-suite-and-ci-commands). Follow both [isolated wheel blocks](wsl2_development.md#isolated-wheel-test) from that revision with a fresh directory and one newly built wheel per revision. Record its size and SHA-256. Check `pip check`, isolated `python -I` smoke tests outside the source tree in both modes, both opposite modes failing for the expected dependency reasons and optional `horn_map_reduce`. Expect 1,068 passes, 25 skips and 186 subtests in the baseline core, 60 passes and two deselections separately in optional, and 144 missing horn indices. Explain changes and skips.

Repeat in a clean detached worktree with a fresh installation, including the comparison with the calculated dimensions and module.

```bash
replay=$(mktemp -d)
git worktree add --detach "$replay/tree" "$TESTED"
(
    cd "$replay/tree"
    python3 -m venv .venv
    . .venv/bin/activate
    python -m pip install -e '.[dev]'
    verify_batch12_core "$TESTED"
    python -m experiments.sphere_adams_comparison --verify-products "$charts"
    python -m experiments.sphere_adams_comparison --verify-module "$charts"
    test -z "$(git status --porcelain)"
)
```

Check the separate [SagePod](https://github.com/flengyel/sagepod) container. When running, replay the [nine files](wsl2_development.md#optional-sagemath-replay-with-sagepod) from a clean `git archive` with `REV="$TESTED"` replacing the first revision assignment in the recipe. Use `/sage/sage -python -m pytest -p no:faulthandler -o addopts="" -q -ra` with the listed files. Only inside the container unset `PYTHONFAULTHANDLER` and export `PYTHONPATH="$work/src:$work"`. Record the actual container, versions, revision, exit and counts. Distinguish an unavailable container from a failed run. Never combine overlapping totals.

## 8. Evidence and publication

Inspect `git log --reverse --format='%H %P %s' "$BASE..$TESTED"`, each topic's paths, `git diff --stat "$BASE" "$TESTED"` and `git diff --check "$BASE" "$TESTED"`. Repin and repeat affected checks after any amendment.

Write `docs/development/Gemini4-Nano-Batch12-Report.md`. Lead with the simultaneous module and the two different splitting questions. Include the general identities, basis algorithm, complete action tables, perfect pairing, section obstruction, exact ranks, reproducible supports, pairings, negative controls, chart counts by stage, the earlier corrections, full parents and paths, commands, versions, wheel hashes, results, interruptions and limitations. Separate local results and hosted jobs by exact SHA. With the draft present, run the two tests below, record their outcome, then rerun on the final text before committing. Relay the report SHA after commit.

```bash
cd "$ROOT"
test "$(git rev-parse HEAD)" = "$TESTED"
python -m pytest -o addopts='' -q tests/test_documentation_links.py tests/test_package_metadata.py
git add -- "$report"
test "$(git diff --cached --name-only)" = "$report"
git diff --cached --check
git commit -m "Report Batch 12 module and Hopf section checks"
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

If the remote moves, inspect and preserve the intervening work. Integrate safely before pushing, refreshing evidence and rerunning affected checks. If a later commit appears after the push, identify it separately. Never force-push. Remove only temporary resources created for this assignment. Relay links to the commits, comparisons and report, actual remote head, readback, report hash, checks, deviations and open questions. Check Actions by exact SHA when available. Distinguish absent, pending and unchecked runs. **Stop for coordinator review before Batch 13.**
