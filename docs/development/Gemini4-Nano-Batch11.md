# Gemini 4 Nano · Batch 11 · Left and right multiplication by $h_0$ on the 14-sphere

**Prove that the connecting class $[p]\in E_2^{33,6}(S^{14})$ is killed by left multiplication by $h_0$ and generates a right cyclic module of length three.** Explain the difference by a chain homotopy and the algebraic EHP sequence. Compute the full groups in filtrations six through eight. Compare with the exported differential into filtration eight only after the independent calculation.

First correct the proof and the retained-row check in the [Batch 10 review](Gemini4-Nano-Batch10-Review.md). Work through verification, separate implementation and evidence commits, ordinary fast-forward push and readback in Debian WSL2. Stop for review.

## 1. Starting revision and scope

Read [AGENTS.md](../../AGENTS.md), [GUIDELINES.md](../../GUIDELINES.md), [README.md](../../README.md), [pyproject.toml](../../pyproject.toml), [CI](../../.github/workflows/ci.yml), the [WSL2 guide](wsl2_development.md), the [Batch 10 assignment](Gemini4-Nano-Batch10.md), [report](Gemini4-Nano-Batch10-Report.md) and review. Use clean `main` in `flengyel/SimplicialTensors`. Leave work in progress intact, using a separate clean checkout if necessary.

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
prior=44e9d90be091355fe31d038c83a60a45d6503f16
assignment=docs/development/Gemini4-Nano-Batch11.md
report=docs/development/Gemini4-Nano-Batch11-Report.md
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
charts=$(mktemp -d /tmp/adams11.XXXXXXXX)
pin=765bf2f13b8022a7e3c016ba419d778b9a8901df
for page in 2 3 4 5 6 7 8; do
    file="E${page}_76.csv"
    curl -fsSL "https://raw.githubusercontent.com/jfbaer/adams-ehp/$pin/charts/data/$file" -o "$charts/$file"
    git hash-object "$charts/$file"
done
```

Inspect intervening commits first. If another submission or handoff exists, avoid duplicate work. Check the ignored environment before reuse, verify launchers and imports as in the WSL2 guide and keep optional dependencies separate. Before editing, reproduce section 2 and run the baseline in section 7.

Limit implementation to [sphere script](../../experiments/sphere_adams_comparison.py), [tests](../../tests/test_sphere_adams_comparison.py) and [guide](../experiments/sphere_adams_comparison.md), plus the two prose corrections to the [benchmark guide](../experiments/integer_linalg_benchmarks.md). Add the report alone afterwards. Preserve `src/`, other experiments and tests, benchmark code, historical implementations, packaging, dependencies, CI, manuscripts, notebooks, research notes, generated data and earlier handoffs. Keep standard-library Python 3.10+ for the experiment. No network in tests, no new timings or stored matrices.

## 2. Close the Batch 10 findings first

1. In the connecting-map proof put $S=S_{15}$, $H=H_{15}$ and $dW=R^2B$. Prove $a=HW+RT$ is a cycle, $U=W+S(RT)$ lifts it, and $dU=RZ$. Show independence of lift and representative by comparing $U'$ lifting $a+dh$ with $U+d(Sh)$. Remove the extra $dW$ inside the disputed bracket. Regress the error on the 69-term $W$ and on $W'=W+d(SL)$. Verify $H(dU)=0$ and $H(dU+dW)=R^2u\ne0$ **as chains**. Separate cycles $Z,p$ from primitives and two evaluations of one detector from a dual basis.
2. State exactly which helpers validate coordinate types, adjacency, first bound and membership in a specified bidegree. Indexed witnesses, section tails and new operations with an explicit domain must check raw words before cancellation. State preconditions for formal products and straightening. Preserve all legitimate zeros, duplicates and the unit.
3. At comparison entry check every retained row on every page against its dictionary key and three numeric columns. Keep the prefilter checks on the same hashed bytes, including duplicate rejection. There are 462,060 parsed rows and 15,220 retained rows, respectively 3,049, 2,209, 2,086 and four times 1,969. Count **distinct** rows in each pass. Mutate page four after parsing, one change at a time. Change the filtration of `15_31_13_0` from 13 to 99 (the target from `15_32_9`), the stem of `10_33_6` to 500 and a key independently of the row name. Require failure before comparison succeeds. Use ordinary string-valued CSV fixtures. A blank target must be the empty field. Reject a lone semicolon and missing components in a list without changing genuine multiple targets. Keep the previous numeric counts, suffix checks and five output decompositions.
4. In the benchmark guide separate checks common to all completed records from growth and probe measurements, probe limits and RSS, and timing samples, scope and repetition verdicts. Give Smith at cap zero on the empty $0\times3$ input (left zero, right one) and the zero $3\times4$ input (left one, right unobserved). Preserve the distinction between absent, unobserved and sampled zero. No benchmark implementation work.

## 3. A homotopy and its obstruction to desuspension

Use [Baer's presentation and EHP conventions](https://github.com/jfbaer/adams-ehp/blob/765bf2f13b8022a7e3c016ba419d778b9a8901df/paper/lambda.tex#L238-L285) and the existing [lambda guide](../experiments/baer_integral_lambda.md). In $C_N(s,f)$ take **all** admissible words of length $f$ and sum $s$, with nonnegative indices, first index below $N$ and $i_{j+1}\le2i_j$. Include the empty word in $(0,0)$ and use zero spaces in negative degrees. Work over $\mathbb F_2$. The differential has degree $(-1,1)$. Write $L_0$ and $R$ for left and right multiplication by $\lambda_0$ with straightening, $E$ for inclusion, $H_N$ for removal of an initial $N-1$ (zero otherwise) and $S_N$ for prefixing $N-1$. Write $P_N$ for the connecting map to the homology of $C_{N-1}$. Suppress inclusions only after checking the domains.

On the free algebra define the derivation $D(1)=0$, $D\lambda_i=\lambda_{i+1}$. Prove the following claims for all degrees. Finite tests are checks on the proof.

1. **Descent.** Let $\rho_{a,e}$ be the sum of the two sides of the straightening relation

   $$
   \lambda_a\lambda_{2a+1+e}=
   \sum_{0\le2j<e}\binom{e-1-j}{j}\lambda_{a+e-j}\lambda_{2a+1+j}.
   $$

   Prove in the **free** algebra that $D\rho_{a,e}=\rho_{a,e+1}+\rho_{a+1,e-2}$ for $e\ge2$. For $e=0,1$ only the first summand remains. One proof uses $F_e(t)=\sum_{0\le2j<e}\binom{e-1-j}{j}t^j$, $F_0=0$, $F_1=1$, $F_{e+1}=F_e+tF_{e-1}$ for $e\ge1$. Compare $(1+t)F_e$ with $F_{e+1}+t^2F_{e-2}$. Deduce that the ideal of relations is preserved.
2. **Commutator.** Prove $dD+Dd=L_0+R$. Both sides are derivations in characteristic two. Check the generators, including $i=0$ separately. For $i>0$ the coefficient of $(i,0)$ is one. For $(i-k,k)$ with $1\le k\le i$ the residual coefficient is $\binom{i-1-k}{k-1}$ with out-of-range binomials zero. Match the straightening of $(0,i)$.
3. **Unstable domains.** Show $D\colon C_N(s,f)\to C_{N+1}(s+1,f)$ and $H_{N+1}D=E^2H_N$ for $N\ge2$. Raising a noninitial index can create just one violation, a pair $(a,2a+1)$, which is zero. Prove $L_0$ preserves the sphere bound using the [straightening estimate](Gemini4-Nano-Batch9-Review.md#2-the-chain-section). The commutator identity on $C_N$ has an implicit suspension on its right side. Lifting $E^2H_Nx$ by $Dx$ for a cycle gives

   $$
   (L_0+R)[x]=P_{N+1}E^2H_N[x]\quad\text{on } S^N.
   $$

   Show why one suspension suffices and can be necessary. For $x=(1)$ on $S^2$, $L_0x=0$, $Rx=(1,0)$ has no incoming boundary, and $d(2)=Rx$ on $S^3$.

Check the free identities before any reduction for $0\le a\le20$, $0\le e\le40$ (861 pairs) and the generator identity through $i=100$. Test the unstable identities on $2\le N\le15$, $0\le s\le8$, $0\le f\le3$ (1,205 words), all 362 words of $C_{27}(20,4)$ and all 22,378 words of $C_{14}(33,6)$. Check raw inputs before XOR, empty words, the zero relation and wrong-sphere cases.

## 4. The two actions on connecting classes

For $n\ge3$ and $g\in C_{2n-3}(s,f)$ set $\epsilon=(n-2)\bmod 2$ and $\Theta_n=(dS_n+S_nd)E^2$. This is a chain map of degree $(n-2,2)$ into $C_{n-1}$. It represents $P_nE^2$ on cycles. Use the proved Batch 10 identity $H_{n-1}\Theta_n=\epsilon L_0$.

Construct a homotopy on all chains. With $A_n=S_nE^2$ and $B_n=S_n E D$ on this domain, put

$$
J_n=D\Theta_n+\epsilon(RA_n+dB_n+B_nd).
$$

Term by term this is defined in $C_n(s+n-1,f+2)$. Show $H_nJ_n=0$, so the sum lands in $C_{n-1}$. Indeed $H_nD\Theta_n=\epsilon E^2L_0$ and $H_n(dB_n+B_nd)=E^2(L_0+R)$. Now prove

$$
dJ_n+J_nd=L_0\Theta_n+(1+\epsilon)R\Theta_n.
$$

Deduce that $L_0P_nE^2=0$ for odd $n$ and $L_0P_nE^2=RP_nE^2$ for even $n$ on homology. Keep the $E^2$ restriction. Check both identities on the Batch 10 second-Hopf grids (1,355 small words and 362 at $n=15$). Include noncycles. Omitting $B_nd$ fails the domain test already at $n=3$, $g=(2)$, since $Dd(2)=(1,1)+(2,0)$.

## 5. Determine the exact right exponent of $[p]$

Use $G=(3,5,9,3)+(5,3,5,7)+(5,9,3,3)+(6,6,5,3)$ in $C_{27}(20,4)$ and $p=\Theta_{15}G=d(S_{15}E^2G)$ in $C_{14}(33,6)$. Recheck the Batch 10 witnesses. Use the actual 16-term $Q$ printed in the [report](Gemini4-Nano-Batch10-Report.md). Different valid primitives can have the same length.

- $DG$ has 16 terms and already lies on $S^{27}$. Check $dDG=L_0G+RG$ and $DG+Q=d((6,9,7)+(14,5,3))$. Check the four terms of that difference. Distinguish equality of chains from agreement modulo boundaries.
- $Dp$ has 71 terms on $S^{15}$. $J_{15}G$ has 18 terms on $S^{14}$. Verify the latter's differential is the 29-term $L_0p$. Check $L_0Rp=RL_0p$ and extend the boundary certificate along the right cyclic module.
- Detect $R^2G$ on $S^{27}$ by a functional annihilating every incoming column. Pull it back along $H_{14}$ to detect $Rp$, using $H_{14}Rp=RL_0G$ and the primitive $RDG$ for its difference from $R^2G$. Exhibit a primitive $Y\in C_{27}(21,6)$ for $R^3G$. I found one of 57 terms. Now $H_{14}R^2p$ is a boundary with primitive $R^2DG+Y$. **This does not decide $[R^2p]$.**
- Construct a functional on $C_{14}(33,8)$ killing every incoming column and taking value one on $R^2p$. Check it against the original columns. Prove $R^3p$ is a boundary by verifying that $K=A_{15}R^3G+d(A_{15}Y)$ has zero Hopf image and $dK=R^3p$. My choice gave 257 terms in $C_{14}(34,8)$. Any verified $Y,K$ suffice.
- Deduce the right module generated by $[p]$ is $\mathbb F_2[r]/(r^3)$ with generator in filtration six. State why the three iterates are independent. Give exact supports for the primitives and detectors via a deterministic offline command.

### Acceptance data

Compute both adjacent maps in each row. Use $C_N(s+1,f-1)\to C_N(s,f)\to C_N(s-1,f+1)$. Verify basis membership, the composite on **every** source word and the named cycles directly. The final column adjoins the indicated vector to the incoming image.

| $(N,s,f)$ | Source, middle, target | Incoming, outgoing | Dimension | Augmented rank |
| --- | --- | --- | ---: | --- |
| $(27,21,4)$ | 105, 414, 1,124 | 90, 324 | 0 | $DG+Q$ gives 90 |
| $(27,20,6)$ | 1,338, 2,879, 4,885 | 968, 1,910 | 1 | $R^2G$ gives 969 |
| $(27,20,7)$ | 3,557, 6,337, 9,097 | 2,400, 3,937 | 0 | $R^3G$ gives 2,400 |
| $(14,33,6)$ | 5,590, 22,378, 67,513 | 4,727, 17,648 | 3 | $p$ gives 4,728, then $R^2A$ gives 4,729 |
| $(14,33,7)$ | 25,193, 78,774, 197,074 | 20,031, 58,740 | 3 | $Rp$ gives 20,032 |
| $(14,33,8)$ | 91,441, 236,584, 507,692 | 68,798, 167,785 | 1 | $R^2p$ gives 68,799 |

Here $A=(12,7,7,7)+(8,7,11,7)$ is the Batch 10 cycle, distinct from the operator $A_n$. Retain the earlier independent pair in filtration six. Its two classes do not span.

**A sparse implementation suffices.** Enumerate admissible words in increasing lexicographic order. For each map, index the target and stream source differentials as sets of indices. Eliminate by the largest index. Retain one sparse column per pivot and discard it when the map is finished. Bound caches for long runs. Avoid an integer as wide as the full target for every column, a dense matrix or a full change-of-basis matrix. To construct a detector, reduce the cycle to a nonzero remainder. Set one free coordinate in its support to one and the other free coordinates to zero. Solve pivot equations in increasing order, then recheck against every unreduced column. With the largest free index of the remainder I obtained supports of 41 and 520 for $Rp,R^2p$ respectively. Support size is not a minimality claim or acceptance criterion.

Use `python -m experiments.sphere_adams_comparison --verify-products` for the complete offline calculation and witness output. Keep the large maps in this explicit run. Run the general checks on small grids and the direct identities on $G,p$ in ordinary tests and comparison. Test sparse ranks, detector construction and full composites on smaller rows against the existing method. Add negative controls for a wrong domain, a changed primitive, a detector hitting a boundary, a dependent vector, conflating $DG$ with $Q$ and inferring vanishing from a zero Hopf class. Preserve existing entry points. Keep tests offline. Include the large run at both clean tested checkouts.

## 6. Read the charts independently

Use the [pinned files](https://github.com/jfbaer/adams-ehp/tree/765bf2f13b8022a7e3c016ba419d778b9a8901df/charts/data) checked in section 1. Compare numeric $E_2$ multiplicities with all six rows in a run with both `--verify-products` and the chart directory. The ordinary chart commands must also check the following fields, each named target and its degree. Blanks below mean literal empty fields.

| Source | Field | $E_2$ | $E_3$ through $E_8$ |
| --- | --- | --- | --- |
| `27_20_5` | `h0target` | `27_20_6` | same |
| `27_20_6` | `h0target` | blank | blank |
| `27_20_5`, `27_20_6` | `E` | `28_20_5`, `28_20_6` respectively | same |
| `28_20_5`, `28_20_6` | `E` | `29_20_5`, `29_20_6` respectively | same |
| `29_20_5` | `P` | `14_33_7_0` | same |
| `14_33_6_0` | `h0target` | `14_33_7_0` | same |
| `14_33_7_0` | `H` | `27_20_6` | same |
| `14_33_7_0` | `E` | blank | blank |
| `14_33_7_0` | `h0target` | `14_33_8` | blank |
| `29_20_6` | `P` | `14_33_8` | blank |
| `14_34_6_0` | `drinfo`, `drtarget` | `2`, `14_33_8` | this source absent |

Check that `14_33_8` itself is absent on pages three through eight. Mutate each kind of field or absence in offline fixtures, including a reused page-two target. Keep the earlier 91 checks. Distinguish the proved $E_2$ statement from the exported $d_2$. Given that entry, the unique nonzero target class is $R^2[p]$ by dimension and the detector. The export supplies the differential. No chain identification from a suffix, independent proof of that differential, hidden extension, homotopy order or priority claim follows. Keep the [extension proof](../research/unstable_sphere_groups_at_two.md#splitting-the-extension-on-the-16-sphere) separate.

## 7. Verify by revision

Use Bash in the same session with `ROOT`, `BASE`, `report` and absolute `charts` as above. Run serially. Record versions, full SHAs and clean status. Define the following function before editing and run `verify_batch11_core "$BASE"`. After topic commits with regressions and documentation, set `TESTED=$(git rev-parse HEAD)` and run `verify_batch11_core "$TESTED"`. Keep the complete offline output outside Git.

```bash
verify_batch11_core() (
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
    if test "$1" != "$BASE"; then
        python -m experiments.sphere_adams_comparison --verify-products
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

At `BASE` and `TESTED` use a separate fresh `python -m pip install -e '.[dev]' 'dask[bag]' networkx` environment for the [four-file optional selection](wsl2_development.md#test-suite-and-ci-commands). Follow both [isolated wheel blocks](wsl2_development.md#isolated-wheel-test) from that revision with a fresh directory and one newly built wheel per revision. Record its size and SHA-256. Check `pip check`, isolated `python -I` smoke tests outside the source tree in both modes, both opposite modes failing for the expected dependency reasons and optional `horn_map_reduce`. Expect 1,062 passes, 25 skips and 186 subtests in the baseline core, 60 passes and two deselections separately in optional, and 144 missing horn indices. Explain changes and skips.

Repeat in a clean detached worktree with a fresh installation, including the comparison with the calculated product dimensions.

```bash
replay=$(mktemp -d)
git worktree add --detach "$replay/tree" "$TESTED"
(
    cd "$replay/tree"
    python3 -m venv .venv
    . .venv/bin/activate
    python -m pip install -e '.[dev]'
    verify_batch11_core "$TESTED"
    python -m experiments.sphere_adams_comparison --verify-products "$charts"
    test -z "$(git status --porcelain)"
)
```

Check the separate [SagePod](https://github.com/flengyel/sagepod) container. When running, replay the [nine files](wsl2_development.md#optional-sagemath-replay-with-sagepod) from a clean `git archive` with `REV="$TESTED"` replacing the first revision assignment in the recipe. Use `/sage/sage -python -m pytest -p no:faulthandler -o addopts="" -q -ra` with the listed files. Only inside the container unset `PYTHONFAULTHANDLER` and export `PYTHONPATH="$work/src:$work"`. Record the actual container, versions, revision, exit and counts. Distinguish an unavailable container from a failed run. Never combine overlapping totals.

## 8. Evidence and publication

Inspect `git log --reverse --format='%H %P %s' "$BASE..$TESTED"`, each topic's paths, `git diff --stat "$BASE" "$TESTED"` and `git diff --check "$BASE" "$TESTED"`. Repin and repeat affected checks after any amendment.

Write `docs/development/Gemini4-Nano-Batch11-Report.md`. Lead with the two actions on $[p]$ and the distinction between $E_2$ and the exported $d_2$. Include the derivation and domain checks, exact ranks, reproducible supports, pairings, negative controls, chart counts by stage, the earlier corrections, full parents and paths, commands, versions, wheel hashes, results, interruptions and limitations. Separate local results and hosted jobs by exact SHA. With the draft present, run the two tests below, record their outcome, then rerun on the final text before committing. Relay the report SHA after commit.

```bash
cd "$ROOT"
test "$(git rev-parse HEAD)" = "$TESTED"
python -m pytest -o addopts='' -q tests/test_documentation_links.py tests/test_package_metadata.py
git add -- "$report"
test "$(git diff --cached --name-only)" = "$report"
git diff --cached --check
git commit -m "Report Batch 11 left and right products on the 14-sphere"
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

If the remote moves, inspect and preserve the intervening work. Integrate safely before pushing, refreshing evidence and rerunning affected checks. If a later commit appears after the push, identify it separately. Never force-push. Remove only temporary resources created for this assignment. Relay links to the commits, comparisons and report, actual remote head, readback, report hash, checks, deviations and open questions. Check Actions by exact SHA when available. Distinguish absent, pending and unchecked runs. **Stop for coordinator review before Batch 12.**
