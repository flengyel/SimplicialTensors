# Gemini 4 Nano · Batch 15 · Hopf towers in SimplicialTensors

**Compute the full graded Hopf extension of a specified sphere and stem from the installed library.** Return the finite strings, genuine infinite towers, two extension invariants and verifiable sections or obstructions. Compute which scalar tests decide splitting, both for abstract extensions and for submodules of a fixed source. Supply tests, worked API documentation and a separate evidence report.

**Released with the [Batch 14 review](Gemini4-Nano-Batch14-Review.md).** Batch 14 is accepted. Execute Batch 15 only. The two qualifications in §4 of the review are requirements for the new library and its tests. Leave the historical files intact. Stop after the Batch 15 report for independent coordinator review.

**Order of work.** After the baseline, first implement exact chain groups, the direct free tower and the full-stem calculation. Then implement extension maps, restrictions and sections. Finally implement the scalar observations and realization tests. Add independent small tests with each topic. Finish with the installed examples, the complete audit and the report. Keep all three mathematical parts in this batch.

## 1. Pin the inputs

Work in Debian WSL2 on `flengyel/SimplicialTensors`. Florian relays the handoff. Read the following at the actual starting revision. Numbered equations and theorems refer to the paper.

- `AGENTS.md`, `GUIDELINES.md`, `README.md`, `pyproject.toml`, `.github/workflows/ci.yml` and `docs/development/wsl2_development.md`.
- In `docs/development/` read the assignments, reports and reviews for Batches 13 and 14, including qualifications and any accepted follow-ups. Review the actual implementation and tests at the accepted commits. Record the full Batch 14 assignment, TESTED, REPORT and acceptance SHAs. Never infer any of them from a proposed assignment.
- Read [Hopf quotients and infinite towers](https://github.com/flengyel/SimplicialTensors/blob/69a31cf9e52026cefdff2e4323d52d9e7a00ab6a/tex/HopfTowers/HopfTowers.pdf), the [source](https://github.com/flengyel/SimplicialTensors/blob/69a31cf9e52026cefdff2e4323d52d9e7a00ab6a/tex/HopfTowers/HopfTowers.tex), [independent calculation and output](https://github.com/flengyel/SimplicialTensors/tree/69a31cf9e52026cefdff2e4323d52d9e7a00ab6a/tex/HopfTowers), the [Batch 13 review](https://github.com/flengyel/SimplicialTensors/blob/ad7bb32ae870fd2a28540cecb57b883d384bd4f9/docs/development/Gemini4-Nano-Batch13-Review.md) and [Batch 14 assignment](https://github.com/flengyel/SimplicialTensors/blob/ad7bb32ae870fd2a28540cecb57b883d384bd4f9/docs/development/Gemini4-Nano-Batch14.md). The paper commit pins the mathematical inputs. The implementation base is the later, accepted branch tip.

The [submitted Batch 14 report](Gemini4-Nano-Batch14-Report.md) follows TESTED `bff1fefdbea19f120d6c0782dd92889dc7bf95c7`. The reviewed main tip after the submission is `e4436344bd1fce513644d8a4cf1fc8ce2e5ee20e`. It includes the eight-label work and [rank-two boundary reconstruction](../../tex/Amplituhedra/BoundaryReconstruction/README.md). Preserve `tex/Amplituhedra/`, including `TwoRelations/`, `RecursiveGeometry/` and `BoundaryReconstruction/`, and all existing links to them. Preserve the kernel-sequence changes. Keep amplituhedron implementation and mathematical review outside this batch.

Use a separate clean checkout if necessary. Inspect the origin and worktrees before pulling. Keep any other checkout, its environments, local commits and running processes intact.

```bash
set -euo pipefail
ROOT=$(git rev-parse --show-toplevel)
cd "$ROOT"
git remote get-url origin
git worktree list
git status --short --branch
test "$(git branch --show-current)" = main
test -z "$(git status --porcelain)"
git fetch origin main
git pull --ff-only origin main
BASE=$(git rev-parse HEAD)
test "$BASE" = "$(git rev-parse origin/main)"
paper=69a31cf9e52026cefdff2e4323d52d9e7a00ab6a
old=3f17b6bd98d751ddb7b5b4d29bf35339d6d107f2
prior=ad7bb32ae870fd2a28540cecb57b883d384bd4f9
base14=15b1e2f18edaee01c9c965df68c42aa48682d55b
tested14=bff1fefdbea19f120d6c0782dd92889dc7bf95c7
report14=542b4cd7c6594e4700d6c41434f93c1e1a5ab251
reviewed=e4436344bd1fce513644d8a4cf1fc8ce2e5ee20e
dev=docs/development/Gemini4-Nano-Batch
assignment=${dev}15.md
report=${dev}15-Report.md
for path in "${dev}14-Report.md" "${dev}14-Review.md" "$assignment"; do
    if ! git cat-file -e "$BASE:$path" 2>/dev/null; then
        printf 'Incomplete handoff. Missing %s at %s\n' "$path" "$BASE" >&2
        exit 1
    fi
done
assigned=$(git log -1 --format=%H --diff-filter=A "$BASE" -- "$assignment")
test -n "$assigned"
git merge-base --is-ancestor "$old" "$prior"
git merge-base --is-ancestor "$prior" "$paper"
git merge-base --is-ancestor "$paper" "$base14"
git merge-base --is-ancestor "$base14" "$tested14"
test "$(git rev-list --parents -n 1 "$report14")" = "$report14 $tested14"
test "$(git diff --name-only "$tested14" "$report14")" = "${dev}14-Report.md"
git merge-base --is-ancestor "$report14" "$reviewed"
git merge-base --is-ancestor "$reviewed" "$assigned"
test "$(git log -1 --format=%H --diff-filter=A "$BASE" -- "${dev}14-Review.md")" = "$assigned"
git diff --exit-code "$assigned" "$BASE" -- "$assignment" "${dev}14-Review.md"
git diff --exit-code "$report14" "$BASE" -- "${dev}14-Report.md" \
    experiments/sphere_adams_comparison.py tests/test_sphere_adams_comparison.py \
    docs/experiments/sphere_adams_comparison.md experiments/baer_integral_lambda.py
printf '%s  %s\n' 3a6245247febc7216875d1feffdd1ed8273255d431d4e391c0317dff4d04ccc9 \
    "${dev}14-Report.md" | sha256sum -c -
printf 'ASSIGNMENT=%s\nBASE=%s\n' "$assigned" "$BASE"
git merge-base --is-ancestor "$assigned" "$BASE"
git log --reverse --format='%H %P %s' "$prior..$BASE"
git show "$assigned:$assignment" | cmp - "$assignment"
git diff --exit-code "$prior" "$BASE" -- "${dev}13.md" "${dev}13-Report.md" \
    "${dev}13-Review.md" "${dev}14.md"
git diff --exit-code "$paper" "$BASE" -- tex/HopfTowers
for path in "${dev}14-Report.md" "${dev}14-Review.md"; do
    git show "$BASE:$path" | cmp - "$path"
    git log -1 --format='%H %P %s' "$BASE" -- "$path"
done
test ! -e "$report"
test ! -e "${dev}15-Review.md"
unset PYTHONPATH PYTHONHOME
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
evidence=$(mktemp -d /tmp/hopf15.XXXXXXXX)
```

The commit introducing both files is the Batch 14 acceptance and the Batch 15 assignment. BASE is the actual clean starting tip. Check the review verdict and the ancestry above. Inspect any changes to the named inputs, intervening work, a prior submission or a newer handoff before proceeding. Resolve discrepancies with the coordinator. Do not guess a replacement baseline. Run the baseline checks in §8 of this assignment before editing.

## 2. Package boundary and public operations

Add one lazy public module, `src/simplicial_tensors/hopf_towers.py`. Put private helpers beside it as needed, for example `_hopf_lambda.py` and `_hopf_extensions.py`. Use standard-library Python 3.10+ for this computation. Keep the existing package dependencies, optional extras, package layout and version. The following example must work outside a checkout.

```python
from simplicial_tensors import hopf_towers as ht

tower = ht.hopf_tower(6)
assert tower is not None
assert (tower.stem, tower.birth, tower.beta_nonzero) == (5, 2, False)
assert set(tower.lift) == {(5, 0), (3, 2)}
assert ht.hopf_tower(3) is None

stem = ht.hopf_stem(3, 3)
assert (stem.beta_rank, stem.gamma_rank) == (1, 0)
assert (stem.left_split, stem.right_split, stem.common_split) == (False, False, False)
```

Use these names and the example fields. Define and document the detailed types of the remaining arguments and results. Supply the following operations as functions or methods with typed, inspectable results.

| Operation | Required computation |
|---|---|
| `lambda_group(n, stem, filtration)` | Ordered bases, adjacent differentials, ranks, homology basis, cycle coordinates, witnesses of membership or nonmembership in the boundaries |
| `hopf_stem(n, stem)` | The full source, kernel, image, both actions, projection, intervals, invariants, section decisions and supporting maps |
| `hopf_tower(n)` | Direct calculation for the infinite image in stem $n-1$, or `None` for odd $n$. Include its birth, lift and proof of the top value |
| Extension construction and analysis | Graded finite matrices, finite lists of finite or free intervals, restriction to a specified source or tail, recovery of the two maps, sections and failed equations |
| Observation and realization | Deciding and decodable tests, minimum counts and witnesses, and the family of classes with specified embedded ends |

Return mathematical objects for general inputs. Give deterministic ordered coordinates, immutable data or defensive copies, and enough basis information to apply the maps to new inputs. Empty matrices retain both dimensions. Specify rows, columns, offsets and conventions for an empty chain versus the unit chain.

**Permitted changes.** Add the new library module and its private helpers, `tests/test_hopf_towers.py` and additional focused `tests/test_hopf_*.py` files if useful. Update `src/simplicial_tensors/__init__.py`, `tests/test_package_metadata.py`, `tests/wheel_smoke.py`, the two README files at the root and in `docs/`, and the package counts in the WSL2 guide. Add `docs/api/hopf_towers.md`. Commit the report separately. Keep the release assignment and all earlier evidence unchanged.

**Preservation.** Leave `experiments/`, its catalog, `tests/test_sphere_adams_comparison.py`, `docs/experiments/sphere_adams_comparison.md`, `tex/`, CI, packaging, notebooks, unrelated library modules and all Batch 13 and 14 files as at BASE. No generated charts, matrices, virtual environments or logs in Git. Inventory the existing routines in `experiments/baer_integral_lambda.py` and `experiments/sphere_adams_comparison.py`, including the accepted flag solver. Factor the required mathematics once in the installed code. Retain the historical implementations as external comparisons. Do not import or execute an experiment, the paper script or a test from the package, read an answer file, alter search paths or depend on a source tree. Tests may compare the independent implementations. Preserve their original CLI behavior.

## 3. From words to full towers

Work over $F=\mathbb F_2$ on algebraic $E_2$. Follow §§7–9 of the paper. Retain the stem. Use $N\ge1$ for chain groups and $N\ge2$ for Hopf operations. Public stems and filtrations are nonnegative integers. A negative neighboring bidegree contributes the zero space.

1. Use **all** admissible words $i_1<N$, $0\le i_{j+1}\le 2i_j$, of sum $s$ and length $f$, including even and zero endings and the empty word at $(0,0)$. Keep straightening of arbitrary products distinct from validation of admissible input. Implement the mod-two relations and differential of §7. Before cancellation or cached lookup, validate raw data, including each copy of a repeated word. Reject booleans masquerading as integers, floats, negatives where forbidden, incorrect weights, lengths, sphere bounds, invalid shapes, invalid masks and entries other than exact bits. Allow integer grading shifts. Use specific exceptions with context, including under `python -O`.
2. Form $C_N(s+1,f-1)\xrightarrow{D_-}C_N(s,f)\xrightarrow{D_+}C_N(s-1,f+1)$. Verify $D_+D_-=0$ on every original incoming column. Use exact binary elimination with recorded combinations. Check cycles, independence modulo boundaries and spanning by rank. Reduce each asserted boundary to a primitive and redifferentiate it. For a nonzero class give a functional killing every incoming column and taking value one on the cycle. Reject a noncycle before testing its homology class. A rank alone is insufficient.
3. Compute $L$ by prefixing zero and straightening, $R$ by appending zero, and $H_N$ by deleting a leading $m=N-1$ and killing other words. On homology let $\ell,r$ denote the two actions. In source degree $f$ use
   $$
   V_f=M_N(s)_f,\qquad
   I_f=\operatorname{im}(H_N:V_f\to M_{2N-1}(s-m)_{f-1}),\qquad K_f=\ker H_N.
   $$
   Return the target embedding of $I$ as well as $q:V\to I$. Compute matrices by projecting actual images of representatives. Verify descent by testing boundaries and the defining identities. In particular $q\ell=0$, $qr=r_Iq$, $\ell r=r\ell=\ell^2$ and $\ell|_K=r_K$. The induced left action on $I$ is zero. For even $N$ the ordinary left product in the target agrees with $r$ on the image. For odd $N$, $rI=0$.
4. Check (8) independently. On target chains use $\Theta_{N+1}=(dS_{N+1}+S_{N+1}d)E^2$ with prefix $N$. Its homology map $U$ gives $\ell+r=UH_N$ and $H_NU=(m\bmod 2)\ell_{2N-1}$. On noncycles retain both terms. Test the index-raising derivation $D$ with $dD+Dd=L+R$ and $H_{N+1}D=E^2H_N$. Distinguish $D$ from $D_\pm$.
5. Represent right intervals as $[p,t)$ with an explicit infinite end, for example `None`. Return multiplicities, homogeneous generators and their translations, including generator changes sufficient to verify the decomposition in the original spaces. Verify occupied degrees and ranks of composites. Theorem 7 certifies stability at $b=s+1$. At $f=b$ the incoming append-zero map can miss the all-ones word. It is a cycle, so it adds no boundary. Include the outgoing differential at the cutoff. Compute $V,K,I$ through $b$ and check the transition to $b+1$ on the bounded regressions. A surviving string in the full stem continues freely. Never replace it by a zero terminal map. The next kernel top is zero and all socles occur below $b$. In stem zero the unit belongs to the source and kernel, with zero Hopf image.
6. For the direct tower operation use Theorem 8 and verify the lift by chains. Do not build the entire stem through filtration $N$ to answer this question. The image is zero in the stable limit for odd $N$. For even $N$ the free image is in stem $m$ only. Give source and target birth filtrations separately. The target birth is one lower.

| $N$ | Source birth | Lift | Birth obstruction $\beta$ |
|---|---:|---|---|
| $2$ | 1 | $\lambda_1$ | zero |
| $2^a$, $a\ge2$ | 1 | $\lambda_m$ | nonzero, with term $(m-1,1)$ |
| Other even $N$ | 2 | $d\lambda_N$ in $C_N$ | zero, with primitive $L\lambda_N$ for the left product |

The lift $d\lambda_N$ is a cycle in $C_N$ although $\lambda_N$ lies outside it. In all three even cases a right section exists. Only the second row lacks a common section in that stem. Supply a direct certificate and compare with the full calculation on small spheres. Explain the growth of the word spaces and bound caches. If imposing a resource limit, fail explicitly before returning an incomplete result.

## 4. The extension calculation

Use §§1–6 of the paper and the accepted finite criteria of Batch 14. For $0\to K\to V\xrightarrow q I\to0$ use fixed graded ends. Validate all maps, degrees, surjectivity, commutation and end actions before solving. In a linear splitting of $q$ put $T=\ell+r$, $B=\ell s_0$ and $C=Ts_0+s_0r_I$.

$$
r_K C=B r_I,\qquad
(B,C)\longmapsto(B+r_Kh,C+hr_I),\qquad
\beta(\bar v)=\overline{\ell w},\quad\gamma(v)=Tw\quad(rv=0\text{ for }\gamma).
$$

Here $qw=v$, $\bar J=J/rJ$, $J[r]=\ker r_J$. Return the actual degree-one maps on tops and socles with their bases. Check invariance under changes of lifts, naturality on both ends and addition. Support construction from the coordinates and recovery from actions, with one common kernel for all generators. In the finite ungraded matrix calculation do not require nilpotence for the classification. Restrict interval and flag algorithms to their stated domains.

- For a birth $v$ in degree $p$ choose $w$ in that degree. On a finite string of length $d$ put $a=r^dw$, $b'=\ell w$. Check $r^db'=ra$ and $\gamma(r^{d-1}v)=r^{d-1}b'+a$. A right section requires $a\in r^dK$. Recover a correction in $K_p$ or a separating functional on $K_{p+d}$. A free birth has no $a$ and no endpoint condition. Its right section is given by all translates of a lift. Reject artificial terminal relations.
- Compute the flags $P_d(J)=(J[r^d]+rJ)/rJ$, $P_0=0$, $S_d(J)=J[r]\cap r^{d-1}J$ and the isomorphisms $\delta_d$ of (5). Check both inclusions in (6) and equality of the induced layer maps. Test equality in common bases, including repeated lengths. For the layer at $d$, first check $\beta P_i(I)\subseteq P_i(K)$ for $i=d-1,d$ and $\gamma S_i(I)\subseteq S_i(K)$ for $i=d,d+1$. Where any inclusion fails, report the offending vector and mark the comparison undefined, or stop before constructing the quotient maps. For $d=1$ take $P_0=0$. Keep a defined inequality distinct from an undefined comparison. A left section exists iff $\beta=0$, and a common section iff both maps vanish. Distinguish two separate sections from a single map satisfying both conditions.
- Return an actual section of each available type in the given coordinates, checking $qs=1$ and the required intertwining equations, including the last translate of each finite interval. For a left-only section the corrections to successive lifts may differ. For a free tail specify a verified translation rule. For failure report a nonzero coordinate, failed inclusion, layer discrepancy or unsolvable equation with a witness.
- Distinguish a pullback to $r^jI$ with full kernel, a smaller simultaneous submodule and replacement of $I$ by $I/r^jI$. A proper free tail has zero top map into the original free interval and zero socle. A specified submodule may begin after $s+1$. Follow its own generators and stabilization, even when the ambient maps are already isomorphisms. In §6 of the paper the extension with $I=[0,\infty)$, $K=[1,\infty)$, $\ell w=y$ splits on the right, whereas replacing $I$ by any finite cutoff with that same top value fails the right test.

When testing sections one degree at a time, reject the candidate as soon as no compatible partial section remains. Later empty quotient spaces cannot restore a failed earlier constraint. Check this on the three-sphere in stem three.

Use finite presentations with explicit free continuations. Explain the coherent-root condition (7) for left-infinite sources. Do not decide it from a finite search, nor claim an algorithm for arbitrary infinite presentations.

## 5. Which observations decide splitting?

State the observation datum of §1 explicitly in the API guide,

$$
\mathfrak O=(\mathrm{Set},(\mathrm{surj},\mathrm{inj}),W,X,F,b,\mathcal P,\iota)
$$

with cartesian product and one-point unit. Worlds in $W$ are compatible pairs $(B,C)$ with fixed ends. The tests $X$ are tagged by kind and degree. The pairing $b$ is scalar evaluation, $b((B,C),(x,\phi))=\phi(\beta x)$ on the top and $b((B,C),(z,\psi))=\psi(\gamma z)$ on the socle. The probes $\mathcal P$ are all subsets of $X$, with $\iota$ their inclusions over $X$. Use the probe and frame adjunctions of §2.1. An unmixed test evaluates **one** homogeneous top input against a target functional, or one socle input against a target functional. In particular an arbitrary linear form on all top matrix entries need not be a single allowed test. The full reading gives a class in

$$
\mathcal M=\operatorname{Hom}_F^1(\bar I,\bar K)
          \oplus\operatorname{Hom}_F^1(I[r],K[r]).
$$

Implement the following finite-dimensional computations by linear algebra. Enumeration of all worlds or all subsets belongs in small independent tests.

1. Forget $\ell$ by taking $B+C$ modulo $r_Kh+hr_I$. Its kernel in $\mathcal M$ is the right-split space $\mathcal R$. For finite matrices, including nonnilpotent ones, verify that the image is the kernel of pushout along $r_K:K\to K(1)$, where $K(1)_j=K_{j+1}$. Compare $\mathcal R$ with the image of the diagonal pairs $(g,g)$ for $r$-linear $g$ of degree one. For interval ends compute $\mathcal R$ from (6). Compute $\mathcal U$ by requiring $\beta P_d(I)\subseteq P_{d-1}(K)$ and $\gamma S_d(I)\subseteq S_{d+1}(K)$. Compute $\mathcal V$ by keeping the two weak inclusions of (6) and omitting their layer equality. Check $\mathcal U\subseteq\mathcal R\subseteq\mathcal V$.
2. Return bases or defining equations for all three spaces. The coarsest reading of a fixed subset deciding right splitting is $\mathcal M/\mathcal U$. The underlying right extension gives $\mathcal M/\mathcal R$. All unmixed tests decodable from it together give $\mathcal M/\mathcal V$. Check that both successive kernel dimensions equal the sum of the products of the multiplicities of matching **finite** lengths, with target birth one degree higher. Construct an allowed separating family and a decision rule. Test sufficiency by checking that the common kernel of the requested tests lies in the right-split space. Return the two sharp worst-case counts $\operatorname{codim}\mathcal U$ and $\operatorname{codim}\mathcal R$ for unmixed and arbitrary linear queries. Verify the lower bound using the path at zero. State separately the coarseness assertion for fixed subsets and the lower bound for deterministic adaptive tests.
3. Given an ambient extension $\xi_0$ with **specified inclusions** $i:K\hookrightarrow K^\circ$, $u:I\hookrightarrow I^\circ$, implement Proposition C. Validate the embeddings. A class is realized precisely when $i_*\xi=u^*\xi_0$, or
   $$
   \bar i\,\beta=\beta^\circ\bar u,\qquad i\gamma=\gamma^\circ u|_{I[r]}.
   $$
   Compute the induced maps on tops and socles, since $\bar i$ and $\bar u$ can have kernels. Return the empty family with a failed equation, or a particular solution and a basis of the translations $\mathcal L=\operatorname{Hom}_F^1(\bar I,(K\cap rK^\circ)/rK)$ on $\beta$. For a requested realized class construct lifts in the ambient source and verify both closures, the exact intersection with $K^\circ$, and the image. Distinguish classes from embeddings.
4. For a nonempty family with no right-split member the decision is constantly false and costs zero. If a right-split member exists, use it as origin. Return $\dim\mathcal L-\dim(\mathcal L\cap\mathcal U_\beta)$ and a set of top tests attaining it, where $\mathcal U_\beta$ is the top factor of $\mathcal U$. For a free quotient right splitting costs zero. Common splitting is possible precisely when $\beta^\circ\bar u=0$, and then costs $\dim\mathcal L$ top tests. Do not return a zero-cost decision in place of an empty family.

Document exactly how the probe adjunction tests factorization along a report and how the frame adjunction selects the attainable reading. The extension classification follows from the two-term calculation. No general category-theory software is required.

## 6. Acceptance examples and independent checks

Derive the entries before comparing. Stop a failed comparison at the first differing map, word, boundary or basis conversion. Supply a small counterexample if the expected value is wrong. Never choose representatives or populate returned fields from the expected answers.

### 6.1 Full stems

The following are coordinator calculations with rightmost straightening and elimination modulo incoming columns. Check them from the installed API. Intervals are half-open in **source** filtration. The last column gives existence for left, right and common sections, in that order. The penultimate column gives the total ranks of the intrinsic maps.

| $(N,s)$ | $V$ | $I$ | $K$ | $(\operatorname{rank}\beta,\operatorname{rank}\gamma)$ | Sections |
|---|---|---|---|---|---|
| $(2,0)$ | $[0,\infty)$ | $0$ | $[0,\infty)$ | $(0,0)$ | yes, yes, yes |
| $(2,1)$ | $[1,\infty)$ | $[1,\infty)$ | $0$ | $(0,0)$ | yes, yes, yes |
| $(3,1)$ | $[1,2)$ | $0$ | $[1,2)$ | $(0,0)$ | yes, yes, yes |
| $(3,3)$ | $[2,4)$ | $[2,3)$ | $[3,4)$ | $(1,0)$ | no, no, no |
| $(4,3)$ | $[1,\infty)\oplus[2,4)$ | $[1,\infty)$ | $[2,4)$ | $(1,0)$ | no, yes, no |
| $(4,4)$ | $[2,3)\oplus[3,4)$ | $[2,3)$ | $[3,4)$ | $(1,1)$ | no, yes, no |
| $(6,5)$ | $[2,\infty)$ | $[2,\infty)$ | $0$ | $(0,0)$ | yes, yes, yes |
| $(6,7)$ | $[3,5)$ | $[3,4)$ | $[4,5)$ | $(1,0)$ | no, no, no |
| $(8,7)$ | $[1,\infty)\oplus[2,5)$ | $[1,\infty)$ | $[2,5)$ | $(1,0)$ | no, yes, no |
| $(8,10)$ | $[2,5)\oplus[3,6)\oplus[6,7)$ | $[2,5)$ | $[3,6)\oplus[6,7)$ | $(1,1)$ | no, yes, no |

For $(3,1)$ verify $[(1)]\ne0$ and $r[(1)]=[d(2)]=0$. At $(6,5)$ the lift is $(5,0)+(3,2)$, with both terms differentiating to $(3,1,0)$. A power-of-two test alone cannot certify this row.

### 6.2 Three different questions about concrete ends

- **Three-sphere, stem 3.** For $w=[(2,1)]$, $k=[(1,1,1)]$, check $d(2,2)=(1,1,1)+(2,1,0)$, $\ell w=rw=k$ and $(\beta,\gamma)=(1,0)$. With these abstract ends, deciding right splitting costs two unmixed tests or one linear test. With both full ends fixed in the known source only this class occurs and the cost is zero.
- **Four-sphere, stem 3.** Put $x=[(3)]$. Use the inclusions of the preceding $w,k$ into $S^4$. For $I=rI^\circ$ and $K=Fk$ verify both right-module sums $F[r]\,(rx)\oplus Fk$ and $F[r]\,(rx+w)\oplus Fk$. The two top values are 1 and 0. Both split on the right. Only the second splits simultaneously. One top test decides common splitting. Enlarging the kernel to $K^\circ$ kills this distinction. Test the further tail $r^5 I^\circ$, whose birth at 6 lies beyond the ambient cutoff 4.
- **Eight-sphere, stem 10.** Distinguish the full stem, the six-dimensional right submodule in Batch 14 §5, its five-dimensional first pullback and the two planes of the paper. Put $A=(7,3)$, $Y=LA=(4,3,3)$, $a=[(7,1,1,1)]$, $c=[(2,2,3,3)]$, $v=H_8a$ and $z=rc$. Redifferentiate the following three comparisons, the last on $S^{15}$.

$$
\begin{aligned}
d\big((7,2,2)+(7,4,0)\big)&=(7,1,1,1)+R^2A,\\
d\big((4,3,4)+(4,4,3)\big)&=(2,2,3,3)+RY,\\
d\big((2,2)+(4,0)\big)&=(1,1,1)+R^2(3).
\end{aligned}
$$

Use $A,Y$ for chains and $[A],[Y]$ for their classes. Thus $a=r^2[A]$, $c=r[Y]$, $z=r^2[Y]$ and $v=r^2[(3)]$. Recheck the four primitives and two functionals in §7.5. In the order of the paper script, the four incoming and augmented rank pairs must be $(2,3),(45,46),(45,45),(81,81)$. With $I=Fv$ and $K=Fz$, the lifts $a,a+c$ give $(1,1),(0,1)$ respectively. Only the first splits on the right. Both have the same socle value. One top test is necessary and sufficient. Compare with the four-dimensional inverse image of $Fv$ with the **entire** kernel of the six-dimensional submodule. That inverse image has separate left and right sections and no common section. Also test $K=0$ for this same $I$, where the nonzero socle value excludes realization.

In filtration six the full source has a further class. Verify the following cycle independently, writing each digit as one letter.

$$
X=112411+124111+222211+241111+411211 .
$$

At $(8,10,6)$ the middle dimension is 162 and the incoming and outgoing ranks are 81 and 80. Adjoining $X$ raises incoming rank to 82. Check $H_8X=0$ and that $LX,RX$ are boundaries. In particular $R^3Y$ bounds although the group is nonzero. The extra interval $[6,7)$ is absent from the Batch 14 submodule.

**The grading comparison from Batch 14.** On the five-dimensional first pullback put $w=r[A]+[Y]$. Verify the shift $M_{2,3}(+3)\cong M$ by sending $(w,rw,[Y],r[Y],r^2[Y])$ to $([p],[Rp],[c_{14}],[Rc_{14}],t)$ in the stem-33 notation of the review. Compare both actions and the projection to the two-dimensional quotient. Test all degrees, including quotient degrees, and reject the reversed shift. Use the verified small matrices for $M$ in the tests. No large stem-33 computation is needed in the default suite. The symbol $c_{14}$ here denotes the older cycle on $S^{14}$, distinct from $c$ in the two planes. The help text of the historical CLI reverses the shift. Keep its bytes unchanged.

### 6.3 Independent finite controls

Run the ten full-stem examples and the three concrete comparisons in normal pytest, including the short certificates. Put the complete sweeps in an explicitly invoked test file such as `tests/test_hopf_towers_audit.py`, enabled by `HOPF_TOWERS_AUDIT=1` with a documented skip reason otherwise. Use small direct oracles, independently solve section equations, and compare actual maps, fibers, witnesses and decisions before aggregating. Do not count replay of the paper script as a test of the new API.

| Domain from §10 and `check.py` | Required agreement |
|---|---|
| All 256 pairs of binary two-dimensional end operators | 6,496 presentations, 1,024 fixed-end classes, 406 left, 406 right, 256 common. Check 97,472 changes of ends, 71,596 additions and exactness on forgetting $\ell$ |
| Mixed graded example of §10 | 512 presentations, 128 classes, 2 left, 16 right, 1 common. For $x,y\in F^3$, $z\in F$, right splitting requires $y=(z,0,0)$ |
| Scalar observations on those classes | 22 distinct nonzero allowed forms, 2,180 joint kernels, 16 sufficient kernels. Sizes of $\mathcal U,\mathcal R,\mathcal V$ are 8, 16, 32. Minima are 4 unmixed and 3 arbitrary linear tests |
| One-step ends $[0,1),[1,2)$ | Check all 64 report/probe pairs. No nonconstant unmixed test descends along $\beta+\gamma$. Retain the extra decoder choices on unused values |
| $I=[0,1)$, $K^\circ=[0,2)^{\oplus2}\oplus[1,2)$ | For 64 lift pairs and 33 kernel submodules, compare all realized classes with direct lifts. Of 2,112 cases, 1,212 are empty. Exactly 588, 264, 48 cost 0, 1, 2 tests |
| Finite source length 1–8, target length 1–9 or free, target birth $-9$ through 10 | 2,164 compatible presentations and 2,076 right splittings. For the separate branch example of §6 check each cutoff through 12 |
| Chain identities for $2\le N\le15$, $0\le s\le8$, $0\le f\le3$ | 1,205 source words and 1,355 target words including noncycles |
| $1\le N\le10$, $0\le s\le9$ | At $f=s+1$ check 100 groups and 4,214 incoming columns. The 90 additional incoming words at the next step have zero differential. At $s+2,s+3$ check 200 groups and 8,608 incoming columns. Compare by word labels |
| Even $N=2,4,\ldots,32$ | Match every entry of the final table in `results.txt`, including both support sizes. Nonzero $\beta$ occurs exactly at 4, 8, 16, 32 in this range |

**Further controls.** For the split ambient extension with $I^\circ=I=[0,1)\oplus[0,2)$, $K^\circ=[0,2)$ and $K=rK^\circ$, the two top values vary independently and $\gamma=0$. Only the first top value affects right splitting. Verify $\dim\mathcal L=2$, $\dim(\mathcal L\cap\mathcal U_\beta)=1$ and cost one. This detects the erroneous rule that every direction must be observed. Also cover nonempty families with a constant negative answer.

Require a failure for each of the following with a diagnostic identifying the violated condition. Supply the corrupted input to the actual validator or witness checker.

- An invalid duplicate word that would cancel, an incorrect bidegree, a changed detector, a dropped term of one of the three primitives in §6.2 of this assignment and a noncycle.
- A nonsurjection, a wrong degree for each action or inclusion, inconsistent end actions, a false section at the last translate, a bit equal to `False` or `0.0`, and malformed input after warming a cache with equal integer keys.
- A forbidden top map from length one to two, a forbidden socle map from two to one, and different layer maps of equal rank on repeated strings. These are valid extensions failing the right test. Do not reject the presentations as malformed. On $J_1\oplus J_2$ test $\beta(\bar g_1)=\bar g_2$ alone and $\gamma(rg_2)=g_1$ alone. The first prevents defining $\beta_2$ and the second prevents defining $\gamma_1$. In contrast on $J_2\oplus J_2$ with $\beta$ the identity and $\gamma$ the swap, both layer maps exist and differ. Use the ungraded example or shift degrees compatibly. Never infer a comparison from a single historical `per_d_checks` row.
- A false claim that a free birth is killed at the computed cutoff, or that nonzero chain support guarantees nonzero homology.

Include positive tests for empty ends, zero-dimensional products, repeated lengths, negative degree shifts, non-coordinate graded changes of basis and independent changes of generators including a free generator plus a finite one. Exercise the direct graded solver on small accepted Batch 14 examples. Keep the potentially large historical computations out of the default tests.

## 7. Installation and documentation

- Add `hopf_towers` to the lazy `__all__` and mirror it under `TYPE_CHECKING`. Preserve the unknown-attribute error. At the paper pin there are 19 lazy exports and 30 package Python files. With $h$ new private modules the expected totals are 20 and $31+h$. Check BASE first. Update all exact counts and explicit names in both packaging tests, the root README and WSL2 guide. Keep the wheel manifest independent of discovery. Retain the omitted, unexpected and notebook-file controls. Add an omitted Hopf module control.
- In both wheel modes, under isolated Python outside the checkout, run the Python example from §2 of this assignment and at least one genuine free-tail or restricted-ends computation. Check fresh import laziness, installed paths of public and private modules, absence of the experiment and paper modules, and the actual answers. Retain all existing installation and optional-dependency controls.
- Link `docs/api/hopf_towers.md` from the library table and `docs/README.md`. Document signatures, fields, representations, coordinate conventions, exceptions, dependencies, limits, and which facts follow from proofs versus finite computations. Link §§1, 6–10 of the paper by name and give the frozen replay command. Include executable examples for the direct tower, full stem, a mixed extension and the two planes on $S^8$. Run the actual documentation examples in tests, using doctest or a bounded Markdown example test. Explain the distinct ambient, abstract and restricted questions, especially why a truncated chart does not certify an infinite tower.
- Preserve the claims at algebraic $E_2$. Make no assertion about later differentials, hidden extensions, geometric realizability, homotopy groups, priority or performance from these runs.

## 8. Verification by revision

Use Bash in one session. Inspect the cause of any failed guard and retain the evidence directory. Inspect `.venv` before reuse, or use a new checkout. Follow the WSL2 guide's prefix, executable, launcher and import checks. Keep Dask, NetworkX and Sage out of the core environment. Run the first block on BASE, before making edits. Save complete logs outside Git with the revision, exact command, exit status, Python and tool versions.

```bash
git check-ignore -v .venv/bin/python
if ! test -d .venv; then python3 -m venv .venv; fi
. .venv/bin/activate
python -m pip install -e '.[dev]'
python -m pip check
python -m pip install -e '.[dev]'
python -m pip check

verify_hopf15_core() (
    set -euo pipefail
    rev=$1
    label=$2
    test "$(git rev-parse HEAD)" = "$rev"
    test -z "$(git status --porcelain)"
    git rev-parse HEAD
    python -VV
    command -v python pytest ruff mypy bandit
    python -I - <<'PY'
from pathlib import Path
import sys, simplicial_tensors
root = Path.cwd().resolve()
assert Path(sys.prefix).resolve() == (root / ".venv").resolve()
assert Path(simplicial_tensors.__file__).resolve().is_relative_to(root / "src")
print(sys.executable, simplicial_tensors.__file__)
PY
    python -m pip check
    unset HOPF_TOWERS_AUDIT
    python -m pytest -o addopts='' -q -ra
    ruff check src tests --select F,E9
    mypy --ignore-missing-imports src/simplicial_tensors
    bandit -q -r src/simplicial_tensors -ll
    (cd tex/HopfTowers && sha256sum -c SHA256SUMS &&
        python -I check.py > "$evidence/$label-paper.txt" &&
        cmp results.txt "$evidence/$label-paper.txt")
    python -m experiments.sphere_adams_comparison --verify-flags \
        > "$evidence/$label-flags.txt"
    printf '%s  %s\n' 115794845713059ef087d800920f70645e560d5555f611baf87058e242be85af \
        "$evidence/$label-flags.txt" | sha256sum -c -
    if test "$rev" != "$BASE"; then
        HOPF_TOWERS_AUDIT=1 python -m pytest -o addopts='' -q -ra tests/test_hopf_*.py
        python -I -c 'from simplicial_tensors import hopf_towers as h; print(h.__file__)'
        cmp "$evidence/base-flags.txt" "$evidence/$label-flags.txt"
    fi
    test "$(git rev-parse HEAD)" = "$rev"
    test -z "$(git status --porcelain)"
)
verify_hopf15_core "$BASE" base
```

The coordinator's clean Linux CPython 3.12.16 replay on Batch 14 TESTED gave 1,089 passed, 25 skipped and 186 passing subtests. The separate optional run gave 60 passed and two deselected. These are comparison counts. Explain any differences at BASE and at TESTED. The figure 1,083 in the report precedes six new kernel-sequence tests. Compare the assignment, the actual BASE, TESTED and REPORT with Actions runs by full SHA. Inspect job conclusions and distinguish pending jobs, absent runs and unavailable status. Preserve the historical CLI refusal under optimization. Independently exercise public validation and a real calculation under `python -I -O`, using explicit checks that remain active under optimization. Vary the hash seed in ordinary subprocesses for ordered results. Keep new tests deterministic and offline.

Commit focused implementation, tests and documentation with explicit paths. Make the package export, manifest and metadata changes together. Never use `git add .`. The metadata test checks tracked files. Pin the complete implementation before final verification.

```bash
TESTED=$(git rev-parse HEAD)
test "$TESTED" != "$BASE"
git merge-base --is-ancestor "$BASE" "$TESTED"
git log --reverse --format='%H %P %s' --name-status "$BASE..$TESTED"
git diff --stat "$BASE" "$TESTED"
git diff --check "$BASE" "$TESTED"
git diff --exit-code "$BASE" "$TESTED" -- experiments tex docs/experiments \
    tests/test_sphere_adams_comparison.py 'docs/development/Gemini4-*' pyproject.toml .github
verify_hopf15_core "$TESTED" tested
replay=$(mktemp -d /tmp/hopf15-replay.XXXXXXXX)
git worktree add --detach "$replay/tree" "$TESTED"
(
    cd "$replay/tree"
    python3 -m venv .venv
    . .venv/bin/activate
    python -m pip install -e '.[dev]'
    python -m pip check
    python -m pip install -e '.[dev]'
    verify_hopf15_core "$TESTED" replay
)
cmp "$evidence/tested-paper.txt" "$evidence/replay-paper.txt"
cmp "$evidence/tested-flags.txt" "$evidence/replay-flags.txt"
sha256sum "$evidence"/*.txt
```

For BASE before editing and TESTED after committing, run the separate four-file optional selection and both isolated wheel blocks in `docs/development/wsl2_development.md`. Use fresh temporary environments, one newly built wheel per revision and the same wheel for both modes. Record wheel filename, size and SHA-256. Confirm opposite-mode failures for the expected dependency reasons. Confirm the optional horn calculation still gives 144 missing indices. Repeat the new wheel smoke checks from the detached tree with its own freshly built wheel. Verify that no checkout on the import path can supply the implementation.

Replay the nine-file SagePod selection from a clean archive of TESTED if the separate container is running. Follow the guide's scoped signal settings. Record unavailable and failed checks separately. Do not add overlapping suite totals. Run the new audit independently of the paper script. A clean checkout with the script removed from the import path must still support every public operation.

## 9. Report and publish

Write `docs/development/Gemini4-Nano-Batch15-Report.md` after TESTED. Lead with the installed calculation, the new and retained examples, and any mathematical qualification. Include the actual public API, links to tests and guide, exact bases and witnesses for §6.2, the full-stem comparison, observation counts and a table matching each requirement to its evidence. Explain discrepancies. Give reproducible commands and hashes of long outputs. Record assignment and actual BASE separately, Batch 14 acceptance, topic SHAs and parents, paths, TESTED, environments, core and optional totals, skips, wheel receipts, SagePod status, failures, retries and outstanding checks. Separate WSL2, clean replay and hosted CI by commit. Never claim that the precommit draft was tested at a future report SHA.

Inspect the complete diff against the permitted paths in §2 of this assignment. Confirm all protected paths match BASE. Run the documentation and metadata tests with the draft, record their outcome and repeat on the final text. Commit the report alone. Use the block below after the final edit. The commands assume only additions and modifications, with no path deleted or renamed.

```bash
cd "$ROOT"
test "$(git rev-parse HEAD)" = "$TESTED"
python -m pytest -o addopts='' -q tests/test_documentation_links.py tests/test_package_metadata.py
git add -- "$report"
test "$(git diff --cached --name-only)" = "$report"
git diff --cached --check
git commit -m "Report Batch 15 Hopf tower computations and installation checks"
REPORT=$(git rev-parse HEAD)
test "$(git rev-parse HEAD^)" = "$TESTED"
test "$(git diff --name-only "$TESTED" "$REPORT")" = "$report"
git diff --check "$BASE" "$REPORT"
git diff --name-status --no-renames "$BASE" "$REPORT"
git diff --exit-code "$BASE" "$REPORT" -- experiments tex docs/experiments \
    tests/test_sphere_adams_comparison.py "${dev}13*" "${dev}14*" "$assignment"
test -z "$(git status --porcelain)"
git fetch origin main
if test "$(git rev-parse origin/main)" != "$BASE" ||
   test "$(git ls-remote origin refs/heads/main | cut -f1)" != "$BASE"; then
    echo 'Remote main changed. Inspect before integrating and verifying again.' >&2
    exit 1
fi
git push origin HEAD:main
git fetch origin main
REMOTE=$(git ls-remote origin refs/heads/main | cut -f1)
test "$(git rev-parse origin/main)" = "$REMOTE"
git merge-base --is-ancestor "$REPORT" "$REMOTE"
git diff --name-only --no-renames -z "$BASE" "$REPORT" |
    while IFS= read -r -d '' path; do
        git show "$REPORT:$path" | cmp - "$path"
        git show "$REMOTE:$path" | cmp - "$path"
    done
git diff --exit-code "$BASE" "$REPORT" -- experiments tex docs/experiments \
    tests/test_sphere_adams_comparison.py "${dev}13*" "${dev}14*" "$assignment"
printf 'BASE=%s\nTESTED=%s\nREPORT=%s\nREMOTE=%s\n' "$BASE" "$TESTED" "$REPORT" "$REMOTE"
sha256sum "$report"
git status --short --branch
```

If main moves, inspect and preserve intervening commits. If an unrelated update can be integrated safely, replay only the unpublished Batch 15 work over the new main. Record the previous and new bases. Pin the new TESTED, rerun the full core, focused audit, detached replay and installation checks on that revision, and refresh the evidence before the report-only commit. Keep old measurements labelled by their original SHAs. If the work overlaps a protected input or another handoff, stop and report the precise conflict. Use only an ordinary fast-forward. Never force-push, overwrite a later handoff or reset someone else's checkout. Identify any post-push changes separately. Remove only disposable worktrees and environments created for this batch after checking them. Relay links, full SHAs, comparisons, remote readback, report digest, hosted job status by exact SHA, exceptions and open questions. **Stop for independent coordinator review before Batch 16.**
