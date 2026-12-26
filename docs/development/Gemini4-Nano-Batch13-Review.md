# Batch 13 review · Two obstructions to a Hopf section

**Accept the classification, the four realizations and the stem-33 conclusions for the submitted data. Require corrections before closing the proof and verification requirements.** The two coordinates classify extensions with fixed ends. In fact the classification does not require a finite quotient or a nilpotent operator. The [report](Gemini4-Nano-Batch13-Report.md) gives the cyclic calculation but leaves a gap between that calculation and the general isomorphism. Section 2 below supplies the proof. The enumerator also accepts incompatible gradings. Neither defect changes the computed examples.

Keep the [assignment](Gemini4-Nano-Batch13.md), report and implementation history intact. [Batch 14](Gemini4-Nano-Batch14.md) starts with these repairs and asks which extensions split for each action separately.

## 1. What reached main

I checked the GitHub ref, commit objects, trees, parent links, changed paths and bytes. At review the tip was REPORT. Each row after the first has exactly the previous row as parent. BASE introduced the Batch 12 review and Batch 13 assignment. There was no intervening handoff.

| Revision | Full commit | Change | Hosted push jobs |
| --- | --- | --- | --- |
| Batch 12 report | `c14411fd279fb1b0143ea353a98eef8adc5476af` | Previous evidence | [51625389216](https://github.com/flengyel/SimplicialTensors/actions/runs/51625389216) · 7/7 |
| BASE | `a37ad22dcc46de012759e38d26da1eac22aaa678` | Two handoff documents | [51702123859](https://github.com/flengyel/SimplicialTensors/actions/runs/51702123859) · 7/7 |
| Topic 1 | `e5e6b764eb6f56232a96d3cdf5c9b6f8bfdeb061` | Sphere experiment +122/−27 and tests +244/−12 | No push run found |
| Topic 2 | `ad213861b2e75fc286d6099c3f4366239ed25fa6` | Same experiment +1468/−20 and tests +185/−4 | No push run found |
| TESTED | `addd9ed3170b4898e06b8d897e591521c48c804b` | Sphere guide +61/−16 | No push run found |
| REPORT | `3f17b6bd98d751ddb7b5b4d29bf35339d6d107f2` | Evidence report only +200 | [51809050292](https://github.com/flengyel/SimplicialTensors/actions/runs/51809050292) · 7/7 |

[BASE to TESTED](https://github.com/flengyel/SimplicialTensors/compare/a37ad22dcc46de012759e38d26da1eac22aaa678...addd9ed3170b4898e06b8d897e591521c48c804b) changes three allowed files (+2072/−71). [BASE to REPORT](https://github.com/flengyel/SimplicialTensors/compare/a37ad22dcc46de012759e38d26da1eac22aaa678...3f17b6bd98d751ddb7b5b4d29bf35339d6d107f2) changes four (+2272/−71). Both pass `git diff --check`. No protected path changed. The report SHA-256 is `186eb32240a305ecf669d1681e163fb6f09a3c2b3cdf22221c0b6390eb35d7f9`. The relay matches the revision and output evidence. The completed REPORT run supersedes its pending status.

I checked the seven jobs at each listed run. They cover quality, wheel, optional tests and Python 3.10 through 3.13. BASE and REPORT logs show the 30-file type check, both wheel modes, 144 missing horn indices, 60 optional passes with two deselections and four successful core jobs. The quiet core logs do not establish the WSL2 pass counts. No hosted result is attributed to TESTED.

## 2. Proof of the classification

Work over $F=\mathbb F_2$ at algebraic $E_2$. The target of $H_N$ has stem $s-N+1$ and filtration $f-1$. Give its image degree $f$. Require $V$ to be graded when using graded exact sequences. An invariant subspace need not be graded. For instance, in the first small realization in §3 both actions kill $w$ and $k$ in consecutive degrees, so the line through $w+k$ is invariant and inhomogeneous.

**Lowering.** For an admissible word starting below $N$, the bound at position $i$ is $N-1+\sum_{j<i}(a_j+1)$ by induction using $a_i\le 2a_{i-1}$. Prepending zero pays for lowering $N$ by one, including on the empty word. Write $B$ for the new bound at the first position of a violating pair $(a,2a+1+e)$. The next bound gives $2a+1+e\le B+a+1$, hence $a+e\le B$. For each surviving Adem term, $0\le 2k<e$ and
$$
c=a+e-k\le B,\qquad 2a+1+k\le 2c\le B+c+1.
$$
The two entries have unchanged sum, so later bounds persist. For $e=0$ there are no terms. Every surviving step strictly increases lexicographic order at fixed length and sum, so reduction terminates. Thus $LC_N\subseteq C_{N-1}$ and $H_NL=0$. The bound is sharp at $L(2)=(1,1)$ on $S^3$. This defines the local bound left implicit in the report.

Put $T=\ell+r=UH_N$ with $U=P_{N+1}E^2$. Since $T\ell=0$ and the actions commute, $\ell T=0$, $\ell^2=\ell r$ and $T^2=rT$. The second Hopf identity gives $rH_N=((N-1)\bmod 2)\ell_{2N-1}H_N$. For odd $N$, $rT=0$ by right linearity of $U$ and $\ell^2=r^2$. For even $N$ the ordinary target left action restricts to $r$ on the image. The quotient action induced from the source is zero. These agree exactly when $rI=0$ in the even case. Double suspension matters, as $H_2P_3E^2[()]=[(0)]\ne0$ shows.

**Fixed ends.** Set $u=\ell$ and write
$$
\mathcal A=F[u,T]/(uT),\qquad r=u+T.
$$
On $K=\ker q$ the actions $(u,T)$ are $(r_K,0)$, and on $I=qV$ they are $(0,r_I)$. The following argument works for arbitrary $F[r]$-modules with these actions. Write $J[r]=\ker r_J$. In the graded case use degree-zero exact sequences and equivalences and degree-one maps in the two Hom spaces below.

Choose an $F$-linear section $s$ of $q$, degree zero if graded. On $K\oplus I$ write
$$
u(k,i)=(r_K k+B i,0),\qquad T(k,i)=(C i,r_I i).
$$
Here $B=us$ and $C=Ts-sr_I$ take values in $K$. Then $Tu=0$ automatically and $uT=0$ exactly when $r_K C=B r_I$. Conversely these formulas give all extensions. A change of section by $h:I\to K$ adds $(r_K h,h r_I)$ to $(B,C)$. Every equivalence fixing the ends has this triangular form in the chosen coordinates.

The equation makes $B$ descend to $\beta:I/rI\to K/rK$ and carries $C|_{I[r]}=\gamma$ into $K[r]$. Both are invariant under these changes. In terms of a lift $w$ of $v$, they are $\overline{uw}$ and, for $rv=0$, $Tw$. Pushout along $g:K\to K'$ postcomposes both entries with $g$. Pullback along $f:I'\to I$ precomposes them with $f$. The induced maps on quotients and kernels give naturality. The Baer sum pulls two extensions back along the diagonal of $I$ and pushes out along addition on $K$, hence adds the pairs.

For surjectivity choose a linear lift of $\beta$ to $K$ and precompose with $I\to I/rI$. Extend $\gamma$ to $I$ with values in $K[r]$. These choices give $B,C$ with $B r_I=r_K C=0$. For injectivity suppose both coordinates vanish. Then $B(I)\subseteq r_K K$, so choose $h$ with $r_K h=B$. Changing section kills $B$ and leaves $C'=C+h r_I$ in $K[r]$, zero on $I[r]$. The rule $r_I i\mapsto C'i$ is well defined on $r_I I$. Extend it linearly to $h':I\to K[r]$. Changing the section by $h'$ kills $C'$ and preserves $B=0$. All choices can be made degree by degree, with $B,C$ of degree one and $h,h'$ of degree zero. Thus
$$
\operatorname{Ext}^1_{\mathcal A}(I,K)
\cong\operatorname{Hom}_F(I/rI,K/rK)\oplus
\operatorname{Hom}_F(I[r],K[r]).
$$
This proof uses only vector-space splittings. They need not be natural.

**Strings and sections.** Here is the missing finite argument in §4 of the report. For finite-dimensional nilpotent $I$, choose a homogeneous basis of $I[r]$ adapted to $I[r]\cap r^j I$. Lift each depth-$j$ vector homogeneously along $r^j$. Its string has length $j+1$. In a proposed nonzero relation choose the greatest distance from a participating term to its endpoint. Applying that power of $r$ leaves a nonempty sum of distinct endpoint basis vectors. This proves independence. The number of vectors is
$$
\sum_{j\ge0}\dim(I[r]\cap r^j I)
=\sum_{j\ge0}(\dim r^j I-\dim r^{j+1}I)=\dim I.
$$
The same argument without degrees works ungraded.

For each generator $v$ of length $d$, write $a=r^dw,\ b=uw$ for a lift $w$. Then $ra=r^db$, and the coordinates are $\bar b$ and $a+r^{d-1}b$ at the two ends of the string. For prescribed coordinates choose $b$ and put $a=\gamma(r^{d-1}v)+r^{d-1}b$. Use **one copy of $K$** and all the new strings. Send the last vector of each string by $r$ to its $a$ and set $u(r^iw)=r^ib$ for $0\le i<d$. The relation $ra=r^db$ gives commutation at the last vector, including $d=1$, and $u^2=ru$ since $uV\subseteq K$. The quotient has the specified basis. For equal coordinates $b'+b=rh$ implies $a'+a=r^dh$ with the same $h$. Changing that generator by $h$ and its translates by $r^ih$ gives an equivalence fixing $K$. These changes work independently on all strings.

A left section exists exactly when $\beta=0$, by the first change of section above. A right section exists precisely when $a\in r^dK$ for every chosen string. Adjust its first lift to kill $r^dw$ and use its translates. The length must be minimal. A common section exists exactly when both coordinates vanish. Differences of common sections are precisely maps $I/rI\to K[r]$, of degree zero in the graded case, since $uf=0$ forces $r_K f=0$ and $fr_I=0$. In a graded sequence send $v\in I_i$ to the degree-$i$ component of its image under any ungraded section. Since $q$ preserves degree the result is a section. Each degree-one intertwining equation descends by projection to degree $i+1$.

## 3. Independent mathematical checks

I used a separate Python implementation with descending word enumeration, rightmost Adem reduction, binary binomial parity and elimination by least set bit. It includes zero and even endings. For each small bidegree it forms both adjacent differentials, checks every column of the composite and reduces cycles modulo the incoming image. It uses no chart labels. For the large module I also used the submitted sparse solver. I checked its certificates separately without repeating all its large outgoing rank eliminations in the second implementation.

- The chain tests give 1,205 source words and 1,355 second-Hopf inputs in the assigned ranges. All 30 nonzero small homology sources pass, including $T=UH_N$ modulo boundaries. The tests include the unit, noncycles and $L(2,4)=(1,2,3)$.
- For $K=F[r]/(r^3)\oplus F[r]/(r)$ and each quotient length 1 through 4, 64 of 256 pairs satisfy $ra=r^db$. The 16 orbits of size four equal the 16 coordinate fibers as sets. Direct section search gives four left-split, four right-split and one simultaneously split orbit.
- The four examples give all 16 reported adjacent rank rows. In each case the source dimensions in homology are $1,1$ and the target dimensions are $1,0$. I evaluated the 12 detectors on the original incoming columns and the named cycles and differentiated the 20 supplied primitive supports. With $k=[C]$ the results are

| $(N,s,f)$ | $(\ell w,rw)$ | $(\beta,\gamma)$ | Available sections |
| --- | --- | --- | --- |
| $(4,9,3)$ | $(0,0)$ | $(0,0)$ | Both together |
| $(6,7,3)$ | $(k,k)$ | $(1,0)$ | Neither |
| $(6,11,3)$ | $(0,k)$ | $(0,1)$ | Left only |
| $(4,4,2)$ | $(k,0)$ | $(1,1)$ | Right only |

In the last row $RW=d(3,2)$. Nonzero $\gamma$ precludes a common section, yet permits a right section. In the last two rows the boundary is $\Theta_{N+1}(H_NW)+C$. The term $\Theta_{N+1}(H_NW)$ alone represents $k\ne0$. The closure primitives belong to $C_N(s+1,f+1)$ and their differentials to $C_N(s,f+2)$.

**Stem 33.** At $S^{14}$ I independently checked the ten printed cycles, the 15 printed module primitives, the identity pairing with the ten duals, 185,680 evaluations of those duals on original incoming columns, and both action matrices. The sparse replay gives dimensions $1,2,3,3,1$ in filtrations 4 through 8. Seven basis cycles have zero Hopf image on chains. The images of $p,Rp$ are $LG,RLG$, homologous to $RG,R^2G$. The remaining image
$$
H_{14}(R^2p)=d(R^2DG+Y)
$$
has **seven terms**, including $(2,3,5,7,3,0,0)$. Its class vanishes. The equality to zero in §6 of the report holds only in homology. Here $Y$ is the 43-term primitive. On $S^{27}$ the rank pairs $(324,799),(968,1910),(2400,3937)$ give dimensions $1,1,0$ in stem 20, filtrations 5 through 7.

For $v=[RG]$, every lift of $rv$ has $T$-image $U(rv)=[\Theta_{15}(R^2G)]=[R^2p]=t\ne0$. This equality holds in the ambient homology and survives every source enlargement retaining that element in the image. The first coordinate vanishes on the two submitted sources. Recomputing from the matrices with the induced left action gives

| Source | Degree zero required | First images | All pairs | Left | Right | Common |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| $M$ | yes | 2 | 4 | 1 | 1 | 0 |
| $M$ | no | 8 | 64 | 4 | 4 | 0 |
| $V$ | yes | 4 | 16 | 4 | 2 | 0 |
| $V$ | no | 256 | 65,536 | 256 | 64 | 0 |

For the ordinary action a left-linear section would imply $rv=\ell v=H_{14}\ell s(v)=0$, a contradiction.

At $S^{15}$ the chain section for $H_{16}$ gives $P_{16}=0$, hence $\ell=r$. The 8- and 11-term primitives for $A,B$ check. Filtration five has ranks $892,4557$ with $RA,RB$ increasing the incoming rank to 893 and 894. In filtration six the incoming rank goes from 5007 to 5008 with $R^2A$ and stays there with $R^2B$. I also differentiated the separate 69-term $W$ to $R^2B$. On the specified submodule $rK$ in filtration five is spanned by $[RA]$. Thus $\beta(\bar v_{29})=[RB]\bmod rK\ne0$ and $\gamma=0$. Each of the 16 ungraded lifts fails both tests. No assertion about all higher filtrations is needed.

## 4. Implementation and evidence corrections

These are findings against TESTED. The line numbers refer to the [experiment](../../experiments/sphere_adams_comparison.py), [tests](../../tests/test_sphere_adams_comparison.py) and [guide](../experiments/sphere_adams_comparison.md) as submitted.

1. **Grading.** At line 4989 `enumerate_all_section_maps` checks the lengths of the degree lists only. In basis $(k,w)$ take $q=(0,1)$, $\ell w=k$, $\ell k=r_V=r_I=0$ and degrees $(1,1)$ and $(1)$. It returned `(2,2,0,2,0)` although $\ell$ preserves degree on $w$. Boolean and floating degrees also pass. A zero map between one-dimensional spaces supplied as $q$ reached `KeyError(0)`. Reject invalid inputs before counting. The actual examples have the required degrees.
2. **Independent data flow.** Around lines 5399–5469 the action coefficients are tested by correct primitives and detector pairings, but the expected values feed the matrices and returned fields. With the first expected pair changed to `(False,0)` or `(0,0.0)` the verifier still succeeds. Derive entries from the pairings and validate expected bits separately. The tests near 2074 and 2105 compare valid alternatives or check inequality. They must pass the altered inputs to the verifiers and check the resulting diagnostics.
3. **Trace.** Under the actual maximum-pivot convention the fixture near test line 1502 yields `[(),(),(),(2,1)]`. Creator zero never enters the expansion. The real filtration-five run exercises cancellation. A bounded example with the claimed nested cancellation is specified in Batch 14.
4. **Coverage.** The ten basis supports in the required order, all ten duals, action matrices, named minimum list of primitives and both evaluations on all eight lifts are present. The literal claim about all checked primitives exceeds the output. In particular the module mode omits the separate $W,Q$, the primitive for $DG+Q$, $RDG$ and translated or combined supports checked at lines 3261–3296. The separate witness modes supply some of these. Specify and print the inventory. The post-trace source swap, both wrong detector bits, stale chart target with both rows present, missing row and changed differential do exercise the intended failures.
5. **Exposition.** At guide line 165 use $D\lambda_1=\lambda_2$ to keep $D(1)=0$ for the unit. Introduce the stem-33 basis and the 43-term $Y$ before using them. Distinguish the earlier four-term $Y$, the primitive $K$ and the extension kernel. State the grading, boundary and action qualifications in §§2–3 above. Finite checks test identities whose proofs are supplied separately.

## 5. Verification by revision

**Coordinator replay on Linux.** I used separate clean detached worktrees at BASE and TESTED, CPython 3.12.16, two editable dev installs per core environment, checked prefixes and imports, `pip check`, both Ruff checks, mypy on 30 files and Bandit. All gates passed. Core used NumPy 2.5.5, SciPy 1.18.1, SymPy 1.14.0 and pytest 9.2.0. The separate optional environments used Dask 2026.11.0 and NetworkX 3.7.

| Check | BASE | TESTED |
| --- | --- | --- |
| Core `pytest -o addopts='' -q -ra` | 1,073 passed | 1,079 passed |
| Skips and subtests | 25 skipped, 186 subtests passed | 25 skipped, 186 subtests passed |
| Four-file optional selection | 60 passed, 2 deselected | 60 passed, 2 deselected |
| Fresh wheel, isolated core and optional | Both passed | Both passed |

The six added tests account for the difference. The skips are 18 Sage, five NetworkX and two Dask. Each local build gave 116,461 bytes with SHA-256 `2ef3a610100b9108eaae507f3e3241078c6de9a2efad6ba460d8056f12be55e8`. I used the same wheel for both modes per revision outside the checkout. Dependency checks passed, the opposite modes raised the expected errors and the horn example reported 144 missing indices. These are independent builds. The two original WSL2 wheel digests remain reported evidence.

Both witness commands, product and module commands and file and module chart entry points passed at both revisions. TESTED also passed `--verify-extensions`. The optimized subprocesses exited nonzero with the assertion diagnostic and no success text. It is the rejection checks that passed. I used all seven pinned Git blobs from [Baer's export](https://github.com/jfbaer/adams-ehp/tree/765bf2f13b8022a7e3c016ba419d778b9a8901df/charts/data). A separate parse found 462,060 rows, 15,220 retained page/name pairs and 3,332 distinct retained names.

The three TESTED standalone outputs match all three §6 digests and sizes (26,032, 94,893 and 4,730 bytes). Their concatenation equals the first 125,655 bytes of the combined chart run, SHA-256 `3749e491b56679b03a6456e10864b182e68616c7c25b44fdabdbbe9983b736a8`. Instrumenting both sparse solver entry points during that run showed exactly one solve of $(14,33,8)$. Output equality alone would not show this. I also ran the ten documentation and metadata checks on REPORT.

**Reported separately.** The Debian WSL2 Python 3.13.5 runs give 1,073 core passes at BASE and 1,079 at TESTED and again in clean replay, 25 skips and 186 subtests each. The optional selections give 60 passes and two deselections each. The nine-file SagePod archive at TESTED reports 250 passes without skips or failures. WSL2 and SagePod were unavailable here. The relay adds the second ten-test run on the final text before commit. The committed table records the draft run. Neither precommit check is a run on the REPORT SHA. Counts overlap. No timing inference follows.

The conclusions concern the algebraic second page. Exported arrows, higher differentials, hidden extensions in homotopy and priority are separate questions.
