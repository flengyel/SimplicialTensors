# Review of Batch 12 · Two actions on the Hopf quotient

**Accept the module calculation and the obstruction to a simultaneous section.** The five groups in stem 33 on $S^{14}$ have dimensions $1,2,3,3,1$. The indecomposable five-dimensional summand admits a section for right multiplication alone. No section respects both multiplications, even without grading.

The [report](Gemini4-Nano-Batch12-Report.md) contains two false algebraic assertions and misstates the chart source and fields. This review corrects the record. Preserve the historical report. [Batch 13](Gemini4-Nano-Batch13.md) closes the output and regression gaps and determines the two obstructions for general Hopf quotients.

## 1. Revisions and verification

The report was the tip of `main` at review. I checked the Git objects. The [assignment](Gemini4-Nano-Batch12.md) is an ancestor of TESTED, the sole parent of REPORT. From BASE onward each row has the previous row as sole parent.

| Revision | Change | Push workflow at that revision |
| --- | --- | --- |
| `a697cdf2d42a5f96c9547dc7d0b6ab320501c540` | Batch 11 report | [51527266778](https://github.com/flengyel/SimplicialTensors/actions/runs/51527266778), 7 passed |
| `0c7bba49565feecc73a1f47d4cc56c61a6286ef8` | BASE, review and assignment | [51536826523](https://github.com/flengyel/SimplicialTensors/actions/runs/51536826523), 7 passed |
| `45bce8dc56d292c0b377709c6f4b978789dbb88b` | Benchmark guide +8/−5 | None found |
| `81d7e8593b670d40323341e66727dcaf28db8c7d` | Sphere script +1423/−22 and tests +414/−13 | None found |
| `2a9b689dde5b5d87e51a6f4c9ea5cdc1d7287299` | TESTED, sphere guide +61/−13 | None found |
| `c14411fd279fb1b0143ea353a98eef8adc5476af` | REPORT alone +300 | [51625389216](https://github.com/flengyel/SimplicialTensors/actions/runs/51625389216), 7 passed |

[BASE through TESTED](https://github.com/flengyel/SimplicialTensors/compare/0c7bba49565feecc73a1f47d4cc56c61a6286ef8...2a9b689dde5b5d87e51a6f4c9ea5cdc1d7287299) changes four allowed paths by +1906/−53. [Through REPORT](https://github.com/flengyel/SimplicialTensors/compare/0c7bba49565feecc73a1f47d4cc56c61a6286ef8...c14411fd279fb1b0143ea353a98eef8adc5476af) the totals are five and +2206/−53. Both whitespace checks pass. The four implementation hashes match §1 and the report SHA-256 matches the relay, `7b44a60afbbee82827d232331c325f60104a0b26b8da7f1c48622439ca010c75`. The scope and hashes in the relay agree with GitHub. The pending status is superseded.

The seven jobs are quality, wheel, optional tests and core on Python 3.10 through 3.13. At BASE and REPORT the logs show 30 files checked by mypy, 60 optional passes and two deselections, both wheel smoke checks and 144 missing indices. The intermediate revisions have no separate push run in the retrieved history.

## 2. Correct proof of the action relations

Use the [experiment conventions](../experiments/sphere_adams_comparison.md). Write $L,R$ for left and right multiplication by $\lambda_0$ in the mod-two lambda algebra and $\ell,r$ for the induced operators on homology. They commute by associativity. Two corrections to report §3 are essential.

1. The word $(0,0)$ is admissible and represents a nonzero class. Its only possible incoming letter is $\lambda_1$, whose differential vanishes. The zero relation is $(0,1)=0$. Straightening can change the final letter even for a longer input, as $(0,2,4)$ reduces through $(1,1,4)$ to $(1,2,3)$.
2. Exactness gives $EP_{N+1}=0$ and $H_NE=0$ in the respective sequences. It does not give $H_NP_{N+1}=0$. At $N=2$ take the unit on $S^3$. The connecting class $P_3 E^2[()]$ is represented by $d(2)=(1,0)$, whose Hopf image $[(0)]$ is nonzero. In general the second Hopf identity gives
   $$
   H_NP_{N+1}E^2=((N-1)\bmod 2)\,\ell_{2N-1}.
   $$

For $N\ge2$, set $T=\ell+r$ and $U=P_{N+1}E^2$. On cycles the derivation identity $dD+Dd=E(L+R)$ and $H_{N+1}D=E^2H_N$ give $T=UH_N$. The [Batch 11 homotopy](Gemini4-Nano-Batch11-Review.md) gives $\ell U=0$ for even $N$ and $\ell U=rU$ for odd $N$. Thus $\ell T=0,\ \ell^2=\ell r,\ T^2=rT$ for even $N$, and $\ell T=rT,\ \ell^2=r^2,\ T^2=0$ for odd $N$. This is the argument in the guide. Neither false assertion is needed.

There is a stronger conclusion. The straightening bound for $C_{N-1}$ at position $k$ is $N-2+\sum_{j<k}(i_j+1)$. Prefixing a zero to a word of $C_N$ satisfies it, since the zero contributes one at every subsequent position. It also holds for the prefixed unit. Consequently $LC_N\subseteq C_{N-1}$ and $H_N L=0$ on chains. It follows that $T\ell=\ell T=0$ for **every** $N\ge2$. On the Hopf image, $r=0$ for odd $N$ and the ordinary target action satisfies $\ell_{2N-1}=r$ for even $N$. The left action induced from the source is always zero. These conclusions follow by applying $H_N$ to $T=UH_N$.

I checked the 1,205 commutations and the parity equations by independent reduction modulo boundaries. The [code](../../experiments/sphere_adams_comparison.py) tests **30 nonzero sources** among $2\le N\le5$, $0\le s\le6$, $0\le f\le2$, with targets through filtration four. The range printed in report §3 is wrong. The witness $T[(1)]=[(1,0)]\ne0$ on $S^2$ is valid.

## 3. Independent calculation

I enumerated all admissible words, including even and zero endings. I used binary binomial parity, straightened the rightmost violation first and reduced sorted supports over $\mathbb F_2$. An independent C++ calculation checked the composite on every one of the 123,212 source words and reduced **all** outgoing columns. A separate reduction on nonpivot columns in increasing lexicographic order recovered the prescribed dependencies. For the adjacent groups $C_{14}(34,f-1)\to C_{14}(33,f)\to C_{14}(32,f+1)$ I get the following results.

| $f$ | Three dimensions | Ranks | Ordered cycles | Successive augmented ranks | Dual sizes |
| ---: | --- | --- | --- | --- | --- |
| 4 | 86, 865, 4700 | 84, 780 | $A$ | 85 | 15 |
| 5 | 902, 5138, 19788 | 818, 4318 | $RA,Z$ | 819, 820 | 52, 84 |
| 6 | 5590, 22378, 67513 | 4727, 17648 | $p,c,R^2A$ | 4728, 4729, 4730 | 29, 32, 234 |
| 7 | 25193, 78774, 197074 | 20031, 58740 | $Rp,Rc,b$ | 20032, 20033, 20034 | 41, 144, 321 |
| 8 | 91441, 236584, 507692 | 68798, 167785 | $R^2p$ | 68799 | 520 |

The [implementation](../../experiments/sphere_adams_comparison.py) uses sparse sets and records earlier pivot creators. It expands a dependency in decreasing source order, cancelling repeated indices. The first three dependencies have sizes $18,45,12$ in filtration six and $44,115,13$ in seven. The second and first respectively give the reported $c,b$ exactly. The elimination is on $S^{14}$. The selected supports lie on $S^{13}$. Report §4 describes a different algorithm and ambient complex. In the report's filtration-six order $R^2A,p,c$ the printed duals have pairing rows $010,001,100$. The table above gives the order with identity pairing.

All ten duals annihilate every original incoming column in their respective groups, giving 185,680 evaluations. I compared the 19 printed supports and all three matrices with independent computations. As a reproducible check, concatenate `repr(sorted(support)) + "\n"` in printed order and take SHA-256 of the UTF-8 bytes. The ten duals give `ccbda3cbf5315a674af0bd14070a8f18b4d0c336eec207c4c0d3177eba406a0f`. The other nine supports give `8c08f90dcd636eb5254a5cbfcff8f2555f974b6cf9bdbdd215355b8537573923`.

Redifferentiation gives $RZ$ from $V$, then $R^3 A,R^2c+R^2p,Rb$ from the three traced primitives of sizes $322,835,235$. The supports of $DA,DZ,Dc,Db$ have sizes $8,24,220,237$ and give $Lv+Rv$ on the four cycles. The 18-term $J_{15}G$ gives $Lp$. In filtration nine, $d(R^2J_{15}G)=L(R^2p)$ and $dK=R^3p$ with the 109-term $K$. This establishes closure without discarding filtration nine.

## 4. The two sections

Write $a=[A]$, $z=[Z]$, $x=[p]$, $y=[c]$, $u=[b]$ and $t=r^2x=r^2y$. Evaluation on the duals gives the following nonzero arrows. Left multiplication has the strings $a\to ra\to r^2a$ and $y\to ry\to t$. Right multiplication adds $x\to rx\to t$. Thus the $a$ string, $Fz$, $Fu$ and $M=\langle x,y,rx,ry,t\rangle$ give the direct sum over $F=\mathbb F_2$.

The two right strings on $x$ and $x+y$ have lengths three and two and give a basis of $M$. The joint socle is $Ft$. In any nonzero submodule take a nonzero vector and its last nonzero $r$-iterate, then the last nonzero $\ell$-iterate of that vector. Commutation puts the result in $Ft$. This proves indecomposability even ungraded. The relations $\ell^2+\ell r,r^3,\ell r^2$ kill $M$. The quotient ring $B$ is spanned by $1,\ell,r,\ell r,r^2$. Taking the coefficient of $t$ after applying these operators gives rows $00001,00010,00110,01000,11000$ in the displayed order of $M$. Rank five proves independence in $B$. Associativity identifies $M$ with the dual of the regular module, placing $B_i^*$ in filtration $8-i$. The dual is faithful, so these relations generate the annihilator.

Put $v=[RG]$ on $S^{27}$. In stem 20 the adjacent ranks in filtrations five, six and seven are $(324,799),(968,1910),(2400,3937)$ with dimensions $1,1,0$ on homology. Since $H_{14}p=LG$ and $dDG=LG+RG$, we have $H_{14}x=v$, $H_{14}rx=rv\ne0$. The 43-term $Y$ gives $dY=R^3G$, and $H_{14}R^2p=d(R^2DG+Y)$. The kernel on $M$ is $F[r]y$.

After shifting the image by one filtration, $v\mapsto x+y$ defines a right section. With the induced left action zero, the eight ungraded lifts $w=x+\alpha y+\beta ry+\gamma t$ satisfy
$$
\ell w=\alpha ry+\beta t,\qquad r^2 w=(1+\alpha)t.
$$
Two lifts kill $\ell$, four kill $r^2$, and none kills both. With the ordinary target action $\ell v=rv\ne0$, $H_{14}$ fails left linearity. More strongly, $H_{14}\ell=0$ everywhere, so even a left-linear right inverse into the source is impossible for that action.

## 5. Corrections and remaining work

**Previous findings.** On BASE both doubled wrong-degree words from the [previous review](Gemini4-Nano-Batch11-Review.md) pass in either argument, as do sphere zero on the unit and pairing values `True` and `1.0`. TESTED rejects all seven. Filtration zero is valid. The [tests](../../tests/test_sphere_adams_comparison.py) are `test_verify_sparse_detector_strict_raw_validation_and_edge_cases` and `test_sparse_engine_cross_check_direct_witnesses_and_negative_controls`. Removing $(2,4,5,3,3,3)$ retains pairing one and leaves exactly $(2,4,5,4,5,0)$ in the intersection with $d(2,4,5,4,6)$. The old perturbation of the lift mixed lengths four and five. With $h=(15,6,0)$ I verified $(|U'|,|a'|)=(80,14),(69,2)$, $H_{15}U'=a'$ and $dU'=RZ$. Keep $(15,6)$ for the separate change of $T_{29}$.

**Probe fields.** The [benchmark guide](../experiments/integer_linalg_benchmarks.md) fixes the requested distinction. Contrary to report §2, the worker reply for a completed probe has `limits_applied.max_bits_applied` true, a Boolean `mem_limit_applied` and string `mem_limit_note` in that dictionary, plus the checked `peak_rss_kib` and `peak_rss_mib`. The parent sets `limits`, `limits_applied.timeout_s_applied`, `probe_elapsed_s` and `probe_elapsed_scope` after validation. The memory-censored branch does not require the RSS check. No further benchmark change is assigned.

**Charts.** I fetched and hashed [the seven files at the assigned pin](https://github.com/jfbaer/adams-ehp/tree/765bf2f13b8022a7e3c016ba419d778b9a8901df/charts/data). All seven blob hashes in report §6 agree. The repository and commit named there are wrong. I checked unique names **within each page** and all three numeric columns on 462,060 rows, with 15,220 retained page/name pairs and 3,332 distinct names. The column is `label`. All four rows have empty `H`. A dash denotes the empty string.

| Page | Name | Label | `h0target` | `E` | `drinfo` | `drtarget` |
| --- | --- | --- | --- | --- | --- | --- |
| 2 | `14_33_6_2` | `12 3 5 7 3 3` | `14_33_7_1` | `15_33_6_1` | 2 | `14_32_8_0` |
| 2 | `14_33_7_1` | `10 2 3 5 7 3 3` | `14_33_8` | `15_33_7_0` | 2 | `14_32_9_0` |
| 2 | `14_33_7_2` | `5 5 3 6 6 5 3` | — | `15_33_7_1` | — | — |
| 3–8 | `14_33_7_1` | `5 5 3 6 6 5 3` | — | `15_33_7` | — | — |

Both suffix-2 rows disappear after page two. The product and Hopf targets of `14_33_6_1` are blank throughout. The [exporter](https://github.com/jfbaer/adams-ehp/blob/765bf2f13b8022a7e3c016ba419d778b9a8901df/python/ehp_adams.py#L1551-L1569) takes `name` from the current basis element and looks up its label separately. Neither a suffix nor a label proves equality of chain representatives. The arrows are exported data. The [topological extension argument](../research/unstable_sphere_groups_at_two.md) is separate.

**Open programming requirements.** The module command prints $c,b$ but omits eight basis supports, gives only the size of $V$ and omits the direct primitives. Report §4 overstates the output. The two expensive flags together repeat the largest elimination. In `test_s14_module_charts_and_regressions`, renaming the page-three target fails on the missing row. I kept both targets and changed just `14_33_7_1.E` to `15_33_7_1`. The checker then correctly rejected the arrow. The wrong-product test compares chains, although $LG\ne RG$ and $[LG]=[RG]$. The primitive test differentiates a damaged chain outside the solver. I reproduced the two pairing errors and the traced redifferentiation error specified in Batch 13. The dual verifier accepts empty families at $(2,1,1)$ because it checks only the supplied families. The module routine separately compares their size with the computed dimension. Replace these weak controls with the targeted failures in Batch 13. The optimized subprocess must exit nonzero. The test of that rejection succeeds.

## 6. Evidence by environment

**Debian WSL2, as reported.** Nano used Python 3.13.5. BASE gave 1,068 core passes. TESTED and its detached replay each gave 1,073. All three list 25 skips (18 Sage, five NetworkX, two Dask) and 186 passed subtests. Five added test functions account for the difference. Nano reports repeated editable installation, dependency and quality gates, isolated core and optional checks of one fresh wheel per revision and the two rejected opposite modes. Optional gave 60 passes and two deselections on each revision. Two earlier BASE attempts timed out. Host load is a possible explanation. Only the positive witness subprocess limit changed from 120 to 240 seconds in the sphere tests.

Nano reports 250 passes in the separate nine-file SagePod archive replay at TESTED with SageMath 10.10 and the scoped pytest signal settings. The draft documentation check belongs to TESTED with an extra file. The relay gives 10 passes in 1.86 seconds on the final text before commit. These counts overlap. I did not rerun WSL2 or SagePod here.

**Independent Linux checks.** I reconstructed the committed trees from GitHub and used separate clean detached worktrees, CPython 3.12.16 and fresh environments. The chart-enabled `--verify-module` at TESTED and the offline run agreed byte for byte on the algebraic output (81,983 bytes, SHA-256 `b32b20d2a4da2ccc7983d7b104b5cc4d0240574dde4fe8695751b8f642f55def`). The chart run appends its summary after that output. I also ran the documentation and metadata tests at REPORT, with 10 passes.

Separate optional installations at BASE and TESTED each gave 60 passes and two deselections. At each revision I built one 116,461-byte wheel, installed it into separate core and optional environments, ran dependency checks and isolated smoke tests from outside the source tree, confirmed both opposite-mode failures and obtained 144 missing indices in the optional horn example. The local SHA-256 values in revision order were `dfa0061e8748d7c6c04e6bc69e027cba427af88a0c1ec1cf1cc476e2b41ef70e` and `8578095c1e20bb91f2b955b85d6bf1cd246ebcd49f4d99c98f909b244ca2971a`. All 35 member contents agree. I did not have the original WSL2 wheel files for comparison.

In each detached core environment I installed `.[dev]` twice, checked the prefix and import path and ran `pip check`. The [assignment's core command](Gemini4-Nano-Batch12.md#7-verify-by-revision) gave the following counts.

| Revision | Core passed | Skipped | Passed subtests | Optional passed | Optional deselected |
| --- | ---: | ---: | ---: | ---: | ---: |
| BASE | 1068 | 25 | 186 | 60 | 2 |
| TESTED | 1073 | 25 | 186 | 60 | 2 |

The core skips agree with Nano's breakdown. Both revisions passed both Ruff checks, mypy on 30 source files and Bandit. I ran the two witness commands and both chart entry points, including the optimized rejection controls. TESTED also rejected optimized `--verify-module`. The offline `--verify-products` output at BASE matched the first 26,032 bytes of the chart-enabled output at TESTED. The opt-in runs used the same revisions in separate processes. Some local checks overlapped in time. I draw no timing conclusion.

## 7. Why the obstruction persists

Here is the mathematical basis for [Batch 13](Gemini4-Nano-Batch13.md). Fix $N\ge2$ and a stem. Restrict $H_N$ to a graded submodule stable under both actions. Write $q$ for the resulting map onto its image $I$, raising the target filtration by one to make $q$ degree zero. Put $K=\ker q$. By §2 this gives an extension over $\mathcal A=F[\ell,r]/(\ell^2+\ell r)$, where $\ell=r$ on $K$ and the induced $\ell$ vanishes on $I$. Write $J[r]=\ker(r:J\to J)$. For $q(w)=v$ the assignments
$$
\beta(\bar v)=\overline{\ell w}\in K/rK,\qquad
\gamma(v)=(\ell+r)w\in K[r]\quad(v\in I[r])
$$
give linear maps from $I/rI$ and $I[r]$ respectively. Changing $w$ by $h\in K$ changes $\ell w$ by $rh$ and leaves $(\ell+r)w$ fixed. If $q(w')=v'$, then $w+rw'$ lifts $v+rv'$ and $r\ell w'\in rK$. When $rv=0$, one has $rw\in K$ and $r(\ell+r)w=(\ell+r)rw=0$.

Suppose $I$ is finite dimensional and $r$ nilpotent. Choose a homogeneous basis of $I[r]$ adapted to the subspaces $I[r]\cap r^jI$. Lift each basis vector at its greatest depth $j$ along $r^j$ to start a homogeneous string of length $j+1$. The strings are independent since applying the greatest surviving power of $r$ to a relation gives a relation among distinct last vectors. They span since $\dim(I[r]\cap r^jI)=\dim r^jI-\dim r^{j+1}I$ and the sum of these dimensions counts the string vectors. On a cyclic string with generator $v$ of length $d$ write $a=r^dw$, $b=\ell w$. Then $ra=r^db$, and the coordinates are $\bar b$ and $a+r^{d-1}b$. Here $\gamma$ is evaluated at $r^{d-1}v$.

Conversely choose $b$ representing the first and set $a$ equal to the second plus $r^{d-1}b$. Adjoin $d$ independent vectors $w_i$ to $K$, set $rw_i=w_{i+1}$ for $0\le i<d-1$ and $rw_{d-1}=a$, and put $\ell w_i=r^ib$. At the last vector the commutation condition is exactly $ra=r^db$, and $\ell^2=\ell r$ follows from the action on $K$. This constructs the extension with $q(w_i)=r^iv$. In any extension the analogous vectors from a lift form a basis modulo $K$. Changing $b$ by $rh$ changes $a$ by $r^dh$, precisely the change of lift. Applying this to each cyclic summand proves classification with fixed ends. Both formulas commute with pulling back the quotient and pushing out the kernel. Adding the kernel coordinates of pairs of lifts in a Baer sum adds the two maps. Thus the extension splits precisely when both vanish. For the graded statement, take the two maps of degree one and make all the choices in their indicated degrees.

For the Hopf quotient, $\gamma$ is the restriction of $U$ to $I[r]$. On the string generated by $v=[RG]$ the first coordinate vanishes and $\gamma(rv)=U(rv)=rTx=t\ne0$. In particular, **even an arbitrary lift in the full inverse image** cannot remove this obstruction. On the ten-dimensional source my enumeration gave 256 left-linear and 64 right-linear sections among 65,536 ungraded pairs of lifts, with empty intersection. I also verified the four small realizations in Batch 13 by independent word reduction and by comparison with the existing solver. In each case the kernel and quotient have dimension one. The examples distinguish both coordinates by actual cycles.
