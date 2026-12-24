# Review of Batch 11 · The two products on the connecting class

**Accept the mathematics and the computed witnesses. Two implementation corrections remain mandatory.** In stem 33 on $S^{14}$, the class $x=[p]$ satisfies
$$
L_0 x=0,\qquad R^2 x\ne0,\qquad R^3 x=0.
$$
Here $L_0$ and $R$ multiply by $\lambda_0$ on the left and right. Hence $\mathbb F_2[r]x\cong\mathbb F_2[r]/(r^3)$, starting in filtration six. The detector verifier can cancel two words of the wrong degree before checking membership. One test of independence of representative mixes filtrations. I verified the submitted supports without that verifier and repeated the lift calculation with homogeneous inputs. [Batch 12](Gemini4-Nano-Batch12.md) begins with these corrections.

## 1. Revisions and Actions

The [assignment](Gemini4-Nano-Batch11.md) is the direct successor of the preceding report. The [submitted report](Gemini4-Nano-Batch11-Report.md) was the tip of `main` at review. Each row after the first has the preceding row as its sole parent.

| Revision | Change | GitHub Actions on that SHA |
| --- | --- | --- |
| `44e9d90be091355fe31d038c83a60a45d6503f16` | Batch 10 report | [51439800478](https://github.com/flengyel/SimplicialTensors/actions/runs/51439800478), 7 passed |
| `6b6fe3fbf63275f693f7890585c5e1fa4f43ee89` | BASE, review and assignment | [51456966036](https://github.com/flengyel/SimplicialTensors/actions/runs/51456966036), 7 passed |
| `3c30077aa5082259ae9c8e1f478969878cc32cec` | Benchmark guide, +56/−22 | No separate push run found |
| `c829579f6f1bf44301302c885a52bb582aa9a96c` | Sphere script and tests, +1,578/−55 | No separate push run found |
| `6dd9f3ce6ad720953c00e9a2ef0e0d80f5cc7482` | TESTED, sphere guide, +89/−10 | No separate push run found |
| `a697cdf2d42a5f96c9547dc7d0b6ab320501c540` | REPORT alone, +171 | [51527266778](https://github.com/flengyel/SimplicialTensors/actions/runs/51527266778), 7 passed |

I checked the Git objects and both diffs. [BASE through TESTED](https://github.com/flengyel/SimplicialTensors/compare/6b6fe3fbf63275f693f7890585c5e1fa4f43ee89...6dd9f3ce6ad720953c00e9a2ef0e0d80f5cc7482) has four paths, +1,723/−87. [Through REPORT](https://github.com/flengyel/SimplicialTensors/compare/6b6fe3fbf63275f693f7890585c5e1fa4f43ee89...a697cdf2d42a5f96c9547dc7d0b6ab320501c540) it has five, +1,894/−87. Both pass `git diff --check`. All four implementation hashes agree with the report. Its SHA-256 is `7af948deed19cc28d8326b3bdee1fb03a056ee8c5bdeab1c3cdaa6cf0fea6290`. The protected paths are unchanged. The relay's pending run finished successfully. The seven jobs cover quality, Python 3.10 through 3.13, optional tests and the wheel. The BASE and REPORT logs each show 60 optional passes, two deselections, both wheel modes and 144 missing indices.

## 2. Where the identities hold

Use the [sphere guide](../experiments/sphere_adams_comparison.md) conventions. $C_N(s,f)$ has the admissible words of sum $s$ and length $f$ with leading index below $N$, including zero and even endings. The differential changes $(s,f)$ by $(-1,1)$. Suspension $E$ includes words. The Hopf map $H_n$ removes an initial $n-1$ and kills all other words. Prefixing $n-1$ gives its linear section $S_n$. The connecting map $P_n$ differentiates a lift of a cycle.

**Descent and commutator.** Raising each letter in turn gives the free derivation $D$. For the relation $\rho_{a,e}$ of [§3](Gemini4-Nano-Batch11.md#3-a-homotopy-and-its-obstruction-to-desuspension), the recursion for $F_e$ gives $(1+t)F_e=F_{e+1}+t^2F_{e-2}$ when $e\ge2$. Substitution on the finite span $0\le j\le a+e+1$ gives $D\rho_{a,e}=\rho_{a,e+1}+\rho_{a+1,e-2}$. Direct differentiation at $e=0,1$ gives just the first term. This proves descent in all degrees.

The equation $dD+Dd=L_0+R$ holds **in the quotient**. At $\lambda_1$ the formal right side has an extra $\lambda_0\lambda_1$, zero by the relation. Both operations on the quotient are derivations. On $\lambda_0$ both vanish. For $i>0$ the coefficient of $(i,0)$ is $i+(i-1)=1$ in the field. Pascal's identity gives $\binom{i-1-j}{j-1}$ at $(i-j,j)$ for $1\le j<i$. At $j=i$ all contributions vanish. This is the straightened left product together with the right product. Distinguish $D$ of the empty word, zero, from $D\lambda_1=\lambda_2$.

**Instability.** Raising a noninitial index can create only a zero relation $(a,2a+1)$. Only raising the leading $N-1$ can reach $N$. Thus $H_{N+1}D=E^2 H_N$. The straightening estimate keeps $L_0$ on $S^N$. On chains $dD+Dd=E(L_0+R)$, so lifting by $Dx$ for a cycle $x$ proves $L_0+R=P_{N+1}E^2 H_N$ on homology. For $\lambda_1$ on $S^2$ the right product has no incoming column. It becomes $d\lambda_2$ on $S^3$.

**Connecting classes.** Write $\epsilon=(n-2)\bmod 2$, $A_n=S_nE^2$, $B_n=S_nED$ and $\Theta_n=dA_n+A_nd$, viewed in the smaller sphere. In $J_n=D\Theta_n+\epsilon(RA_n+dB_n+B_nd)$, the Hopf images sum to
$\epsilon E^2(L_0+R+L_0+R)=0$.
In $dJ_n+J_nd$ the two copies of $dB_nd$ cancel. Injectivity of suspension gives $L_0\Theta_n+(1+\epsilon)R\Theta_n$ on $S^{n-1}$. These are the two identities tested on **chains**. Omitting $B_nd$ at $n=3$, $g=(2)$ leaves Hopf image $(1,1)+(2,0)$. Passing to homology gives $L_0P_nE^2=0$ for odd $n$ and $L_0P_nE^2=RP_nE^2$ for even $n$. The restriction to $E^2$ matters.

## 3. Independent calculation

I used a separate Python calculation with binary binomial parity, rightmost straightening, symmetric differences of supports and largest-pivot elimination over $\mathbb F_2$. I checked 861 free relations, 101 generators, 1,205 small unstable words and 1,355 small homotopy inputs. I also checked both sets of identities on all 362 words of $C_{27}(20,4)$ and the unstable identities on all 22,378 words of $C_{14}(33,6)$.

The columns below refer to $C_N(s+1,f-1)\to C_N(s,f)\to C_N(s-1,f+1)$. Every source column has zero composite. The last column gives the incoming rank after successive adjunctions in assignment order.

| $(N,s,f)$ | Three chain dimensions | Two ranks | $\dim E_2$ | Augmented |
| --- | --- | --- | ---: | --- |
| $(27,21,4)$ | 105, 414, 1124 | 90, 324 | 0 | 90 |
| $(27,20,6)$ | 1338, 2879, 4885 | 968, 1910 | 1 | 969 |
| $(27,20,7)$ | 3557, 6337, 9097 | 2400, 3937 | 0 | 2400 |
| $(14,33,6)$ | 5590, 22378, 67513 | 4727, 17648 | 3 | 4728, 4729 |
| $(14,33,7)$ | 25193, 78774, 197074 | 20031, 58740 | 3 | 20032 |
| $(14,33,8)$ | 91441, 236584, 507692 | 68798, 167785 | 1 | 68799 |

I compared the ten printed chains term by term. For the four-term $G$ of Batch 10, $p=\Theta_{15}G$ has 13 terms. The 16-term $DG$ and $Q$ differ by $d((6,9,7)+(14,5,3))$. The 18-term $J_{15}G$ has differential $L_0p$ with 29 terms. I checked $dY=R^3G$ on the submitted 43 terms and reconstructed the 109-term $K=A_{15}R^3G+d(A_{15}Y)$. Its leading-14 terms cancel and $dK=R^3p$.

The 41-coordinate detector pairs to one with both $R^2G$ and $RL_0G$ and to zero with all 1,338 incoming columns. Its pullback equals the direct detector on $Rp$ and kills all 25,193 incoming columns. Although $H_{14}R^2p=d(R^2DG+Y)$, the 520-coordinate detector pairs to one with $R^2p$ and annihilates all 91,441 incoming columns. I checked membership and these evaluations directly on the original columns. The homology class above the Hopf boundary is therefore nonzero. In sparse elimination, clearing the largest index terminates. Solving the pivot equations in increasing order from a free coordinate of the reduced cycle supplies a functional. Testing it against the original columns checks that construction independently of the pivot history.

## 4. Corrections and scope

1. **Raw bidegrees.** At TESTED set `v=[(1,)]` and `u=v+[bad,bad]`. For `bad=(0,)` or `bad=(1,0)`, both `verify_sparse_detector(2,1,1,u,v)` and the call with `u,v` swapped succeed. A single bad word raises. The two loops over the reduced supports miss the stem or filtration error. The same helper accepts the unit at sphere zero despite the empty basis there, and accepts `True` or `1.0` as a pairing bit. Check the domain and each raw word first. The indexed paths and the eight bounded operators passed the corresponding tests within their stated domains. The composite check is enabled in the six product calculations. A caller can disable it in the lower-level solver.
2. **Representative change.** The corrected proof uses $U'+U+d(S_{15}h)\in\ker H_{15}$. For both $W,W'$ I obtained $dU=RZ$, $H_{15}dU=0$ and $H_{15}(dU+dW)=(5,7,7,0,0)$. At line 981 of the [submitted test](https://github.com/flengyel/SimplicialTensors/blob/6dd9f3ce6ad720953c00e9a2ef0e0d80f5cc7482/tests/test_sphere_adams_comparison.py#L981) the word $(15,6)$ adds terms of filtration four to a lift of filtration five. Taking $h=(15,6,0)$ instead gives homogeneous lifts of sizes 80 and 69, Hopf images of sizes 14 and 2 and the same differential $RZ$. Keep $(15,6)$ in the earlier change of $T$. Specify what each primitive bounds. Neither $Z$ nor $p$ bounds on $S^{14}$.
3. **Charts.** I independently hashed and parsed [the seven pinned files](https://github.com/jfbaer/adams-ehp/tree/765bf2f13b8022a7e3c016ba419d778b9a8901df/charts/data), checked unique names per page and all three numeric columns and compared the retained dictionaries. The 462,060 records give 15,220 page/name pairs (3,049, 2,209, 2,086 and four times 1,969), with 3,332 different name strings. The six multiplicities, 91 earlier map fields, 12 product and map fields per page, two differential fields and 12 later absences agree. All three page-four mutations failed at `verify_all_charts`. Standalone `check_tails` accepted them. The aggregate comparison supplies the guarantee. Literal blanks and multiple targets work, empty components fail. The differential `14_34_6_0` to `14_33_8` comes from the export. The one-dimensional target identifies its unique nonzero class on $E_2$. This computes neither the differential nor a hidden extension and makes no priority claim.
4. **Benchmark prose.** At cap zero I reproduced Smith peaks (working, left, right) of $(0,0,1)$ on the empty $0\times3$ case and $(0,1,\mathrm{unobserved})$ on the zero $3\times4$ case. The [guide](../experiments/integer_linalg_benchmarks.md) still groups two parent fields with worker checks. The worker validator requires `max_bits_applied` true, a Boolean `mem_limit_applied` that can be false, a string note and consistent RSS. The parent adds `timeout_s_applied` and `probe_elapsed_s` after validation. Correct the prose only.

## 5. Verification by environment

**Independent Linux replay.** I reconstructed the Git trees from GitHub and used clean detached worktrees at BASE and TESTED with CPython 3.12.16. Each fresh core environment passed two editable dev installs, the prefix and import checks, `pip check`, both Ruff checks, mypy on 30 files and Bandit. The suite gave 1,062 and 1,068 passes respectively, each with 25 skips and 186 subtests. Both revisions passed the two existing witness commands and both chart entry points. All four optimized-mode controls refused success. TESTED passed `--verify-products` both offline and with the pinned charts. The product outputs agreed. The documentation and metadata tests passed 10 at REPORT.

The separate optional selections each gave 60 passes and two deselections. The two fresh wheels had 116,461 bytes and identical contents across 35 members. The local SHA-256 values were `66b2610ac8dc5bc45f73bcd2925cb1f30c5533bf235bcf56031380bbdc9bad0b` at BASE and `3fa5bae6738acd39a03a205a0a35cb92e8353e6fee91b0031a0eaa1c54322d51` at TESTED. At each revision I installed the same wheel in isolated core and optional environments, checked dependencies, both smoke modes and their opposite-mode failures and obtained 144 missing indices. These builds have their own hashes.

**Reported in Debian WSL2.** Nano records Python 3.13.5, the same core and optional counts, 18 Sage, two Dask and five NetworkX skips in core, separate wheels and a clean replay of TESTED. The report records the draft documentation run and a rerun. The 2.01-second final duration is in the relay. The nine-file SagePod archive at TESTED reportedly passed 250 tests under SageMath 10.10. Sage and Podman were unavailable here. These suites overlap. No timing comparison follows.

## 6. Decision for the next calculation

The last nonzero product of $x$ is also the last product of a class that desuspends. I obtained a 45-term cycle $c$ on $S^{13}$ with $[R^2c]=R^2x$, and a 44-term cycle $b$ completing the basis in filtration seven. I checked the three additional primitives and the dual evaluations specified in [Batch 12](Gemini4-Nano-Batch12.md). The question is how the two actions together constrain a section of the Hopf map. The next implementation must recover the bases, verify those certificates and distinguish the quotient action from ordinary left multiplication on the target.
