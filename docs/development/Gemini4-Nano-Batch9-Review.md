# Batch 9 review · Gemini 4 Nano

**Accept the algebraic Hopf section theorem, the stem-33 calculation and the positive-limit correction.** On $S^{16}$ the two nonzero second products cancel. On $S^{15}$ exactly one of the two classes over $[u]=[(5,7,7)]$ is killed by $h_0^2$. Multiplication by $h_0$ kills neither lift. The last observation leads to [Batch 10](Gemini4-Nano-Batch10.md).

The submitted witnesses and pinned data pass independent checks. The guide needs two degree corrections, and the report overstates the extent of one loop. I also found that the chart comparison trusts names, that some malformed words pass the Python membership test and that the benchmark accepts a Boolean or floating-point zero in place of an integer in a censored reply at limit zero. No computed class or completed measurement relies on those inputs. Preserve the historical report and correct the guards and exposition in Batch 10.

## 1. Remote record

Remote `main` ended at the [Batch 9 report](Gemini4-Nano-Batch9-Report.md) when reviewed. The [preceding review](Gemini4-Nano-Batch8-Review.md) and [assignment](Gemini4-Nano-Batch9.md) at `BASE` were unchanged. I checked the Git objects, paths and diffs. Each row after the first has just the preceding row as its parent.

| Revision | Full commit | Files and changes |
| --- | --- | --- |
| Batch 8 report | `b5db1c6de62284c1b4731f51df41c86e9cd3d361` | Previous evidence |
| `BASE` | `926d9df07c4c88dc7aa16f5b54632fa0e49c5048` | Batch 8 review and Batch 9 assignment |
| 1 | `0df9a00b2a603cbe1b09668923024341e3894f1a` | `experiments/integer_linalg_benchmarks.py` and `tests/test_integer_linalg_benchmarks.py`, +475/−19 |
| 2 | `e84320341cecbcbc238fe344dce35dd733f170d5` | `docs/experiments/integer_linalg_benchmarks.md`, +36/−20 |
| 3 | `1b33cc1d4f89062bc0155e43efafda05454bb3b1` | `experiments/sphere_adams_comparison.py` and `tests/test_sphere_adams_comparison.py`, +1,073/−44 |
| 4 · `TESTED` | `550117286a55f783f8a73e8df905ebd2ca5db6a2` | `docs/experiments/sphere_adams_comparison.md`, +98/−18 |
| `REPORT` | `e3e51cb0251661728e793d60e2d0eea2880670df` | `docs/development/Gemini4-Nano-Batch9-Report.md` alone, +182 |

The [implementation](https://github.com/flengyel/SimplicialTensors/compare/926d9df07c4c88dc7aa16f5b54632fa0e49c5048...550117286a55f783f8a73e8df905ebd2ca5db6a2) has six files, +1,682/−101. The [submission](https://github.com/flengyel/SimplicialTensors/compare/926d9df07c4c88dc7aa16f5b54632fa0e49c5048...e3e51cb0251661728e793d60e2d0eea2880670df) has seven, +1,864/−101. Both pass `git diff --check`. No protected paths changed. The relay agrees with the committed evidence on revisions, files and test totals. I obtain the same report SHA-256, `3222bcc606e8bb21428b56bebcceff1e101c3b176e198be245589ca0fa3b283a`. Hosted results have since become available.

## 2. The chain section

Let $C_n(s,f)$ denote the unstable mod-two lambda complex in stem $s$ and filtration $f$. For $n\ge2$, put $m=n-1$. A word on $S^n$ either lies in $C_{n-1}$, including the empty word, or begins with $m$. In the second case its tail lies in $C_{2n-1}$. Removing that initial $m$ and killing the first summand gives $H_n$. Prefixing $m$ gives a linear section $S_n$.

In the [straightening argument](../experiments/sphere_adams_comparison.md) fix a positive integer $N$. At position $i$ use the bound $L=N-1+\sum_{j<i}(a_j+1)$. For the adjacent indices $a,b$ the hypotheses are $a\le L$ **and** $b\le L+a+1$. At a violation $b=2a+1+e$, each contributing replacement has the form $(c,2a+1+k)$ with $c=b-a-1-k$ and $2k<e$. Hence $c\le L$ and $2a+1+k\le 2c\le L+c+1$. Later bounds are unchanged. With $N=m$, each pair $(m-j,j-1)$ in $d\lambda_m$ leaves bound $2m$ on the first tail index. Consequently $(d\lambda_m)w$ straightens into $C_{n-1}$ and $H_n d=dH_n$.

For $1\le j\le m/2$ the coefficient of $(m-j,j-1)$ is $\binom{m-j}{j}$ modulo two. If $n$ is a power of two, the bits of $j>0$ and $m-j$ are disjoint, so $d\lambda_m=0$ and $S_n$ commutes with $d$. Otherwise $j=2^{v_2(n)}$ satisfies $2j\le m$ and $m-j\equiv-1\pmod{2j}$. This gives an odd coefficient on a distinct admissible pair. The empty target word is a cycle with incoming space $C_{2n-1}(1,-1)=0$. The guide's $C_n(m+1,0)$ concerns the lift. The only possible lift in $C_n(m,1)$ is $(m)$, which fails to be a cycle. This proves necessity even for surjectivity on that homology group.

I checked the one-letter test for $2\le n\le259$, including the assigned range through 65. In particular

$$
d(14)=(13,0)+(11,2)+(7,6),\qquad dS_{15}(5,7,7)=(7,6,5,7,7),\qquad S_{15}d(5,7,7)=0.
$$

The [submitted loop](https://github.com/flengyel/SimplicialTensors/blob/550117286a55f783f8a73e8df905ebd2ca5db6a2/experiments/sphere_adams_comparison.py#L455-L506) excludes differential checks on the full filtration-six middle bases. The report's “all” is too broad. The assignment required only incoming ranks and named cycles there. I also checked the map identities word by word on those middles, including $H_{15}d=dH_{15}$ on 23,315 words and the split at $n=16$ on 24,091. This needs no stored outgoing matrix.

## 3. Independent ranks, products and witnesses

I enumerated all admissible words from the right, retaining zero and even endings. I used Pascal's recurrence modulo two, straightened a middle violating pair, combined equal terms by symmetric difference and eliminated sparse columns with pivots ordered by reversed words. The calculation used neither the submitted differential nor the charts. For each full row I checked membership and $D_+D_-=0$ on every source word of

$$
C_n(s+1,f-1)\xrightarrow{D_-} C_n(s,f)\xrightarrow{D_+} C_n(s-1,f+1).
$$

| $n$ | $(s,f)$ | Three dimensions | Ranks of $D_-,D_+$ | $\dim E_2$ |
| --- | --- | --- | --- | ---: |
| 31 | (18,2) | 1, 13, 65 | 1, 11 | 1 |
| 31 | (18,3) | 13, 73, 233 | 12, 60 | 1 |
| 31 | (18,4) | 80, 272, 636 | 66, 204 | 2 |
| 31 | (18,5) | 313, 776, 1438 | 239, 536 | 1 |
| 14 | (33,4) | 86, 865, 4700 | 84, 780 | 1 |
| 15 | (33,4) | 100, 945, 4972 | 97, 846 | 2 |
| 15 | (33,5) | 990, 5451, 20564 | 892, 4557 | 2 |
| 16 | (33,3) | 4, 113, 962 | 4, 108 | 1 |
| 16 | (33,4) | 113, 1018, 5205 | 109, 906 | 3 |
| 16 | (33,5) | 1070, 5723, 21200 | 958, 4761 | 4 |

Write $R$ for appending zero, $\eta=(11,7)$, $\xi=S_{16}\eta$, $X=R\xi$ and $u=(5,7,7)$. Take

$$
A=(12,7,7,7)+(8,7,11,7),\qquad
B=(6,9,11,7)+(10,9,7,7)+(14,5,7,7).
$$

These are cycles. We have $H_{15}A=0$, $H_{15}B=u$ and $H_{16}\xi=\eta$. For $u$ the three dimensions are 14, 80, 272 and the ranks 13, 66. Adjoining $u$ raises 13 to 14. On $S^{15}$ adjoining $A,B$ raises 97 to 99 and adjoining $RA,RB$ raises 892 to 894. On $S^{16}$ adjoining $X+A,A,B$ raises 109 to 112. Their first products raise 958 to 961 and span three of four dimensions.

| $(n,s,f)$ | Source, middle | Incoming rank | With $R^2A$ | Then $R^2B$ |
| --- | --- | ---: | ---: | ---: |
| (15,33,6) | 5952, 23315 | 5007 | 5008 | 5008 |
| (16,33,6) | 6265, 24091 | 5246 | 5247 | 5247 |

I differentiated the reported chains of lengths 4, 4 and 69 independently. They give

$$
dY=R^3\eta,\qquad d(S_{16}Y)=R^3\xi=R^2 X,\qquad dW=R^2B.
$$

In the guide, $Y$ has filtration four and $dY$ has filtration five. Likewise $A,B$ have filtration four and their second products have filtration six. On $S^{15}$ the lifts of $[u]$ are $[B]$ and $[B+A]$. Only the first is killed by $R^2$. On $S^{16}$ the two terms of $X=(X+A)+A$ have equal, nonzero second products in homology. They cancel.

I checked the 18 returned functionals in 12 bidegrees against all 14,688 incoming columns, giving 18,144 zero pairings when counted once per functional. The pairings with the ordered cycles are identity matrices. For example, both detector terms for $\xi$ occur in $d(15,19)=(15,11,7)+(15,15,3)$. Either coordinate alone fails on that boundary. The command `python -m experiments.sphere_adams_comparison --print-witnesses` prints the primitives, this small detector and support sizes. All supports are available from `verify_stem33_doubling().functionals`.

The generated words have integral indices. For external inputs, `_validate_words_in_space` checks membership before cancellation but Python equates `False` with 0 and `15.0` with 15. I reproduced acceptance of a doubled `(11,7,False)` and of `(15.0,11,7)` in the detector. The prefix helper also accepts `(-1,)`. Check raw coordinates before lookup or cancellation.

## 4. What the charts show

I matched the seven Git blob IDs in [the pinned export](https://github.com/jfbaer/adams-ehp/tree/765bf2f13b8022a7e3c016ba419d778b9a8901df/charts/data) before parsing. On each page I checked uniqueness of names and compared the numeric `n`, `stem` and `Adams filtration` with each name, across 462,060 rows in total. The ten page-two counts agree with section 3. All assigned products, suspensions and Hopf fields agree on pages 2 through 8. I checked the degree shifts and existence of the named targets. The variable entries are as follows.

| Source and field | Page 2 | Pages 3–8 |
| --- | --- | --- |
| Product of either `16_33_5_0` or `16_33_5_1` | `16_33_6_1` | `16_33_6` |
| Product of `31_18_3` and Hopf image of `16_33_5_0` | `31_18_4_1` | `31_18_4` |
| Product of `15_33_5_0` | `15_33_6_0` | `15_33_6` |
| Suspension of `15_33_5_1` and product of `16_33_4_2` | `16_33_5_3` | `16_33_5_2` |

The [comparison](https://github.com/flengyel/SimplicialTensors/blob/550117286a55f783f8a73e8df905ebd2ca5db6a2/experiments/sphere_adams_comparison.py#L1246-L1323) derives degrees from names. Changing each numeric field separately on `16_33_6` in memory on page 5 passed, while deleting that target failed. Pinning protects the actual files. Verify the columns independently and reject duplicate names before inserting rows into a dictionary.

The product on `15_33_5_1` is blank. The [product exporter](https://github.com/jfbaer/adams-ehp/blob/765bf2f13b8022a7e3c016ba419d778b9a8901df/python/ehp_adams.py#L1430-L1443) and [map exporter](https://github.com/jfbaer/adams-ehp/blob/765bf2f13b8022a7e3c016ba419d778b9a8901df/python/ehp_adams.py#L1480-L1506) can leave fields blank on exceptions. The proof of vanishing is $dW=R^2B$. A label does not specify a representative. The guide should separate the $E_8$ bounds from the checks made on every page.

For a topological lift $x\in\pi_{49}(S^{16})_{(2)}$ of the filtration-three class, cancellation on the associated graded, once established at $E_\infty$, gives $8x\in F^7$. The conclusion $8x=0$ uses the [separate desuspension argument](../research/unstable_sphere_groups_at_two.md#splitting-the-extension-on-the-16-sphere). This review certifies the finite algebra and compares the exports. It makes no independent claim of survival, topological order or priority.

## 5. Initialization and the remaining zero-bit case

I used clean, separately installed worktrees at `CONTROL=b6b3bb2ad93ae8e8d7921828f23765fa1a6a261f` and `ADOPTED=ac293d5b2cfb453e8af587beee4f6e9b45a76728`. I called each driver's `main` with the probe arguments for seed 3 and size 1, checking the worker's driver and implementation revisions and tracked blobs. For each forged reply I checked both saved JSON and `--no-write`. The table holds for each implementation.

| Reply for $(3)$ | Limit | `BASE` | `TESTED` |
| --- | ---: | --- | --- |
| Genuine input stop | 1 | Censored | Censored |
| Genuine completion | 2 | Verified | Verified |
| Set only `peaks.right=1` at the input stop | 1 | Censored | Rejected |
| Inflate working peak and lower bound to 7 | 1 | Censored | Rejected |
| Forge an input stop with both values 3 | 2 | Censored | Rejected |

At cap one the working peak and lower bound are 2. No identity was sampled. Left, right and left inverse are `null`, and right inverse is `"unknown"` on CONTROL and `null` on ADOPTED. Verification is skipped. At cap two both verification and observer comparison pass. The rejections exit 1 with `worker_error` at `worker_reply_validation` and no positive verdict. The final dense CLI cases in [the regression test](https://github.com/flengyel/SimplicialTensors/blob/550117286a55f783f8a73e8df905ebd2ca5db6a2/tests/test_integer_linalg_benchmarks.py#L2317-L2357) request no growth limit. Any bit stop there fails the earlier no-limit check. The capped validator and probe tests exercise the intended condition.

**New regression confined to censored replies.** I called `measure_growth_subprocess` at limit zero on `empty_0x3`. The first positive identity is the right one. Smith and the CONTROL kernel report the empty left identity as integer 0. The ADOPTED kernel reports `null`. I replaced just `peaks.left` by `False` and then `0.0` in each genuine reply. All eight alterations were rejected at `BASE` and admitted as `censored_bits` at `TESTED`. Both drivers accepted the originals. The public CLI requires a positive limit.

In [the right-stop branches](https://github.com/flengyel/SimplicialTensors/blob/550117286a55f783f8a73e8df905ebd2ca5db6a2/experiments/integer_linalg_benchmarks.py#L1382-L1416), equality with zero admits both impostors. In the kernel branch a non-null value can select the Smith layout even for a modified HNF reply. The later strict check concerns the exceeded **right** peak. Require `_is_nonneg_int` on the present left sample before comparing it with zero. Retain both genuine layouts. No change to lattice certification, the implementations or the timing protocol is warranted.

## 6. Verification by revision

I checked the run heads, all seven jobs and the [workflow](../../.github/workflows/ci.yml). Each linked push passed quality, Python 3.10–3.13 core tests, optional tests and wheel checks.

| Git revision | Push run | Result |
| --- | --- | --- |
| `b5db1c6` | [50844785120](https://github.com/flengyel/SimplicialTensors/actions/runs/50844785120) | 7 of 7 |
| `926d9df` | [50885601370](https://github.com/flengyel/SimplicialTensors/actions/runs/50885601370) | 7 of 7 |
| `0df9a00`, `e843203`, `1b33cc1`, `5501172` | No separate push run found for any of the four | No hosted result attributed |
| `e3e51cb` | [51275804385](https://github.com/flengyel/SimplicialTensors/actions/runs/51275804385) | 7 of 7 |

The logs at `BASE` and `REPORT` show 60 optional passes and two deselections, mypy on 30 files and 144 missing horn indices. The quiet hosted core logs do not establish the WSL2 counts. The report commit changes only the evidence file.

### Reported by Nano

| Debian WSL2, Python 3.13.5 | Core passes / skips / passing subtests | Optional passes / deselections |
| --- | --- | --- |
| `926d9df` | 1,049 / 25 / 186 (263.80 s) | 60 / 2 (82.35 s) |
| `5501172` | 1,056 / 25 / 186 (341.29 s) | 60 / 2 (84.34 s) |
| Fresh detached `5501172` | 1,056 / 25 / 186 (437.89 s) | Separate run above |

The [report](Gemini4-Nano-Batch9-Report.md) records clean installs, quality gates, two real chart commands and their optimization controls, two isolated installations of each wheel, and ten documentation and metadata passes with the report present. The seven added tests comprise two benchmark and five sphere tests. I cannot attest to the original machine, elapsed times or cleanup. Nano found the separate SagePod container stopped. SagePod was unavailable here as well. No Sage run is credited to Batch 9. The selections overlap.

### Independent Linux replay

I used GitHub's Git objects to reconstruct the exact trees and commits in a shallow repository. I verified the object IDs and used clean detached worktrees. The core environments used Python 3.12.16, `python -m pip install -e '.[dev]'`, NumPy 2.5.5, SymPy 1.14.0, SciPy 1.18.1 and pytest 9.2.0. The isolated prefix, package origin under `src/`, launchers and `pip check` were checked separately. Each optional development environment used Dask 2026.11.0 and NetworkX 3.7.

| Revision | Core passes / skips / passing subtests | Optional passes / deselections |
| --- | --- | --- |
| `926d9df` | 1,049 / 25 / 186 (479.35 s) | 60 / 2 (258.47 s) |
| `5501172` | 1,056 / 25 / 186 (965.99 s) | 60 / 2 (260.33 s) |

The Linux replays overlapped other checks. The elapsed times identify runs and cannot support a performance comparison. At both revisions the 25 skips comprise 18 Sage, two Dask and five NetworkX cases. The two Ruff checks, mypy on 30 source files and Bandit at `-ll` passed. Both chart commands accepted the pinned data. Both `-O` controls exited 1 with the assertion diagnostic and no success text. At `e3e51cb` I ran the documentation and metadata selection separately, with ten passes.

At each revision I built a fresh 116,461-byte wheel and used it for both isolated installs. Both `pip check` and both matching `python -I` smoke tests passed. Swapped modes failed for the expected dependency reasons. The optional horn calculation gave 144 missing indices. The archives differ in SHA-256, including from the reported WSL2 builds. The 35 uncompressed members of my two archives agree byte for byte.

| Revision | Independent wheel SHA-256 |
| --- | --- |
| `926d9df` | `3cb8381fe7964d4dec38b5891228d0b9d2f94bdd1f6ed9f260085ed1c1571051` |
| `5501172` | `b5bcb81b5a82ab35d7cb78e617b4c900b291e8efd46654686ee56e0c949b07a1` |

## 7. The next mathematical question

I checked that $T=(5,8,7)+(5,7,8)+(6,7,7)$ satisfies $dT=Ru$ on $S^{29}$. Thus $R[u]=0$. A section over its span commuting with $R$ would have to lift it to a class killed by $R$. The only possible homogeneous lifts have products $[RB]$ and $[RB]+[RA]$. Independence rules out both. Equivalently, the obstruction is the nonzero coset of $[RB]$ modulo $\langle[RA]\rangle$. Using $R^2$ alone would miss it.

There is a useful distinction one sphere lower. Although $S_{15}$ is only a linear section, $Z=RB+d(S_{15}T)$ lies in $C_{14}(33,5)$ and suspends to $[RB]$ in homology. I obtained the six terms of $Z$ and verified a 59-term primitive for $RZ$ on $S^{14}$. In contrast the connecting image of the generator in $E_2^{20,4}(S^{29})$ is nonzero on $S^{14}$ and dies under suspension. Appending its representative and then $R^2 A$ raises the incoming rank from 4,727 to 4,728 to 4,729 on $S^{14}$, and from 5,007 to 5,007 to 5,008 on $S^{15}$.

A second Hopf map detects the connecting class. Let $G$ be the cycle of [section 3 of the assignment](Gemini4-Nano-Batch10.md#3-desuspend-the-obstruction-and-compute-the-connecting-map) on $S^{27}$ and put $p=d(S_{15}E^2G)$. I verified $H_{14}p=\lambda_0 G$ after straightening. Left and right multiplication give different chains, but their sum is the differential of a 16-term chain. An eight-coordinate functional kills all 414 incoming columns and detects both products. Thus $[H_{14}p]=[RG]\ne0$, while $H_{14}(R^2A)=0$. The distinction between the two chains is essential to the test.

These are coordinator calculations for [Batch 10](Gemini4-Nano-Batch10.md). Require the general cyclic lifting criterion, exact witnesses, independence of choices and tests distinguishing the two exponents. Keep the implementation corrections local.
