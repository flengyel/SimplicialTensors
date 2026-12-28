# Batch 14 review · Separate and simultaneous Hopf sections

**Batch 14 is accepted. Batch 15 is released for implementation.** The right-section criterion, the normal form for left-split extensions and the three sphere calculations pass independent checks. The five requirements left open in the [Batch 13 review](Gemini4-Nano-Batch13-Review.md) are closed. Two qualifications in §4 govern the new library interface. Preserve the submitted experiments, tests, guides and evidence.

The [assignment](Gemini4-Nano-Batch14.md), [report](Gemini4-Nano-Batch14-Report.md) and [experiment guide](../experiments/sphere_adams_comparison.md) concern the algebraic Adams $E_2$ page over $\mathbb F_2$. The [next assignment](Gemini4-Nano-Batch15.md) asks for installed computations of full graded Hopf extensions, including free intervals. Batch 14 added no package module.

## 1. What reached main

I checked the following single-parent history. Each row after the first has the preceding row as its sole parent. The Git objects reconstructed from repository data match the original tree and commit IDs. Both comparisons from REMOTE_BASE pass `git diff --check`. The assignment and REMOTE_BASE differ by four commits.

| Revision | Commit | Actions run |
|---|---|---|
| Batch 13 report | [`3f17b6bd98d751ddb7b5b4d29bf35339d6d107f2`](https://github.com/flengyel/SimplicialTensors/commit/3f17b6bd98d751ddb7b5b4d29bf35339d6d107f2) | [51809050292](https://github.com/flengyel/SimplicialTensors/actions/runs/51809050292) |
| Batch 13 review and Batch 14 assignment | [`ad7bb32ae870fd2a28540cecb57b883d384bd4f9`](https://github.com/flengyel/SimplicialTensors/commit/ad7bb32ae870fd2a28540cecb57b883d384bd4f9) | [51873370299](https://github.com/flengyel/SimplicialTensors/actions/runs/51873370299) |
| Hopf paper, code and results | [`69a31cf9e52026cefdff2e4323d52d9e7a00ab6a`](https://github.com/flengyel/SimplicialTensors/commit/69a31cf9e52026cefdff2e4323d52d9e7a00ab6a) | [51948906719](https://github.com/flengyel/SimplicialTensors/actions/runs/51948906719) |
| Kernel sequences | [`f0c1c2c2dbb8c3b320ad05c845f822237044ea62`](https://github.com/flengyel/SimplicialTensors/commit/f0c1c2c2dbb8c3b320ad05c845f822237044ea62) | [52137028916](https://github.com/flengyel/SimplicialTensors/actions/runs/52137028916) |
| Amplituhedron reconstruction | [`0f7e27d1709fe23229175d7d6526920a68891397`](https://github.com/flengyel/SimplicialTensors/commit/0f7e27d1709fe23229175d7d6526920a68891397) | [52142235465](https://github.com/flengyel/SimplicialTensors/actions/runs/52142235465) |
| REMOTE_BASE, seven-label prism section | [`15b1e2f18edaee01c9c965df68c42aa48682d55b`](https://github.com/flengyel/SimplicialTensors/commit/15b1e2f18edaee01c9c965df68c42aa48682d55b) | [52144658816](https://github.com/flengyel/SimplicialTensors/actions/runs/52144658816) |
| Topic 1, five repairs | [`fff89201260695ea03ded93df38b20217ffeff60`](https://github.com/flengyel/SimplicialTensors/commit/fff89201260695ea03ded93df38b20217ffeff60) | No run found |
| Topic 2, computation and tests | [`941d9b6ac5aa576db5e0f18ba1d04c0b43084b76`](https://github.com/flengyel/SimplicialTensors/commit/941d9b6ac5aa576db5e0f18ba1d04c0b43084b76) | No run found |
| TESTED, guide | [`bff1fefdbea19f120d6c0782dd92889dc7bf95c7`](https://github.com/flengyel/SimplicialTensors/commit/bff1fefdbea19f120d6c0782dd92889dc7bf95c7) | No run found |
| REPORT only | [`542b4cd7c6594e4700d6c41434f93c1e1a5ab251`](https://github.com/flengyel/SimplicialTensors/commit/542b4cd7c6594e4700d6c41434f93c1e1a5ab251) | [52163933635](https://github.com/flengyel/SimplicialTensors/actions/runs/52163933635) |
| Eight-label triangulation independence | [`d2bce465d6a6c5860bea4682a25cf7769c6f2424`](https://github.com/flengyel/SimplicialTensors/commit/d2bce465d6a6c5860bea4682a25cf7769c6f2424) | [52194584620](https://github.com/flengyel/SimplicialTensors/actions/runs/52194584620) |
| Recursive positive geometry | [`8983f863849f1c00023edb2ea46d8e478291def6`](https://github.com/flengyel/SimplicialTensors/commit/8983f863849f1c00023edb2ea46d8e478291def6) | [52204453709](https://github.com/flengyel/SimplicialTensors/actions/runs/52204453709) |
| External two-planes | [`ce4711e915c3b753ee6f9f924af9786803bcc569`](https://github.com/flengyel/SimplicialTensors/commit/ce4711e915c3b753ee6f9f924af9786803bcc569) | [52204744963](https://github.com/flengyel/SimplicialTensors/actions/runs/52204744963) |
| Rank-two boundary reconstruction | [`e4436344bd1fce513644d8a4cf1fc8ce2e5ee20e`](https://github.com/flengyel/SimplicialTensors/commit/e4436344bd1fce513644d8a4cf1fc8ce2e5ee20e) | [52206759862](https://github.com/flengyel/SimplicialTensors/actions/runs/52206759862) |

All linked runs completed successfully with seven passing jobs each. In particular the [REPORT run](https://github.com/flengyel/SimplicialTensors/actions/runs/52163933635) has finished. Its jobs covered quality, Python 3.10–3.13, optional tests and wheel installation. The three implementation SHAs have no separate push runs in the lookup.

| Comparison | Paths | Added | Deleted |
|---|---:|---:|---:|
| Topic 1 | experiment, tests, guide | 542 | 220 |
| Topic 2 | experiment, tests | 2,811 | 8 |
| Topic 3 | guide | 93 | 3 |
| [REMOTE_BASE to TESTED](https://github.com/flengyel/SimplicialTensors/compare/15b1e2f18edaee01c9c965df68c42aa48682d55b...bff1fefdbea19f120d6c0782dd92889dc7bf95c7) | 3 | 3,445 | 230 |
| [REMOTE_BASE to REPORT](https://github.com/flengyel/SimplicialTensors/compare/15b1e2f18edaee01c9c965df68c42aa48682d55b...542b4cd7c6594e4700d6c41434f93c1e1a5ab251) | 4 | 3,628 | 230 |

| Path at REPORT and at the reviewed tip | SHA-256 |
|---|---|
| `experiments/sphere_adams_comparison.py` | `7cd3f5c28fa172e77bd71f7e6f9c5ce552b8607902030f5253f249d16317de51` |
| `tests/test_sphere_adams_comparison.py` | `9ea2ebdde15b5a44b77407e133c5da06353dc019e7784bfb5d4b68b0721ec7ad` |
| `docs/experiments/sphere_adams_comparison.md` | `112e4f80746a06eb118692e57e1a70f11c2f0fc770d154e59570f7cee332931c` |
| `docs/development/Gemini4-Nano-Batch14-Report.md` | `3a6245247febc7216875d1feffdd1ed8273255d431d4e391c0317dff4d04ccc9` |

All 34 subsequent path changes through `e443634` lie in `tex/Amplituhedra/`, with 13 in `TwoRelations/`, 11 in `RecursiveGeometry/` and 10 in `BoundaryReconstruction/`. I checked all three checksum manifests. The [rank-two result](../../tex/Amplituhedra/BoundaryReconstruction/README.md) distinguishes vertex reconstruction through eight labels from the ambiguity starting at nine. It concerns a separate problem. Preserve all three directories and their references. No amplituhedron computation is assigned here.

## 2. The proof and the finite classifications

For fixed ends a change of vector-space section adds $(r_Kh,hr_I)$ to $(B,C)$. When both induced maps vanish, choose $h$ with $r_Kh=B$. Now $C'=C+hr_I$ lands in $K[r]$ and kills $I[r]$. Extend $r_Iv\mapsto C'v$ to $h':I\to K[r]$. This second change kills $C'$ without restoring $B$. Applying this argument to the difference of two presentations proves injectivity. The guide also supplies existence, functoriality, addition, homogeneous choices and the finite construction with one copy of the kernel. The general proof uses vector-space splittings. The finite flag calculation assumes nilpotence.

A right section $s$ gives the single $r$-linear map $b=\ell s$ with top and socle maps $\beta,\gamma$. For each length $d$ both flags must be preserved. If representatives differ by $u+ry$ with $r^{d-1}u=0$, their images under $r^{d-1}$ differ by $r^dy$ in $S_{d+1}$. Thus the layer comparison uses canonical maps. In the converse construction the top specifies the coefficients on strings of length $e\le d$ and the socle specifies the coefficients on $r^{e-d}$ times generators of length $e>d$. At equal lengths the two prescriptions must agree as maps. The fixed-end result transports the split right action back to the original extension.

When $\beta=0$, allowing automorphisms of both ends gives the stated partial matching. The longest active source and shortest target in its support permit exactly the required column and row additions. A flag automorphism lifts since a nonzero kernel of its lift would meet the socle. The ranks count matches of source length at least $d$ and target length at most $e$. Taking differences in both indices recovers the multiplicities in each degree. This classifies exact sequences with their maps. In $M_{d,e}$ the two strings meet at $r^dw=r^{e-1}y$. In the transpose model this is $1^*$, including $e=1$. Every nonzero submodule meets that line. Killing the terminal value by changing $w$ is possible exactly for $e>d$, while the nonzero socle obstruction excludes a common section.

### Direct checks independent of the flag solver

- For $I=K=J_1\oplus J_2$ I wrote each section as three independent corrections in the three-dimensional kernel, and tested the two intertwining equations on all basis vectors. The 131,072 trials gave the counts below. After changes of basis on the middle space and quotient all 256 answers still agreed. Every returned right section satisfied both defining equations.
- For $J_1\oplus J_2\oplus J_3$ I acted on all 512 socle matrices with the two groups of lower unitriangular matrices. The 34 orbits coincide as sets with the rank fibers. Each has one partial permutation. Orbit sizes $1,2,4,8,16,32,64$ have frequencies $2,3,6,8,8,5,2$, respectively. The eight strict matrices occupy five orbits.
- Additional checks covered repeated lengths, negative shifts, empty ends and 48 graded block presentations with $1\le d,e\le4$. The matched block criterion and degreewise multiplicities agreed.

| Left sections | Right sections | Common sections | Pairs |
|---:|---:|---:|---:|
| 0 | 0 | 0 | 226 |
| 64 | 0 | 0 | 14 |
| 0 | 32 | 0 | 14 |
| 64 | 32 | 0 | 1 |
| 64 | 32 | 16 | 1 |

## 3. Independent calculations in the lambda algebra

I enumerated admissible words, straightened the rightmost offending pair by binomial parity, differentiated by the Leibniz rule, and eliminated columns over $\mathbb F_2$ independently of the submitted implementation. I used the reported supports as certificates to check against these differentials.

**The three spheres.** All 25 adjacent rank rows in §5 of the assignment agree. I checked 7,892 incoming columns and their composites, 17,099 outgoing columns, 24 duals against 3,099 incoming columns counted with multiplicity, and all pairings within each row. The primitives in the next table are ordered as $Z,S_NZ,LS_NZ$, a primitive of $LY_N+RY_N$, and a primitive comparing $\Theta_{N+1}(R^{D-1}v_N)$ with $R^{D-1}Y_N$.

| $N$ | $Y_N$ | Exact common length $D$ | Numbers of terms in the five primitives |
|---:|---|---:|---|
| 4 | $(2,1,1)$ | 1 | 1, 1, 1, 3, 0 |
| 8 | $(4,3,3)$ | 3 | 3, 3, 6, 3, 2 |
| 16 | $(8,7,7)+(14,5,3)$ | 4 | 12, 12, 38, 6, 11 |

At $(16,22,4)$ the selected two classes lie in a four-dimensional group. At $(8,10,6)$ the incoming and outgoing ranks are $81,80$ in a middle space of dimension $162$. The chain $R^3Y_8$ bounds. Adjoining
$$
112411+124111+222211+241111+411211
$$
to the incoming columns raises the rank to $82$ (one digit per letter). Its Hopf image is zero and both products bound. This accounts for the extra interval $[6,7)$ of the full source in the next assignment.

For the three full sequences and all five proper tails I counted actual sections using a correction $h_i\in F[r]y$ to each $r^{j+i}a$. The left equation is $rh_i=r^{j+i}y$, and the right equations are $rh_i=h_{i+1}$ with $h_{D-j}=0$. I checked both unrestricted and degree-preserving corrections. The full sequences have a right section and no left section. The proper tails give $(d,e)=(2,3),(1,3),(3,4),(2,4),(1,4)$. Each has one graded section of each separate kind, and none in common even without the grading. For each tail the endpoint persists on enlarging the source because its socle value is the same nonzero $Uv$ for that endpoint $v$.

**Stem 33.** Independent sparse elimination covered both maps and every incoming composite in all five rows on $S^{14}$. I checked the ten representatives and their duals, both action matrices, the original fifteen primitives and all ten supplementary primitives. In particular $H_{14}(R^2p)$ has seven terms and equals $d(R^2DG+Y)$ with the 51-term primitive of the module output.

| Filtration | Incoming rank | Outgoing rank | Dimension of homology |
|---:|---:|---:|---:|
| 4 | 84 | 780 | 1 |
| 5 | 818 | 4,318 | 2 |
| 6 | 4,727 | 17,648 | 3 |
| 7 | 20,031 | 58,740 | 3 |
| 8 | 68,798 | 167,785 | 1 |

On the first $S^8$ tail take $w=ra+y$. In basis order $(w,rw,y,ry,r^2y)$ the images are $([p],[Rp],[c],[Rc],t)$ with $t=[R^2p]=[R^2c]$. The two actions agree under the map, the last three vectors span the kernel and the first two project to $[RG],[R^2G]$. I checked these two nonzero quotient classes modulo boundaries on $S^{27}$ and the differentials giving the comparison. All five source filtrations increase by three. The change $T=\ell+r$ gives $\ell T=\ell^2+\ell r$, $\ell^3=\ell r^2$ and $T^3=r^3+\ell r^2$ modulo $\ell T$. This proves the asserted equality of ideals after the variable change. These are algebraic identifications.

## 4. Corrections and qualifications

I reproduced the earlier invalid count for a degree-preserving $\ell w=k$, acceptance of Boolean and floating degrees, and the `KeyError` on a nonsurjection at REMOTE_BASE. TESTED raises the appropriate `ValueError` in each case. The repaired examples measure the two actions and the obstruction by detector pairings before comparing with the expected bits. The new trace has immediate dependencies `[(), (0,), (0,), (1, 2)]`. Creator zero enters twice and cancels in the expansion, which leaves `[2, 1]`. The guide now distinguishes a stable subspace from a graded one and gives the lowering bound. The supplementary supports pass the redifferentiation check above.

1. **Direction of the shift.** The help for `--verify-flags` and two docstrings place $+3$ on the wrong side. With the convention of raising degrees the correct statement is **$M_{2,3}(+3)\cong M$**. The guide, report, actual matrices and printed verification use the correct direction.
2. **When a layer map exists.** The last Boolean of `per_d_checks` can be true when an induced quotient map does not exist. On $I=K=J_1\oplus J_2$ take $\beta(\bar g_1)=\bar g_2$ and all other coefficients zero. Length two returns `(2, True, True, True)` although $\beta P_1(I)$ escapes $P_1(K)$. At length two $\beta_2$ is undefined. Dually $\gamma(rg_2)=g_1$ alone gives `(1, True, True, True)` although $\gamma_1$ is undefined. These are comparisons on chosen representatives. Both global answers correctly reject a right section. Before reporting a layer equality in the library, check preservation of both numerator and denominator on both sides. Distinguish an undefined comparison from two defined maps that disagree.

Neither issue changes the section counts or the classification. Keep the old files as evidence and put these distinctions into the new API, its tests and documentation.

## 5. Verification by revision

My Linux replays used two clean detached worktrees, CPython 3.12.16, pytest 9.2.0, NumPy 2.5.5, SciPy 1.18.1 and SymPy 1.14.0. At each revision I repeated the editable development install, checked the isolated import path, ran `pip check`, the full core suite and the two Ruff selections, mypy on 30 files and Bandit. All passed. The four-file optional selection used a separate environment at each revision.

| Coordinator replay | Core passed | Skipped | Passing subtests | Optional passed | Deselected |
|---|---:|---:|---:|---:|---:|
| REMOTE_BASE `15b1e2f` | 1,085 | 25 | 186 | 60 | 2 |
| TESTED `bff1fef` | 1,089 | 25 | 186 | 60 | 2 |

The 25 skips in each core run were 18 Sage, five NetworkX and two Dask checks. Each fresh wheel had 116,461 bytes. Each passed both isolated smoke tests outside the checkout, failed both opposite-mode controls for the expected dependency reasons and gave 144 missing indices in the optional horn calculation. The SHA-256 hashes were `136ea3d1aaffffc7820b28748f23ea22084303b9b928f39de5d3b98b0f82441b` at REMOTE_BASE and `966af092081e09547f47f5d7181ca51a150b544dcb0e6f53b7a609753e8d6280` at TESTED.

All 47 sphere-comparison tests passed separately. With the exact TESTED sources, all four standalone outputs match the sizes and SHA-256 values in §5 of the report. Their 158,268 bytes in order match the prefix of the 158,570-byte combined run. I verified all seven chart blobs at [the pinned revision](https://github.com/jfbaer/adams-ehp/tree/765bf2f13b8022a7e3c016ba419d778b9a8901df/charts/data). Instrumenting both sparse solvers on the real combined run gave eleven calls, exactly one at $(14,33,8)$. The combined SHA-256 is `f0dc387dd8c71039947227197dc8e561e6f61520fd702fc7f663df2a8706f54a`. Both chart entry points reproduced the final 302 bytes. The six offline modes rejected `-O` without success output. The frozen [Hopf paper calculation](../../tex/HopfTowers/README.md) also reproduced `results.txt` byte for byte.

Nano's WSL2 counts of 1,079 and 1,083 belong to the assigned baseline and the pre-rebase implementation. The kernel-sequence change added six tests. The pre-rebase timeout and the overlapping benchmark rerun remain separate observations. The submitted post-rebase local core check was a selection of 74 passes and six skips. The independent full runs above close that coverage gap. The nine-file SagePod result of 256 passes at TESTED is Nano's evidence. SagePod was unavailable in this replay. No counts from different runs have been added.

Proceed with [Batch 15](Gemini4-Nano-Batch15.md) only. Stop for coordinator review after the implementation and evidence report are on main.
