# Batch 4 review and decisions

20 December 2026 · [Assignment](Gemini4-Neon-Batch4.md) · [WSL2 report](Gemini4-Neon-Batch4-Report.md) · [Batch 5](Gemini4-Neon-Batch5.md)

**Accept the library changes and retain the current Smith routine.** The four Batch 3 corrections pass. The Hermite and Smith certificates support the new integral kernel computation. The benchmark verifier still accepts incomplete lattices, and the wheel check misidentifies one greedy path. Batch 5 corrects those checks and the interpretation of the measurements.

1. **Approve both stricter CI checks.** I reproduced exactly five `F401` findings in three tests, none in `src/`. Removing those imports in a disposable copy made `ruff check src tests --select F,E9` pass. `bandit -q -r src/simplicial_tensors -ll` passed on the submitted package. Establish these passing baselines before making them required.
2. **Keep floor division and the existing Smith pivot.** I ran the separate centered-division experiment below. It used fewer operations on the three reported matrices but gave no consistent reduction in coefficient sizes. No further Smith tuning is assigned in Batch 5.

## Evidence and scope

I checked the [eight successive commits](https://github.com/flengyel/SimplicialTensors/compare/05d4cdc460a89cf6f61fad9907a4c78d60c443b3...ac293d5b2cfb453e8af587beee4f6e9b45a76728) through `ac293d5`. They change 29 files. [d71a9e3](https://github.com/flengyel/SimplicialTensors/commit/d71a9e3995477dab47b808fffcc2a2256fe235f1) adds only the report. I confirmed that revision on remote `main`. [Actions run 153](https://github.com/flengyel/SimplicialTensors/actions/runs/50592335365) passed all seven jobs, including Python 3.10–3.13, optional tests, quality and wheel installations.

Gemini reports 958 passes, 25 skips and 186 passing subtests twice on WSL2 with Python 3.13.5. I used files retrieved by revision on Linux with Python 3.12.16, NumPy 2.5.5, SymPy 1.14.0, SciPy 1.18.1 and pytest 9.2.0. My runs overlap.

| Independent check | Result |
| --- | --- |
| Core tests excluding the full documentation link scan and three tests requiring the Git index | 954 passed, 25 skipped, 186 passing subtests |
| Bounded Dask and NetworkX selection | 60 passed, 2 deselected, no skips |
| Existing Ruff and Bandit checks, eight-file and 30-file mypy | Passed |
| Direct wheel in fresh core and optional environments, sdist-derived wheel in a fresh core environment | All passed `pip check` and isolated smoke tests outside the source tree |
| Arithmetic tensor geometry | 33 records including `boundary_orbit`, trace and approximation coefficients 6728 and 6727, combined error zero |

The two 116,461-byte wheel archives had different digests. All corresponding unpacked files agreed and all 30 Python files matched the pinned sources. The optional horn command ran. SageMath remains unverified locally.

**Corrections and qualifications.** I retested extended real and complex precision, `np.matrix`, malformed generator vertices, ambient bounds on zero rows and masked inputs. In report §2 the three masked baseline results use different hidden values. For `[1,h]` with the second entry masked, $h=3$ gave differential $2$ and $h=1$ gave the constant degeneracy. The masked relation $[h]$ gave torsion $(2,)$ at $h=2$. At the tested revision all three calls raised `TypeError` for every $h$ I tried. On the path $0$–$1$–$2$, the normalized-image computation now visits degrees $0,1,2$ once each. Both degree-two labels survive over $\mathbb F_2$ even though the lift has zero columns. The Betti tuples remain $(0,0,0)$ over $\mathbb Q$ and $(0,1,0)$ over $\mathbb F_2$. Fewer calls do not guarantee shorter elapsed time.

## Exact arithmetic and coefficient growth

For $A$ with $n$ columns the Hermite algorithm returns $AV=[0\ H]$ with $V$ unimodular. A nonzero remainder in the active row has smaller absolute value than the pivot, including for a negative divisor. Reselecting a minimum on the next pass strictly decreases the pivot magnitude. After clearing that row, sign normalization and reduction to its right give the prescribed residues. The active columns vanish on previously settled lower rows, so these operations preserve the earlier pivots.

The nonzero pivots give $H$ full column rank $r$. Writing $x=V(u,v)$ gives $Ax=Hv$, so the first $n-r$ columns of $V$ form a basis over $\mathbb Z$ of the kernel. The inverse updates have the correct order and sign. I checked both forms against SymPy and mutual integral changes of basis between the Hermite and Smith kernels on 89 matrices, including empty rectangles. For $A=(2,1,1)$ and $w=(-1,1,1)^t$, the incoming column $2w$ gives $\mathbb Z\oplus\mathbb Z/2$ with $w$ nonbounding.

I replayed [the control](https://github.com/flengyel/SimplicialTensors/commit/b6b3bb2ad93ae8e8d7921828f23765fa1a6a261f) and the submitted code. An independent observer scanned whole working and transformation matrices after each operation. It agreed with the driver's slice measurements on the completed cases. The table gives maximum bit lengths for the Hermite working matrix. For each row use a fresh `np.random.default_rng(seed).integers(-5,6,size=(n,n),dtype=np.int64)`.

| Seed | $n$ | Control | Minimum chosen only at row entry | Submitted algorithm |
| --- | ---: | ---: | ---: | ---: |
| 20261219 | 20 | 4824 | 1720 | 354 |
| 20261220 | 20 | 11879 | 3500 | 356 |
| 20261221 | 20 | 17217 | 17513 | 380 |
| 20261219 | 25 | stopped at 33830 | untested | 547 |
| 20261219 | 30 | stopped at 33298 | untested | 824 |

For the middle experiment I changed only the control's initial active-row selection to minimize `(abs(work[row][j]), pivot_col - j)`. The submitted code also reduces the other active entries in a sweep and reselects the pivot after a nonzero remainder. Choosing a small initial pivot alone does not explain the measured reductions. The last two control observations are lower bounds at the 32,768-bit stop, with 1,033 and 1,833 completed operations. The submitted forms verified at ranks 25 and 30.

## Smith quotient experiment

With the submitted first-nonzero pivot, I changed only the two Euclidean quotients in `smith_normal_form` in a temporary copy. For dividend $a$ and divisor $b\ne0$, put $d=|b|$ and use

$$
q=\operatorname{sgn}(b)\left\lfloor\frac{a+\lfloor d/2\rfloor}{d}\right\rfloor,
\qquad -d/2\le a-bq<d/2.
$$

A tie gives the negative remainder. Each nonzero remainder reduces the pivot magnitude. The divisibility repair and the row and column operations remain unchanged. In Python the substitution for each `a // b` is `(1 if b > 0 else -1) * ((a + abs(b)//2) // abs(b))`. I checked the certificates and compared the resulting diagonals with SymPy over $\mathbb Z$. The last column gives the largest bit length reached by an entry of the working matrix, either transform or either inverse. Each pair lists floor division first.

| Seed, $n=20$ | Operations | Working peak | Peak across five matrices |
| --- | ---: | ---: | ---: |
| 20261219 | 981 → 816 | 3838 → 3871 | 3896 → 3930 |
| 20261220 | 987 → 806 | 2141 → 2163 | 4282 → 4325 |
| 20261221 | 924 → 749 | 1291 → 1291 | 1349 → 1349 |

At $n=10$ with the same generator and seeds 0 through 39, the maximum across the five matrices decreased in 5 cases, stayed equal in 14 and increased in 21. It tied for all 625 two-by-two inputs with entries in $[-2,2]$. I separately reproduced the working peak 7388 on seed 20261219 by minimizing $(|a_{ij}|,i,j)$ in each active Smith block with floor division. These observations concern specific algorithms and inputs. They give no timing comparison or general growth bound.

## What Batch 5 must correct

**The benchmark accepts a proper sublattice.** In `experiments/integer_linalg_benchmarks.py`, `_verify_output` checks rank and annihilation for `integral_kernel`. I obtained `(True, 1)` for all three candidates below.

```python
import sympy as sp
from experiments.integer_linalg_benchmarks import _verify_output

A = sp.Matrix([[1, 0]])
for t in (1, 2, sp.Rational(1, 2)):
    print(_verify_output("integral_kernel", A, sp.Matrix([0, t])))
```

Only the first is a basis of the integral kernel. The second has index two and the third is nonintegral. The production kernel passed the stronger comparison above. The benchmark must independently test integrality and primitivity. I also obtained `(True, 1)` for both normal-form routines when the input was $A=(1,0)$ and the valid certificate was computed for $(0,1)$. The driver checks the certificate against its stored matrix and omits comparison with the supplied input.

**Timing and data labels.** The $25\times25$ and $30\times30$ probe timings include process startup, observation and verification. The probe disables the second run for observer comparison. I confirmed `observer_invariant` was null on both. The elapsed times cannot establish a speedup from incremental inverses. The submitted Smith median for seed 20261221 rose from 83.73 to 93.07 ms. All three dense $20\times20$ inputs have zero nullity. Their timings do not measure the cost of returning a nonempty kernel basis. At seed 20261219 the kernel record gives `finals.right=0` for the empty output, whereas the actual right transform has a 61-bit entry. The report gives no pinned source revisions or patches for its temporary A, B and C variants. Treat their timings as reported observations. The driver also exits zero for `--suite dense --sizes 2 --seeds 20261219 --routines integral_kernel --skip-growth --repeats 0 --no-write` even though the worker failed.

**A third difference alone does not certify greediness.** The wheel test goes from `(3,3,3,4)` to `(3,3,4,4)` at cost 76 when `(3,3,3,5)` is feasible at cost 74. For the target `(3,3,4,5)` both first moves cost 62. The genuine alternative greedy path starts by incrementing the third coordinate to reach `(3,3,4,3)`. The remaining moves are forced. I checked the costs by counting coordinate tuples containing both labels 1 and 2. The [finite-difference test](../../tests/test_finite_difference_analysis.py) has the correct example. The canonical and alternate third differences remain $4$ and $-2$.
