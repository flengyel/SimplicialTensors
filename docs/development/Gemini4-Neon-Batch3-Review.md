# Batch 3 review and decision

19 December 2026 · [Assignment](Gemini4-Nano-Batch3.md) · [WSL2 report](Gemini4-Nano-Batch3-Report.md) · [Batch 4](Gemini4-Neon-Batch4.md)

**Proceed to Batch 4 with corrections first.** I accept the face and horn checks, the dense boundary reference, the graph computations and the distinction between filler validity and exact support. The claims of exact coefficient handling and complete certificate validation remain open. Two regressions and two gaps in validation have concrete witnesses below. Close them before changing the integer algorithms.

## What was checked

The [seven implementation commits](https://github.com/flengyel/SimplicialTensors/compare/a902c57158a7d724df52a0b7c1611c109d5543bd...26314031c10fc0cfbf834d74e865f908b8435e3c) change 44 files. The next commit [1381606](https://github.com/flengyel/SimplicialTensors/commit/138160615c81fdfb026878f5f9551dc0877dafed) adds only the report. I verified that commit on remote `main`. [Actions run 151](https://github.com/flengyel/SimplicialTensors/actions/runs/50566833545) passed quality, wheel and the Python 3.10, 3.11 and 3.12 tests.

Gemini reports two WSL2 runs on Python 3.13.5 with 940 passes, 25 skips and 171 passing subtests each. My independent Linux replay used files retrieved at `2631403`, Python 3.12.16, NumPy 2.5.5, SciPy 1.18.1, SymPy 1.14.0 and pytest 9.2.0. I ran a selection of tests. The runs overlap.

| Check | Independent result |
| --- | --- |
| 25 core test files covering the edited APIs, experiments and their callers | 687 passed, 17 skipped (10 SageMath, 2 Dask, 5 NetworkX), 162 passing subtests |
| Report §3 optional command with Dask 2026.11.0 and NetworkX 3.7 | 60 passed, 2 deselected, no skips |
| Current Ruff, eight-file mypy and Bandit commands | Passed |
| Full-package mypy 2.5.0 | 10 errors in five of 30 files |
| One rebuilt wheel installed separately in fresh core and optional environments | Both passed `pip check`, isolated smoke tests and all 30 imports with origin checks |

All 30 Python files in the rebuilt wheel matched the pinned sources byte for byte. The archive was 114,605 bytes, SHA-256 `3444dd591c42d699cf722483f67c3ca95238f9f5f37814d057b5d415832766d5`. Its digest differs from the WSL2 build. I checked the missing-Dask diagnostic, the two nontrivial sets of sizes 3 and 6, and the optional module example. Actual SageMath execution remains unverified here.

## Mathematical findings

**Rank 190 has an exact proof.** For the full diagonal tensors of shape $(q+1,q+1,q+1,q+1)$ over a field, let $D_q$ be the alternating boundary and $D_0=0$. Define $s_q$ by shifting every index up by one and filling the new coordinate hyperplanes with zero. Put $s_{-1}=0$. Deleting index zero gives $d_0s_q=1$. For $1\le i\le q+1$, deletion gives $d_i s_q=s_{q-1}d_{i-1}$. Thus

$$
D_{q+1}s_q+s_{q-1}D_q=1.
$$

Since consecutive boundaries compose to zero, this identity gives $\operatorname{im} D_{q+1}=\ker D_q$. With $r_q=\operatorname{rank}D_q$ we get $r_0=0$ and $r_{q+1}=(q+1)^4-r_q$. The first four positive-degree ranks are $1,15,66,190$. This contraction concerns the full ambient complex. The extra insertion need not preserve a tensor-generated subcomplex.

I verified the four identities by integer matrices. Direct coordinate construction and a dense pseudoinverse agreed with the operators on eight shapes and 86 real and complex projector trials. For the $256\times625$ boundary $B$, the residual $\lVert BB^+B-B\rVert_F$ was about $0.0402$ with the default NumPy cutoff and $5.14\times10^{-14}$ with `rcond=64*625*eps` on this build. The exact rank justifies which singular values to retain.

**Graphs.** Direct coface insertion and explicit binary row spans reproduced each rank for all 2,880 Atlas labelings, both characteristic polynomials and rank sum 8,744. The Petersen run is a 500-permutation sample. The three minimum times in the report all increased. In particular the Atlas minimum rose from 0.8945 s to 3.0210 s. The observations establish a slowdown in those runs. They do not isolate its cause.

**Horns and coefficients.** A change at a coordinate is invisible to all retained faces precisely when every retained label occurs in that coordinate. Thus support containment in $M_k$ tests agreement on those faces. Equality of supports is stronger. The tie example again gave $(50,62,74,90)$ and third difference $4$ on the canonical path, versus $(50,62,76,90)$ and $-2$ on the other greedy path. Both homotopy constraint modules import without Dask. Contrary to a possible reading of report §4, executing either default `python -m` command without Dask exits 1 at the first nontrivial enumeration. That dependency is documented. The two newly guarded package demos ran under isolated Python. The symbolic demo took about 18 seconds here and reached four order-five examples. Batch 4 will keep those examples available by explicit request.

**Integral comparison.** For the generating vector $(1,3)$ I recovered differential $2$, integral $H_0=\mathbb Z/2$, and mod-two Betti tuples $(1,1)$ for abstract reduction and $(1,0)$ for fresh generation. Descent through the surjections $f_q$ requires $a_q(\ker f_q)\subseteq\ker f_{q-1}$, equivalently the existence of $b_q$ with $b_q f_q=f_{q-1}a_q$. Incompatible custom lifts violate this hypothesis. At $p=3$ the negative comparison also passed exactness. Its identification with a particular ambient map would require checking the lifts.

**Other checks.** The arithmetic tensor geometry run produced 33 records, including `boundary_orbit`. The trace and approximation coefficients 6728 and 6727 give exact cancellation in the quadratic example. The general estimate is the triangle inequality. The occupancy command at $(m,n)=(6,4)$ produced a nonempty JSON report.

## Reproduced cases still open

Compare the Batch 3 baseline `a902c57` with `2631403`. The following cases concern public inputs or existing result objects.

1. **Loss of precision in `tensor_ops.decompose_degen`.** Set `x = np.longdouble(1)` and `y = np.nextafter(x, np.longdouble(2))`. Here $y=1+2^{-63}$, while `float(y) == float(x)`. In degree one with one axis the degeneracy image consists exactly of constant pairs. The new code reports `True` for `is_degen(np.array([x,y]))` and reconstructs $(1,1)$. It also collapses the imaginary parts of a `clongdouble` pair and the corresponding object arrays. The baseline returned `False` on the unequal pairs, but also missed a genuinely degenerate constant complex pair. Keep the latter fix. The conversion via `float` loses information before `as_integer_ratio`.
2. **Recursion in `integer_matrix`.** `integer_matrix(np.matrix([[2]]))` returned the exact one-by-one matrix at baseline and now raises `RecursionError`. Iterating the matrix subclass yields two-dimensional rows. The new recursive validator never reaches a scalar. Ordinary arrays and the nested string rejection work.
3. **False or exceptional verification.** On both revisions the first two calls to `verify` return `True` and the third raises `ValueError` from array comparison. All three should return the Boolean `False`.

   ```python
   from dataclasses import replace
   import numpy as np
   from simplicial_tensors.integral_tensor_complex import integral_generated_complex

   C = integral_generated_complex([1, 3], missing_face=1)
   for v in (((False,), (True,)), ((0.0,), (1.0,)), np.array([[0], [1]])):
       bad = replace(C, generator_vertices=(v, C.generator_vertices[1]))
       print(bad.verify())
   ```

   Ambient bounds also matter on rows with zero support. Starting with `integral_generated_complex([0,0])`, replace degree-zero labels by `((99,),)`, lift by the $1\times0$ zero matrix, generator matrix by the $1\times2$ zero matrix and generation witness by its column HNF. Keep every other field. The certificate passes on both revisions although degree zero has only coordinate $(0,)$.

4. **Masked coefficients.** With `import sympy as sp`, both revisions give differential $2$ for `integral_generated_complex(np.ma.array([1,3], mask=[0,1]))` and torsion `(2,)` for `relative_homology(sp.zeros(0,1), np.ma.array([[2]], mask=True))`. The new `decompose_degen` uses the hidden entry of `np.ma.array([1,1], mask=[0,1])`. Masked values are unspecified. Reject them before converting the container. The improved `integer_matrix` already rejects the masked relation.

## Evidence for Batch 4 and decisions

I compared column HNF and Smith forms with SymPy and checked mutual integral changes of kernel basis on 89 matrices. They included all 81 two-by-two matrices over $\{-1,0,1\}$, empty rectangles, dependent columns and large entries. For $A=(2,1,1)$ and $z=(-1,1,1)^t$, the complex with incoming column $2z$ and outgoing row $A$ gave $\mathbb Z\oplus\mathbb Z/2$, with $z$ representing the torsion generator.

For a reproducible coefficient check on `2631403` I used the following input. Its compact JSON encoding with `separators=(',',':')` has SHA-256 `16c0780eba56129dca3f7e6479447d4f01fa383d984a86b2b1f72febb2661d76`.

```python
import numpy as np

A = np.random.default_rng(20261219).integers(-5, 6, size=(20, 20), dtype=np.int64).tolist()
```

I took the maximum of `abs(int(x)).bit_length()` over the initial arrays and the modified row or column after each elementary addition. Swaps and sign reversals leave that maximum unchanged. Both forms verified at rank 20 and agreed with SymPy.

| Routine | Working peak | Left peak | Right peak | Final form | Final left inverse | Final right inverse |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Column HNF | 4824 | — | 4824 | 62 | — | 5 |
| Smith | 3838 | 3835 | 3895 | 62 | 3896 | 1864 |

All table entries are bit lengths. The last two columns give final inverse sizes only. With a fresh generator of the same seed for each size, I stopped the $25\times25$ and $30\times30$ HNF probes when working entries first exceeded 32,768 bits. These are censored observations. The [audit](CODE_AUDIT_2026-12-19.md) gives no seed for these figures. Their exact values, runtime improvements and memory improvements remain unverified.

- Put the benchmark in `experiments/integer_linalg_benchmarks.py`, its guide in `docs/experiments/` and its conclusions in the evidence report. Keep each proposed algorithm change separately measurable.
- Expand wheel coverage in Batch 4, in a commit separate from the typing work. Test all installed modules against the intended source list. Keep SciPy for the supported arithmetic tensor geometry workflow.
- I observed `_normalized_images` calls in degrees `0,1,2,0,1,2` for the path on three vertices over each of $\mathbb Q$ and $\mathbb F_2$. Share the records within one computation and preserve the ambient rows.

The [Batch 4 assignment](Gemini4-Neon-Batch4.md) gives the acceptance criteria and GitHub handoff. The earlier filenames retain the original model designation.
