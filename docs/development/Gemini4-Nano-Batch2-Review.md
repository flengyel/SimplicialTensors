# Batch 2 review and decision

19 December 2026 · [Assignment](Gemini4-Nano-Batch2.md) · [WSL2 report](Gemini4-Nano-Batch2-Report.md) · [Batch 3](Gemini4-Nano-Batch3.md)

**Accept the Batch 2 implementation. Begin Batch 3.** The exact counts, canonical path, ordered probe inputs and optional Dask boundary pass independent checks. The report needs the qualifications below. The face experiment tests distinctness of images. Its stronger statement about a basis requires a further check, assigned in Batch 3.

## Revision and replay

I checked the five consecutive [implementation commits](https://github.com/flengyel/SimplicialTensors/compare/8a9b048b2dd871fc2e5f6efe6f9f9a9b31a584ae...b858718c5c95b8cdba9c6ab1af3641d9bf1c45ad) from `8a9b048` through `b858718`. They change 24 files. [8517700](https://github.com/flengyel/SimplicialTensors/commit/8517700e8b477e70747b97c7abc8ab16a9d03ea6) adds only the report. [Actions run 149](https://github.com/flengyel/SimplicialTensors/actions/runs/50555470143) passed quality, wheel and Python 3.10, 3.11 and 3.12 tests.

Gemini reports 880 passes, 19 skips and 159 passing subtests in each of two WSL2 runs on Python 3.13.5. I ran selected files retrieved by revision on Linux, Python 3.12.16, NumPy 2.5.5, SciPy 1.18.1, SymPy 1.14.0 and pytest 9.2.0. My runs overlap and should be read separately.

| Independent check | Outcome |
| --- | --- |
| Five changed pytest files, core environment | 86 passed, one Dask skip |
| Horn and finite-difference files, separate Dask 2026.11.0 environment | 34 passed, no skips |
| Thirteen further files covering algebra, homology, graphs, numerical and symbolic operators | 465 passed, seven SageMath skips, 150 passing subtests |
| CI Ruff, eight-file mypy and Bandit | Passed |
| Full-package mypy 2.5.0 | 10 errors in five files, down from 19 in eight |
| Same rebuilt wheel installed separately with core dependencies and with `dask[bag]` | Both passed `pip check`, isolated smoke checks and actual imports of all six adapters |

I included the repository license in the rebuild. The 108,418-byte wheel had SHA-256 `469c6c2b105af1f8d4fd136a7d2c9a0c6701d6a57de5e1ee4e95c4e8c8e3e4f8`. All 30 packaged Python files matched the retrieved sources byte for byte. The independently built archive has a different digest from the WSL2 artifact. No byte-for-byte build reproducibility claim follows.

## Mathematical checks and corrections to the report

**Enumeration.** Report §5 conflates two ranges. The 1,274 cases use **one through four axes**, each of length 1 through 5, with every valid omitted face. I compared all 1,274 explicit Dask sets with direct enumeration. Extending the count test to five axes gives 5,699 cases. Both adapters and the package count agreed throughout.

**Path minima.** The test in `test_finite_difference_analysis.py` independently enumerates competitors but calls the production count to score them. I used a separate recurrence. For $n$ required labels, let $c_j$ count assignments to the axes processed so far containing exactly $j$ distinct required labels. Initially $c_0=1$ and all other counts vanish. On adding an axis of length $a$, update simultaneously by

$$
c'_j=(a-n+j)c_j+(n-j+1)c_{j-1},\qquad 0\le j\le n,\quad c_{-1}=0.
$$

The next component either introduces no new required label or introduces one of the remaining labels. The answer is $c_n$. This reproduced the step minima for all 36,530 feasible shapes in 3,562 target and step pairs. The two greedy choices still give third differences $4$ and $-2$. Only the specified tie rule selects $4$. There is no demonstrated hash-seed effect. Add a link from the public guide to the exchange proof in [Batch 2 §4](Gemini4-Nano-Batch2.md#4-canonical-path-and-exact-differences).

**Archived tables.** The report's script reuses production functions. I replayed it on the unchanged twelve logs and compared it with the [independent audit](Gemini4-Nano-Batch1-Review.md). Both give 24 tables, 250 counts, 1,677 differences and 195 minimizing unit transitions. Six paths agree, 13 change only shapes, four change counts, and one table uses a different enumeration. Keep these records unchanged.

**Probes.** The three abbreviated calls in report §4 cannot reproduce the stated baseline output. Passing a dictionary, set or one-dimensional masked array as the entire assignment supplies scalar rows. On the baseline those calls raised exceptions. The regression tests use the correct nesting. I reproduced the following cases on both revisions.

```python
import numpy as np
from simplicial_tensors.lie_boundary_probes import LieBoundaryProbes

P = LieBoundaryProbes.from_words((((1,), (1, 2)),), 2)
positions = range(len(P.alphabet))
second = [7 if c == (2, 3) else 0 for c in P.alphabet]
bad = [{i: "bad" for i in positions}, set(positions),
       np.ma.array(list(positions), mask=True)]
assert P.evaluate([list(positions), second], 5) == (1,)
```

Evaluate `P.evaluate([row, second], 5)` separately for each `row` in `bad`. All three returned `(1,)` on the baseline. The implementation raises `TypeError`, `TypeError` and `ValueError`, respectively. The valid control passes on both. For the import test from an empty directory, load the experiment by absolute path as the regression does. A bare `import experiments.verify_injective_face_map` from `/tmp` needs a separately available checkout path.

## Decisions for Batch 3

1. **Defer the ten older typing diagnostics and CI expansion to Batch 4.** If a functional correction removes one naturally, record that change. Introduce no new diagnostics. Keep the full-package check visible.
2. **Include both homotopy constraint scripts and guides.** Both default runs passed with Dask. On shape `(2,3)` with invalid omission 2, one returned `None` and the other `True`. The independence experiment also accepted a zero substitute on a nonempty surviving domain. Use `'dask[bag]'` for a consistent installation recipe. The tested distribution advertises that extra. There is no demonstrated failure of plain `pip install dask` here.
3. **Check the actual coordinate images.** For shape $(2,3)$ and deletion 0, the survivors are $E_{11},E_{12}$. The substitute $X\mapsto (X_{11}+2X_{12},0)$ gives distinct nonzero but dependent images over $\mathbb Q$. The current injectivity check returns `True`. The genuine face is an isomorphism on the surviving span because it sends that basis bijectively to the target basis. Require this stronger fact before reporting it. An invalid zero-length axis also currently passes vacuously.

## Independent checks for the next batch

- A direct coordinate construction of the boundary and a rank-checked dense pseudoinverse agreed with the package on eight shapes, including degree zero, and 86 real and complex spectral gate trials. At shape `(5,5,5,5)` exact rational rank was 190. On this build, with one OpenBLAS thread, the default pseudoinverse gave a first Moore–Penrose residual of about $0.0402$. A relative cutoff of $64\max(256,625)\epsilon_{\rm mach}$ reduced it to $5.14\times10^{-14}$. This discrepancy came from the reference computation.
- All three graph studies agreed with direct coface insertion and explicit binary row spans for all 2,880 labelings of G63, G64, G115 and G117. The two characteristic polynomials in the assignment were computed exactly. Integer inputs outside the binary adjacency domain require an explicit parity convention.
- The documented arithmetic tensor geometry module returned 33 JSON records, including `boundary_orbit`. The quadratic transfer had trace coefficient 6728, approximation coefficient 6727 and zero combined error.

The [next assignment](Gemini4-Nano-Batch3.md) specifies the independent matrix references, exact evidence checks and remaining audit work. Preserve this review alongside the original report.
