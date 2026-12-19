# Batch 1 review and decision

19 December 2026 · [Batch 1 assignment](SimplicialTensors-Gemini4-Nano-Batch1-2026-12-19.md) · [WSL2 report](Gemini4-Nano-Batch1-Report.md) · [Batch 2 assignment](Gemini4-Nano-Batch2.md)

**Accept the environment procedure and all four Batch 1 changes for the specified inputs. Proceed to Batch 2.** Its first commit must address three issues in the cut and probe validators found during review. They concern ordered inputs, allocation for sparse words and typing. Keep the Batch 1 report as a historical record.

## Evidence and limits

I compared [the baseline](https://github.com/flengyel/SimplicialTensors/commit/5331d8e7dd19548abca57392de0b5c6295ebb308) with [the five implementation commits](https://github.com/flengyel/SimplicialTensors/compare/5331d8e7dd19548abca57392de0b5c6295ebb308...49cb9b2c2dd5a65ac14c3f1588c0f3a176922b60). The direct successor [9c1bed8](https://github.com/flengyel/SimplicialTensors/commit/9c1bed8bcf0538dcd36c489b79d9215340cacd40) adds only the report. [Actions run 147](https://github.com/flengyel/SimplicialTensors/actions/runs/50547108043) passed all five jobs on that successor, including Python 3.10, 3.11 and 3.12, quality and wheel installation.

Gemini reports 787 then 848 passes on WSL2 with Python 3.13.5 and 19 skips in each run (18 SageMath and one Dask). The fresh final `.[dev]` installation ran 143 focused, documentation and metadata tests successfully with three skips. The 848 figure belongs to the project `.venv`.

I replayed the five affected test files on Linux with Python 3.12.16, NumPy 2.5.5, SciPy 1.18.1, SymPy 1.14.0 and pytest 9.2.0 using the package sources and tests retrieved by revision. This was a focused replay. The full WSL2 result above is Gemini's.

| Source | Tests | Passed | Failed | Skipped |
| --- | --- | ---: | ---: | ---: |
| `5331d8e` | `5331d8e` | 75 | 0 | 3 |
| `5331d8e` | `49cb9b2` | 104 | 32 | 3 |
| `49cb9b2` | `49cb9b2` | 136 | 0 | 3 |

Each run also passed 118 subtests. The 32 failures comprise four quotient lifts, four symbolic comparisons, 23 cut and probe cases and one diagnostic assertion. The final editable installation passed `pip check`, the scoped Ruff and mypy checks and Bandit at the CI threshold.

I built a separate wheel at `49cb9b2` and installed it outside the source tree. The smoke test passed. Actual isolated imports succeeded for the CoCalc and two homology adapters. Both finite-difference modules and `horn_map_reduce` failed for lack of Dask. Installing Dask 2026.11.0 in a second environment enabled those imports. Both environments passed `pip check`. The development extra gives a repeatable installation procedure. Its dependencies remain unpinned.

## Mathematical findings

1. **Quotient lifts.** Compute both Fitting decompositions over the same degrees, using the zero extension `matrix(q)`. I also tested the direct sum of two disks with identity differential, projecting to the first and second disk respectively with quotient map $-I$. I used zero tails of lengths $(0,2),(2,0),(3,1),(1,3)$ over $\mathbb Q,\mathbb F_2,\mathbb F_3,\mathbb F_5$, both automatic and singular lifts (send the chosen summand to minus the other and kill the complement). Sixteen baseline cases failed. All 32 final cases passed commutation and both inverse identities.
2. **Symbolic horns.** The retained faces of the current filler are checked before a discrepancy can return `False`. Quiet mode needs no term count. The exact integer and rational controls pass in both modes. Agreement with one filler alone cannot prove uniqueness. For example, the constant vector $(1,1)$ still gives `False` for outer horns with degeneracy allowed.
3. **Cuts and probes.** The tests include all $4+16+8+64+16+256=364$ one- and two-factor words in degrees two through four and verify $\partial^2=0$. The two-position probe in §5.3 has coefficient $-xy$. Reducing exact integers before narrowing preserves it, including at modulus 128. Two products of residues in $[0,127]$ differ by at most $127^2$ in absolute value, within signed 16-bit range.
4. **Base change.** The new exception identifies incompatible custom lifts. The examples in [audit H2](CODE_AUDIT_2026-12-19.md) violate the descent hypothesis. On the second example the baseline actually raised the basis-span error before constructing the fresh chain complex. The new error identifies degree 1 modulo 2. That example passes modulo 3. Neither incompatible example refutes the comparison for tensor-generated complexes.

For the last point, work over $\mathbb F_p$. Let $d_q$ be the reduced differential, $R_q$ the relation matrix and $h_q$ the lift. Write $A_q=\mathbb F_p^{r_q}/\operatorname{im}R_q$ for the abstract reduction and $B_q=\operatorname{im}h_q/\operatorname{im}(h_qR_q)$ for the fresh quotient. Let $a_q$ denote the differential induced by $d_q$ on $A$ and $f_q:A_q\to B_q$ the surjection induced by $h_q$. A differential $b_q$ on $B$ is well defined precisely when

$$
a_q(\ker f_q)\subseteq\ker f_{q-1},
\qquad\text{equivalently}\qquad
h_{q-1}d_q(\ker h_q)\subseteq\operatorname{im}(h_{q-1}R_{q-1}).
$$

Indeed, $\ker f_q$ consists of classes represented by elements of $\ker h_q$, since representatives can be adjusted by relations. Surjectivity makes $b_q f_q=f_{q-1}a_q$ a complete test of the candidate differential and implies $b_{q-1}b_q=0$ in consecutive degrees. Injectivity of the reduced lifts is unnecessary.

I tested this criterion by direct residue enumeration in 156 cases. For $p=2,3$ take both ranks two, $d_1$ with rows $(1,x),(y,1)$ for all residues $x,y$, $h_0=I$, no degree-one relations and degree-zero relations generated by nothing, $(1,0)^T$ or $(1,1)^T$. Take $h_1$ equal to $I$, $\operatorname{diag}(1,p)$, $pI$ or the matrix with rows $(1,1),(1,1+p)$. All 58 compatible cases verified. All 98 others raised the expected descent error. A separate complex with ranks $(1,1,1)$, $d_1=0$, $d_2=1$ and lifts $(1,1,3)$ failed in degree 2 modulo 3 and passed modulo 2.

## Follow-up required in Batch 2

- **Ordered data.** For the probe below, each of a dictionary with nonnumeric values, a set and a completely masked row produced `(1,)`. The dictionary supplied its keys as coefficients. Likewise `cut_face({1: "bad"}, 2, 1)` returned `(1,)`. Reject these inputs before interpreting their entries.
- **Sparse words.** After validating all cuts, their union is a subset of $\{1,\ldots,q\}$. Its cardinality therefore suffices to test coverage. The explicit comparison set in `_covers_degree` allocates in proportion to $q$ even on `normalized_word_boundary(((),), q)`. In one local `tracemalloc` measurement around this call at $q=100000$, peak traced allocation rose from 552 to 8,800,592 bytes. This observation concerns only that call.
- **Typing.** With mypy 2.5.0, `mypy --ignore-missing-imports src/simplicial_tensors` checked 30 files. The total went from 16 to 19 errors in eight files. The old optional-array error disappeared. Four new diagnostics occur at `sphere_cuts.py` lines 32, 55 and 70 and `lie_boundary_probes.py` line 29. The CI check covers eight selected files.

```python
import numpy as np
from simplicial_tensors.lie_boundary_probes import LieBoundaryProbes

P = LieBoundaryProbes.from_words((((1,), (1, 2)),), 2)
second = [7 if c == (2, 3) else 0 for c in P.alphabet]
positions = range(len(P.alphabet))
bad_rows = [{i: "bad" for i in positions}, set(positions),
            np.ma.array(list(positions), mask=True)]
for row in bad_rows:
    print(P.evaluate([row, second], 5))  # behavior at 49cb9b2
```

## Evidence for the next assignment

With Dask installed, both analysis modules gave third difference $4$ for $(5,4,3,3)$ in separate Python 3.12 processes with `PYTHONHASHSEED` set to `0`, `1`, `2`, `42` and `random` using the synchronous scheduler. Both first moves give 62. These runs provide no evidence of variation with the seed. All three analysis modules exited successfully under `python -m` without running their examples. Repeated logger setup wrote the second message to the first directory. The face verification script failed to import without `logs/`, added a root handler when one already existed and returned `True` when a substitute face sent every expected survivor to zero.

I checked the [twelve archived logs](../../experiments/results/finite_difference_analysis/logs/) against the formula and path rule in the next assignment. All 250 counts and 1,677 difference entries agree with their recorded row order. Of 24 tables, six already use the prescribed path, 13 would change only the shape sequence, four would also change counts, and one is a different enumeration. All 195 transitions in the 23 unit-step paths minimize the next count. Choosing among tied moves matters.

| Log timestamp after `analysis_log_` | Table (one-based) | Sorted target | First changed count, step from zero | Recorded → canonical |
| --- | ---: | --- | ---: | ---: |
| `2025-06-24_21-41-12` | 2 | `(4,4,4,5,5,7,8)` | 2 | 14796 → 14406 |
| `2025-06-24_21-55-05` | 4 | `(3,5,7,11)` | 11 | 234 → 230 |
| `2025-06-28_13-48-00` | 2 | `(4,4,5,7,9)` | 7 | 876 → 870 |
| `2025-06-28_19-36-46` | 2 | `(4,4,5,7,9)` | 7 | 876 → 870 |

Table 2 at `2025-06-24_21-18-47` has 32 rows where the unit-step path has ten. One transition changes the final two coordinates from $(4,8)$ to $(5,5)$. Preserve all the original logs.
