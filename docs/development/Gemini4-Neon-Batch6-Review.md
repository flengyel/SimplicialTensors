# Batch 6 review and decision

20 December 2026 · [Assignment](Gemini4-Neon-Batch6.md) · [WSL2 report](Gemini4-Neon-Batch6-Report.md) · [Batch 7](Gemini4-Neon-Batch7.md)

**Accept the mathematical checks, matched replay, source checks and probe controls. Keep worker reply validation open.** A malformed reply can still terminate the parent before it writes a report. Several contradictory measurements can pass. Batch 7 addresses those cases and records the separate SagePod procedure. The normal-form routines stay unchanged.

## Revisions and hosted checks

The [implementation diff](https://github.com/flengyel/SimplicialTensors/compare/5d59f9a46a8dff01ac6a80459e270f8e81de9501...cbbc8453eb22806fdfe3ee2b24fd0e87d0d3d2d5) contains four commits and three files, with 2,049 additions and 239 deletions. Only the benchmark driver, its tests and its guide changed. The [report commit](https://github.com/flengyel/SimplicialTensors/commit/4acba59617173a6a623e67377ef854f0469fb4c5) adds one file. Its SHA-256 is `2f2721388f52bd4ccbbb67bbc6aff059df90ca2369fb606870471096a3a5b99f`.

[Actions run 50699819795](https://github.com/flengyel/SimplicialTensors/actions/runs/50699819795) passed all seven jobs on `4acba59`. These cover Python 3.10–3.13, quality, optional tests and wheel installation. The push lookup returned no separate run on `cbbc845`. The WSL2 report records 975 passes, 25 skips and 186 passing subtests in the core environment and the clean replay, 60 passes with two deselections in the optional selection, and both isolated wheel modes. The SagePod result below supplements that record.

## Mathematical checks and independent replay

For an $m\times n$ input of rational rank $r$, put $z=n-r$. An integer $n\times z$ matrix $K$ with $AK=0$ and $\operatorname{HNF}(K^t)=I_z$ for $z>0$ has an integral left inverse. Its columns span a direct summand of the required rank. They span the rational kernel, and applying the left inverse to any integral kernel vector gives integral coordinates. The zero-nullity case requires $n\times0$. This excludes a proper sublattice even when the rational span is correct. The Hermite and Smith checks verify the returned certificates against the actual input and compare their ranks with an independent rank computation.

The timing loop retains each measured output, samples process peak RSS before verification and checks every measured return outside the intervals. This addresses the early bad return that a valid last return previously concealed. The frozen certificates contain immutable matrices. The code copies mutable matrix returns. Tracking the path and checking its blob against the requested revision address the ignored-module example. The comparison assumes cooperative local workers.

I replayed the 20 benchmark tests on a partial checkout of the report revision using CPython 3.12.16, NumPy 2.5.5, SciPy 1.18.1, SymPy 1.14.0 and pytest 9.2.0. All passed. I separately ran the three suites on each of the two historical source snapshots with one warm-up, three repetitions, single-thread settings and the reported seeds and sizes. The driver and both implementation files matched the three SHA-256 values in §3 of the report. I used local source paths and checked every returned source digest. The detached-worktree revision checks are evidence from WSL2.

- All 120 growth records had matching observer results. All 120 timing records passed all 360 measured checks. Both adopted Hermite probes completed with observer agreement and the requested 2,048 MiB limit applied. Their working peaks were 547 and 824 bits.
- I matched both endpoints by suite, case, routine, shape, digest, rank and nullity. All 32 printed comparisons agreed on digest prefix, reported coefficient peaks, final sizes and operation counts. All 64 printed medians agree with the corresponding three displayed samples. The local run produced fresh samples. The seven original JSON files were outside Git.
- The dense Hermite working peaks changed from 4,824, 11,879 and 17,217 bits to 354, 356 and 380. The kernel peaks on `large_entries_2x3` and `wide_s20261219_10x15` increased from 122 to 242 and from 72 to 74. Unknown inverse peaks stay unknown. These data support comparisons for the measured endpoints only.

Both case generators give the same matrix for `integral_homology_inc_210_deg1`,

$$
A=\begin{pmatrix}0&1&-1\\0&1&-1\\1&0&-1\end{pmatrix}.
$$

The first and third rows are independent. The equations give $x_1=x_2=x_3$, so the integral kernel is $\mathbb Z(1,1,1)^t$. The $3\times3$ correction and digest `9d0c4c86bee4882698113f1d308f7c38303cc8650c850e339abe603c56b781b0` agree with the replay. The Batch 5 report remains historical.

## Remaining worker failures

I generated valid growth and timing records for `integral_kernel` on `dense_s3_n1`, the matrix $(3)$, with zero warm-ups and one repetition. A temporary local executable read stdin and emitted a record with exactly one mutation. I ran the actual CLI with `--suite dense --sizes 1 --seeds 3 --routines integral_kernel --warmup 0 --repeats 1 --no-write`, the temporary `--impl-python` and the opposite mode skipped.

| Mode | Changed field | Observed outcome |
| --- | --- | --- |
| Growth | `status = []` | Uncaught `TypeError`, no JSON |
| Timing | `wall_times_s = [10**400]` using the expanded decimal integer | Uncaught `OverflowError`, no JSON |
| Growth | `peaks.right = -1` or `finals.kernel = -1` | Each exited 0 with `passed` |
| Timing | `retained_results_during_rss_sample = false` or `timing_scope.includes_verification = true` | Each exited 0 with `passed` |
| Timing | `peak_rss_mib = 0` with positive KiB, or `repetition_verifications[0].repetition = true` | Each exited 0 with `passed` |

These failures concern the parent's treatment of inconsistent evidence. The reproduced records above passed the independent checks. A malformed reply warrants a worker diagnostic and preservation of valid siblings. It gives no verdict on the algebraic result.

## SagePod addendum at the report revision

Florian supplied the WSL2 [SagePod](https://github.com/flengyel/sagepod) replay of a Git archive of `4acba59617173a6a623e67377ef854f0469fb4c5`. The nine files in [Batch 7](Gemini4-Neon-Batch7.md#2-document-the-sagepod-replay) gave **250 passed, zero skipped, zero failed in 55.93 s** with SageMath 10.10, Python 3.13.5, NumPy 2.4.4, SciPy 1.17.1, SymPy 1.14.0 and pytest 9.0.2. The eight-file run gave 247 passes. The ninth added all three libgap/Petersen tests. The archive was removed after the run.

My independent core run of those nine files gave **131 passed and 18 skipped**. Five skips occur during module collection, including one for the entire three-test Petersen module. The other thirteen arise in chain maps (3), dendroidal references (3), homology (1) and kernel sequences (6). A skip count cannot be read as the number of test functions restored by Sage. The selections overlap. Keep the core, optional and SagePod totals separate.

On this host the direct virtual-environment interpreter omitted Sage's GAP setup. The reported failure was an `oper1.g` CRC mismatch and a segmentation fault in `GAP_Initialize`. The successful run used `/sage/sage -python` for `GAP_ROOT_PATHS` and `-p no:faulthandler` to avoid the signal-handler conflict with `cysignals`. Retain these settings in the Sage recipe only.
