# Batch 5 review and decision

20 December 2026 · [Assignment](Gemini4-Neon-Batch5.md) · [WSL2 report](Gemini4-Neon-Batch5-Report.md) · [Batch 6](Gemini4-Neon-Batch6.md)

**Accept the integral kernel criterion, the wheel checks and the CI changes. Keep the benchmark review open.** A timing run can pass with an incorrect first or middle result. A worker can also pass without supplying verification evidence, or claim the revision of a checkout whose source it did not load. Batch 6 is confined to these measurement and reporting issues. Retain the library algorithms.

## What was verified

I checked the [four implementation commits](https://github.com/flengyel/SimplicialTensors/compare/b3717903e564fe8fef166386b200a852b92f9199...c4aba01bb2a5ae117cad9b5842cff6f2797d0412). They change ten files and leave `src/` untouched. [3a54fff](https://github.com/flengyel/SimplicialTensors/commit/3a54fff775db192b5f54fc9306dbc3b3cd7bf450) added only the report and was the head of `main` at review. All seven jobs in [Actions run 155](https://github.com/flengyel/SimplicialTensors/actions/runs/50673183243) passed, including Python 3.10–3.13.

Gemini reports two WSL2 runs on Python 3.13.5 with 965 passes, 25 skips and 186 passing subtests. I used revision-pinned files on Linux with Python 3.12.16, NumPy 2.5.5, SymPy 1.14.0, SciPy 1.18.1 and pytest 9.2.0. My selections overlap.

| Independent check | Result |
| --- | --- |
| Core suite excluding the full documentation scan and three Git index checks unavailable in the retrieved subset | 961 passed, 25 skipped, 186 passing subtests |
| Optional selection with Dask 2026.11.0 and NetworkX 3.7 | 60 passed, 2 deselected, 0 skipped |
| Ruff `F,E9`, Bandit `-ll`, full-package mypy | Passed, 30 source files type-checked |
| Fresh wheel in separate core and optional environments | Both passed `pip check` and isolated smoke tests. Both reversed modes failed as required. The optional horn command returned 144. |

My 116,461-byte wheel had SHA-256 `05e288104683efa7b5cf54e94f8e09102ed0cabb1bd43cddbfd11d6dff50e02c`. Its archive digest differs from the WSL2 build. All 30 Python files matched the pinned sources byte for byte. The 18 SageMath skips remain unverified locally.

## Mathematical decisions

**Integral kernel.** Let $A$ have $n$ columns and $z=n-\operatorname{rank}_{\mathbb Q}A$. The library obtains $AV=[0\ H]$ with $V$ unimodular and $H$ of full column rank. Applying $V^{-1}$ to any integral kernel vector shows that its last $n-z$ coordinates vanish. The first $z$ columns of $V$ give an integral basis.

The benchmark can accept any integral $n\times z$ matrix $K$ satisfying $AK=0$ and $\operatorname{im}_{\mathbb Z}K^t=\mathbb Z^z$. The latter condition gives $BK=I_z$ over the integers. The columns then span the rational kernel and every integral solution $x=Kc$ has $c=Bx$ integral. The converse follows since the quotient by the kernel is free. At $z=0$ the required shape is $n\times0$.

I compared the new transpose-Hermite test with integral Smith factors on all 625 two-by-two matrices over $\{-2,-1,0,1,2\}$, the 25 zero matrices of shapes $0\le m,n\le4$, and the rows $(2,1,1)$, $(2,3,5)$ and $(2^{100}+3,2^{100}+5,-2^{100}-1)$. All 653 calls passed. Doubling the first basis column and, separately, halving the whole basis produced 152 index-two and 152 nonintegral candidates. All 304 failed. I also reproduced the old acceptance and new rejection of certificates for $(0,1)$ presented against $(1,0)$.

**Horn counts.** For these paths, omission zero leaves labels 1 and 2. Inclusion–exclusion gives $\prod_i s_i-2\prod_i(s_i-1)+\prod_i(s_i-2)$. Both first increments cost 62. The lexicographic minimum gives $50,62,74,90$ and third difference $4$. Incrementing the third axis first gives $50,62,76,90$ and $-2$. After incrementing the fourth axis first, 76 would be nonminimal. The wheel now tests that distinction.

**Base change.** The custom lifts must satisfy $b_q f_q=f_{q-1}a_q$. An incompatible choice cannot refute the compatible construction. Exactness by itself does not identify the intended ambient map.

## Matched replay and corrections to report §3

The driver at [c717227](https://github.com/flengyel/SimplicialTensors/commit/c717227d25c0b579693168e9425a4ed6ac1ced4c) agrees byte for byte with the tested driver. I used separate editable installations of [the control](https://github.com/flengyel/SimplicialTensors/commit/b6b3bb2ad93ae8e8d7921828f23765fa1a6a261f) and [the adopted code](https://github.com/flengyel/SimplicialTensors/commit/ac293d5b2cfb453e8af587beee4f6e9b45a76728). With no local Git index for those snapshots I checked interpreter paths, source paths and SHA-256 digests in all 170 records. The 120 growth records cover smoke, nonzero nullity and dense size 20. The 48 timing records cover the latter two suites. The two bounded probes use the adopted code only.

All 25 displayed control/adopted working-peak pairs agree with my replay. The displayed medians agree arithmetically with their three printed times. For dense seeds 20261219 through 20261221 the Hermite working peaks fell from 4824, 11879 and 17217 bits to 354, 356 and 380. Smith working peaks stayed at 3838, 2141 and 1291. Both bounded Hermite probes passed verification and observer comparison with the address-space limit applied.

| Size | Operations | Peak bits in work, $V$, $V^{-1}$ | Final bits in $H$, $V$, $V^{-1}$ |
| ---: | ---: | --- | --- |
| 25 | 1637 | 547, 543, 473 | 82, 79, 5 |
| 30 | 2739 | 824, 820, 729 | 99, 95, 5 |

Three rows label `integral_homology_inc_210_deg1` as $4\times3$. Both implementations and both suites give

$$
A=\begin{pmatrix}0&1&-1\\0&1&-1\\1&0&-1\end{pmatrix},
\qquad \ker_{\mathbb Z}A=\mathbb Z(1,1,1)^t.
$$

The correct shape is $3\times3$, rank 2, nullity 1, with row digest `9d0c4c86bee4882698113f1d308f7c38303cc8650c850e339abe603c56b781b0`. The repeated row matters for the shape. Preserve the historical report and record this correction in the next one. The tags containing `<role>` are templates. Bash treats the angle brackets as redirections.

The working peak for `large_entries_2x3` in `integral_kernel` rose from 122 to 242 bits, nearly doubling. On the wide $10\times15$ case it rose from 72 to 74. The WSL2 medians increased for the first dense Hermite case and the third dense kernel case despite lower working peaks. The two endpoints combine several changes. These observations establish neither a uniform speedup nor a general growth bound.

## Why the benchmark remains open

1. **Only the last return is checked.** In `_run_timing_in_process` with $A=(1,0)$, zero warm-ups and two repetitions, I substituted $(0,2)^t$ then $(0,1)^t$. The verifier ran once and the record said `completed`, `verified=true`. Reversing the order failed. A bad middle return also passed. Hermite and Smith certificates for $(0,1)$ in the same positions reproduced the error. In a separate replay I retained every return from both implementations across 20 suite entries each and three routines. All 360 measured returns and 120 warm-ups passed individually. That replay tests correctness only. It cannot certify earlier discarded returns or reproduce their timing.
2. **A missing check can count as a pass.** A temporary worker printing only `{"status":"completed"}` for a size-one dense case yielded two completed records, `overall_status="passed"` and exit 0. A missing executable and an empty reply instead raised exceptions with no diagnostic JSON. A revision mismatch reported failed mathematical verification although the routine never ran.
3. **An enclosing Git revision can identify the wrong file.** In a disposable clean repository I tracked the control module (`48d8c695715f…`) and installed the adopted wheel (`df9e53b3061b…`) under its ignored `.venv`. The full enclosing SHA passed `--expected-impl-rev`, with `impl_git_dirty=false`. The recorded paths and hashes distinguish the files. I found no such substitution in the matched replay.
4. **Some requested controls and reported limits disagree.** A size-one probe requesting only Smith ran Hermite and passed. A negative dense seed reached NumPy and exited 1. A probe timeout before any worker reply still reported `max_bits_applied=true`. Only the parent deadline was known to have applied.

[Batch 6](Gemini4-Neon-Batch6.md) gives the acceptance tests. No further Smith or Hermite tuning is authorized in this batch.
