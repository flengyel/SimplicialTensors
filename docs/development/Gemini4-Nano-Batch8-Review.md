# Batch 8 review · Gemini 4 Nano

**Accept the finite Adams calculation and the bounds for completed benchmark records.** The suspended line on $S^{16}$ is exactly the kernel of the algebraic Hopf map in stem 34 and filtration 4. The two classes outside that line have the same Hopf image. In the benchmark, a genuine input stop is preserved, but the parent still accepts two impossible accounts of what was measured before the stop. Neither yields a verified result.

[Batch 9](Gemini4-Nano-Batch9.md) asks why the two graded contributions to the third doubling in stem 33 cancel. The algebraic Hopf map has a chain section on the 16-sphere. This reduces the cancellation to a four-term boundary on the 31-sphere. A separate small correction concerns the input stop.

## 1. What reached main

I read the [Batch 7 review](Gemini4-Neon-Batch7-Review.md) and the [assignment](Gemini4-Nano-Batch8.md) at `BASE` and compared their blobs with the submission. Both are unchanged. When reviewed, remote `main` ended at the [Batch 8 report](Gemini4-Nano-Batch8-Report.md). No later review or assignment intervened. From `BASE` onward, each commit has the preceding row as its sole parent.

| Revision | Full commit | Changes |
| --- | --- | --- |
| Previous report | `97471ec9a7e3a0b41a4d14528e37cedf921f6008` | Batch 7 evidence |
| `BASE` | `ca5dbe90549d81456b4c90d2a35a0b1e719c4635` | Batch 7 review and Batch 8 assignment |
| 1 | `b2122e39807a5aab7b8603dbf1fcc7d74755c525` | `experiments/integer_linalg_benchmarks.py` and `tests/test_integer_linalg_benchmarks.py`, +401/−2 |
| 2 | `2c9d316170cff3ced80f645e2787e4b9273f475a` | `docs/experiments/integer_linalg_benchmarks.md`, +41/−15 |
| 3 | `3d689428afe9f36c57f5ac45acd397f6689bb115` | `experiments/sphere_adams_comparison.py` and `tests/test_sphere_adams_comparison.py`, +633/−2 |
| 4 · `TESTED` | `a91667c6a87106e1c62c2ffa5e9c38de9481e70c` | `docs/experiments/sphere_adams_comparison.md`, +54/−4 |
| `REPORT` | `b5db1c6de62284c1b4731f51df41c86e9cd3d361` | `docs/development/Gemini4-Nano-Batch8-Report.md` alone, +127 |

The [implementation diff](https://github.com/flengyel/SimplicialTensors/compare/ca5dbe90549d81456b4c90d2a35a0b1e719c4635...a91667c6a87106e1c62c2ffa5e9c38de9481e70c) has six files, +1,129/−23. The [full submission](https://github.com/flengyel/SimplicialTensors/compare/ca5dbe90549d81456b4c90d2a35a0b1e719c4635...b5db1c6de62284c1b4731f51df41c86e9cd3d361) has seven, +1,256/−23. No protected path changed. The relay agrees with the Git history, test totals and report SHA-256 `0e2885942f7f0fa903182577ba9bcafcf6612a86cb15e834f80c95efddbdf6ca`. Its heading says Neon. The assignment and report identify Nano.

## 2. Independent calculation in the lambda algebra

Write $C_n(s,f)$ for the full unstable mod-two lambda complex on $S^n$ in stem $s$ and filtration $f$. I enumerated words from the last index back, allowing zero and even endings. I used Pascal's recurrence modulo two, straightened a middle inadmissible pair, cancelled equal terms by symmetric difference and eliminated sparse columns with pivots ordered by reversed words. This calculation used neither the submitted reducer nor the chart labels.

For $C_n(s+1,f-1)\xrightarrow{D_-} C_n(s,f)\xrightarrow{D_+} C_n(s-1,f+1)$ I verified basis membership, $D_+D_-=0$ on every source word and both ranks. The last column is the middle dimension less the two ranks.

| $n$ | $(s,f)$ | Three dimensions | Two ranks | $\dim E_2^{s,f}(S^n)$ |
| --- | --- | --- | --- | ---: |
| 29, 30, 31 each | (19,3) | 14, 80, 272 | 13, 66 | 1 |
| 27 | (21,3) | 15, 97, 362 | 14, 82 | 1 |
| 10 | (34,4) | 27, 470, 3367 | 27, 443 | 0 |
| 11 | (34,4) | 39, 587, 3894 | 39, 548 | 0 |
| 14 | (34,4) | 85, 902, 5138 | 83, 818 | 1 |
| 15 | (34,4) | 100, 990, 5451 | 97, 892 | 1 |
| 16 | (34,4) | 114, 1070, 5723 | 110, 958 | 2 |
| 29, auxiliary target of $H_{15}$ | (20,3) | 15, 88, 313 | 14, 74 | 0 |

All fifteen stem-34 groups with $n=10,11,14,15,16$ and $1\le f\le3$ vanish. All 24 assigned dimensions agree with the program and the page-two multiplicities. I also checked the auxiliary zero against the CSV. The program compares the 24 assigned dimensions.

Let $u=(5,7,7)$, $v=(7,7,7)$, $a=(13,7,7,7)$, $b=(7,9,11,7)$, $z=a+b$ and $t=(15,5,7,7)$. Then

$$
du=dv=dt=0,\qquad da=db=(7,5,7,7,7)\ne0.
$$

Thus $z$ is a cycle. Adjoining $u$ raises the incoming rank from 13 to 14 on each of the three spheres, and $v$ raises it from 14 to 15. Adjoining $z$ gives 84 on $S^{14}$ and 98 on $S^{15}$, where suspension $E$ includes the same words. On $S^{16}$, adjoining $E^2z,t$ gives 112. Repeating $E^2z$ gives only 111, and adjoining a boundary alone leaves 110.

The algebraic Hopf map $H_n$ deletes an initial $n-1$ and kills the other words. I checked the chain identities on the source and middle bases. We have

$$
H_{14}z=v,\qquad H_{15}Ez=H_{16}E^2z=0,\qquad
H_{16}t=H_{16}(t+E^2z)=u.
$$

The dimensions and nonzero images give $\operatorname{im}E=\langle[E^2z]\rangle=\ker H_{16}$ here. Even the largest word and Hopf image together can leave a choice. In the ambient algebra put $q=d(21,7,7)=t+a+(11,9,7,7)$. The triple lies outside $C_{16}$, but its differential lies inside. On $S^{16}$ itself,

$$
q+t+E^2z=d\big((7,13,15)+(9,15,11)+(11,13,11)+(11,17,7)+(11,21,3)\big).
$$

Hence $q$ and $t$ have the same largest lexicographic word and distinct classes. This example does not identify the exporter's representative.

### Pinned charts and the extension

I matched all seven files to the Git blob IDs in the report at [Baer's pinned revision](https://github.com/jfbaer/adams-ehp/tree/765bf2f13b8022a7e3c016ba419d778b9a8901df/charts/data). I counted by the numerical sphere, stem and filtration columns. Every page from 2 through 8 contains the actual `27_21_3` row. The two successive suspensions from `14_34_4` give `15_34_4` and `16_34_4_0`. The nonempty Hopf entries from `14_34_4` and `16_34_4_1` give `27_21_3` and `31_19_3`. The Hopf entries on `15_34_4` and `16_34_4_0` are empty. The chain calculation proves the corresponding zeros on page two.

On page eight the stem-34 minima on spheres 10, 11, 15, 16 are 6, 6, 4, 4. The stem-19 filtrations on sphere 29 are 3, 9, 10, 11. For $r\ge9$ a differential from filtration $f\ge4$ lands in stem 33 at $f+r\ge13$. Only 16 and 17 remain in the table. The suspension checks through $S^{36}$ pass.

Let $x$ lift the surviving filtration-three class in stem 33 on $S^{16}$. The two graded contributions in filtration six cancel, so $8x\in F^7$ for the decreasing Adams filtration $F$. The [extension proof](../research/unstable_sphere_groups_at_two.md#splitting-the-extension-on-the-16-sphere) separately proves $8x=0$ by evaluating $H_{15}$ on the unique desuspension. It uses Mukai, Proposition 2.2(1), or the Moore-space argument. Mikhailov's role concerns the ordinary Lie calculation. This review checks finite algebra and chart data. It makes no inference of priority.

Correct the [sphere guide](../experiments/sphere_adams_comparison.md) where it first uses $x$, and replace its misplaced exporter link with the [product](https://github.com/jfbaer/adams-ehp/blob/765bf2f13b8022a7e3c016ba419d778b9a8901df/python/ehp_adams.py#L1430-L1443), [map](https://github.com/jfbaer/adams-ehp/blob/765bf2f13b8022a7e3c016ba419d778b9a8901df/python/ehp_adams.py#L1480-L1506) and [uncertainty](https://github.com/jfbaer/adams-ehp/blob/765bf2f13b8022a7e3c016ba419d778b9a8901df/python/ehp_adams.py#L1541-L1549) fields. An exception can leave a field blank.

## 3. Integer benchmarks

For an integer matrix $M$ let $b(M)$ be the maximum bit length of the absolute entries, zero for an empty matrix. On input $(3)$, $b(A)=2$, the right identity needs one bit and the kernel has zero columns. On $0_{3\times4}$ and the $0\times3$ input the working peak is zero and the kernel needs one bit. On $3\times0$ and $0\times0$ the right dimension is zero.

I checked the input and form against the working peak, each observed transform and inverse against its own peak, and the kernel against the right peak. Zero records a measured zero. The value `null` can denote an unused matrix or a sample never reached. The historical `"unknown"` marks an unavailable observation. The code retains per-call verification outside the timing window.

For $AV=[0\ H]$ with $V$ unimodular and $H$ of full column rank, write $V^{-1}x=(c,d)$ for an integral kernel vector $x$. Then $Hd=0$, so $d=0$ and $c$ is integral. The first $z=n-\operatorname{rank}A$ columns of $V$ generate the full kernel. The first $z$ rows of $V^{-1}$ split this inclusion. On the scalar, smoke and nullity examples I checked both inverse identities, saturation and agreement with the Smith kernel by column Hermite forms. Doubling the first column when $z>0$ produced a rejected sublattice of index two.

### What the regression counts mean

The report's “nine” is ambiguous. The committed [tests](../../tests/test_integer_linalg_benchmarks.py) contain 16 direct parameter cases, eight distinct single-field growth changes through the CLI, a repeated Smith change among valid siblings and a separate probe. The exact nine transient commands are unknown. I used a disposable worker to replay **all 16** direct mutations through the CLI, one field at a time.

| Routine | Separate changes to the genuine scalar reply |
| --- | --- |
| `integral_kernel` | Working peak 0 or 1, right peak 0, right inverse peak 0 |
| `column_hnf` | Each of the form, right transform and right inverse finals set to 0 or 99 |
| `smith_normal_form` | Form, both transforms and both inverses set individually to 99 in the finals, or left peak 0 |

Every altered reply passed on `BASE` and failed on `TESTED` with exit 1, `worker_error` at `worker_reply_validation` and no positive verification. The genuine replies passed.

### Remaining defect at initialization

Use `--suite probe --probe-seed 3 --probe-sizes 1 --max-bits 1`. The observer samples the two-bit input first and stops at step zero. No identity has been sampled. With both pinned implementations I replayed the genuine reply and two separate fabrications through the `TESTED` parent.

| Reply | Actual parent result | Required |
| --- | --- | --- |
| Working peak and lower bound 2, right peak `null` | Exit 0, censored | Preserve |
| Only right peak changed to 1 | Exit 0, censored | Reject |
| Working peak and lower bound both changed to 7 | Exit 0, censored | Reject |

All three retained `verified=null` and skipped verification. The inequalities in `_validate_peaks` do not enforce the sampling order or equality with the known input at this stop. No accepted completed measurement depends on this defect.

In the [benchmark guide](../experiments/integer_linalg_benchmarks.md), distinguish the independently recomputed input rank and kernel primitivity from the library's own Hermite and Smith `verify()` methods. An unused left transform is `null`. The 401-digit decimal expansion of $10^{400}$ parses as JSON and fails timing validation. Literal `10**400` fails parsing. State the absolute tolerance $10^{-9}$ in the MiB comparison.

### Matched replay

I ran the [assigned comparison](Gemini4-Nano-Batch8.md) with `--skip-timing` twice, using the `TESTED` driver and the `BASE` driver, which is byte-identical to Batch 7's at `1a65559`. Each used clean, separately installed worktrees at `CONTROL=b6b3bb2ad93ae8e8d7921828f23765fa1a6a261f` and `ADOPTED=ac293d5b2cfb453e8af587beee4f6e9b45a76728`. I checked source identities, input digests, limits, operation counts, peak relations, verification and observer comparisons.

The 72 smoke, 30 nullity and 18 dense growth records and the two adopted bounded Hermite probes agreed across drivers after excluding provenance, elapsed time and RSS. Both probes applied the 2,048 MiB limit. Each triple lists the working matrix (or final form), the right transform and its inverse in that order.

| Size | Operations | Peak bits | Final bits |
| --- | ---: | --- | --- |
| 25 | 1,637 | 547, 543, 473 | 82, 79, 5 |
| 30 | 2,739 | 824, 820, 729 | 99, 95, 5 |

The published figures agree. The original WSL2 JSON was untracked. The full comparison above is between fresh runs. There is no timing series in this replay and no general speed conclusion.

## 4. Verification by revision

I inspected the [workflow](../../.github/workflows/ci.yml), run heads and individual jobs. All seven jobs passed on each linked push, covering quality, core Python 3.10–3.13, optional tests and wheel checks.

| Push head | Actions |
| --- | --- |
| `97471ec` | [50726381673](https://github.com/flengyel/SimplicialTensors/actions/runs/50726381673) |
| `ca5dbe9` | [50729715516](https://github.com/flengyel/SimplicialTensors/actions/runs/50729715516) |
| `b5db1c6` | [50844785120](https://github.com/flengyel/SimplicialTensors/actions/runs/50844785120) |

GitHub returned no separate push run for `b2122e3`, `2c9d316`, `3d68942` or `a91667c`. The report run supersedes the relay's unchecked status for `b5db1c6`. Hosted logs for the last two runs confirm 60 optional passes, two deselections and 144 missing horn indices. I use the local runs for the detailed core totals.

| Environment and source | Revision | Core passes / skips / passing subtests | Optional passes / deselections |
| --- | --- | --- | --- |
| Independent Linux, Python 3.12.16, detached | `ca5dbe9` | 1,025 / 25 / 186 (101.09 s) | 60 / 2 |
| Independent Linux, Python 3.12.16, detached | `a91667c` | 1,049 / 25 / 186 (110.48 s) | 60 / 2 |
| Reported Debian WSL2, Python 3.13.5 | `ca5dbe9` | 1,025 / 25 / 186 (765.53 s) | 60 / 2 |
| Reported Debian WSL2, Python 3.13.5 | `a91667c` | 1,049 / 25 / 186 (477.44 s) | 60 / 2 |
| Reported fresh WSL2 worktree | `a91667c` | 1,049 / 25 / 186 (326.65 s) | Separate run above |

For each independent replay I verified the Git tree, clean status before and after, a fresh `.venv`, `pip install -e '.[dev]'`, isolated prefix and import paths, tool launchers and `pip check`. NumPy 2.5.5, SciPy 1.18.1, SymPy 1.14.0, pytest 9.2.0, Ruff 0.17.8, mypy 2.5.0 and Bandit 1.9.4 matched the report. Both Ruff checks, mypy on 30 files and Bandit at `-ll` passed. The extra 24 tests comprise 18 benchmark and six sphere cases. The same 18 Sage, two Dask and five NetworkX skips remain. Both real chart entry points passed at both revisions. Both `-O` invocations exited 1 at `TESTED` without printing success. At `REPORT` I separately ran the documentation and metadata tests, 10 passed.

I built one wheel per revision and installed that same wheel in fresh core and optional environments outside the checkout. Both `pip check` and the corresponding isolated smoke test passed in each. The opposite modes failed as required. The optional horn calculation gave 144 missing indices. Both wheels were 116,461 bytes and all 35 uncompressed members agreed. The independent build hashes differ from the WSL2 hashes.

| Revision | Independent wheel SHA-256 |
| --- | --- |
| `ca5dbe9` | `2e53f837e3c84988c8caacbbc839b04f7482533d8aebe144ab25f9ededd7751a` |
| `a91667c` | `314f478ecc6db0f671457f597429cb5d6d623a58a5b797da7078a9964226d787` |

The report discloses an initial timeout during concurrent work and an interrupted WSL2 session. The successful reruns establish the results above. The cause of the timeout remains unproved. SagePod was unavailable to this review. The nine-file SageMath 10.10 archive replay at `a91667c` yielded 250 passes according to the report. Core, optional and Sage selections overlap. Keep their totals separate.

The [Batch 7 evidence corrections](Gemini4-Neon-Batch7-Review.md) stand, including the second topic `d6985f8f106f280b8d558c54564921ed1e7fc464` and the 284.33 s detached replay at `1a655592fb59c3bdc8c91f12938c0df4cd79734b`. The 292.06 s run citing `0959a62` remains unattributed. No earlier report requires editing.

## 5. Decision

No blocker remains for the 24 finite calculations or the completed measurements. The open issue is how the parent validates a partial record before the first operation. The original WSL2 runs, including SagePod, remain reported evidence. Acceptance of the finite results rests on the independent replays. Proceed with [Batch 9](Gemini4-Nano-Batch9.md).
