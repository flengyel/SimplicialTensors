# Gemini 4 Nano · Batch 9 Evidence Report

22 December 2026 · WSL2 · `flengyel/SimplicialTensors` · `main`

## Executive mathematical result and scope

For $n \ge 2$ and $m = n - 1$, the short exact sequence of full unstable mod-two lambda complexes
$$
0 \longrightarrow C_{n-1}(s, f) \xrightarrow{E} C_n(s, f)
 \xrightarrow{H_n} C_{2n-1}(s - m, f - 1) \longrightarrow 0
$$
admits a bigraded chain section $S$ of the algebraic Hopf map $H_n$ in all degrees **if and only if** $n$ is a power of two (proved in [sphere_adams_comparison.md](../experiments/sphere_adams_comparison.md#when-the-algebraic-ehp-chain-sequence-splits) and verified directly on the one-letter criterion for $2 \le n \le 65$ and on the stem-33 bases). Because $16 = 2^4$, $S$ splits $C_{16} = E C_{15} \oplus S C_{31}$ as chain complexes respecting right multiplication $R$ by $\lambda_0$. With $\eta = (11, 7) \in C_{31}(18, 2)$, $\xi = S\eta = (15, 11, 7) \in C_{16}(33, 3)$, $X = R\xi = (15, 11, 7, 0)$, $A = (12, 7, 7, 7) + (8, 7, 11, 7) \in C_{14}(33, 4)$, and $B = (6, 9, 11, 7) + (10, 9, 7, 7) + (14, 5, 7, 7) \in C_{15}(33, 4)$:

1. **Four-term boundary on $S^{31}$ and cancellation on $S^{16}$:** $Y = (15, 1, 1, 2) + (15, 2, 2, 0) + (15, 4, 0, 0) + (19, 0, 0, 0) \in C_{31}(19, 4)$ satisfies $dY = R^3\eta$, so $d(SY) = R^3\xi = R^2 X$ in $C_{16}(33, 6)$. In the ordered filtration-four basis $[X + A], [A], [B]$ of $E_2^{33,4}(S^{16})$, we have $X = (X + A) + A$ and $[R^2(X + A)] = [R^2 A] \ne 0$, so the two nonzero filtration-six contributions cancel modulo $2$ in $[R^3\xi] = [R^2 X] = 0$.
2. **Suspended summand on $S^{15}$:** Tracked $\mathbb F_2$ elimination in $C_{15}(34, 5)$ produces an explicit 69-term admissible primitive $W$ with $dW = R^2 B$, while an independently verified linear functional certifies $[R^2 A] \ne 0$. Hence $[B]$ is the unique class over $[u] = [(5, 7, 7)] \in E_2^{19,3}(S^{29})$ killed by $R^2$ (matching the empty `h0target` on `15_33_5_1`), whereas $[B + A]$ has nonzero $R^2$ image $[R^2 A]$.
3. **Separate benchmark correction:** In [integer_linalg_benchmarks.py](../../experiments/integer_linalg_benchmarks.py), `_validate_peaks` now enforces exact initialization bit-stop sampling order and input bit-length equality, rejecting fabricated transform peaks, inflated working/lower-bound peaks, and forged initialization stops when the input fits, while preserving genuine cap-1/cap-2 stops, operation stops, empty shapes, and direct `max_bits=0` calls.

**Separation of layers:**
- *Algebraic theorem & local finite computation:* The power-of-two chain-section theorem, the 10 full $E_2$ bidegrees, the two filtration-6 incoming rank checks, the explicit primitives $Y, SY, W$, and all dual linear functionals are proved/computed locally over $\mathbb F_2$ with Python's standard library only.
- *External pinned chart inputs:* The page-by-page checks verify Baer's exported `E2_76.csv`–`E8_76.csv` tables at pinned commit `765bf2f13b8022a7e3c016ba419d778b9a8901df` after full Git blob SHA-1 verification.
- *Survival and topological extension:* Survival to $E_\infty$ and the vanishing of $8x$ for a topological lift $x \in \pi_{49}(S^{16})_{(2)}$ of `16_33_3` rely on known 32-stem/stable orders and the separate EHP/desuspension proof in [unstable_sphere_groups_at_two.md](../research/unstable_sphere_groups_at_two.md#splitting-the-extension-on-the-16-sphere). Neither the algebraic section nor the word witnesses imply a topological section, a homotopy order, an exporter's chosen chain representative, or priority.
- *Hosted CI:* Reported separately by exact commit SHA in Section 6.

---

## 1. Revisions, environment, and topic commits

- **Assignment:** [Gemini4-Nano-Batch9.md](Gemini4-Nano-Batch9.md) (verified byte-for-byte against `$BASE:docs/development/Gemini4-Nano-Batch9.md`)
- **Prior review:** [Gemini4-Nano-Batch8-Review.md](Gemini4-Nano-Batch8-Review.md)
- **Prior Batch 8 report (preserved untouched):** `b5db1c6de62284c1b4731f51df41c86e9cd3d361` ([Gemini4-Nano-Batch8-Report.md](Gemini4-Nano-Batch8-Report.md))
- **Baseline (`BASE`):** `926d9df07c4c88dc7aa16f5b54632fa0e49c5048` (sole intervening commit after `b5db1c6`: coordinator Batch 8 review + Batch 9 assignment; verified `origin` is `git@github.com:flengyel/SimplicialTensors.git`)
- **Benchmark historical implementations:** `CONTROL` = `b6b3bb2ad93ae8e8d7921828f23765fa1a6a261f`, `ADOPTED` = `ac293d5b2cfb453e8af587beee4f6e9b45a76728`
- **Final tested implementation (`TESTED`):** `550117286a55f783f8a73e8df905ebd2ca5db6a2`
- **Report commit (`REPORT`):** committed alone directly on top of `TESTED` (full SHA relayed after commit and remote readback).

### Host and tool versions (Debian WSL2)

| Component | Version / details |
| --- | --- |
| OS / Kernel | Debian GNU/Linux 13 (trixie), `Linux 6.6.87.2-microsoft-standard-WSL2 x86_64` |
| Core `.venv` Python & runtime | `Python 3.13.5`, `numpy 2.5.5`, `scipy 1.18.1`, `sympy 1.14.0`, `SimplicialTensors 0.1.0` (editable from `src/`, verified free of `dask`, `networkx`, `sage`) |
| Core `.venv` dev tools | `pytest 9.2.0`, `ruff 0.17.8`, `mypy 2.5.0`, `bandit 1.9.4` |
| Optional isolated env packages | `dask 2026.11.0` (`dask[bag]`), `networkx 3.7` |
| Separate SagePod container | Unavailable (`pod_sagepod` / `sagepod` status `Exited`; recorded separately from failure) |

### Batch 9 topic commits (`BASE..TESTED`: 4 commits, 6 files, `+1682/-101`; 0 changes to `src/`, packaging, CI, notebooks, manuscripts, research notes, or prior reports)

| # | Full Git SHA | Sole parent SHA | Subject | Files & diffstat |
| --- | --- | --- | --- | --- |
| 1 | `0df9a00b2a603cbe1b09668923024341e3894f1a` | `926d9df07c4c88dc7aa16f5b54632fa0e49c5048` | Enforce initialization bit-stop sampling order and input equality | `experiments/integer_linalg_benchmarks.py`, `tests/test_integer_linalg_benchmarks.py` (`+475/-19`) |
| 2 | `e84320341cecbcbc238fe344dce35dd733f170d5` | `0df9a00b2a603cbe1b09668923024341e3894f1a` | Document initialization bit-stop invariants and review wording corrections | `docs/experiments/integer_linalg_benchmarks.md` (`+36/-20`) |
| 3 | `1b33cc1d4f89062bc0155e43efafda05454bb3b1` | `e84320341cecbcbc238fe344dce35dd733f170d5` | Add algebraic Hopf section, stem-33 doubling witnesses, and page-by-page chart checks | `experiments/sphere_adams_comparison.py`, `tests/test_sphere_adams_comparison.py` (`+1073/-44`) |
| 4 | `550117286a55f783f8a73e8df905ebd2ca5db6a2` | `1b33cc1d4f89062bc0155e43efafda05454bb3b1` | Document algebraic Hopf section, stem-33 doubling witnesses, and chart maps | `docs/experiments/sphere_adams_comparison.md` (`+98/-18`) |

`git diff --check 926d9df07c4c88dc7aa16f5b54632fa0e49c5048 550117286a55f783f8a73e8df905ebd2ca5db6a2` exited `0`. File SHA-256 at `TESTED`: `experiments/integer_linalg_benchmarks.py` = `6123618a7357ae99f8ab75b9de6736746213c3e68e222994b4a3b2a9f8b46281`, `experiments/sphere_adams_comparison.py` = `73d4631752a310324b3a25cca59d79a773831dbbd761831b4c755d17aa19d34a`.

---

## 2. Mod-two lambda-algebra computations, primitives, and functional witnesses (§§2–3)

### Algebraic Hopf section tests (§2)

- **One-letter criterion (`2 <= n <= 65`):** `verify_hopf_section_criterion(2, 65)` verified on the empty target word `()` in $C_{2n-1}(0,0)$ that its unique lift $(n-1) \in C_n(n-1, 1)$ satisfies $d(n-1) = 0$ iff $n \in \{2, 4, 8, 16, 32, 64\}$, and for every non-power-of-two $n$ that $j = 2^{v_2(n)} \le (n-1)/2$ yields odd $\binom{n-1-j}{j}$ and $(n-1-j, j-1) \in d(n-1) \subseteq C_{n-1}(n-2, 2)$ with no incoming boundary.
- **Stem-33 chain identities and $n = 15$ failure:** `verify_stem33_chain_identities()` verified on all stem-33 source and middle bases for $S^{16}$ the disjoint first-index decomposition $C_{16} = E C_{15} \oplus S C_{31}$, $H_{16} S = \mathrm{id}$, $H_{16} E = 0$, $d E = E d$, $d S = S d$, $H_{16} d = d H_{16}$, and compatibility with $R$; verified $H_{15} d = d H_{15}$ on all used $S^{15}$ bases; and verified actual $d S_{15} \ne S_{15} d$ failures on both `()` ($d(14) = (13, 0) + (11, 2) + (7, 6) \ne 0$) and $u = (5, 7, 7)$.

### Computed rank tables (§3, matching all independent coordinator values)

| $n$ | $s$ | $f$ | Source | Middle | Target | $\operatorname{rank} D_-$ | $\operatorname{rank} D_+$ | $\dim E_2$ | `E2_76.csv` count |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 31 | 18 | 2 | 1 | 13 | 65 | 1 | 11 | 1 | 1 |
| 31 | 18 | 3 | 13 | 73 | 233 | 12 | 60 | 1 | 1 |
| 31 | 18 | 4 | 80 | 272 | 636 | 66 | 204 | 2 | 2 |
| 31 | 18 | 5 | 313 | 776 | 1438 | 239 | 536 | 1 | 1 |
| 14 | 33 | 4 | 86 | 865 | 4700 | 84 | 780 | 1 | 1 |
| 15 | 33 | 4 | 100 | 945 | 4972 | 97 | 846 | 2 | 2 |
| 15 | 33 | 5 | 990 | 5451 | 20564 | 892 | 4557 | 2 | 2 |
| 16 | 33 | 3 | 4 | 113 | 962 | 4 | 108 | 1 | 1 |
| 16 | 33 | 4 | 113 | 1018 | 5205 | 109 | 906 | 3 | 3 |
| 16 | 33 | 5 | 1070 | 5723 | 21200 | 958 | 4761 | 4 | 4 |

Filtration-6 incoming-only computations (no outgoing matrix constructed; cycle differentials $d(R^2 A) = d(R^2 B) = d(R^3\xi) = 0$ checked directly):

| $(n, s, f)$ | Source | Middle | $\operatorname{rank} D_-$ | With $R^2 A$ | With $R^2 A, R^2 B$ |
| --- | ---: | ---: | ---: | ---: | ---: |
| `(15, 33, 6)` | 5952 | 23315 | 5007 | 5008 | 5008 |
| `(16, 33, 6)` | 6265 | 24091 | 5246 | 5247 | 5247 |

### Explicit primitives (independently re-differentiated from admissible words)

- **$Y \in C_{31}(19, 4)$ ($4$ terms, $dY = R^3\eta$):** `[(15, 1, 1, 2), (15, 2, 2, 0), (15, 4, 0, 0), (19, 0, 0, 0)]`
- **$SY \in C_{16}(34, 5)$ ($4$ terms, $d(SY) = R^3\xi = R^2 X$):** `[(15, 15, 1, 1, 2), (15, 15, 2, 2, 0), (15, 15, 4, 0, 0), (15, 19, 0, 0, 0)]`
- **$W \in C_{15}(34, 5)$ ($69$ terms, $dW = R^2 B$; also verified $d(EW) = R^2 B$ in $C_{16}(33, 6)$):**
  `[(3, 5, 8, 11, 7), (3, 6, 6, 12, 7), (5, 5, 6, 11, 7), (5, 5, 10, 7, 7), (5, 7, 6, 9, 7), (5, 8, 6, 8, 7), (5, 8, 8, 6, 7), (5, 8, 9, 4, 8), (5, 8, 10, 4, 7), (5, 9, 6, 7, 7), (5, 9, 8, 5, 7), (6, 5, 6, 10, 7), (6, 5, 7, 9, 7), (6, 5, 8, 8, 7), (6, 6, 6, 9, 7), (6, 6, 8, 7, 7), (6, 7, 6, 8, 7), (6, 7, 8, 6, 7), (6, 7, 9, 4, 8), (6, 7, 10, 4, 7), (6, 9, 6, 6, 7), (6, 9, 7, 4, 8), (6, 9, 10, 4, 5), (6, 9, 11, 4, 4), (6, 9, 11, 6, 2), (6, 9, 11, 8, 0), (6, 9, 12, 4, 3), (6, 9, 12, 6, 1), (6, 10, 6, 5, 7), (6, 10, 10, 5, 3), (7, 5, 8, 7, 7), (7, 6, 7, 7, 7), (7, 7, 6, 7, 7), (9, 5, 6, 7, 7), (9, 7, 4, 7, 7), (9, 8, 4, 6, 7), (9, 8, 5, 4, 8), (9, 8, 6, 4, 7), (9, 9, 4, 5, 7), (10, 5, 4, 8, 7), (10, 6, 4, 7, 7), (10, 7, 4, 6, 7), (10, 7, 5, 4, 8), (10, 7, 6, 4, 7), (10, 9, 4, 4, 7), (10, 9, 6, 4, 5), (10, 9, 7, 4, 4), (10, 9, 7, 6, 2), (10, 9, 7, 8, 0), (10, 9, 8, 4, 3), (10, 9, 8, 6, 1), (10, 10, 6, 5, 3), (11, 3, 6, 7, 7), (13, 3, 4, 7, 7), (13, 4, 4, 6, 7), (13, 4, 5, 4, 8), (13, 4, 6, 4, 7), (13, 5, 4, 5, 7), (14, 3, 4, 6, 7), (14, 3, 5, 4, 8), (14, 3, 6, 4, 7), (14, 5, 4, 4, 7), (14, 5, 6, 4, 5), (14, 5, 7, 4, 4), (14, 5, 7, 6, 2), (14, 5, 7, 8, 0), (14, 5, 8, 4, 3), (14, 5, 8, 6, 1), (14, 6, 6, 5, 3)]`

### Dual linear functional witnesses and pairings

Constructed via RCEF non-pivot basis vectors $v_q \in \ker(D_-^T)$ and verified independently by `verify_functional_witnesses` against **every original incoming column** of $D_-$ (`l_i D_- = 0`) and exact Kronecker delta pairings `l_i(c_j) = delta_{ij}` (regenerable deterministically via `python3 -m experiments.sphere_adams_comparison --print-witnesses`):

| Bidegree $(n, s, f)$ | Certified cycles | Incoming cols checked | Support sizes | Pairing matrix $\ell_i(c_j)$ |
| --- | --- | ---: | --- | --- |
| `(29, 19, 3)` | `[u]` | 14 | `[5]` | `(1)` |
| `(31, 18, 2)` | `[eta]` | 1 | `[2]` | `(1)` |
| `(31, 18, 3)` | `[R eta]` | 13 | `[7]` | `(1)` |
| `(31, 18, 4)` | `[R^2 eta]` | 80 | `[19]` | `(1)` |
| `(14, 33, 4)` | `[A]` | 86 | `[15]` | `(1)` |
| `(15, 33, 4)` | `[A], [B]` | 100 | `[15, 5]` | `I_2` |
| `(15, 33, 5)` | `[RA], [RB]` | 990 | `[52, 101]` | `I_2` |
| `(15, 33, 6)` | `[R^2 A]` (also pairs `1` with `[R^2(B+A)]`) | 5952 | `[234]` | `(1)` |
| `(16, 33, 3)` | `[xi]` (exact 2-term witness `[(15, 11, 7), (15, 15, 3)]`) | 4 | `[2]` | `(1)` |
| `(16, 33, 4)` | `[X + A], [A], [B]` | 113 | `[7, 22, 5]` | `I_3` |
| `(16, 33, 5)` | `[R(X + A)], [RA], [RB]` | 1070 | `[19, 71, 101]` | `I_3` |
| `(16, 33, 6)` | `[R^2 A]` (also pairs `1` with `[R^2(X+A)]`) | 6265 | `[234]` | `(1)` |

---

## 3. Pinned Adams chart comparison and offline regressions (§4)

All 7 CSVs (`E2_76.csv`–`E8_76.csv`) were fetched from `jfbaer/adams-ehp@765bf2f13b8022a7e3c016ba419d778b9a8901df` into a temporary directory and verified against their exact pinned Git blob SHA-1 hashes (`e14fb9862794945c71242f22db114e81b6cf2840`, `7569cddf674257fdd9b9416178168b1fba1a2598`, `bbef9836e79739a0664116dcf99d814048159ce8`, `4e45a070a3d382450898d21d40081cba9ef5be3a`, `5c2041c2360353159a937eb8fe9ce83fb4abad0a`, `2a611295b88519455abbcd97768f2d9e009d923e`, `dcc02e07eb5a5b6e501a201a9f950832398ae406`) before consuming rows. `check_stem33_doubling_charts` confirmed all 10 full bidegree multiplicities on `E2`, plus on **every** page `E2`–`E8` the presence, exact bidegree, and maps for `16_33_3` (`H -> 31_18_2`, `h0target -> 16_33_4_0;16_33_4_1`), `16_33_4_i -> 16_33_5_i -> 16_33_6_1` (E2) / `16_33_6` (E3–E8), `14_33_4 -> 15_33_4_0` (`E`), `15_33_4_1 -> 29_19_3` (`H`), `15_33_4_i -> 15_33_5_i` (`h0target`) and `16_33_4_(i+1)` (`E`), `15_33_5_0 -> 15_33_6_0` (E2) / `15_33_6` (E3–E8), empty `h0target` on `15_33_5_1`, `15_33_5_1` (`E`) and `16_33_4_2` (`h0target`) -> `16_33_5_3` (E2) / `16_33_5_2` (E3–E8), `31_18_2 -> 31_18_3 -> 31_18_4_1` (E2) / `31_18_4` (E3–E8) matching `16_33_5_0` (`H`), and `16_33_4_0 -> 31_18_3` (`H`).

**Named new offline tests in `tests/test_sphere_adams_comparison.py` (+5 tests, 21 total):**
- `test_hopf_section_criterion_and_stem33_chain_identities`
- `test_stem33_doubling_ranks_primitives_and_functionals`
- `test_witness_negative_controls_and_pre_cancellation_membership` (corrupted primitives, out-of-space & duplicated out-of-space words rejected before XOR cancellation, functional breaking $\ell D_- = 0$, functional breaking $\ell_i(c_j) = \delta_{ij}$, genuine boundary, repeated/dependent classes, noncycle)
- `test_synthetic_stem33_doubling_charts_and_regressions` (changed branch, omitted target, collapsed pair, page-2 suffix used on a later page)
- `test_print_witnesses_cli_and_optimize_rejection` (both file and `-m` entry points plus `-O` rejection)

---

## 4. Benchmark initialization-stop fix and before/after worker evidence (§5)

Using fresh detached worktrees and editable environments at `CONTROL` (`b6b3bb2ad93ae8e8d7921828f23765fa1a6a261f`) and `ADOPTED` (`ac293d5b2cfb453e8af587beee4f6e9b45a76728`) with `--suite probe --probe-seed 3 --probe-sizes 1 --max-bits "$cap" --probe-check-observer --impl-python "$interp" --expected-impl-rev "$rev" --no-write` (seed 3, size 1 gives $A = (3)$, $b(A) = 2$):

| Impl | Case / Worker reply | Cap | `BASE` (`926d9df`) result | `TESTED` (`5501172`) result |
| --- | --- | ---: | --- | --- |
| `b6b3bb2` | Genuine (`peaks={'working':2,'left':None,'right':None,'left_inverse':None,'right_inverse':'unknown'}`, `lb=2`, steps `0/0/0`) | 1 | Exit `0`, `completed_with_censoring`, `censored_bits`, `ver=None/skipped` | Exit `0`, `completed_with_censoring`, `censored_bits`, `ver=None/skipped` (preserved) |
| `b6b3bb2` | Genuine (`peaks={'working':2,'left':None,'right':1,'left_inverse':None,'right_inverse':'unknown'}`) | 2 | Exit `0`, `passed`, `completed`, `ver=True/passed`, `obs=passed` | Exit `0`, `passed`, `completed`, `ver=True/passed`, `obs=passed` (preserved) |
| `ac293d5` | Genuine (`peaks={'working':2,'left':None,'right':None,'left_inverse':None,'right_inverse':None}`, `lb=2`, steps `0/0/0`) | 1 | Exit `0`, `completed_with_censoring`, `censored_bits`, `ver=None/skipped` | Exit `0`, `completed_with_censoring`, `censored_bits`, `ver=None/skipped` (preserved) |
| `ac293d5` | Genuine (`peaks={'working':2,'left':None,'right':1,'left_inverse':None,'right_inverse':1}`) | 2 | Exit `0`, `passed`, `completed`, `ver=True/passed`, `obs=passed` | Exit `0`, `passed`, `completed`, `ver=True/passed`, `obs=passed` (preserved) |
| Both | Fabricated: only `peaks.right = 1` | 1 | Exit `0`, `completed_with_censoring`, `censored_bits` | Exit `1`, `failed`, `worker_error`, `worker_reply_validation`, `ver=None/unknown`, summary `0/0/1` (`--no-write` & saved) |
| Both | Fabricated: `peaks.working = 7` and `observed_lower_bound_bits = 7` | 1 | Exit `0`, `completed_with_censoring`, `censored_bits` | Exit `1`, `failed`, `worker_error`, `worker_reply_validation`, `ver=None/unknown`, summary `0/0/1` (`--no-write` & saved) |
| Both | Fabricated: forged init stop (`peaks.working = 3`, `lb = 3`) when input fits | 2 | Exit `0`, `completed_with_censoring`, `censored_bits` | Exit `1`, `failed`, `worker_error`, `worker_reply_validation`, `ver=None/unknown`, summary `0/0/1` (`--no-write` & saved) |

Both driver and implementation provenance certified `verified_tracked_git_blob` (`driver=926d9df` at `BASE`, `driver=5501172` at `TESTED`, `impl=b6b3bb2` / `ac293d5`).

**Named new tests in `tests/test_integer_linalg_benchmarks.py` (+2 tests, 80 total):**
- `test_validate_init_bit_stop_sampling_order_and_zero_limit_edge_cases` (covers `column_hnf`, `smith_normal_form`, `integral_kernel`, observable & unobservable control replies, forged cap-2 init stop, forged op stop when `input_bits > max_bits`, genuine later op stop on `dense_s20261219_n12` at `max_bits=10`, and `max_bits=0` on `zero_0x0`, `empty_0x3`, `empty_3x0`, `zero_3x4`, and `(3)`)
- `test_cli_init_stop_genuine_and_fabricated_probe_and_growth` (covers genuine cap 1/2 probes, all 3 fabricated probes on both `--no-write` and saved output, and direct growth CLI for `smith_normal_form` and `integral_kernel`)

In [integer_linalg_benchmarks.md](../experiments/integer_linalg_benchmarks.md), all four review wording corrections were applied (distinguishing independent SymPy input rank & kernel primitivity from library `verify()`, clarifying unused left transform is `null`, distinguishing invalid literal `10**400` parse errors from 401-digit decimal $10^{400}$ float-overflow validation errors, and stating the $10^{-9}$ absolute tolerance in the MiB check), alongside documenting the initialization-stop invariants.

---

## 5. Serial verification matrix (`BASE` vs `TESTED`) (§6)

All checks ran **serially** with `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1`, `unset PYTHONPATH PYTHONHOME`, and verified clean status and exact `HEAD` immediately before and after every run. **Zero runs were interrupted.**

| Environment & command | `BASE` (`926d9df`) | `TESTED` (`5501172`) |
| --- | --- | --- |
| Core `.venv` (`verify_batch9_core`: isolated prefix/src check, `pip check`, `pytest -o addopts='' -q -ra`) | **`1049 passed, 25 skipped, 186 subtests passed`** (`263.80s`) | **`1056 passed, 25 skipped, 186 subtests passed`** (`341.29s`; +7 new tests: +2 benchmark, +5 sphere; exact same 25 skips: 18 `sage.all`, 2 `dask`, 5 `networkx`) |
| `ruff check src tests --select F,E9` & `ruff check experiments/integer_linalg_benchmarks.py experiments/sphere_adams_comparison.py --select F,E9` | Exit `0` (both) | Exit `0` (both) |
| `mypy --ignore-missing-imports src/simplicial_tensors` & `bandit -q -r src/simplicial_tensors -ll` | Exit `0` (30 files, 0 findings) | Exit `0` (30 files, 0 findings) |
| Real charts (`python experiments/sphere_adams_comparison.py "$charts"` & `-m` form) + `-O` controls (file & module) | Both passed; both `-O` exited `1` with `'needs assertions'`, no success output | Both passed; both `-O` exited `1` with `'needs assertions'`, no success output |
| Optional dev env (`-e '.[dev]' 'dask[bag]' networkx`, bounded 4-file selection `-k 'not test_weight_256'`) | **`60 passed, 2 deselected`** (`82.35s`, 0 skips) | **`60 passed, 2 deselected`** (`84.34s`, 0 skips) |
| Fresh wheel (`pip wheel --no-deps`), size & SHA-256 | `116,461` bytes, `6ddafc0c4c69ec3425399fdafaf1f328da6c13ceefeb287dc30573ffd6207f79` | `116,461` bytes, `9696e16e87e3592ef8e562db766654ff3a1d739e1cc0645cedc0f383a7b9a41d` |
| Isolated core wheel (`pip check`, `python -I wheel_smoke.py --mode core`, negative `--mode optional`) | Exit `0`; negative exited `1` (`dask=False, networkx=False`) | Exit `0`; negative exited `1` (`dask=False, networkx=False`) |
| Isolated optional wheel (`pip check`, `python -I wheel_smoke.py --mode optional`, negative `--mode core`, `horn_map_reduce`) | Exit `0`; negative exited `1` (`dask=True, networkx=True`); **`144`** missing indices | Exit `0`; negative exited `1` (`dask=True, networkx=True`); **`144`** missing indices |
| Clean detached worktree replay at `TESTED` (fresh `.venv`, `pip install -e '.[dev]'`, full `verify_batch9_core "$TESTED"`) | N/A | Clean before & after, isolated prefix & `src/` verified, `pip check` OK, **`1056 passed, 25 skipped, 186 subtests passed`** (`437.89s`), `ruff`/`mypy`/`bandit`/both chart commands/both `-O` controls all passed |
| Separate SagePod 9-file archive replay (`REV=5501172`) | N/A | **Unavailable** (`pod_sagepod` / `sagepod` container status `Exited`, not running; recorded separately from failure; `src/` untouched) |

*(Core and optional counts overlap and are kept strictly separate.)*

---

## 6. Hosted CI status, limitations, and open questions

- **Hosted GitHub Actions by exact SHA:**
  - Prior Batch 8 report `b5db1c6de62284c1b4731f51df41c86e9cd3d361` passed all 7 jobs in Actions run `50844785120` (per Batch 8 review).
  - Batch 9 `TESTED` (`550117286a55f783f8a73e8df905ebd2ca5db6a2`) and `REPORT` are **unchecked / queued on push** (no separate push runs are expected for intermediate commits pushed together with `REPORT`).
- **Local scope and limitations:**
  - Local WSL2 tests cover `Python 3.13.5` only (`Python 3.10–3.12` are covered by hosted CI).
  - `pod_sagepod` (`sagepod` container) was stopped (`Exited`) during this session; `pod_sagequeue` (`sagemath`, Sage 10.7) is a separate container and was intentionally not used as a substitute for SagePod.
- **Deviations and open questions:** None blocking. All mathematical witnesses, benchmark input-stop fixes, tests, and guides are complete and verified on clean `TESTED`; stopping for coordinator review before any Batch 10.
