# Gemini 4 Nano · Batch 10 Evidence Report

23 December 2026 · WSL2 · `flengyel/SimplicialTensors` · `main`

## Executive mathematical result and scope

On the $E_2$ page of the unstable mod-two Adams spectral sequence in stem 33, **no $\mathbb F_2[r]$-module section (graded or ungraded) of the algebraic Hopf map $H_{15} : E_2^{33,*}(S^{15}) \to E_2^{19,*-1}(S^{29})$ exists over the line spanned by $[u] = [(5, 7, 7)] \in E_2^{19,3}(S^{29})$.**

1. **General cyclic lifting obstruction and distinction between the two exponents:** In the exact sequence $0 \to K \to M \to I \to 0$ of graded $\mathbb F_2[r]$-modules ($r$ of degree $1$ acting by right multiplication $R$ by $h_0 = [\lambda_0]$), for any homogeneous $y \in I_f$ with $R^k y = 0$ ($k \ge 1$) and any lift $x \in M_f$, the obstruction $\partial_k(y) = R^k x + R^k K_f \in K_{f+k}/R^k K_f$ is well-defined, linear, and vanishes iff there exists a lift killed by $R^k$; when $y \ne 0$ and $k$ is the **least** exponent with $R^k y = 0$, $\partial_k(y) = 0$ is equivalent to a graded $\mathbb F_2[r]$-module section over $\mathbb F_2[r]y$. Here $dT = Ru$ gives $R[u] = 0$ (least exponent $k = 1$), $K_4 = \langle [A] \rangle$, and $K_5 = M_5 = \langle [RA], [RB] \rangle$. Both homogeneous lifts $[B]$ and $[B + A]$ satisfy $[RB], [R(B+A)] \notin \langle [RA] \rangle$ (certified by an independently verified functional on $C_{15}(33, 5)$ killing all 990 incoming columns and $RA$ while taking value $1$ on both $RB$ and $R(B+A)$), so
   $$
   \partial_1([u]) = [RB] + \langle [RA] \rangle \ne 0, \qquad \partial_2([u]) = 0.
   $$
   Although the 69-term Batch 9 primitive $W \in C_{15}(34, 5)$ gives $dW = R^2 B$ (with $[R^2 A] \ne 0$, so $[B]$ is killed by $R^2$), testing $R^2$ alone misses $\partial_1([u]) \ne 0$. Taking the degree-four component of any putative ungraded lift excludes even an ungraded section on $\langle [u] \rangle$.
2. **Desuspension to $S^{14}$, connecting homomorphism $P$, and second Hopf map $H_{14}$:** $Z = RB + d(S_{15} T)$ is a 6-term cycle in $C_{14}(33, 5)$ with $E[Z] = [RB]$; $[RA], [Z]$ form a basis of $E_2^{33,5}(S^{14})$, so $E$ is an isomorphism in $(33, 5)$. For $L = (5,7,9)+(5,8,8)+(6,7,8)+(6,8,7)$, $dL = H_{15} W + RT$, yielding the 59-term primitive $V = W + S_{15}(RT) + d(S_{15} L) \in C_{14}(34, 5)$ with $dV = RZ$ directly without moving $d$ through $S_{15}$, and the 62-term chain $W' = W + d(S_{15} L)$ with $H_{15} W' + RT = 0$ as a chain. By contrast, the connecting image $p = d(S_{15} E^2 G) \in C_{14}(33, 6)$ (13 terms) of the generator $G$ of $E_2^{20,4}(S^{27}) \cong E_2^{20,4}(S^{29})$ satisfies $[p] \ne 0$ on $S^{14}$ and $Ep = d(S_{15} E^2 G)$ is a boundary on $S^{15}$, so $\ker E = \langle [p] \rangle$ in $E_2^{33,6}(S^{14})$. Proving and verifying $H_{n-1}((d S_n + S_n d) E^2 g) = ((n - 2) \bmod 2) L_0 g$ gives $H_{14} p = L_0 G \ne RG$ as chains, a 16-term primitive $Q \in C_{27}(21, 4)$ for $L_0 G + RG$, and an 8-coordinate detector on $C_{27}(20, 5)$ whose pullback along $H_{14}$ kills all 5,590 incoming columns of $C_{14}(33, 6)$ and separates $p$ (value $1$) from $R^2 A$ (value $0$).
3. **Local hardening fixes:** (a) Strict raw word validation (`type(coord) is int and coord >= 0`) and basis membership before XOR cancellation in `experiments/sphere_adams_comparison.py`; (b) strict CSV blob hashing, duplicate-name rejection, and numeric `(n, stem, Adams filtration)` validation before filtering and at comparison time; (c) exact-integer checks in `_validate_peaks` for zero-bit initialization stops in `experiments/integer_linalg_benchmarks.py`, rejecting `False` and `0.0` impostors on all 8 historical `empty_0x3` paths.

**Separation of layers:**
- *Mathematical deductions:* The cyclic lifting obstruction criterion, the chain identity $H_{n-1}((d S_n + S_n d) E^2 g) = ((n - 2) \bmod 2) L_0 g$, and $\ker E = \langle [p] \rangle$ by exactness.
- *Local finite computations:* Exact $\mathbb F_2$ ranks, primitives ($T, Z, \text{prim}(Z'+Z), L, V, W', p, Q$), dual linear functional witnesses, negative controls, and benchmark subprocess validations executed locally in Debian WSL2.
- *External pinned inputs:* Baer's `E2_76.csv`–`E8_76.csv` at `jfbaer/adams-ehp@765bf2f13b8022a7e3c016ba419d778b9a8901df` (462,060 rows checked across all 7 pages after Git blob SHA-1 verification).
- *Survival, topology, and hosted CI:* Homotopy-group survival and topological extensions remain in [unstable_sphere_groups_at_two.md](../research/unstable_sphere_groups_at_two.md); no chain representative from a CSV label, topological order, or priority claim is inferred here. Hosted GitHub Actions status is reported separately by exact SHA in Section 6.

---

## 1. Revisions, environment, and topic commits

- **Assignment:** [Gemini4-Nano-Batch10.md](Gemini4-Nano-Batch10.md) (verified byte-for-byte against `$BASE:docs/development/Gemini4-Nano-Batch10.md`)
- **Prior review:** [Gemini4-Nano-Batch9-Review.md](Gemini4-Nano-Batch9-Review.md)
- **Prior Batch 9 report (preserved untouched):** `e3e51cb0251661728e793d60e2d0eea2880670df` ([Gemini4-Nano-Batch9-Report.md](Gemini4-Nano-Batch9-Report.md))
- **Baseline (`BASE`):** `6779a876267cbf6889c2137fbbe1ab3615c9ba6e` (sole intervening commit after `e3e51cb`: Batch 9 review + Batch 10 assignment; `origin` verified `git@github.com:flengyel/SimplicialTensors.git`)
- **Benchmark historical implementations:** `CONTROL` = `b6b3bb2ad93ae8e8d7921828f23765fa1a6a261f`, `ADOPTED` = `ac293d5b2cfb453e8af587beee4f6e9b45a76728`
- **Final tested implementation (`TESTED`):** `b0d8ccf268edb2c772644a8c2064662c20720467`
- **Report commit (`REPORT`):** committed alone directly on top of `TESTED` (full SHA relayed after commit, push, and byte-for-byte remote readback).

### Host and tool versions (Debian WSL2)

| Component | Version / details |
| --- | --- |
| OS / Kernel | Debian GNU/Linux 13 (trixie), `Linux 6.6.87.2-microsoft-standard-WSL2 x86_64` |
| Core `.venv` Python & runtime | `Python 3.13.5`, `numpy 2.5.5`, `scipy 1.18.1`, `sympy 1.14.0`, `SimplicialTensors 0.1.0` (editable from `src/`, verified free of `dask`, `networkx`, `sage`) |
| Core `.venv` dev tools | `pytest 9.2.0`, `ruff 0.17.8`, `mypy 2.5.0`, `bandit 1.9.4` |
| Optional isolated env packages | `dask 2026.11.0` (`dask[bag]`), `networkx 3.7` |
| Separate SagePod container | Unavailable (`pod_sagepod` / `sagepod` status `Exited`; recorded separately from failure) |

### Batch 10 topic commits (`BASE..TESTED`: 4 commits, 6 files, `+1112/-99`; 0 changes to `src/`, packaging, CI, notebooks, manuscripts, research notes, or prior reports)

| # | Full Git SHA | Sole parent SHA | Subject | Files & diffstat |
| --- | --- | --- | --- | --- |
| 1 | `f3ceb039b776edb6c7b56092aa4c4096ce35c1a2` | `6779a876267cbf6889c2137fbbe1ab3615c9ba6e` | Require exact integers in zero-bit initialization stops and add capped growth regressions | `experiments/integer_linalg_benchmarks.py`, `tests/test_integer_linalg_benchmarks.py` (`+132/-9`) |
| 2 | `46fc843386f37423212b87bb17ad3ba950eed14e` | `f3ceb039b776edb6c7b56092aa4c4096ce35c1a2` | Document growth, probe, and timing modes and exact zero-bit peak typing | `docs/experiments/integer_linalg_benchmarks.md` (`+29/-1`) |
| 3 | `bf5c02d0b04e35d035d0659e9965ca7a918bb9e2` | `46fc843386f37423212b87bb17ad3ba950eed14e` | Add S15 Hopf lifting obstruction, second-Hopf witnesses, strict word and chart validation | `experiments/sphere_adams_comparison.py`, `tests/test_sphere_adams_comparison.py` (`+858/-40`) |
| 4 | `b0d8ccf268edb2c772644a8c2064662c20720467` | `bf5c02d0b04e35d035d0659e9965ca7a918bb9e2` | Document S15 Hopf lifting obstruction, second-Hopf identity, and review fixes | `docs/experiments/sphere_adams_comparison.md` (`+93/-49`) |

`git diff --check 6779a876267cbf6889c2137fbbe1ab3615c9ba6e b0d8ccf268edb2c772644a8c2064662c20720467` exited `0`. File SHA-256 at `TESTED`: `experiments/integer_linalg_benchmarks.py` = `4b7dea3c94d84f584c4ea6635a4008e0123244aa28a1869ab293e458f7f5b509`, `experiments/sphere_adams_comparison.py` = `44f662e55543fe8f6c5c7f1f39fad8d0685b04ffb6fa67028d148a6cea70d5cd`.

---

## 2. Mod-two lambda-algebra ranks, primitives, and functional pairings (§§2–3)

### Second-Hopf chain identity verification

`verify_hopf_left_h0_identity()` verified $H_{n-1}((d S_n + S_n d) E^2 g) = ((n - 2) \bmod 2) L_0 g$ (checking $(d S_n + S_n d) E^2 g \in C_{n-1}$ **before** applying $H_{n-1}$) on all **1,355** words for $3 \le n \le 16$, $0 \le s \le 8$, $0 \le f \le 3$, and on all **362** words of $C_{27}(20, 4)$ at $n = 15$. Direct check on $G$ confirmed $H_{14} p = L_0 G \ne RG$ as chains, so replacing $L_0$ by $R$ in the chain identity fails on $G$.

### Computed rank tables (§3, all matching acceptance values)

| $(n, s, f)$ | Three dimensions | Ranks of $D_-, D_+$ | $\dim E_2$ | Cycles and augmented rank | `E2_76.csv` numeric count |
| --- | --- | --- | ---: | --- | ---: |
| `(27, 20, 4)` | 97, 362, 937 | 82, 279 | 1 | $G \to 83$ | 1 |
| `(27, 20, 5)` | 414, 1124, 2305 | 324, 799 | 1 | $RG \to 325$, then $H_{14} p \to 325$ | 1 |
| `(29, 19, 3)` | 14, 80, 272 | 13, 66 | 1 | $u \to 14$ | 1 |
| `(29, 19, 4)` | 88, 313, 776 | 74, 239 | 0 | $Ru \to 74$ | 0 |
| `(29, 20, 4)` | 97, 362, 937 | 82, 279 | 1 | $HW + RT \to 82$, then $G \to 83$ | 1 |
| `(14, 33, 5)` | 902, 5138, 19788 | 818, 4318 | 2 | $RA, Z \to 819, 820$ | 2 |

Filtration-six incoming-only ranks (no outgoing matrix built; named cycles differentiated directly):

| $(n, s, f)$ | Source, middle | Incoming rank | Append $p$ | Append $R^2 A$ | Append $RZ$ |
| --- | --- | ---: | ---: | ---: | ---: |
| `(14, 33, 6)` | 5590, 22378 | 4727 | 4728 | 4729 | 4729 |
| `(15, 33, 6)` | 5952, 23315 | 5007 | 5007 | 5008 | 5008 |

### Complete primitives and chains (re-differentiated from admissible words)

All chains below are deterministically reproduced by `python -m experiments.sphere_adams_comparison --print-lifting-witnesses`:

- **$T \in C_{29}(20, 3)$ ($3$ terms, $dT = Ru$):** `[(5, 7, 8), (5, 8, 7), (6, 7, 7)]`
- **$Z = RB + d(S_{15} T) \in C_{14}(33, 5)$ ($6$ terms, $H_{15} Z = 0$, $dZ = 0$, $E[Z] = [RB]$):** `[(6, 9, 11, 7, 0), (7, 6, 5, 7, 8), (7, 6, 5, 8, 7), (7, 6, 6, 7, 7), (10, 9, 7, 7, 0), (11, 3, 5, 7, 7)]`
- **Primitive for $Z' + Z$ with $T' = T + d(15, 6)$ in $C_{14}(34, 4)$ ($8$ terms):** `[(7, 8, 13, 6), (11, 8, 9, 6), (11, 10, 7, 6), (11, 12, 5, 6), (13, 8, 7, 6), (13, 12, 3, 6), (13, 14, 3, 4), (13, 14, 4, 3)]`
- **$L \in C_{29}(21, 3)$ ($4$ terms, $dL = H_{15} W + RT$):** `[(5, 7, 9), (5, 8, 8), (6, 7, 8), (6, 8, 7)]`
- **$V = W + S_{15}(RT) + d(S_{15} L) \in C_{14}(34, 5)$ ($59$ terms, $H_{15} V = 0$, $dV = RZ$):**
  `[(3, 5, 8, 11, 7), (3, 6, 6, 12, 7), (5, 5, 6, 11, 7), (5, 5, 10, 7, 7), (5, 7, 6, 9, 7), (5, 8, 6, 8, 7), (5, 8, 8, 6, 7), (5, 8, 9, 4, 8), (5, 8, 10, 4, 7), (5, 9, 6, 7, 7), (5, 9, 8, 5, 7), (6, 5, 6, 10, 7), (6, 5, 7, 9, 7), (6, 5, 8, 8, 7), (6, 6, 6, 9, 7), (6, 6, 8, 7, 7), (6, 7, 6, 8, 7), (6, 7, 8, 6, 7), (6, 7, 9, 4, 8), (6, 7, 10, 4, 7), (6, 9, 6, 6, 7), (6, 9, 7, 4, 8), (6, 9, 10, 4, 5), (6, 9, 11, 4, 4), (6, 9, 11, 6, 2), (6, 9, 11, 8, 0), (6, 9, 12, 4, 3), (6, 9, 12, 6, 1), (6, 10, 6, 5, 7), (6, 10, 10, 5, 3), (7, 5, 8, 7, 7), (7, 6, 5, 7, 9), (7, 6, 5, 8, 8), (7, 6, 6, 7, 8), (7, 6, 6, 8, 7), (7, 6, 7, 7, 7), (7, 7, 6, 7, 7), (9, 5, 6, 7, 7), (9, 7, 4, 7, 7), (9, 8, 4, 6, 7), (9, 8, 5, 4, 8), (9, 8, 6, 4, 7), (9, 9, 4, 5, 7), (10, 5, 4, 8, 7), (10, 6, 4, 7, 7), (10, 7, 4, 6, 7), (10, 7, 5, 4, 8), (10, 7, 6, 4, 7), (10, 9, 4, 4, 7), (10, 9, 6, 4, 5), (10, 9, 7, 4, 4), (10, 9, 7, 6, 2), (10, 9, 7, 8, 0), (10, 9, 8, 4, 3), (10, 9, 8, 6, 1), (10, 10, 6, 5, 3), (11, 3, 5, 7, 8), (11, 3, 5, 8, 7), (11, 3, 6, 7, 7)]`
- **$W' = W + d(S_{15} L) \in C_{15}(34, 5)$ ($62$ terms, $H_{15} W' + RT = 0$ as a chain, $dW' = R^2 B$):** `V` plus the three $S_{15}(RT)$ terms `(14, 5, 7, 8, 0)`, `(14, 5, 8, 7, 0)`, `(14, 6, 7, 7, 0)`.
- **$p = d(S_{15} E^2 G) \in C_{14}(33, 6)$ ($13$ terms, $dp = 0$, $Ep = d(S_{15} E^2 G)$):**
  `[(7, 6, 3, 5, 9, 3), (7, 6, 5, 3, 5, 7), (7, 6, 5, 9, 3, 3), (7, 6, 6, 6, 5, 3), (11, 2, 3, 5, 9, 3), (11, 3, 5, 6, 5, 3), (13, 2, 3, 5, 7, 3), (13, 3, 3, 6, 5, 3), (13, 4, 3, 5, 5, 3), (13, 4, 5, 5, 3, 3), (13, 4, 7, 3, 3, 3), (13, 5, 3, 4, 5, 3), (13, 5, 4, 3, 5, 3)]`
- **$Q \in C_{27}(21, 4)$ ($16$ terms, $dQ = L_0 G + RG$):**
  `[(3, 5, 9, 4), (3, 5, 10, 3), (3, 6, 5, 7), (3, 6, 9, 3), (4, 5, 9, 3), (5, 3, 5, 8), (5, 3, 6, 7), (5, 4, 5, 7), (5, 8, 5, 3), (5, 9, 3, 4), (5, 9, 4, 3), (5, 10, 3, 3), (6, 3, 5, 7), (6, 6, 5, 4), (6, 6, 6, 3), (6, 9, 3, 3)]`

### Dual linear functional witnesses and pairings

Every functional below was independently checked by `verify_functional_witnesses` against **every original incoming column** of $D_-$ (`l_i D_- = 0`) and exact Kronecker delta pairings (`l_i(c_j) = delta_{ij}`):

| Bidegree $(n, s, f)$ | Certified cycles | Incoming cols checked | Support sizes | Pairing matrix | Explicit small supports / regeneration |
| --- | --- | ---: | --- | --- | --- |
| `(29, 19, 3)` | `[u]` | 14 | `[5]` | `(1)` | `[(5, 7, 7), (9, 7, 3), (10, 9, 0), (13, 3, 3), (14, 5, 0)]` |
| `(27, 20, 4)` | `[G]` | 97 | `[2]` | `(1)` | `[(2, 3, 6, 9), (3, 5, 9, 3)]` (sole hit `d(4, 6, 11)`) |
| `(29, 20, 4)` | `[G]` | 97 | `[2]` | `(1)` | `[(2, 3, 6, 9), (3, 5, 9, 3)]` (sole hit `d(4, 6, 11)`) |
| `(27, 20, 5)` | `[RG]`, `[H_{14} p]` | 414 | `[8]` | `(1)` on each | `[(1,2,3,5,9), (2,3,5,7,3), (2,3,5,8,2), (2,3,6,9,0), (3,4,7,3,3), (3,4,7,4,2), (3,5,9,2,1), (3,5,9,3,0)]` |
| `(14, 33, 5)` | `[RA], [Z]` | 902 | `[52, 84]` | `I_2` | Printed in full by `--print-lifting-witnesses` |
| `(14, 33, 6)` | `[p], [R^2 A]` | 5590 | `[29, 234]` + 8-term pullback | `I_2` + `(1, 0)` | Pullback `S_14(DETECTOR_H14_P)` (8 terms); dual pair printed by `--print-lifting-witnesses` |
| `(15, 33, 4)` | `[A], [B]` | 100 | `[15, 5]` | `I_2` | Printed in full by `--print-lifting-witnesses` |
| `(15, 33, 5)` | `[RA], [RB]` (`f[1](R(B+A))=1`) | 990 | `[52, 101]` | `I_2` | Printed in full by `--print-lifting-witnesses` |
| `(15, 33, 6)` | `[R^2 A]` | 5952 | `[234]` | `(1)` | Printed in full by `--print-lifting-witnesses` |

---

## 3. Pinned Adams chart comparison and strict validation (§4)

All 7 pinned files (`E2_76.csv`–`E8_76.csv`) from `jfbaer/adams-ehp@765bf2f13b8022a7e3c016ba419d778b9a8901df` passed full Git blob SHA-1 verification before parsing those exact bytes, with unique row names and exact numeric `(n, stem, Adams filtration)` agreement verified across all **462,060** rows before filtering and again at comparison time. All 6 full `E2` numeric counts (including `(29, 19, 4) = 0`) and all 13 page-by-page map rows (`27_20_4 -> 28_20_4 -> 29_20_4`, `27_20_4 -> 27_20_5`, `14_33_6_0 -> 27_20_5`, blank `29_19_3.h0target`, `14_33_4 -> 14_33_5_0 -> 14_33_6_1`, blank `14_33_5_1.h0target`, `14_33_5_i -> 15_33_5_i`, `29_20_4.P -> 14_33_6_0`, blank `14_33_6_0.E`, and `14_33_6_1.E -> 15_33_6_0` on E2 / `15_33_6` on E3–E8) passed on every page `E2`–`E8`.

**Before/after §4 word & chart defects (`BASE` `6779a87` vs `TESTED` `b0d8ccf`):**
- On `BASE`, `[(11, 7, False), (11, 7, False)]`, `(15.0, 11, 7)`, `hopf_section(16, [(-1,)])`, and a CSV with duplicate `16_33_6` and mismatched `Adams filtration=99` were all accepted.
- On `TESTED`, every one of those is rejected with `ValueError` before lookup, XOR cancellation, or row filtering.

**Named new offline tests in `tests/test_sphere_adams_comparison.py` (+5 tests, 26 total):**
- `test_hopf_left_h0_identity_and_right_product_failure`
- `test_s15_lifting_obstruction_ranks_witnesses_and_exponents`
- `test_strict_word_validation_and_lifting_negative_controls`
- `test_read_chart_strict_parsing_and_s15_lifting_chart_regressions`
- `test_print_lifting_witnesses_cli_and_optimize_rejection`

---

## 4. Benchmark zero-bit guard and before/after worker evidence (§5)

Using fresh detached worktrees and editable environments at `CONTROL` (`b6b3bb2ad93ae8e8d7921828f23765fa1a6a261f`) and `ADOPTED` (`ac293d5b2cfb453e8af587beee4f6e9b45a76728`) with verified tracked Git blobs (`verified_tracked_git_blob`):

| Impl | Case / Worker reply | Cap | `BASE` (`6779a87`) | `TESTED` (`b0d8ccf`) |
| --- | --- | ---: | --- | --- |
| Both | Positive probe `(3)` genuine cap 1 / cap 2 | 1 / 2 | Censored / Verified | Censored / Verified (preserved) |
| Both | Positive probe `(3)` 3 forgeries (`peaks.right=1`, `working=lb=7`, forged cap 2) | 1 / 2 | Rejected | Rejected (`worker_reply_validation`, `--no-write` & saved) |
| `b6b3bb2` | `empty_0x3` `smith_normal_form` genuine (`left=0, right=1, li=ri='unknown'`) | 0 | `censored_bits`, `ver=None/skipped` | `censored_bits`, `ver=None/skipped` (preserved) |
| `b6b3bb2` | `empty_0x3` `smith_normal_form` mutated `peaks.left=False` or `0.0` | 0 | **`censored_bits`** (defect) | **Rejected** (`worker_error`, `worker_reply_validation`, `ver=None/unknown`) |
| `b6b3bb2` | `empty_0x3` `integral_kernel` genuine (`left=0, right=1, li=ri='unknown'`) | 0 | `censored_bits`, `ver=None/skipped` | `censored_bits`, `ver=None/skipped` (preserved) |
| `b6b3bb2` | `empty_0x3` `integral_kernel` mutated `peaks.left=False` or `0.0` | 0 | **`censored_bits`** (defect) | **Rejected** (`worker_error`, `worker_reply_validation`, `ver=None/unknown`) |
| `b6b3bb2` | `empty_0x3` `column_hnf` genuine (`left=None, right=1, ri='unknown'`) | 0 | `censored_bits`, `ver=None/skipped` | `censored_bits`, `ver=None/skipped` (preserved) |
| `ac293d5` | `empty_0x3` `smith_normal_form` genuine (`left=0, right=1, li=ri=None`) | 0 | `censored_bits`, `ver=None/skipped` | `censored_bits`, `ver=None/skipped` (preserved) |
| `ac293d5` | `empty_0x3` `smith_normal_form` mutated `peaks.left=False` or `0.0` | 0 | **`censored_bits`** (defect) | **Rejected** (`worker_error`, `worker_reply_validation`, `ver=None/unknown`) |
| `ac293d5` | `empty_0x3` `integral_kernel` genuine (`left=None, right=1, li=ri=None`) | 0 | `censored_bits`, `ver=None/skipped` | `censored_bits`, `ver=None/skipped` (preserved) |
| `ac293d5` | `empty_0x3` `integral_kernel` mutated `peaks.left=False` or `0.0` | 0 | **`censored_bits`** (defect) | **Rejected** (`worker_error`, `worker_reply_validation`, `ver=None/unknown`) |
| `ac293d5` | `empty_0x3` `column_hnf` genuine (`left=None, right=1, li=ri=None`) | 0 | `censored_bits`, `ver=None/skipped` | `censored_bits`, `ver=None/skipped` (preserved) |

**Named new test in `tests/test_integer_linalg_benchmarks.py` (+1 test, 81 total):**
- `test_measure_growth_subprocess_capped_init_stop_and_zero_bit_impostors` (capped `max_bits=1` growth subprocess regressions for Smith and kernel accepting genuine reply and rejecting `peaks.right=1` for `"before sampling any identity"`; plus `empty_0x3` at `max_bits=0` across Smith, HNF-kernel, Smith-kernel observable & control, and HNF rejecting `False`, `0.0`, and `1`), while the uncapped dense CLI test now explicitly checks `"no max_bits limit was requested"`.

---

## 5. Serial verification matrix (`BASE` vs `TESTED`) (§6)

All checks ran **serially** with `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1`, `unset PYTHONPATH PYTHONHOME`, and verified clean status and exact `HEAD` immediately before and after every run.

*Interruption note:* One initial launch of `verify_batch10_core "$TESTED"` was cancelled after ~10 seconds because `--print-lifting-witnesses` had been piped to `head -n 35` (which would cause `SIGPIPE` under `set -o pipefail`). It was immediately relaunched verbatim with the unpiped `verify_batch10_core "$TESTED"` block from Section 6 and ran cleanly to completion.

| Environment & command | `BASE` (`6779a87`) | `TESTED` (`b0d8ccf`) |
| --- | --- | --- |
| Core `.venv` (`verify_batch10_core`: isolated prefix/src check, `pip check`, `pytest -o addopts='' -q -ra`) | **`1056 passed, 25 skipped, 186 subtests passed`** (`1096.92s`) | **`1062 passed, 25 skipped, 186 subtests passed`** (`606.56s`; +6 new tests: +1 benchmark, +5 sphere; exact same 25 skips: 18 `sage.all`, 2 `dask`, 5 `networkx`) |
| `ruff check src tests --select F,E9` & `ruff check experiments/integer_linalg_benchmarks.py experiments/sphere_adams_comparison.py --select F,E9` | Exit `0` (both) | Exit `0` (both) |
| `mypy --ignore-missing-imports src/simplicial_tensors` & `bandit -q -r src/simplicial_tensors -ll` | Exit `0` (30 files, 0 findings) | Exit `0` (30 files, 0 findings) |
| Offline witness commands (`--print-witnesses`, and `--print-lifting-witnesses` at `TESTED`) | `--print-witnesses` exit `0` | Both exit `0` |
| Real charts (file & `-m`) + `-O` controls (file & module) | Both passed; both `-O` exited `1` with `'needs assertions'`, no success output | Both passed; both `-O` exited `1` with `'needs assertions'`, no success output |
| Optional dev env (`-e '.[dev]' 'dask[bag]' networkx`, bounded 4-file selection `-k 'not test_weight_256'`) | **`60 passed, 2 deselected`** (`182.62s`, 0 skips) | **`60 passed, 2 deselected`** (`125.33s`, 0 skips) |
| Fresh wheel (`pip wheel --no-deps`), size & SHA-256 | `116,461` bytes, `4e70e6886a3b18b87eeb04e6c7c5ac0fb2b8f5a4e6c36f45421523d171b64597` | `116,461` bytes, `85570bb7dcee41bddfa845dd433e4b4ae9d058f7cdc58b583e2c1ca3752dd9c0` |
| Isolated core wheel (`pip check`, `python -I wheel_smoke.py --mode core`, negative `--mode optional`) | Exit `0`; negative exited `1` (`dask=False, networkx=False`) | Exit `0`; negative exited `1` (`dask=False, networkx=False`) |
| Isolated optional wheel (`pip check`, `python -I wheel_smoke.py --mode optional`, negative `--mode core`, `horn_map_reduce`) | Exit `0`; negative exited `1` (`dask=True, networkx=True`); **`144`** missing indices | Exit `0`; negative exited `1` (`dask=True, networkx=True`); **`144`** missing indices |
| Clean detached worktree replay at `TESTED` (fresh `.venv`, `pip install -e '.[dev]'`, full `verify_batch10_core "$TESTED"`) | N/A | Clean before & after, isolated prefix & `src/` verified, `pip check` OK, **`1062 passed, 25 skipped, 186 subtests passed`** (`1091.26s`), `ruff`/`mypy`/`bandit`/both witness commands/both chart commands/both `-O` controls all passed |
| Separate SagePod 9-file archive replay (`REV=b0d8ccf`) | N/A | **Unavailable** (`pod_sagepod` / `sagepod` container status `Exited`, not running; recorded separately from failure; `src/` untouched) |

*(Core and optional totals overlap and are kept strictly separate.)*

---

## 6. Hosted CI status, limitations, and open questions

- **Hosted GitHub Actions by exact SHA:**
  - Prior Batch 9 report `e3e51cb0251661728e793d60e2d0eea2880670df` passed all 7 jobs in Actions run `51275804385` (per Batch 9 review).
  - Batch 10 `TESTED` (`b0d8ccf268edb2c772644a8c2064662c20720467`) and `REPORT` are **unchecked / pending on push** (no separate push runs expected for intermediate commits pushed together with `REPORT`).
- **Qualifications and limitations:**
  - Local WSL2 verification covers `Python 3.13.5` only (`Python 3.10–3.12` are covered by hosted CI).
  - `pod_sagepod` (`sagepod` container) remained stopped (`Exited`) during this session; `pod_sagequeue` (`sagemath`, Sage 10.7) is a separate container and was intentionally not substituted.
  - The two filtration-six incoming tables do not construct outgoing matrices, so they do not assert that $[p]$ and $[R^2 A]$ span all of $E_2^{33,6}(S^{14})$.
- **Open questions / blockers:** None. Ready for coordinator review before any Batch 11.
