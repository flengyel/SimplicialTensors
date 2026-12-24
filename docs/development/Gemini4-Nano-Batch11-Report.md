# Gemini 4 Nano · Batch 11 Evidence Report

24 December 2026 · Debian WSL2 · `flengyel/SimplicialTensors` · `main`

## Executive mathematical result and scope

On the $E_2$ page of the unstable mod-two Adams spectral sequence for $S^{14}$, the connecting class $[p] = [\Theta_{15} G] \in E_2^{33,6}(S^{14})$ ($p = d(S_{15} E^2 G)$, $13$ terms) is **annihilated by left multiplication by $h_0$ and generates a right cyclic $\mathbb F_2[r]$-submodule of length three**:

$$
L_0[p] = 0, \qquad R[p] \ne 0, \qquad R^2[p] \ne 0, \qquad R^3[p] = 0, \qquad \mathbb F_2[r] \cdot [p] \cong \mathbb F_2[r]/(r^3).
$$

- **Why left and right actions differ (derivation $D$ and homotopy $J_n$):** On the free associative $\mathbb F_2$-algebra, the derivation $D(1) = 0, D\lambda_i = \lambda_{i+1}$ preserves the straightening ideal ($D\rho_{a,e} = \rho_{a,e+1} + \rho_{a+1,e-2}$ for $e \ge 2$, and $D\rho_{a,e} = \rho_{a,e+1}$ for $e \in \{0, 1\}$), satisfies $dD + Dd = L_0 + R$, maps $C_N(s, f) \to C_{N+1}(s+1, f)$ with $H_{N+1} D = E^2 H_N$ ($N \ge 2$), and gives $(L_0 + R)[x] = P_{N+1} E^2 H_N[x]$ on $S^N$ (one suspension always suffices and is necessary at $x = (1)$ on $S^2$). For $n \ge 3$ on $C_{2n-3}(s, f)$ with $\epsilon = (n - 2) \bmod 2$, $\Theta_n = (d S_n + S_n d) E^2$, $A_n = S_n E^2$, $B_n = S_n E D$, the homotopy $J_n = D\Theta_n + \epsilon(R A_n + d B_n + B_n d)$ satisfies $H_n J_n = 0$ (landing in $C_{n-1}$) and $d J_n + J_n d = L_0 \Theta_n + (1 + \epsilon) R \Theta_n$, giving $L_0 P_n E^2 = 0$ for odd $n$ and $L_0 P_n E^2 = R P_n E^2$ for even $n$ (preserving the $E^2$ restriction). At $n = 15$, $J_{15} G \in C_{14}(34, 6)$ ($18$ terms) has $H_{15}(J_{15} G) = 0$ and $d(J_{15} G) = L_0 p$ ($29$ terms), extending along the right module via $d(R^k J_{15} G) = L_0(R^k p)$.
- **Full $E_2$ groups in filtrations 6–8 on $S^{14}$:** Exact sparse $\mathbb F_2$ computation yields $\dim E_2^{33,6}(S^{14}) = 3$, $\dim E_2^{33,7}(S^{14}) = 3$, and $\dim E_2^{33,8}(S^{14}) = 1$. In filtration $6$, the independent pair $[p], [R^2 A]$ raises the incoming rank $4{,}727 \to 4{,}728 \to 4{,}729$ and does **not** span. In filtration $7$, $R[p]$ is detected both by the pullback $S_{14}(\ell_{R^2 G})$ and by direct sparse elimination ($41$-term detector verified against all $25{,}193$ incoming columns). In filtration $8$, although $H_{14}(R^2 p) = R^2 L_0 G = d(R^2 DG + Y)$ is a boundary on $S^{27}$ (which does **not** decide $[R^2 p]$), a $520$-term sparse detector annihilates all $91{,}441$ incoming columns of $C_{14}(33, 8)$ and takes value $1$ on $R^2 p$. In filtration $9$, $K = A_{15}(R^3 G) + d(A_{15} Y) \in C_{14}(34, 8)$ ($109$ terms, built from a $43$-term primitive $Y \in C_{27}(21, 6)$ with $dY = R^3 G$) has $H_{15} K = 0$ and $dK = R^3 p$. Because $[p], R[p], R^2[p]$ are nonzero in distinct filtrations $6, 7, 8$, they are linearly independent over $\mathbb F_2$.
- **Distinction between proved $E_2$ and exported $d_2$:** On Baer's pinned `E2_76.csv`, the class `14_34_6_0` carries `drinfo=2, drtarget=14_33_8`, and both `14_34_6_0` and `14_33_8` are absent on `E3`–`E8` (with `14_33_7_0.h0target` and `29_20_6.P` becoming blank on `E3`–`E8`). Our independent calculation proves $E_2^{33,8}(S^{14}) = \langle R^2[p] \rangle$ of dimension $1$, so **given** that exported differential, its unique nonzero target class is $R^2[p]$. The chart export supplies the $d_2$ differential itself; no chain identification from a suffix, independent proof of $d_2$, hidden extension, homotopy order, or priority claim follows, and the topological extension argument in [unstable_sphere_groups_at_two.md](../research/unstable_sphere_groups_at_two.md#splitting-the-extension-on-the-16-sphere) remains separate.

---

## 1. Revisions, environment, and topic commits

- **Assignment:** [Gemini4-Nano-Batch11.md](Gemini4-Nano-Batch11.md) (verified byte-for-byte against `$BASE:docs/development/Gemini4-Nano-Batch11.md`)
- **Prior review:** [Gemini4-Nano-Batch10-Review.md](Gemini4-Nano-Batch10-Review.md)
- **Prior Batch 10 report (preserved untouched):** `44e9d90be091355fe31d038c83a60a45d6503f16` ([Gemini4-Nano-Batch10-Report.md](Gemini4-Nano-Batch10-Report.md))
- **Baseline (`BASE`):** `6b6fe3fbf63275f693f7890585c5e1fa4f43ee89` (sole intervening commit after `44e9d90`: Batch 10 review + Batch 11 assignment; `origin` verified `git@github.com:flengyel/SimplicialTensors.git`)
- **Final tested implementation (`TESTED`):** `6dd9f3ce6ad720953c00e9a2ef0e0d80f5cc7482`
- **Report commit (`REPORT`):** committed alone directly on top of `TESTED` (full SHA relayed after commit, push, and byte-for-byte remote readback).

### Host, core, optional, and SagePod versions (Debian WSL2)

| Component | Version / details |
| --- | --- |
| OS / Kernel | Debian GNU/Linux 13 (trixie), `Linux 6.6.87.2-microsoft-standard-WSL2 x86_64` |
| Core `.venv` Python & runtime | `Python 3.13.5`, `numpy 2.5.5`, `scipy 1.18.1`, `sympy 1.14.0`, `SimplicialTensors 0.1.0` (editable from `src/`, verified free of `dask`, `networkx`, `sage`) |
| Core `.venv` dev tools | `pytest 9.2.0`, `ruff 0.17.8`, `mypy 2.5.0`, `bandit 1.9.4` |
| Optional isolated env packages | `dask 2026.11.0` (`dask[bag]`), `networkx 3.7` |
| Separate SagePod container | `sagepod` (`localhost/sagepod-sagemath:10.10-pycryptosat`, pod `pod_sagepod`): `SageMath 10.10` (Release Date `2026-09-28`), `Python 3.13.5`, `NumPy 2.4.4`, `SciPy 1.17.1`, `SymPy 1.14.0`, `pytest 9.0.2` |

### Batch 11 topic commits (`BASE..TESTED`: 3 commits, 4 allowed files, `+1723/-87`; 0 changes to `src/`, benchmark code/tests, other experiments/tests, packaging, CI, manuscripts, notebooks, research notes, generated results, or earlier handoffs)

| # | Full Git SHA | Sole parent SHA | Subject | Files & diffstat |
| --- | --- | --- | --- | --- |
| 1 | `3c30077aa5082259ae9c8e1f478969878cc32cec` | `6b6fe3fbf63275f693f7890585c5e1fa4f43ee89` | Clarify benchmark validation modes and zero-cap Smith cases | `docs/experiments/integer_linalg_benchmarks.md` (`+56/-22`) |
| 2 | `c829579f6f1bf44301302c885a52bb582aa9a96c` | `3c30077aa5082259ae9c8e1f478969878cc32cec` | Add derivation D, homotopy J_n, sparse product solver, and strict chart checks | `experiments/sphere_adams_comparison.py`, `tests/test_sphere_adams_comparison.py` (`+1578/-55`) |
| 3 (`TESTED`) | `6dd9f3ce6ad720953c00e9a2ef0e0d80f5cc7482` | `c829579f6f1bf44301302c885a52bb582aa9a96c` | Document connecting-map fix, derivation D, homotopy J_n, and S14 product witnesses | `docs/experiments/sphere_adams_comparison.md` (`+89/-10`) |

`git diff --check 6b6fe3fbf63275f693f7890585c5e1fa4f43ee89 6dd9f3ce6ad720953c00e9a2ef0e0d80f5cc7482` exited `0`. File SHA-256 at `TESTED`:
- `experiments/sphere_adams_comparison.py`: `9783b0d6dec374ee7552983383db8ed3e2b4141022701bfff0234f83189490d4`
- `tests/test_sphere_adams_comparison.py`: `ec19d147ba97fcdc6c7c5070c37ec51a733e27b5c518403c30eb34677e6a1567`
- `docs/experiments/sphere_adams_comparison.md`: `a89879f7eb393b748d035d8aa7f71e16f3d9e7f680af569351f7f01f25720944`
- `docs/experiments/integer_linalg_benchmarks.md`: `3784ba6e0d75648a8a49bc3ce63a37258c365cbafee9b9a6772fdeaa1b36ef12`

---

## 2. Batch 10 review findings reproduced on `BASE` and closed on `TESTED` (§2)

1. **Connecting-map proof fix (§2.1):**
   - *Reproduced on `BASE` and regressed on `TESTED`:* On both the 69-term $W$ and the 62-term $W' = W + d(S_{15} L)$, $a = H_{15} W + RT$ is a cycle, $U = W + S_{15}(RT)$ lifts $a$ with $dU = RZ$ and $H_{15}(dU) = 0$ as a chain, while adding the erroneous extra $dW$ inside the bracket gives $H_{15}(dU + dW) = R^2 u = (5, 7, 7, 0, 0) \ne 0$ as a chain.
   - *Closed:* Corrected the proof in `docs/experiments/sphere_adams_comparison.md` (proving lift and representative independence via $U' + U + d(Sh) \in C_{14}$, removing the extra $dW$, separating cycles from primitives, and distinguishing two evaluations of one detector from a dual basis) and added regression checks in `verify_s15_lifting_obstruction` and `test_connecting_map_proof_regression_and_operator_domains`.
2. **Explicit operator validation domains (§2.2):**
   - Hardened `suspend_chain`, `hopf_map`, `hopf_section`, `derivation_D(..., sphere=...)`, `theta_map`, `operator_A`, `operator_B`, and `homotopy_J` to check raw coordinate types, adjacency ($i_{k+1} \le 2 i_k$), and sphere first-index bounds **before** XOR cancellation (rejecting e.g. `suspend_chain([(2,5)] * 2, 16)` and `hopf_map(16, [(15,31)])`), while documenting formal product/straightening preconditions (`right_h0`, `left_h0`, `lambda_differential`, `derivation_D_free`, `derivation_D(..., sphere=None)`) and preserving zeros, legitimate duplicates, and the unit `()`.
3. **Full retained-row revalidation and strict `targets` (§2.3):**
   - *Reproduced on `BASE`:* Mutating page 4 after parsing—changing `15_31_13_0` filtration `13 -> 99`, changing `10_33_6` stem `33 -> 500`, and changing a dictionary key independently of `row["name"]`—all three escaped full comparison on `BASE`; and `targets({"h0target": ";"}, "h0target")` returned `()` while `targets({"h0target": "a;;b"}, "h0target")` returned `('a', 'b')`.
   - *Closed on `TESTED`:* `validate_retained_charts` revalidates every retained row on every page (**15,220** distinct rows) against its dictionary key and three numeric columns at comparison entry (`verify_all_charts` and each chart checker); `targets` returns `()` only for literal `""` and raises `ValueError` on `";"` or any empty list component while preserving genuine multiple targets.
4. **Benchmark guide prose (§2.4):**
   - Updated `docs/experiments/integer_linalg_benchmarks.md` only (zero benchmark code/test changes): separated checks common to all completed records from growth/probe measurements, probe limits & RSS, and timing samples/scope/repetition verdicts; documented cap-zero `smith_normal_form` on `empty_0x3` (`peaks.left == 0` sampled zero requiring $m = 0$, `peaks.right == 1`) and `zero_3x4` (`peaks.left == 1`, `peaks.right == null` unobserved); preserved absent vs unobserved vs sampled zero.

---

## 3. Derivation $D$, homotopy $J_n$, sparse ranks, witnesses, and negative controls (§§3–5)

### Derivation $D$ and homotopy $J_n$ checks

| Check | Domain / Grid | Distinct items verified | Result |
| --- | --- | ---: | --- |
| Free descent $D\rho_{a,e} = \rho_{a,e+1} + \rho_{a+1,e-2}$ before reduction | $0 \le a \le 20, 0 \le e \le 40$ (plus $D(1)=0$, zero relation $(a,2a+1)=0$) | 861 pairs | Passed |
| Generator commutator $dD + Dd = L_0 + R$ & explicit binomial formula | $0 \le i \le 100$ ($i = 0$ checked separately) | 101 generators | Passed |
| Unstable domain $D: C_N \to C_{N+1}$, $H_{N+1} D = E^2 H_N$, $L_0$ bound, $dD + Dd = E(L_0 + R)$ | $2 \le N \le 15, 0 \le s \le 8, 0 \le f \le 3$ | 1,205 words | Passed |
| Unstable domain checks on $C_{27}(20, 4)$ and $C_{14}(33, 6)$ | $C_{27}(20, 4)$ (ordinary + full); $C_{14}(33, 6)$ (`--verify-products`) | 362 + 22,378 words | Passed |
| Necessity of one suspension at $x = (1)$ on $S^2$ | $d(1)=0, L_0(1)=0, R(1)=(1,0)$, $C_2(2,1)=0$, $D(1)=(2), d(2)=(1,0)$ | Direct | Passed |
| Homotopy $H_n J_n = 0$ and $d J_n + J_n d = L_0\Theta_n + (1+\epsilon)R\Theta_n$ | $3 \le n \le 16, 0 \le s \le 8, 0 \le f \le 3$ & $C_{27}(20, 4)$ (incl. noncycles) | 1,355 + 362 words | Passed |
| Missing $B_n d$ negative control | $n = 3, g = (2)$: $H_3(J_3^{\text{no } B_3 d}(2)) = D d(2) = (1,1)+(2,0) \ne 0$ | Direct | Rejected domain test as required |

### Exact sparse $\mathbb F_2$ acceptance table (`python -m experiments.sphere_adams_comparison --verify-products`)

Every row verified basis membership and $D_+ D_- = 0$ on **every** source word, eliminated sparsely by largest index, discarded pivots after each map, and bounded `d1`/`reduce_word` caches. All six dimensions matched `E2_76.csv` numeric multiplicities in the combined `--verify-products "$charts"` replay.

| $(N, s, f)$ | Source, middle, target | Incoming, outgoing | $\dim E_2$ | Augmented rank | `E2_76.csv` numeric count |
| --- | --- | ---: | ---: | --- | ---: |
| `(27, 21, 4)` | 105, 414, 1,124 | 90, 324 | 0 | $DG + Q \to 90$ | 0 |
| `(27, 20, 6)` | 1,338, 2,879, 4,885 | 968, 1,910 | 1 | $R^2 G \to 969$ | 1 |
| `(27, 20, 7)` | 3,557, 6,337, 9,097 | 2,400, 3,937 | 0 | $R^3 G \to 2,400$ | 0 |
| `(14, 33, 6)` | 5,590, 22,378, 67,513 | 4,727, 17,648 | 3 | $p \to 4,728$, then $R^2 A \to 4,729$ | 3 |
| `(14, 33, 7)` | 25,193, 78,774, 197,074 | 20,031, 58,740 | 3 | $Rp \to 20,032$ | 3 |
| `(14, 33, 8)` | 91,441, 236,584, 507,692 | 68,798, 167,785 | 1 | $R^2 p \to 68,799$ | 1 |

### Reproducible witness chains, primitives, and detector pairings

All supports below are deterministically regenerated by `python -m experiments.sphere_adams_comparison --verify-products`:

- **$DG \in C_{27}(21, 4)$ ($16$ terms, $d(DG) = L_0 G + RG$, distinct from the $16$-term Batch 10 $Q$):**
  `[(3, 5, 9, 4), (3, 5, 10, 3), (3, 6, 9, 3), (4, 5, 9, 3), (5, 3, 5, 8), (5, 3, 6, 7), (5, 4, 5, 7), (5, 9, 3, 4), (5, 9, 4, 3), (5, 10, 3, 3), (6, 3, 5, 7), (6, 6, 5, 4), (6, 6, 6, 3), (6, 7, 5, 3), (6, 9, 3, 3), (7, 6, 5, 3)]`
- **$DG + Q \in C_{27}(21, 4)$ ($4$ terms, $= d((6, 9, 7) + (14, 5, 3))$):**
  `[(3, 6, 5, 7), (5, 8, 5, 3), (6, 7, 5, 3), (7, 6, 5, 3)]`
- **$Dp \in C_{15}(34, 6)$:** $71$ terms (printed in full by `--verify-products`).
- **$J_{15} G \in C_{14}(34, 6)$ ($18$ terms, $H_{15}(J_{15} G) = 0$, $d(J_{15} G) = L_0 p$ of $29$ terms):**
  `[(7, 7, 3, 5, 9, 3), (7, 7, 5, 3, 5, 7), (7, 7, 5, 9, 3, 3), (7, 7, 6, 6, 5, 3), (8, 6, 3, 5, 9, 3), (8, 6, 5, 3, 5, 7), (8, 6, 5, 9, 3, 3), (8, 6, 6, 6, 5, 3), (11, 3, 3, 5, 9, 3), (11, 3, 5, 3, 5, 7), (11, 3, 5, 9, 3, 3), (11, 3, 6, 6, 5, 3), (12, 2, 3, 5, 9, 3), (12, 3, 5, 6, 5, 3), (13, 3, 3, 3, 5, 7), (13, 3, 4, 6, 5, 3), (13, 3, 5, 7, 3, 3), (13, 4, 3, 6, 5, 3)]`
- **$Y \in C_{27}(21, 6)$ ($43$ terms, $dY = R^3 G$):**
  `[(3, 5, 7, 2, 2, 2), (3, 5, 7, 2, 4, 0), (3, 5, 7, 4, 1, 1), (3, 5, 9, 1, 1, 2), (3, 5, 9, 2, 2, 0), (3, 5, 9, 4, 0, 0), (5, 3, 3, 2, 4, 4), (5, 3, 3, 3, 3, 4), (5, 3, 3, 3, 4, 3), (5, 3, 3, 3, 5, 2), (5, 3, 3, 4, 5, 1), (5, 3, 3, 4, 6, 0), (5, 3, 3, 5, 3, 2), (5, 3, 3, 6, 2, 2), (5, 3, 3, 6, 4, 0), (5, 3, 4, 7, 1, 1), (5, 3, 5, 2, 2, 4), (5, 3, 5, 3, 2, 3), (5, 3, 5, 3, 3, 2), (5, 3, 5, 4, 2, 2), (5, 3, 5, 4, 4, 0), (5, 3, 5, 5, 1, 2), (5, 3, 5, 6, 2, 0), (5, 3, 5, 8, 0, 0), (5, 3, 6, 2, 2, 3), (5, 3, 6, 4, 2, 1), (5, 3, 6, 5, 1, 1), (5, 9, 3, 1, 1, 2), (5, 9, 3, 2, 2, 0), (5, 9, 3, 4, 0, 0), (6, 5, 3, 1, 2, 4), (6, 5, 3, 2, 2, 3), (6, 5, 3, 2, 4, 1), (6, 5, 3, 4, 2, 1), (6, 5, 4, 2, 2, 2), (6, 5, 4, 2, 4, 0), (6, 5, 4, 4, 1, 1), (6, 6, 3, 2, 2, 2), (6, 6, 3, 2, 4, 0), (6, 6, 3, 4, 1, 1), (6, 6, 5, 1, 1, 2), (6, 6, 5, 2, 2, 0), (6, 6, 5, 4, 0, 0)]`
- **$R^2 DG + Y \in C_{27}(21, 6)$:** $51$ terms, $d(R^2 DG + Y) = H_{14}(R^2 p) = R^2 L_0 G$ (does **not** decide $[R^2 p]$).
- **$K = A_{15}(R^3 G) + d(A_{15} Y) \in C_{14}(34, 8)$:** $109$ terms, $H_{15} K = 0$, $dK = R^3 p$ (printed in full by `--verify-products`).
- **Sparse detectors (each independently verified against EVERY original unreduced incoming column):**
  - $\ell_{R^2 G}$ on $C_{27}(20, 6)$: **$41$ terms**, annihilates all $1{,}338$ incoming columns, pairs $1$ with both $R^2 G$ and $R L_0 G = H_{14}(Rp)$ (which differ by $d(R DG)$).
  - Pullback $S_{14}(\ell_{R^2 G})$ and direct sparse detector $\ell_{Rp}$ on $C_{14}(33, 7)$: identical **$41$-term** support, annihilates all $25{,}193$ incoming columns, pairs $1$ with $Rp$.
  - Direct sparse detector $\ell_{R^2 p}$ on $C_{14}(33, 8)$: **$520$-term** support (reproduced verbatim by `--verify-products`), annihilates all $91{,}441$ incoming columns, pairs $1$ with $R^2 p$.

### Negative controls and cross-checks (+6 new offline tests in `tests/test_sphere_adams_comparison.py`, 32 total)

1. `test_connecting_map_proof_regression_and_operator_domains`: $H(dU) = 0$ vs $H(dU + dW) = R^2 u$ on $W$ and $W'$, lift/representative independence, and pre-cancellation domain validation on `suspend_chain`, `hopf_map`, `derivation_D`, `theta_map`, `operator_A`, `operator_B`, `homotopy_J` while preserving zeros, duplicates, and `()`.
2. `test_derivation_D_identities_and_suspension_necessity`: free descent (`861` pairs), generator commutator (`101`), unstable domains (`1,205` + `362`), and suspension necessity at $x = (1)$ on $S^2$.
3. `test_homotopy_J_identities_and_missing_bd_negative_control`: `1,355` + `362` words, both parities ($n = 15$ and $n = 4$), and missing $B_3 d$ failing $H_3 J_3 = 0$ at $g = (2)$.
4. `test_sparse_engine_cross_check_direct_witnesses_and_negative_controls`: cross-checks sparse ranks, composites, and detectors against bitmask `compute_lambda_e2` on six smaller rows; verifies direct witnesses; tests all six §5 negative controls (wrong domain, changed primitives, detector hitting a boundary, dependent/boundary vector, conflating $DG$ with $Q$, and zero Hopf class not implying vanishing).
5. `test_strict_targets_retained_row_revalidation_and_s14_products_charts`: strict `targets` (rejecting lone `";"` and empty list components), distinct parsed vs retained counts, all three page-4 post-parse mutations (`15_31_13_0` filtration `13 -> 99`, `10_33_6` stem `33 -> 500`, dict key mismatch), and offline mutations of every §6 field, blank, absence, reused page-2 target, and `E2` multiplicity.
6. `test_verify_products_optimize_rejection`: `-O` refuses `--verify-products` nonzero without success output.

---

## 4. Pinned Adams chart counts by stage and §6 verification

Pinned files (`jfbaer/adams-ehp@765bf2f13b8022a7e3c016ba419d778b9a8901df`, `E2_76.csv`–`E8_76.csv`) matched all 7 Git blob SHA-1 digests (`e14fb986...` through `dcc02e07...`) before parsing those exact bytes:

| Stage | `E2` | `E3` | `E4` | `E5` | `E6` | `E7` | `E8` | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Distinct parsed rows checked (`read_chart`) | 103,460 | 71,068 | 62,070 | 56,370 | 56,364 | 56,364 | 56,364 | **462,060** |
| Distinct retained rows revalidated at entry (`validate_retained_charts`) | 3,049 | 2,209 | 2,086 | 1,969 | 1,969 | 1,969 | 1,969 | **15,220** |

Zero retained rows contained malformed semicolon targets. All 91 prior checks and all 11 new §6 checks passed across `E2`–`E8`, including `14_34_6_0` (`drinfo=2, drtarget=14_33_8`) on `E2`, `14_33_7_0.h0target=14_33_8` and `29_20_6.P=14_33_8` on `E2` becoming blank on `E3`–`E8`, and absence of both `14_34_6_0` and `14_33_8` on `E3`–`E8`.

---

## 5. Serial verification matrix (`BASE` vs `TESTED`) (§7)

All checks ran **serially** with `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1`, `unset PYTHONPATH PYTHONHOME`, and clean `git status` verified before and after every run. No interruptions or cancelled verification runs occurred. Core, optional, and SagePod totals overlap and are kept strictly separate.

| Environment & command | `BASE` (`6b6fe3f`) | `TESTED` (`6dd9f3c`) |
| --- | --- | --- |
| Core `.venv` (`verify_batch11_core`: isolated prefix/`src` check, `pip check`, `pytest -o addopts='' -q -ra`) | **`1062 passed, 25 skipped, 186 subtests passed`** (`1351.36s`) | **`1068 passed, 25 skipped, 186 subtests passed`** (`1197.73s`; +6 new sphere tests; exact same 25 skips: 18 `sage.all`, 2 `dask`, 5 `networkx`) |
| `ruff check src tests --select F,E9` & `ruff check experiments/integer_linalg_benchmarks.py experiments/sphere_adams_comparison.py --select F,E9` | Exit `0` (both) | Exit `0` (both) |
| `mypy --ignore-missing-imports src/simplicial_tensors` & `bandit -q -r src/simplicial_tensors -ll` | Exit `0` (30 files, 0 findings) | Exit `0` (30 files, 0 findings) |
| Offline witness commands (`--print-witnesses`, `--print-lifting-witnesses`, and `--verify-products` on `TESTED`) | Both `BASE` modes exit `0` | All three exit `0` (`--verify-products` offline completed in `5m1s`, peak RSS `~706 MiB`) |
| Real charts (file & `-m`) + `-O` controls (file & module) | Both passed; both `-O` exited `1` with `'needs assertions'`, no success output | Both passed; both `-O` exited `1` with `'needs assertions'`, no success output |
| Separate optional dev env (`-e '.[dev]' 'dask[bag]' networkx`, 4-file selection `-k 'not test_weight_256'`) | **`60 passed, 2 deselected`** (`208.30s`, 0 skips) | **`60 passed, 2 deselected`** (`129.60s`, 0 skips) |
| Fresh wheel (`pip wheel --no-deps`), size & SHA-256 | `116,461` bytes, `981e72c5ec39353d82991e2f1f1e349f5e0256ea048ab3da7c5a5dc28f78f7b5` | `116,461` bytes, `bfada6665e964a6b3423f0ba7d08f0b098894814b7d12c3606fce35aac7ee1ce` |
| Isolated core wheel (`pip check`, `python -I wheel_smoke.py --mode core`, negative `--mode optional`) | Exit `0`; negative exited `1` (`dask=False, networkx=False`) | Exit `0`; negative exited `1` (`dask=False, networkx=False`) |
| Isolated optional wheel (`pip check`, `python -I wheel_smoke.py --mode optional`, negative `--mode core`, `horn_map_reduce`) | Exit `0`; negative exited `1` (`dask=True, networkx=True`); **`144`** missing indices | Exit `0`; negative exited `1` (`dask=True, networkx=True`); **`144`** missing indices |
| Clean detached worktree replay at `TESTED` (fresh `.venv`, `pip install -e '.[dev]'`, `verify_batch11_core "$TESTED"` + `--verify-products "$charts"`) | N/A | Clean before & after, isolated prefix & `src/` verified, `pip check` OK, **`1068 passed, 25 skipped, 186 subtests passed`** (`772.08s`), `ruff`/`mypy`/`bandit`/all 3 witness commands/both chart runs/both `-O` controls + combined `--verify-products "$charts"` all passed |
| Separate nine-file SagePod archive replay (`REV=6dd9f3c`, container `sagepod`, `/sage/sage -python -m pytest -p no:faulthandler -o addopts="" -q -ra`, `PYTHONFAULTHANDLER` unset & `PYTHONPATH="$work/src:$work"` inside container only) | N/A | **`250 passed, 0 skipped, 0 failed`** (`60.63s`, exit `0`; `SageMath 10.10`, `Python 3.13.5`, `NumPy 2.4.4`, `SciPy 1.17.1`, `SymPy 1.14.0`, `pytest 9.0.2`) |
| Draft/final report doc & metadata check (`pytest -o addopts='' -q tests/test_documentation_links.py tests/test_package_metadata.py`) | N/A | **`10 passed`** (`3.64s` with draft present; rerun on final text before commit) |

---

## 6. Hosted CI status, limitations, and open questions

- **Hosted GitHub Actions by exact SHA (queried via GitHub REST API before push):**
  - Prior Batch 10 `REPORT` (`44e9d90be091355fe31d038c83a60a45d6503f16`): Actions run `51439800478` (`completed`, `success`).
  - Batch 11 `BASE` (`6b6fe3fbf63275f693f7890585c5e1fa4f43ee89`): Actions run `51456966036` (`completed`, `success`).
  - Batch 11 `TESTED` (`6dd9f3ce6ad720953c00e9a2ef0e0d80f5cc7482`) and `REPORT`: **absent before push / pending upon push** (intermediate topic commits pushed together with `REPORT` do not trigger separate push runs).
- **Qualifications and limitations:**
  - Local WSL2 verification runs `Python 3.13.5` only (`Python 3.10–3.12` remain verified by hosted CI).
  - Our independent lambda-algebra calculation determines $E_2$ groups, maps, and products; the $d_2$ differential `14_34_6_0 -> 14_33_8` is read from Baer's pinned `E2_76.csv` export and not independently proved here.
  - No chain representative is inferred from a CSV label/suffix, and no homotopy-group order, hidden extension, or priority claim is deduced from $E_2$ alone.
- **Open questions / blockers:** None. Stopping for coordinator review before Batch 12.
