# Gemini 4 Nano · Batch 14 · Verification and Evidence Report

**Summary of mathematical results (algebraic $E_2$ over $F = \mathbb F_2$).**

1. **Right-section flag criterion (§3):** For a degree-zero exact sequence $0 \to K \to V \xrightarrow{q} I \to 0$ over $\mathcal A = F[\ell, r]/(\ell^2 + \ell r)$ ($\ell|_K = r_K$, induced $\ell_I = 0$) with finite-dimensional nilpotent $F[r]$-modules $K, I$, let $P_d(J) = (J[r^d] + rJ)/rJ$ ($P_0 = 0$), $S_d(J) = J[r] \cap r^{d-1} J$, and $\delta_d^J : P_d(J)/P_{d-1}(J) \xrightarrow{\sim} S_d(J)/S_{d+1}(J)$ (induced by $r^{d-1}$, degree $d - 1$). A right ($F[r]$-linear) section exists **if and only if** $\beta P_d(I) \subseteq P_d(K)$, $\gamma S_d(I) \subseteq S_d(K)$, and $\delta_d^K \beta_d = \gamma_d \delta_d^I$ for all $d \ge 1$ (both graded and ungraded). When $\beta = 0$ (left-split), right splitting is equivalent to the **strict** socle flag condition $\gamma S_d(I) \subseteq S_{d+1}(K)$ for all $d \ge 1$, and a common section exists iff $\gamma = 0$.
2. **Left-split normal form up to end isomorphisms (§4):** When $\beta = 0$, allowing automorphisms of both $I$ and $K$ classifies exact sequences up to commuting diagrams of isomorphisms (not arbitrary middle modules with maps forgotten) by a partial matching of string endpoints with multiplicities $m_{d, e} = \rho_{d, e} - \rho_{d+1, e} - \rho_{d, e-1} + \rho_{d+1, e-1}$ (per source socle degree $h$ in the graded case), where $\rho_{d, e} = \operatorname{rank}(S_d(I) \xrightarrow{\gamma} S_1(K) \to S_1(K)/S_{e+1}(K))$. Each matched pair gives an indecomposable (even ungraded) block $M_{d, e} \cong (F[\ell, T]/(\ell T, \ell^e, T^{d+1}))^*$ ($T = \ell + r$, one-dimensional common socle $F \cdot 1^*$), which has a left section always, a right section iff $e > d$ (via $w + r^{e-1-d} y$), and never a common section.
3. **Five proper tails on $S^8$ and $S^{16}$ and explicit algebraic isomorphism $M_{2, 3}(+3) \cong M$ (§5):** On $S^4, S^8, S^{16}$ with $m = N/2 - 1$, $s = N - 1 + m$, $A_N = (N - 1, m)$, $Y_N = L A_N$, and $v_N = (m)$ on $S^{2N-1}$ (regraded to degree $2$), all three homology classes have exact right length $D = 1, 3, 4$ across all $25$ verified bidegrees (checking $D_+ D_- = 0$ on every original incoming column). The Hopf submodule $W = F[r] a \oplus F[r] y$ maps onto $I = F[r] v$ with $(\beta, \gamma) = (1, 1)$ (right-split via $a$, not left-split). Taking the inverse image of $r^j I$ inside $W$ ($1 \le j < D$) yields exactly **five proper tails** $M_{D - j, D}$ with $(d, e) = (2, 3), (1, 3)$ on $S^8$ and $(3, 4), (2, 4), (1, 4)$ on $S^{16}$ (none on $S^4$): each has $\beta = 0$, nonzero $\gamma$ (from $U = P_{N+1} E^2$, precluding a common section even on the ambient inverse image), and separate left and right sections. Shifting all degrees of the $S^8$ tail $j = 1$ ($M_{2, 3}$ in $E_2^{10, 3..5}(S^8)$) by $+3$ gives an explicit isomorphism of graded $\mathcal A$-extensions onto the stem-33 summand $M \subset E_2^{33, 6..8}(S^{14})$ ($w \mapsto x = [p]$, $y \mapsto [c]$, $r^2 y \mapsto t = [R^2 p]$), and $T = \ell + r$ identifies $M_{2, 3}^* \cong F[\ell, T]/(\ell T, \ell^3, T^3)$ with $B = F[\ell, r]/(\ell^2 + \ell r, r^3, \ell r^2)$. This is an algebraic isomorphism on $E_2$; no geometric identification, extrapolation, hidden homotopy extension, or topological differential is asserted.

Full self-contained proofs of §§2–5 live in [sphere_adams_comparison.md](../experiments/sphere_adams_comparison.md).

---

## 1. Revisions, Intervening Remote Commits, Topic Commits, and Scope

While Batch 14 was running locally on `BASE=ad7bb32ae870fd2a28540cecb57b883d384bd4f9`, `origin/main` advanced by four disjoint commits (`69a31cf`, `f0c1c2c`, `0f7e27d`, `15b1e2f`, adding `tex/HopfTowers/*`, updating kernel-sequence docs/tests/manuscript, and adding `tex/Amplituhedra/*`). Before pushing, the three unpushed Batch 14 topic commits (originally `e17fd04b`, `ac58aae4`, `ae12d5f3`) were cleanly rebased onto `origin/main` (`15b1e2f18edaee01c9c965df68c42aa48682d55b`) with zero conflicts, preserving all intervening work untouched and keeping all three Batch 14 implementation/test/guide files byte-for-byte identical to the pre-rebase verified tree `ae12d5f3`. Affected checks (`pip check`, `ruff`, `mypy`, `bandit`, `tests/test_documentation_links.py`, `tests/test_package_metadata.py`, `tests/test_kernel_sequences.py`, `--verify-flags`, and the nine-file SagePod archive replay) were then refreshed directly on the rebased `TESTED` SHA `bff1fefd`.

| Label | Full commit SHA | Parent SHA | Scope / changed paths |
| --- | --- | --- | --- |
| Prior report (Batch 13) | `3f17b6bd98d751ddb7b5b4d29bf35339d6d107f2` | `addd9ed3170b4898e06b8d897e591521c48c804b` | `docs/development/Gemini4-Nano-Batch13-Report.md` |
| `BASE` (assigned) | `ad7bb32ae870fd2a28540cecb57b883d384bd4f9` | `3f17b6bd98d751ddb7b5b4d29bf35339d6d107f2` | `docs/development/Gemini4-Nano-Batch13-Review.md`, `docs/development/Gemini4-Nano-Batch14.md` |
| Intervening remote 1 | `69a31cf9e52026cefdff2e4323d52d9e7a00ab6a` | `ad7bb32ae870fd2a28540cecb57b883d384bd4f9` | `tex/HopfTowers/*` (preserved untouched) |
| Intervening remote 2 | `f0c1c2c2dbb8c3b320ad05c845f822237044ea62` | `69a31cf9e52026cefdff2e4323d52d9e7a00ab6a` | `docs/api/kernel_sequences.md`, `docs/experiments/three_by_three_kernels.md`, `tests/test_kernel_sequences.py`, `tex/dstm_short.*`, `tex/generated_section.tex`, `tex/submissions/dstm_v4_arxiv_source.tar.gz` (preserved untouched) |
| Intervening remote 3 | `0f7e27d1709fe23229175d7d6526920a68891397` | `f0c1c2c2dbb8c3b320ad05c845f822237044ea62` | `README.md`, `tex/README.md`, `tex/Amplituhedra/*` (preserved untouched) |
| Intervening remote 4 (`REMOTE_BASE`) | `15b1e2f18edaee01c9c965df68c42aa48682d55b` | `0f7e27d1709fe23229175d7d6526920a68891397` | `README.md`, `tex/README.md`, `tex/Amplituhedra/*` (preserved untouched) |
| Topic 1 (§2 repairs) | `fff89201260695ea03ded93df38b20217ffeff60` | `15b1e2f18edaee01c9c965df68c42aa48682d55b` | `experiments/sphere_adams_comparison.py`, `tests/test_sphere_adams_comparison.py`, `docs/experiments/sphere_adams_comparison.md` (+542/−220) |
| Topic 2 (§§3–6 code & tests) | `941d9b6ac5aa576db5e0f18ba1d04c0b43084b76` | `fff89201260695ea03ded93df38b20217ffeff60` | `experiments/sphere_adams_comparison.py`, `tests/test_sphere_adams_comparison.py` (+2811/−8) |
| Topic 3 / `TESTED` (§§3–6 guide) | `bff1fefdbea19f120d6c0782dd92889dc7bf95c7` | `941d9b6ac5aa576db5e0f18ba1d04c0b43084b76` | `docs/experiments/sphere_adams_comparison.md` (+93/−3) |

- Total `15b1e2f..bff1fefd` diff: 3 allowed files (`docs/experiments/sphere_adams_comparison.md`, `experiments/sphere_adams_comparison.py`, `tests/test_sphere_adams_comparison.py`), `+3445/−230`, `git diff --check 15b1e2f bff1fefd` clean, and `git diff ae12d5f bff1fefd -- docs/experiments/sphere_adams_comparison.md experiments/sphere_adams_comparison.py tests/test_sphere_adams_comparison.py` empty.
- Zero changes to `src/`, `tex/`, `README.md`, packaging, dependencies, CI, other experiments/tests, notebooks, research notes, or earlier reports/reviews/assignments.
- Preflight on `BASE=ad7bb32` confirmed `BASE == assigned`, zero intervening handoffs between `3f17b6b` and `BASE`, byte-for-byte `cmp` on `Gemini4-Nano-Batch14.md` and `Gemini4-Nano-Batch13-Review.md`, `.venv` ignored by `.gitignore`, two reproducible `pip install -e '.[dev]'` + `pip check`, and all 7 pinned Baer chart CSVs (`jfbaer/adams-ehp@765bf2f13b8022a7e3c016ba419d778b9a8901df`, `E2_76.csv`–`E8_76.csv`) matching their pinned Git blob SHA-1s.

---

## 2. Batch 13 Review Reproductions, Repairs, and Correction Table

All five Batch 13 review findings were reproduced on `BASE` (`ad7bb32`) before editing and closed in Topic 1 (`fff89201`, identical tree on Batch 14 paths to pre-rebase `e17fd04`), keeping [Gemini4-Nano-Batch13-Report.md](Gemini4-Nano-Batch13-Report.md) untouched.

| Batch 13 finding | Reproduced on `BASE` (`ad7bb32`) | Correction in Batch 14 (`fff89201` / `TESTED`) |
| --- | --- | --- |
| Fixed-end proof gap, inhomogeneous invariant subspace, lowering bound $B$, exposition | Guide relied on cyclic string calculation without the general two-section-change proof; line 165 wrote `$D(1) = (2)$`; stem-33 symbols and $Y$ were used before introduction; $H_{14}(R^2 p)$ equality to $0$ was stated only in homology without noting the 7-term chain boundary | Added self-contained proof in [sphere_adams_comparison.md](../experiments/sphere_adams_comparison.md) via $\mathcal A = F[u, T]/(uT)$ with section changes $h, h'$ (no finiteness/nilpotency required), naturality, Baer sum, graded version, and finite string proof with one common kernel $K$; distinguished invariant vs graded subspaces (inhomogeneous line $w + k$ in `(4, 9, 3)`); defined local lowering bound $B$ explicitly; fixed `$D\lambda_1 = \lambda_2$`; moved stem-33 application after basis/43-term $Y_{R^3 G}$ introduction; disambiguated $Y$ (4-term) vs $Y_{R^3 G}$ (43-term), $K_{R^3 p}$ (109-term primitive) vs kernel $K$, and $V_{RZ}$ (59-term primitive) vs 10-dim $V$; noted 7-term boundary $H_{14}(R^2 p) = d(R^2 DG + Y_{R^3 G})$ and closure primitives for $LC, RC$ in filtration $f + 1$ ($C_N(s+1, f+1)$) |
| Weak matrix/grading validation before section counting | `enumerate_all_section_maps` accepted degree-preserving $\ell w = k$ (`(2, 2, 0, 2, 0)`), bool/float degrees `(True, 1.0)`/`(1.0,)` (`(2, 2, 2, 2, 2)`), and hit `KeyError(0)` on nonsurjective `q = ((0,),)` | Added common validator `validate_extension_matrices` called **before** counting or computing invariants in `compute_extension_invariants_matrix` and `enumerate_all_section_maps`; enforces shapes, exact bits, surjectivity, exact-int paired gradings (degree-0 $q$, degree-1 $\ell_V, r_V, r_I$, allowing arbitrary integer shifts), commutation, $\ell^2 = \ell r$, $q\ell = 0$, $qr_V = r_I q$, $\ell = r$ on $\ker q$, and zero quotient/spaces/intermediate products; specific `ValueError` diagnostics tested for every map shift and invalid case |
| Expected bits fed matrices in four small realizations | `verify_four_small_realizations` constructed `left_2, right_2` and return fields from expected `(li, rj)` and accepted `(False, 0)` / `(0, 0.0)` | Extracted `verify_small_realization_spec` deriving `measured_lw`, `measured_rw`, and `measured_gamma` directly from verified detector pairings on $LW, RW, \Theta_{N+1}(H_N W)$, forming primitives and matrices from measured values, and validating exact-int expectations separately; forced false action `(1, 0)`, false $\beta = 1$, false $\gamma = 1$, `(False, 0)`, `(0, 0.0)` through `verify_small_realization_spec`, and verified at `(6, 7, 3)` that removing `(2, 2, 4)` from the retained submitted primitive `{(2,2,4),(4,2,2),(5,1,2)}` fails `verify_primitive_witness` against actual $RW + C$ |
| Nested cancellation trace fixture under max-pivot rule | `[{0},{0,1},{0,2},{1,2}]` produced log `[(), (), (), (2, 1)]` (creator 0 never entered) | Replaced with `[{2},{2,1},{2,0},{1,0}]` under max pivots: log `[(), (0,), (0,), (1, 2)]`, dependency `(3, (1, 2))`, expansion `_expand_sparse_trace((1, 2), log) == [2, 1]` (creator 0 enters twice and cancels mod 2); preserved $S^2$ post-trace source-swap test |
| Incomplete `--verify-module` primitive inventory | `format_s14_module_report` omitted the 10 supplementary verified primitives checked in `verify_s14_module_full` | Preserved all existing ordered lines of `--verify-module` and appended full sorted supports, spheres, bidegrees, and boundaries (all re-verified by differentiation) for all 10 supplementary primitives: $W$ (`69` terms, $C_{15}(34,5)$, $d = R^2 B$), $Q$ (`16` terms, $C_{27}(21,4)$, $d = L_0 G + RG$), $\mathrm{prim}_{DG+Q}$ (`2` terms, $C_{27}(22,3)$, $d = DG + Q$), $R DG$ (`16` terms, $C_{27}(21,5)$, $d = R L_0 G + R^2 G$), $R DA$ (`8` terms, $C_{14}(34,5)$, $d = L_0(RA) + R^2 A$), $R^2 DA$ (`8` terms, $C_{14}(34,6)$, $d = L_0(R^2 A) + R^3 A$), $R Dc$ (`220` terms, $C_{14}(34,7)$, $d = L_0(Rc) + R^2 c$), $Db + \mathrm{prim}_{Rb}$ (`142` terms, $C_{14}(34,7)$, $d = L_0 b$), $DZ + V_{RZ}$ (`67` terms, $C_{14}(34,5)$, $d = L_0 Z$), and $R^2 DA + \mathrm{prim}_{R^3 A}$ (`326` terms, $C_{14}(34,6)$, $d = L_0(R^2 A)$) |

---

## 3. Mathematical Proof Summary and Finite Algebraic Witnesses (§§3–4)

- **Flag criterion (`compute_r_flags_and_deltas`, `check_right_section_flag_criterion`, `solve_right_section_linear`):** Computes $P_d(J), S_d(J)$ in explicit top/socle bases, verifies representative ambiguity ($r^{d-1}(ry) \in S_{d+1}(J)$ for $ry \in J[r^d] \cap rJ$) and invertibility/degree $(d - 1)$ of $\delta_d^J$, checks $\beta P_d(I) \subseteq P_d(K)$, $\gamma S_d(I) \subseteq S_d(K)$, and $\delta_d^K \beta_d = \gamma_d \delta_d^I$ on actual subspaces/quotients, constructs the $r$-linear map $b : I \to K$ (degree $1$ if graded) and solves/checks the linear system for an actual right section $s : I \to V$ whenever the criterion holds (confirming inconsistency whenever it fails).
  - **Negative controls (`test_right_section_flag_criterion_counterexamples_and_linear_solver`):**
    1. Top coefficient $1 \to 2$ on $J_1 \oplus J_2$ ($\beta(g_1) = g_2, \gamma = 0$): diagonal blocks both $0$, `beta_preserves_p = False`, no right section.
    2. Socle coefficient $2 \to 1$ on $J_1 \oplus J_2$ ($\beta = 0, \gamma(r g_2) = g_1$): diagonal blocks both $0$, `gamma_preserves_s = False`, no right section.
    3. Distinct equal-rank matrices on repeated same-length strings $J_2 \oplus J_2$ ($\beta = I_2$, $\gamma = \left(\begin{smallmatrix} 0 & 1 \\ 1 & 0 \end{smallmatrix}\right)$, both rank $2$): `beta_preserves_p = True`, `gamma_preserves_s = True`, `deltas_agree = False`, no right section (whereas $\beta = \gamma = I_2$ passes and exhibits both $b$ and $s$).
    4. Non-nilpotent $r$ rejected with `ValueError("Operator r_mat is not nilpotent")`.
- **Left-split normal form (`compute_left_split_normal_form`, `lift_socle_flag_automorphism`, `build_matched_block_m_de`):**
  - **Bounded check 1 (`verify_j1_j2_exhaustive_extensions`, $I = K = J_1 \oplus J_2$, ungraded):** Built all `256` pairs of $2 \times 2$ $(\beta, \gamma)$ matrices as $6$-dimensional extensions, recovered $(\beta, \gamma)$ from each sequence, verified agreement with `check_right_section_flag_criterion`, and independently tested all `512` vector-space sections of each sequence. Exact `(left, right, common)` histogram:
    - `(0, 0, 0)`: `226`
    - `(64, 0, 0)`: `14`
    - `(0, 32, 0)`: `14`
    - `(64, 32, 0)`: `1`
    - `(64, 32, 16)`: `1`
  - **Bounded check 2 (`verify_j1_j2_j3_socle_orbits`, $I = K = J_1 \oplus J_2 \oplus J_3$, $\beta = 0$, ungraded):** Enumerated all `512` ($3 \times 3$) socle matrices, formed the two groups of `8` flag-preserving automorphisms (verifying each lifts to an $r$-automorphism of $J_1 \oplus J_2 \oplus J_3$), and verified:
    - `34` orbits matching the rank-data fibers as sets, with **exact 1** partial permutation matrix per orbit.
    - Orbit size distribution: `{1: 2, 2: 3, 4: 6, 8: 8, 16: 8, 32: 5, 64: 2}`.
    - Exactly `8` matrices in `5` orbits satisfy the strict condition $\gamma S_d(I) \subseteq S_{d+1}(K)$ (including zero).
    - All `9` matched blocks $M_{d, e}$ ($1 \le d, e \le 3$) and $e = 1$ blocks ($M_{d, 1}$ for $d = 1, 2, 3$) verify transpose duality with $B_{d, e} = F[\ell, T]/(\ell T, \ell^e, T^{d+1})$, $1$-dimensional common socle (indecomposability even ungraded), right section iff $e > d$ (via $w + r^{e-1-d} y$), and zero common sections.
  - **Additional controls (`test_left_split_normal_form_bounded_checks_and_controls`):** Repeated-length reduction (`(2, 2, 1) -> (3, 2, 2)`), shifted graded reduction across degrees `(-3, -3, 5) -> (-2, -2, 6)` (both non-strict and strict cases, plus degree-0 lifted $r$-automorphisms), empty-end cases (empty source, empty target, both empty), and rejections with specific `ValueError` diagnostics for a degree-changing matching (`gamma_mat is not degree 1`), cross-degree automorphism (`not degree 0`), and forbidden flag direction (`violates descending socle flag`).

---

## 4. Three-Sphere Hopf Submodules ($S^4, S^8, S^{16}$) and $M_{2, 3}(+3) \cong M$ (§5)

`verify_three_sphere_hopf_submodules()` computes all $25$ exact homology rows below with $D_+ D_- = 0$ checked on **every** original incoming column, verifying $A_N = (N-1, m)$, straightened $Y_N = L A_N \in C_{N-1}$, $v_N = (m) \in C_{2N-1}$, $H_N A_N = v_N$, $H_N Y_N = 0$ on chains, exact right length $D = 1, 3, 4$, augmented ranks, and separating detectors verified against every original incoming column.

| $(N, s)$ | $f$ | Chain dims | Ranks | $\dim E_2$ | Selected homology classes & aug. ranks | Detector support sizes |
| --- | ---: | --- | --- | ---: | --- | --- |
| `(4, 4)` | 2 | `0, 2, 4` | `0, 1` | 1 | `[A_4]` (`1`) | `[1]` |
| `(4, 4)` | 3 | `2, 5, 4` | `2, 2` | 1 | `[Y_4]` (`3`; `R A_4 = 0`) | `[1]` |
| `(4, 4)` | 4 | `6, 6, 4` | `4, 2` | 0 | `R Y_4 = 0` | — |
| `(7, 1)` | 1 | `0, 1, 1` | `0, 0` | 1 | `[v_4]` (`1`) | `[1]` |
| `(7, 1)` | 2 | `1, 1, 1` | `1, 0` | 0 | `R v_4 = 0` | — |
| `(8, 10)` | 2 | `0, 4, 19` | `0, 3` | 1 | `[A_8]` (`1`) | `[1]` |
| `(8, 10)` | 3 | `4, 21, 44` | `4, 15` | 2 | `[R A_8], [Y_8]` (`5, 6`) | `[2, 1]` |
| `(8, 10)` | 4 | `23, 54, 77` | `18, 34` | 2 | `[R^2 A_8], [R Y_8]` (`19, 20`) | `[3, 4]` |
| `(8, 10)` | 5 | `67, 105, 108` | `45, 59` | 1 | `[R^2 Y_8]` (`46`; `R^3 A_8 = 0`) | `[12]` |
| `(8, 10)` | 6 | `139, 162, 130` | `81, 80` | 1 | `R^3 Y_8 = 0` (vanishes in 1-dim group) | — |
| `(15, 3)` | 1 | `0, 1, 2` | `0, 0` | 1 | `[v_8]` (`1`) | `[1]` |
| `(15, 3)` | 2 | `1, 3, 2` | `1, 1` | 1 | `[R v_8]` (`2`) | `[2]` |
| `(15, 3)` | 3 | `3, 4, 2` | `2, 1` | 1 | `[R^2 v_8]` (`3`) | `[3]` |
| `(15, 3)` | 4 | `6, 4, 2` | `3, 1` | 0 | `R^3 v_8 = 0` | — |
| `(16, 22)` | 2 | `0, 8, 83` | `0, 7` | 1 | `[A_16]` (`1`) | `[1]` |
| `(16, 22)` | 3 | `8, 86, 392` | `8, 76` | 2 | `[R A_16], [Y_16]` (`9, 10`) | `[2, 2]` |
| `(16, 22)` | 4 | `90, 435, 1311` | `80, 351` | 4 | `[R^2 A_16], [R Y_16]` (`81, 82`; 2 of 4 dims) | `[3, 10]` |
| `(16, 22)` | 5 | `484, 1534, 3529` | `394, 1138` | 2 | `[R^3 A_16], [R^2 Y_16]` (`395, 396`) | `[4, 33]` |
| `(16, 22)` | 6 | `1784, 4305, 8105` | `1340, 2964` | 1 | `[R^3 Y_16]` (`1341`; `R^4 A_16 = 0`) | `[28]` |
| `(16, 22)` | 7 | `5215, 10277, 16354` | `3646, 6631` | 0 | `R^4 Y_16 = 0` | — |
| `(31, 7)` | 1 | `0, 1, 5` | `0, 0` | 1 | `[v_16]` (`1`) | `[1]` |
| `(31, 7)` | 2 | `1, 5, 11` | `1, 3` | 1 | `[R v_16]` (`2`) | `[2]` |
| `(31, 7)` | 3 | `6, 14, 18` | `4, 9` | 1 | `[R^2 v_16]` (`5`) | `[3]` |
| `(31, 7)` | 4 | `17, 25, 23` | `10, 14` | 1 | `[R^3 v_16]` (`11`) | `[4]` |
| `(31, 7)` | 5 | `35, 36, 24` | `21, 15` | 0 | `R^4 v_16 = 0` | — |

**Explicit chain primitives verified by redifferentiation** (full sorted supports printed by `--verify-flags`, SHA-256 `115794845713059ef087d800920f70645e560d5555f611baf87058e242be85af`):
- $N = 4$ ($D = 1$, $Y_4 = (2, 1, 1)$): $Z = (2) \in C_7(2, 1)$ ($dZ = R v_4$); $S_4 Z = (3, 2) \in C_4(5, 2)$ ($d = R A_4$); $L S_4 Z = (2, 1, 2) \in C_3(5, 3)$ ($d = R Y_4$); $D(Y_4) = (2, 1, 2) + (2, 2, 1) + (3, 1, 1) \in C_4(5, 3)$ ($d = L Y_4 + R Y_4$); $\Theta_5(v_4) + Y_4 = 0$ on chains (`0` terms).
- $N = 8$ ($D = 3$, $Y_8 = (4, 3, 3)$): $Z = (1, 1, 2) + (2, 2, 0) + (4, 0, 0) \in C_{15}(4, 3)$ ($3$ terms, $dZ = R^3 v_8$, matching the independent $S^{15}$ control); $S_8 Z = (7, 1, 1, 2) + (7, 2, 2, 0) + (7, 4, 0, 0) \in C_8(11, 4)$ ($3$ terms, $d = R^3 A_8$); $L S_8 Z \in C_7(11, 5)$ ($6$ terms, $d = R^3 Y_8$); $D(Y_8) = (4, 3, 4) + (4, 4, 3) + (5, 3, 3) \in C_8(11, 3)$ ($3$ terms, $d = L Y_8 + R Y_8$); independent $S^8$ control $d((4, 3, 4) + (4, 4, 3)) = L Y_8 + R Y_8$; $\mathrm{prim}(\Theta_9(R^2 v_8) + R^2 Y_8) = (7, 1, 1, 2) + (7, 2, 2, 0) \in C_8(11, 4)$ ($2$ terms).
- $N = 16$ ($D = 4$, $Y_{16} = (8, 7, 7) + (14, 5, 3)$): $Z \in C_{31}(8, 4)$ ($12$ terms, $dZ = R^4 v_{16}$); $S_{16} Z \in C_{16}(23, 5)$ ($12$ terms, $d = R^4 A_{16}$); $L S_{16} Z \in C_{15}(23, 6)$ ($38$ terms, $d = R^4 Y_{16}$); $D(Y_{16}) = (8, 7, 8) + (8, 8, 7) + (9, 7, 7) + (14, 5, 4) + (14, 6, 3) + (15, 5, 3) \in C_{16}(23, 3)$ ($6$ terms, $d = L Y_{16} + R Y_{16}$); $\mathrm{prim}(\Theta_{17}(R^3 v_{16}) + R^3 Y_{16}) \in C_{16}(23, 5)$ ($11$ terms).

**Full $W$ and five proper tails — direct linear section-map counts (first, all, left, right, common):**

| Sphere | Sequence | Degrees $(V;\ I)$ | $(\beta, \gamma)$ | Graded counts | Ungraded counts |
| --- | --- | --- | --- | --- | --- |
| $S^4$ ($D=1$) | Full $W$ | `(3, 2); (2)` | `(1, 1)` | `(1, 1, 0, 1, 0)` | `(2, 2, 0, 2, 0)` |
| $S^8$ ($D=3$) | Full $W$ | `(3,4,5,2,3,4); (2,3,4)` | `(1, 1)` | `(1, 4, 0, 1, 0)` | `(8, 512, 0, 8, 0)` |
| $S^8$ ($D=3$) | Tail $j=1 \to M_{2,3}$ | `(3,4,5,3,4); (3,4)` | `(0, 1)` | `(2, 4, 1, 1, 0)` | `(8, 64, 4, 4, 0)` |
| $S^8$ ($D=3$) | Tail $j=2 \to M_{1,3}$ | `(3,4,5,4); (4)` | `(0, 1)` | `(2, 2, 1, 1, 0)` | `(8, 8, 2, 2, 0)` |
| $S^{16}$ ($D=4$) | Full $W$ | `(3,4,5,6,2,3,4,5); (2,3,4,5)` | `(1, 1)` | `(1, 8, 0, 1, 0)` | `(16, 65536, 0, 16, 0)` |
| $S^{16}$ ($D=4$) | Tail $j=1 \to M_{3,4}$ | `(3,4,5,6,3,4,5); (3,4,5)` | `(0, 1)` | `(2, 8, 1, 1, 0)` | `(16, 4096, 8, 8, 0)` |
| $S^{16}$ ($D=4$) | Tail $j=2 \to M_{2,4}$ | `(3,4,5,6,4,5); (4,5)` | `(0, 1)` | `(2, 4, 1, 1, 0)` | `(16, 256, 4, 4, 0)` |
| $S^{16}$ ($D=4$) | Tail $j=3 \to M_{1,4}$ | `(3,4,5,6,5); (5)` | `(0, 1)` | `(2, 2, 1, 1, 0)` | `(16, 16, 2, 2, 0)` |

All counts match the derived formulas `(1, 2^{D-1}, 0, 1, 0)`, `(2^D, 2^{D^2}, 0, 2^D, 0)`, `(2, 2^d, 1, 1, 0)`, and `(2^D, 2^{Dd}, 2^d, 2^d, 0)` ($d = D - j$).

**Isomorphism with stem-33 summand $M$ on $S^{14}$:** The $S^8$ tail $j = 1$ ($M_{2, 3}$, degrees `3, 4, 5, 3, 4` on basis `[y, ry, r^2 y, ra, r^2 a]` with left lift $w = ra + y$, right lift $ra$) shifted by $+3$ maps isomorphically onto $M \subset E_2^{33, 6..8}(S^{14})$ (`[x, [c], rx, r[c], t]`, degrees `6, 6, 7, 7, 8`) sending $w \mapsto x = [p]$, $y \mapsto [c]$, $r^2 y \mapsto t = [R^2 p]$, preserving both actions, kernel, quotient, and degree shift. Standalone `--verify-flags` checks against `STEM33_M_{LEFT,RIGHT,Q,RI}_FIXTURE` without invoking the stem-33 filtration-8 solve; in the combined run (`--verify-products --verify-module --verify-extensions --verify-flags "$charts"`), `verify_three_sphere_hopf_submodules(module_result=mod)` additionally extracts the computed $5 \times 5$ restriction of `mod.left_matrix, mod.right_matrix` and checks exact agreement (tested with a mutated-matrix negative control). Under $T = \ell + r$, the invertible $5 \times 5$ change-of-variables matrix verifies $F[\ell, T]/(\ell T, \ell^3, T^3) \cong F[\ell, r]/(\ell^2 + \ell r, r^3, \ell r^2)$.

**Section 5.2 negative controls (`test_three_sphere_hopf_submodules_isomorphism_and_negative_controls`):** Verified intended failure diagnostics for (1) shortened string (`find_boundary_primitive` returns `None` for $R^2 v_8$ in $C_{15}(3, 3)$, and forcing $r^2 v_8 = 0$ raises `ValueError("not right-linear")`), (2) corrupted primitives (dropping a term from $Z_8$, $S^8$ control $(4,3,4)+(4,4,3)$, or $\mathrm{prim}(\Theta_9(R^2 v_8) + R^2 Y_8)$ fails `verify_primitive_witness`), (3) modified detector (dropping `(2, 2, 3, 3)` from the 4-term $R Y_8$ detector fails `l D_- = 0`; flipping expected pairing fails `pairing with cycle was 1, expected 0`), and (4) omitting either term of $Y_{16} = (8, 7, 7) + (14, 5, 3)$ fails `rank_with_extra_cycles` with `AssertionError("not a cycle")`.

---

## 5. Verification Results by Revision and Environment

Environment (Debian GNU/Linux 13 WSL2, x86\_64, 4 vCPUs, `unset PYTHONPATH PYTHONHOME`, `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1`):
- Core `.venv`: `Python 3.13.5` (GCC 14.2.0), `numpy 2.5.5`, `scipy 1.18.1`, `sympy 1.14.0`, `pytest 9.2.0`, `ruff 0.17.8`, `mypy 2.5.0`, `bandit 1.9.4`, `SimplicialTensors 0.1.0`.
- Separate optional venvs: `dask 2026.11.0`, `networkx 3.7` (plus core packages above).
- Separate SagePod container (`sagepod`, image `localhost/sagepod-sagemath:10.10-pycryptosat`): `SageMath 10.10` (`2026-09-28`), `Python 3.13.5`, `numpy 2.4.4`, `scipy 1.17.1`, `sympy 1.14.0`, `pytest 9.0.2`.

Counts below are **never combined across overlapping environments**. Pre-rebase `ae12d5f` and rebased `TESTED=bff1fefd` are byte-for-byte identical on all Batch 14 files (`experiments/sphere_adams_comparison.py`, `tests/test_sphere_adams_comparison.py`, `docs/experiments/sphere_adams_comparison.md`).

| Check (run serially) | `BASE` (`ad7bb32`) | Pre-rebase `ae12d5f` (identical Batch 14 paths) | Clean detached worktree (`ae12d5f`) | Rebased `TESTED` (`bff1fefd`, over `15b1e2f`) |
| --- | --- | --- | --- | --- |
| Core `python -m pytest -o addopts='' -q -ra` | `1079 passed, 25 skipped, 186 subtests passed` (`1286.42s`) | `1083 passed, 25 skipped, 186 subtests passed` (`1265.06s`) | See retry log: `1082 passed, 1 timed out (30s)` on untouched benchmark subprocess test (`1366.93s`) + `81 passed` (`765.91s`) on `tests/test_integer_linalg_benchmarks.py` | Refreshed affected suite (`test_documentation_links.py`, `test_package_metadata.py`, `test_kernel_sequences.py`): `74 passed, 6 skipped` (`84.56s`) |
| Core skips breakdown | `18 sage.all`, `5 networkx`, `2 dask` | `18 sage.all`, `5 networkx`, `2 dask` | `18 sage.all`, `5 networkx`, `2 dask` | `6 sage.all` in `test_kernel_sequences.py` |
| `pip check`, both `ruff`, `mypy` (30 files), `bandit` | All exit `0` | All exit `0` | All exit `0` | All exit `0` |
| Offline modes & all `-O` rejections | All passed (5 modes) | All passed (6 modes) | All passed (6 modes; 4 standalone digests match byte-for-byte) | `--verify-flags` identical SHA-256 `11579484...` |
| Chart runs (file & module entry points + `-O` rejections) | All passed | All passed | All passed | Verified on intermediate rebase `f3eb62bb` (identical Batch 14 code) |
| Separate 4-file optional selection (`-k 'not test_weight_256'`) | `60 passed, 2 deselected` (`368.92s`, after 2 load retries) | `60 passed, 2 deselected` (`114.50s`) | — | — |
| Fresh wheel size & SHA-256 | `116,461` bytes, `e4cff78b809fbc9b8530b1b07253ec6f8b73290839b81e44d6cf789f84374a70` | `116,461` bytes, `825f0e321047089a97de67feff1090cafb4a5f497b63a343f219a8192c117483` | — | — |
| Isolated wheel `core` & `optional` `wheel_smoke.py` (30 files each) + opposite-mode negative controls (`RuntimeError`, exit `1`) + `horn_map_reduce` | Both passed; both negatives exited `1` with `RuntimeError`; `144` missing indices | Both passed; both negatives exited `1` with `RuntimeError`; `144` missing indices | — | — |
| Nine-file SagePod `git archive` replay | — | `250 passed, 0 skipped, 0 failed` (`149.88s`, exit `0`) | — | `256 passed, 0 skipped, 0 failed` (`140.58s`, exit `0`, `REV=bff1fefd`, +6 tests from `f0c1c2c`) |

The `+4` Batch 14 core tests (`1,079 -> 1,083` over `BASE`) are `test_right_section_flag_criterion_counterexamples_and_linear_solver`, `test_left_split_normal_form_bounded_checks_and_controls`, `test_three_sphere_hopf_submodules_isomorphism_and_negative_controls`, and `test_verify_flags_optimize_rejection` (plus expanded assertions in existing tests for §§2.2–2.5 and §6). Intervening commit `f0c1c2c` independently added tests to `tests/test_kernel_sequences.py` (accounting for the SagePod increase `250 -> 256`).

### Standalone output regeneration hashes, combined prefix match, and single `(14, 33, 8)` solve

Regeneration commands (run without `-O` from repo root at `TESTED=bff1fefdbea19f120d6c0782dd92889dc7bf95c7`; pre-rebase `ae12d5f` has identical tree on all Batch 14 files):

| Command | Bytes | SHA-256 |
| --- | ---: | --- |
| `python -m experiments.sphere_adams_comparison --verify-products` | `26,032` | `cffcb81e16f013a2e26c0047dcd8848dc3b1d8c4be00a8c72d97141fa3e755db` |
| `python -m experiments.sphere_adams_comparison --verify-module` | `114,005` | `636b387165ff37461a76d2c1d9f21c5fc9819a07523bf1e879bb7f8d859a7a53` |
| `python -m experiments.sphere_adams_comparison --verify-extensions` | `4,730` | `25325a2009d70b502830b7d5bd4c95d2e06877509a0cc170f0af4093ff72cf48` |
| `python -m experiments.sphere_adams_comparison --verify-flags` | `13,501` | `115794845713059ef087d800920f70645e560d5555f611baf87058e242be85af` |
| Concatenation of the four outputs in flag order | `158,268` | `8c2d1228b0b7740b3eabb41bec9d75de6f80f37dc3882d8d0eeaab5f4c706446` |
| Combined `--verify-products --verify-module --verify-extensions --verify-flags "$charts"` | `158,570` | `f0dc387dd8c71039947227197dc8e561e6f61520fd702fc7f663df2a8706f54a` |

- `head -c 158268` of the combined run matched the concatenated four standalone outputs **byte-for-byte** (`cmp` exit `0`).
- **Instrumented sparse-solver call count during the real combined run** (wrapping both `compute_lambda_e2_sparse` and `_compute_module_row_sparse`, logging separately from stdout, with stdout verified byte-for-byte against the uninstrumented combined run): `total_calls=11` — `compute_lambda_e2_sparse` on `(27,21,4), (27,20,6), (27,20,7), (14,33,6), (14,33,7), (16,22,7)` and `_compute_module_row_sparse` on `(14,33,4), (14,33,5), (14,33,6), (14,33,7), (14,33,8)` — confirming **`row_14_33_8_calls=1`** (exact single solve of `(14, 33, 8)`).

### Interruptions, retries, hosted CI, and limitations

- **Interruptions and retries:**
  1. On `BASE`, the optional 4-file selection hit transient WSL2 CPU-load timeouts (host `load average: 14.60` on 4 vCPUs) twice (`7 failed` on 15s import subprocesses; `1 failed` on 120s Dask CLI subprocess) before passing unmodified (`60 passed, 2 deselected in 368.92s`) when load subsided.
  2. During initial pre-rebase `ae12d5f` wheel installation, the WSL2 session restarted cleanly; all `/tmp` state was recreated cleanly, re-verifying all 7 pinned chart blobs, building a fresh wheel, and completing optional, isolated wheel, worktree, and SagePod checks.
  3. After the WSL2 restart, `sagepod` (`localhost/sagepod-sagemath:10.10-pycryptosat`) was in `Exited (0)` state and was restarted with `podman start sagepod` (no edits to the separate SagePod repository) before running the clean `git archive` replays (`250 passed` on `ae12d5f` and `256 passed` on rebased `bff1fefd`).
  4. In the clean detached worktree (`/tmp/batch14_replay/tree` at `ae12d5f`), persistent background WSL2 host load (`load average: 5.9–9.2` on 4 vCPUs) caused transient subprocess timeouts during full pytest runs: attempt 1 timed out on `test_print_witnesses_cli_and_optimize_rejection` (240s) and `test_print_lifting_witnesses_cli_and_optimize_rejection` (180s) (`1081 passed`); attempts 2 and 3 passed all `sphere_adams_comparison` tests (`1082 passed`) while timing out at 30s on the untouched benchmark subprocess test `test_zero_size_and_seed_zero_and_timeout_parameter_reporting` (`tests/test_integer_linalg_benchmarks.py`). Running `tests/test_integer_linalg_benchmarks.py` in the same detached worktree immediately passed all `81` tests (`81 passed in 765.91s`), and the main core `.venv` run at `ae12d5f` passed all `1,083` tests in a single unbroken run (`1083 passed, 25 skipped, 186 subtests passed in 1265.06s`).
  5. Prior to push, `git fetch origin main` detected four disjoint intervening commits (`69a31cf`, `f0c1c2c`, `0f7e27d`, `15b1e2f`). The three unpushed topic commits were cleanly rebased onto `15b1e2f` (`fff89201 -> 941d9b6a -> bff1fefd`), verified byte-for-byte identical on all Batch 14 files, and refreshed with quality gates, doc/metadata/`test_kernel_sequences.py` checks (`74 passed, 6 skipped`), `--verify-flags` (identical SHA-256), and the nine-file SagePod replay (`256 passed`) on `bff1fefd`.
- **Draft & final documentation checks:**
  - Draft check on `TESTED=bff1fefd` with draft report present: `python -m pytest -o addopts='' -q tests/test_documentation_links.py tests/test_package_metadata.py` -> `10 passed in 3.35s` (re-run identically on the final text prior to commit; neither pre-commit check is a post-commit run on `REPORT`).
- **Hosted GitHub Actions & local environment limits:**
  - Prior `REPORT` (`3f17b6b`) passed 7/7 hosted CI jobs (run `51809050292` per Batch 13 review). Hosted Actions runs for Batch 14 commits (`fff89201`, `941d9b6a`, `bff1fefd`, and this report commit) are absent/pending prior to push and will be checked by exact SHA after pushing.
  - Python 3.10–3.12 are not installed locally in Debian WSL2 (covered by hosted CI matrix).
  - Mathematical scope: all results hold on the algebraic Adams $E_2$ page over $\mathbb F_2$. No extrapolation beyond $S^4, S^8, S^{16}$, no geometric identification of the $S^8$ tail with $S^{14}$ stem $33$, and no new hidden homotopy extension, higher topological differential, priority, or speedup claim is made.
