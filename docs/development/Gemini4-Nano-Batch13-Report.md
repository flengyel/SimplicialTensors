# Gemini 4 Nano · Batch 13 Evidence Report

25 December 2026 · Debian WSL2 · `flengyel/SimplicialTensors` · `main`

## Executive mathematical result: extension classification and four realizations

Over $F = \mathbb F_2$, write $L, R$ for left and right multiplication by $\lambda_0$ on the unstable mod-two lambda complex $C_N(s, f)$ ($N \ge 2$), and $\ell, r$ for the commuting degree-$(0, 1)$ homology operators on $E_2(S^N)$. Because left multiplication lowers the sphere bound ($L C_N \subseteq C_{N-1}$, hence $H_N L = 0$ on chains), restricting $H_N$ to any simultaneous $\mathbb F_2[\ell, r]$-submodule $V$ in fixed stem $s$ and shifting the Hopf target $E_2^{s-(N-1), f-1}(S^{2N-1})$ up by one filtration produces a degree-zero exact sequence
$$
0 \longrightarrow K \longrightarrow V \xrightarrow{\;q\;} I \longrightarrow 0
$$
over $\mathcal A = F[\ell, r]/(\ell^2 + \ell r)$, where $\ell = r$ on $K = \ker q$ and the **induced** left action on $I = qV$ vanishes ($\ell = 0$).

- **Classification theorem (§4):** Let $K, I$ be graded $F[r]$-modules with these $\ell$-actions, and assume **$I$ is finite dimensional with nilpotent $r$** (used precisely to obtain a homogeneous cyclic decomposition of $I$). For any lift $w \in V$ of $v \in I$, the intrinsic linear maps
  $$
  \beta : I/rI \longrightarrow K/rK, \quad \beta(\bar v) = \overline{\ell w}, \qquad
  \gamma : I[r] \longrightarrow K[r], \quad \gamma(v) = (\ell + r) w
  $$
  (where $J[r] = \ker(r: J \to J)$) induce a natural isomorphism of ungraded extension groups fixing both ends:
  $$
  \operatorname{Ext}^1_{\mathcal A}(I, K) \;\cong\; \operatorname{Hom}_F(I/rI, K/rK) \;\oplus\; \operatorname{Hom}_F(I[r], K[r])
  $$
  (in the graded category, degree-zero exact sequences/equivalences correspond to degree-one homomorphisms on the right). A simultaneous $\mathcal A$-section exists iff $\beta = 0$ and $\gamma = 0$; a left-only section exists iff $\beta = 0$; a right-only section exists iff $r^d w \in r^d K$ for every cyclic generator of exact length $d$. On Hopf quotients, $\gamma = U|_{I[r]}$ where $U = P_{N+1} E^2$, so a nonzero $\gamma$ **persists** under enlarging the source $V$ to any larger simultaneous submodule—even the entire inverse image of that quotient string.
- **Four small realizations on $S^4$ and $S^6$ (§5):** All four equivalence classes with one-dimensional $K = Fk$ and $I = Fv$ ($d = 1$) are realized by actual mod-two lambda cycles in full $1$-dimensional adjacent groups $E_2^{s, f}(S^N)$ and $E_2^{s, f+1}(S^N)$, with explicit primitives in filtration $f + 2$ proving closure:

| $(N, s, f)$ | $W$ | $C$ | $H_N W$ | $(\ell w, rw)$ | $(\beta, \gamma)$ | Graded / ungraded sections `(first, maps, left, right, both)` |
| --- | --- | --- | --- | --- | --- | --- |
| `(4, 9, 3)` | `(3, 3, 3)` | `(1, 2, 3, 3)` | `(3, 3)` | `(0, 0)` | `(0, 0)` | `(1, 1, 1, 1, 1)` / `(2, 2, 2, 2, 2)` |
| `(6, 7, 3)` | `(2,2,3)+(4,2,1)+(5,1,1)` | `(1,1,2,3)+(2,2,2,1)+(4,1,1,1)` | `(1, 1)` | `(k, k)` | `(1, 0)` | `(1, 1, 0, 0, 0)` / `(2, 2, 0, 0, 0)` |
| `(6, 11, 3)` | `(5, 3, 3)` | `(3, 2, 3, 3)` | `(3, 3)` | `(0, k)` | `(0, 1)` | `(1, 1, 1, 0, 0)` / `(2, 2, 2, 0, 0)` |
| `(4, 4, 2)` | `(3, 1)` | `(2, 1, 1)` | `(1)` | `(k, 0)` | `(1, 1)` | `(1, 1, 0, 1, 0)` / `(2, 2, 0, 2, 0)` |

- **Persistence on $S^{14}$ and odd-sphere check on $S^{15}$ (§6):** In stem $33$ on $S^{14}$, both the $5$-dimensional indecomposable summand $M$ and the full $10$-dimensional submodule $V = E_2^{33, 4..8}(S^{14})$ map onto $I = \langle v, rv \rangle = \langle [RG], [R^2 G] \rangle$ with $\beta = 0$ and $\gamma(rv) = U(rv) = [\Theta_{15}(R^2 G)] = t \ne 0$. Hence no simultaneous section exists even ungraded or after enlarging the source to the full inverse image of $\langle v, rv \rangle$ (direct map enumeration on $M$ and $V$ gives $0$ simultaneous sections among $4$, $64$, $16$, and $65{,}536$ candidate lift pairs). For the ordinary target left action on $E_2(S^{27})$, $\ell v = rv \ne 0$ while $H_{14}\ell = 0$ everywhere, so $H_{14}$ is not left linear and admits no left-linear right inverse either. On $S^{15}$, $S_{16}$ splits $H_{16}$, giving $P_{16} = 0$, $\ell = r$, $\gamma = 0$, and $\beta(\bar v_{29}) = [RB] \bmod rK \ne 0$ for the distinct target class $v_{29} = [(5, 7, 7)] \in E_2^{19, 3}(S^{29})$.

---

## 1. Revisions, environment, and topic commits

- **Assignment:** [Gemini4-Nano-Batch13.md](Gemini4-Nano-Batch13.md) (verified byte-for-byte against `$BASE:docs/development/Gemini4-Nano-Batch13.md`)
- **Prior review:** [Gemini4-Nano-Batch12-Review.md](Gemini4-Nano-Batch12-Review.md) (verified byte-for-byte against `$assigned:docs/development/Gemini4-Nano-Batch12-Review.md`)
- **Prior Batch 12 report (preserved untouched):** `c14411fd279fb1b0143ea353a98eef8adc5476af` ([Gemini4-Nano-Batch12-Report.md](Gemini4-Nano-Batch12-Report.md))
- **Baseline (`BASE`):** `a37ad22dcc46de012759e38d26da1eac22aaa678` (sole commit after `c14411f`: Batch 12 review + Batch 13 assignment; `origin` verified `git@github.com:flengyel/SimplicialTensors.git`)
- **Final tested implementation (`TESTED`):** `addd9ed3170b4898e06b8d897e591521c48c804b`
- **Report commit (`REPORT`):** committed alone directly on top of `TESTED` (full SHA relayed after commit, push, and byte-for-byte remote readback).

### Host, core, optional, and SagePod versions (Debian WSL2)

| Component | Version / details |
| --- | --- |
| OS / Kernel | Debian GNU/Linux 13 (trixie), `Linux 6.6.87.2-microsoft-standard-WSL2 x86_64` |
| Core `.venv` Python & runtime | `Python 3.13.5` (`Aug 10 2026`, GCC `14.2.0`), `numpy 2.5.5`, `scipy 1.18.1`, `sympy 1.14.0`, `SimplicialTensors 0.1.0` (editable from `src/`, verified free of `dask`, `networkx`, `sage`; repeated `pip install -e '.[dev]'` + `pip check` OK) |
| Core `.venv` dev tools | `pytest 9.2.0`, `ruff 0.17.8`, `mypy 2.5.0`, `bandit 1.9.4` |
| Optional isolated env packages | `dask 2026.11.0` (`dask[bag]`), `networkx 3.7` |
| Separate SagePod container | `sagepod` (`localhost/sagepod-sagemath:10.10-pycryptosat`, pod `pod_sagepod`, running `Up 39 hours`): `SageMath 10.10` (Release Date `2026-09-28`), `Python 3.13.5`, `NumPy 2.4.4`, `SciPy 1.17.1`, `SymPy 1.14.0`, `pytest 9.0.2` |

### Batch 13 topic commits (`BASE..TESTED`: 3 commits, 3 allowed files, `+2072/-71`; 0 changes outside scope)

| # | Full Git SHA | Sole parent SHA | Subject | Files & diffstat |
| --- | --- | --- | --- | --- |
| 1 | `e5e6b764eb6f56232a96d3cdf5c9b6f8bfdeb061` | `a37ad22dcc46de012759e38d26da1eac22aaa678` | Close Batch 12 module output, sharing, chart, and trace regression gaps | `experiments/sphere_adams_comparison.py`, `tests/test_sphere_adams_comparison.py` (`+366/-39`) |
| 2 | `ad213861b2e75fc286d6099c3f4366239ed25fa6` | `e5e6b764eb6f56232a96d3cdf5c9b6f8bfdeb061` | Add left-lowering proofs, extension classifier, four realizations, and --verify-extensions | `experiments/sphere_adams_comparison.py`, `tests/test_sphere_adams_comparison.py` (`+1653/-24`) |
| 3 (`TESTED`) | `addd9ed3170b4898e06b8d897e591521c48c804b` | `ad213861b2e75fc286d6099c3f4366239ed25fa6` | Document left-lowering proof, Hopf extension classification, and four realizations | `docs/experiments/sphere_adams_comparison.md` (`+61/-16`) |

`git diff --check a37ad22dcc46de012759e38d26da1eac22aaa678 addd9ed3170b4898e06b8d897e591521c48c804b` exited `0`. File SHA-256 at `TESTED`:
- `experiments/sphere_adams_comparison.py`: `02bcfd3da7945e2d2c00e162a9dafbdd4e0ab42226479a0e6724fadd91bf07c2`
- `tests/test_sphere_adams_comparison.py`: `63237fe44c7f5da11d8d0352c1ecbc0fb00238967d1414719bfc0f1df2123d20`
- `docs/experiments/sphere_adams_comparison.md`: `f2a664428e14cb88eb43ec5b774ce8d657411fa75eb0fa7c0d2529dfdf94c90e`

---

## 2. Corrections to earlier Batch 12 evidence (without editing historical handoffs) and §2 closures

### Record corrections to [Gemini4-Nano-Batch12-Report.md](Gemini4-Nano-Batch12-Report.md) (preserved untouched)

| Topic in Batch 12 report | Historical misstatement | Corrected fact verified in Batch 13 |
| --- | --- | --- |
| Zero relation & straightening (§3) | Claimed $\lambda_0\lambda_0 = 0$ and straightening never alters the rightmost letter | $(0, 0)$ is admissible and nonzero ($[(0, 0)] \ne 0$ in $E_2^{0, 2}(S^2)$); the zero relation is $(0, 1) = 0$; straightening alters the final letter e.g. $L(2, 4) = (1, 2, 3)$ on $S^3$. |
| Exactness & $H_N P_{N+1}$ (§3) | Claimed $H_N P_{N+1} = 0$ from exactness | Exactness gives $E P_{N+1} = 0$ and $H_N E = 0$, **not** $H_N P_{N+1} = 0$. The second Hopf identity gives $H_N P_{N+1} E^2 = ((N-1) \bmod 2)\ell_{2N-1}$; at $N = 2$, $H_2 P_3 E^2[()] = [(0)] \ne 0$ on $S^3$. |
| Small homology range (§3) | Listed $2 \le N \le 9, 1 \le s \le 6, 1 \le f \le 3$ | The code checks the **30 nonzero sources** in $2 \le N \le 5, 0 \le s \le 6, 0 \le f \le 2$ (targets through filtration 4). |
| Ambient complex & f=6 order (§4) | Described $C_{13}$ elimination and order $R^2 A, p, c$ | Elimination runs in $C_{14}$ on nonpivot outgoing columns (selected supports $c, b$ happen to lie in $C_{13}$); filtration-6 order with identity pairing $I_3$ is `p, c, R^2 A`. |
| Chart repository, pin, & fields (§6) | Named `hbaer/uass@1338044...`, column `representative`, and wrong `14_33_7_1`/`14_33_6_2` fields | Actual pinned source is `https://github.com/jfbaer/adams-ehp/tree/765bf2f13b8022a7e3c016ba419d778b9a8901df/charts/data` (all 7 blob SHA-1s identical); column is `label`; `E2` `14_33_6_2` has `E = 15_33_6_1, drtarget = 14_32_8_0`; `E2` `14_33_7_1` has `label = '10 2 3 5 7 3 3', E = 15_33_7_0, drinfo = 2, drtarget = 14_32_9_0`. |
| Probe worker fields (§2) | Listed `peaks, rss_mib, verification, observation, timed_out` vs `resource_limits` | Worker reply checks `limits_applied.max_bits_applied` (True), `mem_limit_applied` (bool), `mem_limit_note` (str), `peak_rss_kib`, `peak_rss_mib`; parent adds `limits`, `limits_applied.timeout_s_applied`, `probe_elapsed_s`, `probe_elapsed_scope`. |

### Batch 13 §2 closures reproduced at `BASE` and regressed at `TESTED`

1. **Complete `--verify-module` output and direct lift diagnostics (§2.1):** At `BASE`, `format_s14_module_report` omitted eight basis supports, printed only the size of $V$, omitted $DG, Y, R^2 DG + Y, R^i J_{15} G, K$, and verified nonsplitting via caught `AssertionError`. At `TESTED`, `format_s14_module_report` emits all 10 ordered basis supports (verifying filtration-6 order `p, c, R^2 A`), full sorted supports for all primitives (`V`, `DG`, `Y`, `R^2 DG + Y`, `R^0 J_15 G`, `R^1 J_15 G`, `R^2 J_15 G`, `K`, `R^3 A`, `R^2 c + R^2 p`, `Rb`, `D(A)`, `D(Z)`, `D(c)`, `D(b)`), all 10 duals, pairings, ranks, matrices, and directly computed `(w, l(w), r^2(w))` on all 8 lifts. Tested on a bounded fixture in `test_module_formatter_completeness_and_shared_row8_coordinator` and matched byte-for-byte on replay (`94,893` bytes, SHA-256 `9aba4a68eab01fa73b7c77fb8b4c8a30b4eef7aefa8e846aec818501a476d862`).
2. **Chart target regressions (§2.2):** In `test_s14_module_charts_and_regressions`, page 3 retains `15_33_7` AND adds `15_33_7_1` (matching key and `(15, 33, 7)`); the unmodified arrow passes, mutating only `14_33_7_1.E = "15_33_7_1"` triggers the map diagnostic `14_33_7_1.E = ('15_33_7_1',), expected ('15_33_7',)`, deleting `15_33_7` is preserved separately (`missing row 15_33_7`), and mutating `14_33_6_2.drtarget = "14_32_8_1"` matches `14_33_6_2.drtarget = ('14_32_8_1',), expected ('14_32_8_0',)`.
3. **Stronger detector and trace negative controls (§2.3):** In `test_sparse_basis_recovery_traced_dependencies_duals_and_section_negatives`, the 41-coordinate pulled-back detector `direct.pullback_detector_rp` is verified on both `L_0 p` (`0`) and `R p` (`1`) via `verify_sparse_detector`, forcing both wrong bits (`expected_value=1` on `L_0 p` and `expected_value=0` on `R p`) to fail; `LG != RG` and `d(DG) = LG + RG` are checked separately; on $S^2$, source words `(1, 1, 2), (1, 2, 1)` (`d(1,1,2)=(1,1,1,0)`, `d(1,2,1)=0`) are traced, solved, and then swapped **after** tracing to trigger `Traced primitive failed redifferentiation`; nested parity cancellation in `_expand_sparse_trace` is exercised on `[{0}, {0, 1}, {0, 2}, {1, 2}]` (cancelling creator `0` twice mod 2 to `[1, 2, 3]`); and `verify_sparse_dual_basis(2, 1, 1, [], [])` confirms the dual verifier checks supplied families while callers check dimension completeness.
4. **Shared filtration-8 coordination (§2.4):** `run_s14_expensive_modes` computes `module_result` once when `--verify-module` or `--verify-extensions` is requested and passes `shared_row8=module_result.rows[(14, 33, 8)]` and `shared_direct=module_result.direct_products` to `verify_s14_products_full` (preserving all derivation, homotopy, filtration-6/7, and detector checks) and `module_result` to `verify_s14_extensions_full`. Call count `row8_solves == 1` is tested on a bounded fixture in `test_module_formatter_completeness_and_shared_row8_coordinator`, and the combined `--verify-products --verify-module --verify-extensions "$charts"` replay completed in `444s` matching the concatenated standalone algebraic output (`125,655` bytes) byte-for-byte.
5. **Guide precision (§2.5):** Updated `docs/experiments/sphere_adams_comparison.md` to distinguish $D(1) = 0$ from $D\lambda_1 = \lambda_2$, define $G$ before first use, write $p = \Theta_{15} G$ and $Ep = d(S_{15} E^2 G)$, specify exact nonnegative `int` `power` of `right_h0`, clarify that only `verify_sparse_detector` takes an expected pairing bit while `verify_sparse_dual_basis` checks supplied families only, state per-file uniqueness of `name` and aggregate revalidation of retained page/name pairs, and distinguish exporter `name` vs `label`.

---

## 3. Left multiplication lowers the sphere bound (§3)

**Proof ($N \ge 2$).**
1. *Lowering ($L C_N \subseteq C_{N-1}$):* Every admissible word $(i_0, \ldots, i_{f-1}) \in C_N$ satisfies $i_k \le N - 1 + \sum_{j < k}(i_j + 1)$ by induction ($i_0 \le N - 1$, and $i_k \le 2 i_{k-1} \le i_{k-1} + N - 1 + \sum_{j < k-1}(i_j + 1) < N - 1 + \sum_{j < k}(i_j + 1)$). Prefixing $\lambda_0$ places $i'_0 = 0 \le N - 2$ at index $0$ and adds $i'_0 + 1 = 1$ to every subsequent sum, so $(0)w$ satisfies the straightening bounds $i'_k \le (N - 2) + \sum_{j < k}(i'_j + 1)$ for $C_{N-1}$ (also holding for the prefixed unit $(0) \in C_{N-1}(0, 1)$). Any Adem replacement on a violating pair $(a, 2a + 1 + e)$ replaces it by $(c, 2a + 1 + k)$ with $c = a + e - k \le L$ and $2a + 1 + k \le 2c \le L + c + 1$ while keeping the sum $a + b = c + (2a + 1 + k)$ invariant, so all bounds at and after the pair are preserved. Hence $L C_N \subseteq C_{N-1}$. Sharpness holds already at $L(2) = (1, 1) \in C_2 \setminus C_1$ on $S^3$.
2. *Homology consequences:* Since $C_{N-1} = \ker H_N$, $H_N L = 0$ on chains (while $H_N R = R H_N$). Setting $U = P_{N+1} E^2$ and $T = \ell + r = U H_N$, the chain identity $H_N \Theta_{N+1} = ((N-1) \bmod 2) L$ gives $H_N U = ((N-1) \bmod 2) \ell_{2N-1}$. For **both** parities, $H_N \ell = 0$ implies $T\ell = U H_N \ell = 0$, hence $\ell T = T\ell = 0$, $\ell^2 = \ell r$, and $T^2 = (\ell + r)T = rT$. Applying $H_N$ to $T = U H_N$ gives $r H_N = H_N(\ell + r) = H_N U H_N = ((N-1) \bmod 2) \ell_{2N-1} H_N$:
   - **Odd $N$:** $r H_N = 0$, so $rT = r U H_N = U(r H_N) = 0$, $T^2 = 0$, and $\ell^2 = \ell r = r^2$.
   - **Even $N$:** $\ell_{2N-1} v = r v$ on $\operatorname{im} H_N$ (ordinary target left action equals $r$, distinct from the induced zero left action on any Hopf quotient).
3. *Verification (`verify_left_lowering_and_hopf_identities`, tested in `test_left_lowering_second_hopf_and_small_homology_identities`):*
   - `1,205` chain words ($2 \le N \le 15, 0 \le s \le 8, 0 \le f \le 3$, including noncycles and unit `()`): $L C_N \subseteq C_{N-1}$, $H_N L = 0$, $H_N R = R H_N$, $LR = RL$.
   - `1,355` input words in $C_{2N-1}$ ($2 \le N \le 15, 0 \le s \le 8, 0 \le f \le 3$): $H_N \Theta_{N+1} = ((N-1) \bmod 2) L$.
   - `30` nonzero homology sources ($2 \le N \le 5, 0 \le s \le 6, 0 \le f \le 2$): all universal and parity-specific relations on homology.
   - Explicit witnesses: $[(0, 0)] \ne 0$ in $E_2^{0, 2}(S^2)$, sharp $L(2) = (1, 1)$ on $S^3$, $L(2, 4) = (1, 2, 3)$ on $S^3$, and $H_2 P_3 E^2[()] = [(0)] \ne 0$ in $E_2^{0, 1}(S^3)$ (ruling out $H_N P_{N+1} = 0$).

---

## 4. Extension classification proof and finite orbit verification (§4)

Let $\mathcal A = F[\ell, r]/(\ell^2 + \ell r)$, and let $K, I$ be graded $F[r]$-modules with $\ell = r$ on $K$ and $\ell = 0$ on $I$, assuming **$I$ is finite dimensional with nilpotent $r$**.
- **Well-definedness, naturality, and Baer-sum additivity:** Given $0 \to K \to V \xrightarrow{q} I \to 0$ and $q(w) = v$: changing $w \mapsto w + h$ ($h \in K$) shifts $\ell w$ by $\ell h = r h \in rK$ and fixes $(\ell + r) w$ since $(\ell + r) h = 0$. Changing $v \mapsto v + r v'$ lifts to $w + r w'$ ($q(w') = v'$), shifting $\ell w$ by $\ell r w' = r(\ell w') \in rK$ (since $\ell w' \in K$). For $v \in I[r]$, $q(rw) = rv = 0$ puts $rw \in K$, and $r(\ell + r) w = (\ell + r) r w = 0$ puts $(\ell + r) w \in K[r]$. Both maps commute with pushout along $K \to K'$ and pullback along $I' \to I$. In the Baer sum (pullback over $I$, pushout along $+ : K \oplus K \to K$), a lift of $v$ is $(w_1, w_2)$ whose $\ell$ and $\ell + r$ values add componentwise, proving additivity.
- **Cyclic generator ($d \ge 1$) and construction:** For $v \in I$ of exact $r$-length $d \ge 1$ and lift $w$, set $a = r^d w, b = \ell w \in K$. Commutation and $\ell = r$ on $K$ give $r^d b = r^d(\ell w) = \ell(r^d w) = r(r^d w) = ra$ since $r^d w \in K$. Changing $w \mapsto w + h$ changes $(a, b) \mapsto (a + r^d h, b + rh)$, while $\beta(\bar v) = \overline{b}$ and $\gamma(r^{d-1} v) = (\ell + r)(r^{d-1} w) = r^{d-1} b + a$. Conversely, given $(\beta, \gamma)$, choose $b \in K$ lifting $\beta(\bar v)$ and set $a = \gamma(r^{d-1} v) + r^{d-1} b$. On $K \oplus \langle w_0, \ldots, w_{d-1} \rangle$, define $r w_i = w_{i+1}$ ($0 \le i < d - 1$), $r w_{d-1} = a$, and $\ell w_i = r^i b$ (at $d = 1$: $r w_0 = a, \ell w_0 = b$). At $w_{d-1}$, $r(\ell w_{d-1}) = r^d b = r a = \ell(r w_{d-1})$ and $\ell^2 w_i = r^{i+1} b = \ell r w_i$ (for $i = d - 1$, $\ell r w_{d-1} = \ell a = ra = r^d b = \ell(r^{d-1} b) = \ell^2 w_{d-1}$), giving an exact $\mathcal A$-extension with the prescribed $(\beta, \gamma)$.
- **Where finiteness and nilpotency of $I$ are used:** Choosing homogeneous bases adapted to the descending filtration $I[r] \cap r^j I$ (which terminates because $r$ is nilpotent and $I$ is finite dimensional) and lifting each basis vector at its greatest depth $j$ along $r^j$ yields a homogeneous cyclic decomposition $I = \bigoplus_m F[r]/(r^{d_m})$. Summing the cyclic constructions (and verifying independence via the intrinsic maps $\beta, \gamma$) proves the isomorphism for both ungraded and graded extensions (degree $0$ exact sequences $\leftrightarrow$ degree $1$ maps $\beta, \gamma$).
- **Splitting criteria and persistence:**
  - Simultaneous section $\iff$ $\beta = 0$ and $\gamma = 0$; taking homogeneous components of an ungraded simultaneous section yields a graded one; differences from a fixed simultaneous section are $\mathcal A$-maps $I \to K$, which vanish on $rI$ (since $r = \ell = 0$ on the image of $I$ under $\ell = 0$ vs $\ell = r$ on $K$) and land in $K[r]$, giving $\operatorname{Hom}_F(I/rI, K[r])$.
  - Left-only section $\iff$ $\beta = 0$. Right-only section $\iff$ $a \in r^d K$ for every cyclic generator (recovering Batch 10's cyclic lifting obstruction at the least exponent $d$).
  - On any Hopf quotient, $\gamma(v) = (\ell + r) w = U H_N w = U v$ ($v \in I[r]$) depends only on $v$ and the ambient connecting map $U = P_{N+1} E^2$, so a nonzero $\gamma(v)$ persists on enlarging $V$ to any larger simultaneous submodule keeping that quotient line or string in the image.
- **Finite orbit verification (`verify_finite_extension_orbits`, tested in `test_finite_extension_orbits_and_negative_controls`):** On $K = F[r]/(r^3) \oplus F[r]/(r)$ and $I = F[r]/(r^d)$ ($d = 1, 2, 3, 4$), every $d$ yields `256` pairs, `64` compatible pairs, `16` lift-change orbits all of size `4` matching the `16` invariant fibers identically, with `4` right-splitting orbits, `4` left-splitting orbits, and `1` simultaneous-splitting orbit (with `4 = |K[r]|` simultaneous sections), confirmed by independent direct section search, plus incompatible-pair (`(e_0, 0)`), nonminimal-exponent (`(f_0, 0)` at $d = 1$ with $r^2 w_0 = 0$), and nonzero lift-change (`h = e_0`) controls.

---

## 5. Four small realizations on $S^4$ and $S^6$ (§5)

Verified in `verify_four_small_realizations` and `test_four_small_realizations_and_corrupted_witness_controls` (all raw words checked before XOR, $D_+ D_- = 0$ on every incoming column, every detector checked against all original incoming columns, every primitive redifferentiated, and every case cross-checked by independent direct section enumeration):

| $(N, s, f)$ | $C_N(s, f)$ dims / ranks | $C_N(s, f+1)$ dims / ranks | Target $S^{2N-1}$ dims / ranks (`dim=1` $\to$ `dim=0`) | $(\beta, \gamma)$ |
| --- | --- | --- | --- | --- |
| `(4, 9, 3)` | `(0, 7, 21)` / `(0, 6)` | `(6, 24, 39)` / `(5, 18)` | `(0, 5, 8)` / `(0, 4)` $\to$ `(4, 11, 12)` / `(3, 8)` | `(0, 0)` |
| `(6, 7, 3)` | `(3, 12, 17)` / `(2, 9)` | `(13, 23, 22)` / `(8, 14)` | `(1, 2, 1)` / `(0, 1)` $\to$ `(3, 2, 1)` / `(1, 1)` | `(1, 0)` |
| `(6, 11, 3)` | `(2, 16, 44)` / `(2, 13)` | `(16, 53, 94)` / `(14, 38)` | `(1, 5, 8)` / `(0, 4)` $\to$ `(5, 11, 12)` / `(3, 8)` | `(0, 1)` |
| `(4, 4, 2)` | `(0, 2, 4)` / `(0, 1)` | `(2, 5, 4)` / `(2, 2)` | `(0, 1, 1)` / `(0, 0)` $\to$ `(1, 1, 1)` / `(1, 0)` | `(1, 1)` |

Exact detectors and primitives (from captured `--verify-extensions` output):
- **`(4, 9, 3)` (`(0, 0)`):** `det_W=[(3,3,3)]`, `det_C=[(1,2,3,3),(2,3,3,1),(2,4,3,0)]`, `det_v=[(3,3)]`; `prim(LW)=[]`, `prim(RW)=[(3,3,4),(3,4,3)]`, `prim(Theta(HW))=[]`; closure `prim(LC)=[]`, `prim(RC)=[(1,2,3,4),(1,2,4,3)]`.
- **`(6, 7, 3)` (`(1, 0)`):** `det_W=[(5,1,1)]`, `det_C=[(4,1,1,1),(4,2,1,0),(4,3,0,0)]`, `det_v=[(1,1)]`; `prim(LW+C)=[(3,2,3)]`, `prim(RW+C)=[(2,2,4),(4,2,2),(5,1,2)]`, `prim(Theta(HW))=[(3,4,1)]`; closure `prim(LC)=[(1,2,4,1),(2,4,1,1),(3,2,2,1)]`, `prim(RC)=[(1,1,2,4),(1,2,4,1),(2,2,2,2),(2,4,1,1),(4,1,1,2)]`.
- **`(6, 11, 3)` (`(0, 1)`):** `det_W=[(5,3,3)]`, `det_C=[(3,2,3,3),(3,4,3,1),(3,6,1,1),(4,3,3,1),(4,4,3,0),(4,7,0,0),(5,3,2,1),(5,3,3,0)]`, `det_v=[(3,3)]`; `prim(LW)=[]`, `prim(RW+C)=[(5,3,4),(5,4,3)]`, `prim(Theta(HW)+C)=[]`; closure `prim(LC)=[(4,2,3,3)]`, `prim(RC)=[(3,2,3,4),(3,2,4,3)]`.
- **`(4, 4, 2)` (`(1, 1)`):** `det_W=[(3,1)]`, `det_C=[(2,1,1)]`, `det_v=[(1,)]`; `prim(LW+C)=[]`, `prim(RW)=[(3,2)]`, `prim(Theta(HW)+C)=[]`; closure `prim(LC)=[(2,2,1)]`, `prim(RC)=[(2,1,2)]`. Right section exists (`RW = d(3, 2)`) even though $\gamma = 1 \ne 0$.

---

## 6. Application in stem 33 on $S^{14}$ and odd-sphere check on $S^{15}$ (§6)

- **$S^{14}$ stem 33 on $M$ and full $10$-dim $V$:** In ordered basis `(a, ra, z, x, y, r2a, rx, ry, u, t)`, $H_{14}$ maps $x \mapsto v = [RG]$ (via $H_{14} p = L_0 G$, $d(DG) = L_0 G + RG$, `DETECTOR_H14_P`), $rx \mapsto rv = [R^2 G]$ (`direct.detector_r2g`), $t \mapsto d(R^2 DG + Y) = 0$, and the remaining seven basis cycles to `0` on chains. Both $M$ and $V$ yield $\beta = 0$ and $\gamma(rv) = U(rv) = [\Theta_{15}(R^2 G)] = [R^2 p] = t \ne 0$ (verified from $x$, $x + y$, and all $8$ lifts in $M$ and all $256$ lifts in $V$). Right section $s_R(v) = x + y, s_R(rv) = rx + ry$ and left-only section $s_L(v) = x, s_L(rv) = rx$ (for induced $\ell = 0$) both exist, while simultaneous sections are impossible even ungraded or in the entire inverse image of $\langle v, rv \rangle$. Ordinary target left action has $\ell v = rv \ne 0$ while $H_{14}\ell = 0$ everywhere, ruling out both left linearity of $H_{14}$ and any left-linear right inverse into $V$. Direct enumeration of all lift pairs $(w_0, w_1)$ confirms:

| Source | Grading required | Possible first images | All pairs | Left linear | Right linear | Both |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| $M$ | yes | `2` | `4` | `1` | `1` | `0` |
| $M$ | no | `8` | `64` | `4` | `4` | `0` |
| $V$ | yes | `4` | `16` | `4` | `2` | `0` |
| $V$ | no | `256` | `65,536` | `256` | `64` | `0` |

- **Odd-sphere $S^{15}$ check (`verify_s15_odd_sphere_extension`, tested in `test_stem33_extension_matrix_counts_and_s15_odd_sphere_check`):** On $S^{15}$, $16 = 2^4$ gives chain section $S_{16}$ for $H_{16}$, so $P_{16} = 0$ and $\ell = r$ on $E_2(S^{15})$ (explicit $C_{15}$ primitives: $8$-term $D(A)$ for $LA + RA$ and $11$-term $D(B) + S_{16}(5, 7, 7)$ for $LB + RB$). For the submodule generated by $[A], [B]$ mapping onto $\langle v_{29} \rangle = \langle [(5, 7, 7)] \rangle \subset E_2^{19, 3}(S^{29})$ (distinct from $v = [RG]$ on $S^{27}$), `RA, RB` are independent in $E_2^{33, 5}(S^{15})$ (`ranks = (892, 4557)`, augmented `893, 894`), $R^2 B = dW$ (`69`-term primitive), $R^2 A$ is nonzero (`5007 -> 5008`, `R^2 B` leaves `5008`), $R^3 A$ bounds on $S^{15}$ via $E(\text{prim}_{R^3 A})$, $\gamma = 0$, $\beta(\bar v_{29}) = [RB] \bmod rK \ne 0$, and direct ungraded enumeration yields `(16, 16, 0, 0, 0)` sections.
- **Regenerating all long supports deterministically:** Run `python -m experiments.sphere_adams_comparison --verify-products`, `--verify-module`, `--verify-extensions`, or the combined shared-row-8 invocation `python -m experiments.sphere_adams_comparison --verify-products --verify-module --verify-extensions "$charts"`. Captured offline outputs at `TESTED` (matched byte-for-byte in detached replay):
  - `--verify-products`: `26,032` bytes, SHA-256 `cffcb81e16f013a2e26c0047dcd8848dc3b1d8c4be00a8c72d97141fa3e755db`
  - `--verify-module`: `94,893` bytes, SHA-256 `9aba4a68eab01fa73b7c77fb8b4c8a30b4eef7aefa8e846aec818501a476d862`
  - `--verify-extensions`: `4,730` bytes, SHA-256 `25325a2009d70b502830b7d5bd4c95d2e06877509a0cc170f0af4093ff72cf48`
  - Combined `--verify-products --verify-module --verify-extensions "$charts"` algebraic prefix: `125,655` bytes (exact concatenation of the three standalone outputs, `444s` total).

---

## 7. Complete serial verification matrix (separated by revision and environment)

All runs were executed strictly serially. Core, optional, and SagePod totals overlap and are never combined.

### A. `BASE` (`a37ad22dcc46de012759e38d26da1eac22aaa678`)

| Suite / check | Environment & command | Result |
| --- | --- | --- |
| Core `verify_batch13_core "$BASE"` | Core `.venv` (`Python 3.13.5`, `OMP/OPENBLAS/MKL_NUM_THREADS=1`): `pip check`, `pytest -o addopts='' -q -ra`, both `ruff`, `mypy` (30 files), `bandit`, `--print-witnesses`, `--print-lifting-witnesses`, `--verify-products`, `--verify-module`, `-O` rejections on `--verify-products`, `--verify-module`, and file/module charts | **`1073 passed, 25 skipped, 186 subtests passed`** (`747.99s`; total script `21m32s`; exact 25 skips: `18 sage.all`, `5 networkx`, `2 dask`); all linters, CLI verifiers, and `-O` controls exited `0` |
| Separate fresh optional 4-file selection | Fresh `/tmp/opt-base13.qwcKNzFA` (`-e '.[dev]' 'dask[bag]' networkx`, `dask 2026.11.0`, `networkx 3.7`): `pytest -o addopts='' -q -ra tests/test_horn_experiment_validation.py tests/test_face_and_horn_experiments.py tests/test_graph_boundary_experiments.py tests/test_experiment_entrypoints.py -k 'not test_weight_256'` | **`60 passed, 2 deselected`** (`107.16s`, `0 skipped`, first attempt) |
| Fresh `BASE` wheel & isolated smoke | Fresh `/tmp/wheel-base13.EdUDtNpW`, `simplicialtensors-0.1.0-py3-none-any.whl`: **`116,461` bytes**, SHA-256 `bcd6bff47732d48a2a31fe1f4a45dd9035c3430c979a8a59d5f996cccd5666ae` | `pip check` OK in both venvs; isolated `core` & `optional` `wheel_smoke.py` passed (30 files each; both opposite modes failed with expected `RuntimeError`); `horn_map_reduce` reported **`144` missing indices** |

### B. `TESTED` (`addd9ed3170b4898e06b8d897e591521c48c804b`)

| Suite / check | Environment & command | Result |
| --- | --- | --- |
| Core `verify_batch13_core "$TESTED"` | Core `.venv` (`Python 3.13.5`): full `verify_batch13_core "$TESTED"` including `--verify-products`, `--verify-module`, `--verify-extensions`, all `-O` rejections, and file/module charts | **`1079 passed, 25 skipped, 186 subtests passed`** (`1008.28s`; total script `35m34s`; `+6` new test functions over `BASE`, exact same 25 skips: `18 sage.all`, `5 networkx`, `2 dask`); all linters, CLI verifiers, and `-O` controls passed |
| Separate fresh optional 4-file selection | Fresh `/tmp/opt-tested13.ZQ3jFqQa` (`-e '.[dev]' 'dask[bag]' networkx`, `dask 2026.11.0`, `networkx 3.7`): exact 4-file command with `-k 'not test_weight_256'` | **`60 passed, 2 deselected`** (`147.87s`, `0 skipped`, first attempt) |
| Fresh `TESTED` wheel & isolated smoke | Fresh `/tmp/wheel-tested13.itBHJAbQ`, `simplicialtensors-0.1.0-py3-none-any.whl`: **`116,461` bytes**, SHA-256 `0715e4e8fe6d6e5e620d81b0f07c9f7474b6ebafd33df1e2c7fbdd0685fae319` | `pip check` OK in both venvs; isolated `core` & `optional` `wheel_smoke.py` passed (30 files each; both opposite modes failed with expected `RuntimeError`); `horn_map_reduce` reported **`144` missing indices** |
| Clean detached worktree replay | Fresh `git worktree add --detach /tmp/replay-tested13.iTojPpJO/tree addd9ed3170b4898e06b8d897e591521c48c804b`, fresh `.venv`, two `pip install -e '.[dev]'` + `pip check`, `verify_batch13_core "$TESTED"`, and combined `--verify-products --verify-module --verify-extensions "$charts"` | **`1079 passed, 25 skipped, 186 subtests passed`** (`1036.39s`; total replay `44m20s`); standalone algebraic outputs matched `TESTED` byte-for-byte (`26,032`, `94,893`, `4,730` bytes); combined invocation completed in `444s` matching the `125,655`-byte algebraic prefix byte-for-byte (`REPLAY_ALL_CLEAN_OK`); worktree removed |
| Separate nine-file SagePod archive replay | Running `sagepod` (`localhost/sagepod-sagemath:10.10-pycryptosat`, `SageMath 10.10`, `Python 3.13.5`, `NumPy 2.4.4`, `SciPy 1.17.1`, `SymPy 1.14.0`, `pytest 9.0.2`), clean `git archive --format=tar addd9ed3170b4898e06b8d897e591521c48c804b`, inside container only `unset PYTHONFAULTHANDLER` and `export PYTHONPATH="$work/src:$work"`, `/sage/sage -python -m pytest -p no:faulthandler -o addopts="" -q -ra` on the 9 files from [wsl2_development.md](wsl2_development.md#optional-sagemath-replay-with-sagepod) | **`250 passed, 0 skipped, 0 failed`** (`83.46s`, exit `0`) |
| Draft report documentation/metadata check | Core `.venv` on `TESTED` with this report draft present: `python -m pytest -o addopts='' -q tests/test_documentation_links.py tests/test_package_metadata.py` | **`10 passed`** (`3.57s`, exit `0`; rerun on final text before commit) |

### C. Hosted GitHub Actions status by exact commit SHA (checked via GitHub REST API before push)

| Revision | Exact SHA | Workflow run ID | Status / Conclusion | URL |
| --- | --- | --- | --- | --- |
| Prior Batch 12 report | `c14411fd279fb1b0143ea353a98eef8adc5476af` | `51625389216` | `completed` / `success` (`push`, `2026-12-24T16:31:27Z`) | `https://github.com/flengyel/SimplicialTensors/actions/runs/51625389216` |
| `BASE` (Batch 12 review + Batch 13 assignment) | `a37ad22dcc46de012759e38d26da1eac22aaa678` | `51702123859` | `completed` / `success` (`push`, `2026-12-25T01:30:19Z`) | `https://github.com/flengyel/SimplicialTensors/actions/runs/51702123859` |
| `TESTED` | `addd9ed3170b4898e06b8d897e591521c48c804b` | — | **Absent** before push (local commit not yet pushed) | — |
| `REPORT` | *(relayed after commit and push)* | — | **Pending** post-push trigger on `origin/main` | — |

---

## 8. Interruptions, retries, and limitations

- **Zero verification retries or interruptions:** All `BASE`, `TESTED`, optional, isolated wheel, detached worktree, combined chart, and SagePod verification runs passed cleanly on the first attempt.
- **Development bug fixed before Topic 2 commit:** During Topic 2 development, `_gf2_mat_mul(left, right)` inferred output columns from `len(right[0]) if inner else 0`, which returned a $1 \times 0$ matrix instead of a $1 \times 1$ zero matrix when an intermediate homology group had dimension $0$ (first hit at `S^3(2, 2)` where $\dim E_2^{2, 3}(S^3) = 0$). Adding an explicit `cols` parameter to `_gf2_mat_mul` fixed zero-dimensional intermediate matrix products cleanly before committing Topic 2.
- **Local Python version coverage:** Local WSL2 verification runs on `Python 3.13.5` only; `Python 3.10`, `3.11`, and `3.12` are covered by hosted GitHub Actions CI after push.
- **Scope boundary:** Zero changes to `src/`, benchmark code/tests, other experiments/tests, packaging, CI, manuscripts, notebooks, research notes, generated outputs, or earlier handoff documents. Stopping after push and remote readback for coordinator review before any Batch 14.
