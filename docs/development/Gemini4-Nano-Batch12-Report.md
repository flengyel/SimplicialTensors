# Gemini 4 Nano · Batch 12 Evidence Report

24 December 2026 · Debian WSL2 · `flengyel/SimplicialTensors` · `main`

## Executive mathematical result: simultaneous $\mathbb F_2[\ell, r]$-module and the two splitting questions

On the $E_2$ page of the unstable mod-two Adams spectral sequence for $S^{14}$, the total $10$-dimensional space across filtrations $4 \le f \le 8$ in stem $33$ decomposes as a **simultaneous $\mathbb F_2[\ell, r]$-module** (with $\ell = h_0^{\mathrm{left}}$ and $r = h_0^{\mathrm{right}}$) into four direct summands:

$$
E_2^{33,4..8}(S^{14})
\;=\;
\underbrace{\langle a, ra, r^2 a \rangle}_{\mathbb F_2[r]/(r^3),\;\ell = r}
\;\oplus\;
\underbrace{\langle z \rangle}_{\mathbb F_2,\;\ell = r = 0}
\;\oplus\;
\underbrace{M}_{\langle x, y, rx, ry, t \rangle \;\cong\; B^*}
\;\oplus\;
\underbrace{\langle u \rangle}_{\mathbb F_2,\;\ell = r = 0},
$$

where the basis representatives in filtrations $(4, 5, 6, 7, 8)$ are $a = [A]$ ($f=4$), $(ra, z) = ([RA], [Z])$ ($f=5$), $(r^2 a, x, y) = ([R^2 A], [p], [c])$ ($f=6$), $(rx, ry, u) = ([Rp], [Rc], [b])$ ($f=7$), and $t = [R^2 p] = [R^2 c]$ ($f=8$). Here $M = \langle x, y, rx, ry, t \rangle$ is a **$5$-dimensional indecomposable $\mathbb F_2[\ell, r]$-module** isomorphic to the $\mathbb F_2$-linear dual $B^*$ of the $5$-dimensional commutative local algebra

$$
B = \mathbb F_2[\ell, r] / (\ell^2 + \ell r,\; r^3,\; \ell r^2),
$$

with $1$-dimensional socle $\operatorname{soc}(M) = \mathbb F_2 t$ ($rx = [Rp]$, $ry = [Rc] = \ell y$, $t = [R^2 p] = r(rx) = r(ry) = \ell(ry)$, while $\ell x = 0$, $\ell(rx) = 0$, $\ell t = rt = 0$).

### Two distinct splitting questions for the Hopf map $H_{14}|_M$

Restricting $H_{14}: E_2^{33,f}(S^{14}) \to E_2^{20,f-1}(S^{27})$ to $M$ gives a surjection onto the $2$-dimensional right module $I = \langle [RG], [R^2 G] \rangle$ ($f = 5, 6$ on $S^{27}$) with $H_{14}(x) = [RG]$, $H_{14}(rx) = [R^2 G]$, and $\ker(H_{14}|_M) = \langle y, ry, t \rangle = \mathbb F_2[r] y$:

1. **Right-module splitting (exists):** Because $H_{14}$ is strictly $\mathbb F_2[r]$-linear and $r^2(x + y) = t + t = 0$, the assignment
   $$
   s_R([RG]) = x + y, \qquad s_R([R^2 G]) = rx + ry
   $$
   is an exact $\mathbb F_2[r]$-linear section of $H_{14}|_M: M \to I$ ($H_{14}(s_R([RG])) = [RG]$, $r\cdot s_R([RG]) = s_R([R^2 G])$, $r^2 \cdot s_R([RG]) = 0$).
2. **Simultaneous $\mathbb F_2[\ell, r]$-module splitting (obstructed under both left actions on $I$):**
   - *Usual left action on $E_2(S^{27})$:* $H_{14}|_M$ is **not even left linear**, since $\ell x = 0$ gives $H_{14}(\ell x) = 0$ whereas $\ell H_{14}(x) = \ell[RG] = [R^2 G] \ne 0$.
   - *Induced quotient left action on $I \cong M/\ker(H_{14}|_M)$:* Because $\operatorname{im}(\ell|_M) = \langle ry, t \rangle \subseteq \langle y, ry, t \rangle = \ker(H_{14}|_M)$, the quotient left action induced on $I$ is **identically zero** ($\ell_{\mathrm{ind}} = 0$). Even if we allow **ungraded** lifts $w = x + c_y y + c_{ry} ry + c_t t \in M$ of $[RG]$ ($8$ choices of $(c_y, c_{ry}, c_t) \in \mathbb F_2^3$), we obtain
     $$
     \ell w = c_y ry + c_{ry} t, \qquad r^2 w = (1 + c_y) t.
     $$
     Preserving $\ell_{\mathrm{ind}}([RG]) = 0$ forces $c_y = c_{ry} = 0$, whereas preserving $r^2([RG]) = 0$ forces $c_y = 1$, a contradiction ($0 = 1$ in $\mathbb F_2$). Exhaustive evaluation over all $8$ ungraded lifts confirms $0$ valid simultaneous sections.

- **Scope boundary with Baer's exported charts:** On Baer's pinned CSVs (`E2_76.csv`–`E8_76.csv`), our independent $E_2$ calculation establishes the dimensions $(1, 2, 3, 3, 1)$, simultaneous $(\ell, r)$ structure, perfect pairing, and section obstruction strictly on $E_2$ without using chart labels or suffixes as chain certificates. Exported chart differentials (`d2` arrows) and the topological extension proof in [unstable_sphere_groups_at_two.md](../research/unstable_sphere_groups_at_two.md#splitting-the-extension-on-the-16-sphere) remain logically separate.

---

## 1. Revisions, environment, and topic commits

- **Assignment:** [Gemini4-Nano-Batch12.md](Gemini4-Nano-Batch12.md) (verified byte-for-byte against `$BASE:docs/development/Gemini4-Nano-Batch12.md`)
- **Prior review:** [Gemini4-Nano-Batch11-Review.md](Gemini4-Nano-Batch11-Review.md)
- **Prior Batch 11 report (preserved untouched):** `a697cdf2d42a5f96c9547dc7d0b6ab320501c540` ([Gemini4-Nano-Batch11-Report.md](Gemini4-Nano-Batch11-Report.md))
- **Baseline (`BASE`):** `0c7bba49565feecc73a1f47d4cc56c61a6286ef8` (sole intervening commit after `a697cdf`: Batch 11 review + Batch 12 assignment; `origin` verified `git@github.com:flengyel/SimplicialTensors.git`)
- **Final tested implementation (`TESTED`):** `2a9b689dde5b5d87e51a6f4c9ea5cdc1d7287299`
- **Report commit (`REPORT`):** committed alone directly on top of `TESTED` (full SHA relayed after commit, push, and byte-for-byte remote readback).

### Host, core, optional, and SagePod versions (Debian WSL2)

| Component | Version / details |
| --- | --- |
| OS / Kernel | Debian GNU/Linux 13 (trixie), `Linux 6.6.87.2-microsoft-standard-WSL2 x86_64` |
| Core `.venv` Python & runtime | `Python 3.13.5` (`Aug 10 2026`, GCC `14.2.0`), `numpy 2.5.5`, `scipy 1.18.1`, `sympy 1.14.0`, `SimplicialTensors 0.1.0` (editable from `src/`, verified free of `dask`, `networkx`, `sage`) |
| Core `.venv` dev tools | `pytest 9.2.0`, `ruff 0.17.8`, `mypy 2.5.0`, `bandit 1.9.4` |
| Optional isolated env packages | `dask 2026.11.0` (`dask[bag]`), `networkx 3.7` |
| Separate SagePod container | `sagepod` (`localhost/sagepod-sagemath:10.10-pycryptosat`, pod `pod_sagepod`): `SageMath 10.10` (Release Date `2026-09-28`), `Python 3.13.5`, `NumPy 2.4.4`, `SciPy 1.17.1`, `SymPy 1.14.0`, `pytest 9.0.2` |

### Batch 12 topic commits (`BASE..TESTED`: 3 commits, 4 allowed files, `+1906/-53`; 0 changes to `src/`, benchmark code/tests, other experiments/tests, packaging, CI, manuscripts, notebooks, research notes, generated results, or earlier handoffs)

| # | Full Git SHA | Sole parent SHA | Subject | Files & diffstat |
| --- | --- | --- | --- | --- |
| 1 | `45bce8dc56d292c0b377709c6f4b978789dbb88b` | `0c7bba49565feecc73a1f47d4cc56c61a6286ef8` | Distinguish probe worker validation fields from parent-added fields | `docs/experiments/integer_linalg_benchmarks.md` (`+8/-5`) |
| 2 | `81d7e8593b670d40323341e66727dcaf28db8c7d` | `45bce8dc56d292c0b377709c6f4b978789dbb88b` | Harden sparse verifier and add simultaneous S14 module and Hopf section checks | `experiments/sphere_adams_comparison.py`, `tests/test_sphere_adams_comparison.py` (`+1837/-35`) |
| 3 (`TESTED`) | `2a9b689dde5b5d87e51a6f4c9ea5cdc1d7287299` | `81d7e8593b670d40323341e66727dcaf28db8c7d` | Document general l/r relations, S14 simultaneous module, and chart checks | `docs/experiments/sphere_adams_comparison.md` (`+61/-13`) |

`git diff --check 0c7bba49565feecc73a1f47d4cc56c61a6286ef8 2a9b689dde5b5d87e51a6f4c9ea5cdc1d7287299` exited `0`. File SHA-256 at `TESTED`:
- `docs/experiments/integer_linalg_benchmarks.md`: `fd01bb722419c20dfa5cd7886c751c9828e6ab2e79526f126f95c28d26e605ac`
- `experiments/sphere_adams_comparison.py`: `7eb97bd9d66d286072b037185394424330eea7b1a00682a91ca81f6ca2be864c`
- `tests/test_sphere_adams_comparison.py`: `2dc9d5ca0db8f3c30cebd93b23b4694fd152dbe3a191b9b0105826cfccfafef4`
- `docs/experiments/sphere_adams_comparison.md`: `5029951aa952dafc9ac553ecf4319ae5d1344d30df6ee97d5374f85cc39ad459`

---

## 2. Batch 11 review findings reproduced on `BASE` and closed on `TESTED` (§2)

1. **Hardened `verify_sparse_detector` input validation (§2.1):**
   - *Reproduced on `BASE`:* Passing doubled invalid words `bad=(0,)` or `bad=(1, 0)` to `verify_sparse_detector(2, 1, 1, u, v)` or `(v, u)` succeeded because XOR cancelled the duplicate raw words before domain checks; `verify_sparse_detector(0, 0, 0, [()], [()])` accepted the empty unit at `sphere=0`; and `expected_value=True` or `1.0` was accepted instead of rejecting non-int/bool values.
   - *Closed on `TESTED`:* `verify_sparse_detector` validates `sphere >= 1`, `stem >= 0`, `filtration >= 1` (each exact `int`, not `bool`), `expected_value` exact `int` in `{0, 1}` (rejecting `bool` and `float`), and checks every raw word in both `cycle` and `detector` against the admissible basis of $C_{\text{sphere}}(\text{stem}, \text{filtration})$ **before** XOR reduction. Regressed in `test_sparse_detector_validation_and_decisive_negative_control`.
2. **Homogeneous representative-change lift test (§2.2):**
   - *Reproduced on `BASE`:* The old perturbation `h = (15, 6)` had length 2, so `d(S(15, 6))` had length 4 and mixed filtrations `[4, 5]` inside `U' = U + d(Sh)`.
   - *Closed on `TESTED`:* Replaced with the homogeneous chain `h = (15, 6, 0)` in $C_{29}(21, 3)$, giving $S_{15} h \in C_{15}(35, 4)$ and homogeneous $U' = U + d(S_{15} h) \in C_{15}(34, 5)$ (length $80$ for $W_{69}$ and $69$ for $W_{62}$), with $a' = a + dh \in C_{29}(20, 4)$ (length $14$ and $2$), $H_{15}(U') = a'$, and $dU' = dU = RZ$. Regressed in `test_connecting_map_proof_regression_and_operator_domains`.
3. **Decisive incoming-column negative control (§2.3):**
   - *Closed on `TESTED`:* Deleting `(2, 4, 5, 3, 3, 3)` from the $41$-term sparse detector for $R^2 G$ leaves the $40$-term functional pairing to $1$ on the boundary `d(2, 4, 5, 4, 6)` (an incoming column of $C_{27}(20, 6)$) while keeping the pairing with $R^2 G$ unchanged at $1$, isolating incoming-column orthogonality without touching the target value. Regressed in `test_sparse_detector_validation_and_decisive_negative_control`.
4. **Documentation prose closures (§2.4):**
   - `docs/experiments/integer_linalg_benchmarks.md` (Topic 1): Distinguished the worker-validated fields (`peaks`, `rss_mib`, `verification`, `observation`, `timed_out`) from parent-added wrapper fields (`resource_limits`) in the bounded HNF probe documentation.
   - `docs/experiments/sphere_adams_comparison.md` (Topic 3): Replaced ambiguous wording ("zero-chain", "witnesses" vs "certificates", "independent proof" of exported arrows) and documented all Batch 12 identities, basis recovery, action matrices, perfect pairing, section obstruction, `--verify-module`, and chart-suffix non-identification.

---

## 3. General $\ell, r, T$ relations on $E_2(S^N)$ (§3)

On the free $\Lambda$-algebra, $L_0 R = R L_0$ holds identically because appending $\lambda_0$ on the right commutes with prepending $\lambda_0$ on the left (straightening of $\lambda_0 \lambda_i$ never modifies the rightmost factor unless a single-letter word is straightened, and $\lambda_0 \lambda_0 = 0$ on both sides). Verified directly on all **$1{,}205$** small unstable words ($2 \le N \le 15, 0 \le s \le 8, 0 \le f \le 3$).

For $N \ge 2$, the Batch 11 derivation identity $dD + Dd = E(L_0 + R)$ with $H_{N+1} D = E^2 H_N$ induces $T := \ell + r = P_{N+1} E^2 H_N$ on $E_2(S^N)$. Combining $T = P_{N+1} E^2 H_N$ with the Batch 11 homotopy $J_{N+1}$ (where $n = N + 1 \ge 3$ has parity opposite to $N$, so $\ell P_n E^2 = 0$ for odd $n$ and $\ell P_n E^2 = r P_n E^2$ for even $n$) and $H_N P_{N+1} = 0$ (exactness of the EHP sequence) yields the exact parity-dependent polynomial relations on $E_2(S^N)$:

| Parity of $N$ ($N \ge 2$) | Parity of $n = N+1$ | $\ell P_n E^2$ | $\ell T$ | $\ell^2$ | $T^2$ |
| --- | --- | --- | --- | --- | --- |
| **Even $N$** (e.g. $N = 14$) | Odd $n$ | $0$ | $\ell T = 0$ | $\ell^2 = \ell r$ | $T^2 = r T$ |
| **Odd $N$** (e.g. $N = 15$) | Even $n$ | $r P_n E^2$ | $\ell T = r T$ | $\ell^2 = r^2$ | $T^2 = 0$ |

Verified directly by exact linear algebra on **$30$ small computed homology groups** ($2 \le N \le 9, 1 \le s \le 6, 1 \le f \le 3$), including explicit nonzero $T$ at $N = 2$ (e.g. $x = (1) \in E_2^{1,1}(S^2)$ has $\ell[1] = 0$, $r[1] = [(1,0)] \ne 0$, so $T[1] = [(1,0)] \ne 0$ and $\ell T[1] = 0, T^2[1] = rT[1]$).

---

## 4. Sparse quotient basis recovery, exact ranks, traced primitives, and dual bases (§4)

### Basis recovery algorithm (no hardcoded supports or chart labels)

`recover_quotient_cycles_sparse(sphere, stem, filtration)` constructs an $\mathbb F_2$-basis of $E_2^{s,f}(S^N) = \ker(D_+)/\operatorname{im}(D_-)$ from scratch:
1. Build the admissible bases of $C_N(s+1, f-1)$, $C_N(s, f)$, and $C_N(s-1, f+1)$ and verify $D_+ D_- = 0$ on every source word.
2. Row-reduce incoming columns $D_-$ over $\mathbb F_2$ as sparse integer bitsets, recording the incoming pivot row indices.
3. Restrict $D_+$ to the nonpivot middle indices and eliminate outgoing images $D_+(e_i)$ by pivot row while maintaining each reduced row's nonpivot source combination `combo` as a bitset.
4. Whenever an outgoing column reduces to zero, `combo` is an exact cycle in $\ker(D_+)$ (since $D_+(\text{combo}) = 0$) whose nonpivot coordinates are linearly independent modulo $\operatorname{im}(D_-)$.

Running this on $C_{13}(33, 6)$ and $C_{13}(33, 7)$ recovers the two new independent $C_{13}$-supported cycles automatically (with $H_{14}(c) = H_{14}(b) = 0$ guaranteed by support in $C_{13} \subset C_{14}$):
- **`c` in $C_{13}(33, 6)$ ($45$ terms, max word `(12, 3, 5, 7, 3, 3)`):**
  `[(2, 3, 5, 9, 7, 7), (2, 4, 6, 7, 7, 7), (3, 4, 4, 8, 7, 7), (3, 6, 4, 6, 7, 7), (3, 6, 6, 4, 7, 7), (4, 4, 4, 7, 7, 7), (4, 5, 5, 5, 7, 7), (4, 6, 4, 5, 7, 7), (4, 7, 3, 5, 7, 7), (4, 7, 4, 4, 7, 7), (4, 7, 6, 4, 5, 7), (4, 7, 7, 3, 5, 7), (4, 7, 7, 9, 3, 3), (4, 7, 8, 6, 5, 3), (5, 8, 2, 4, 7, 7), (6, 7, 2, 4, 7, 7), (6, 9, 2, 4, 5, 7), (6, 9, 3, 3, 5, 7), (6, 9, 4, 6, 5, 3), (6, 9, 5, 7, 3, 3), (7, 3, 3, 6, 7, 7), (7, 5, 3, 4, 7, 7), (7, 5, 4, 5, 9, 3), (7, 5, 5, 4, 5, 7), (7, 6, 2, 4, 7, 7), (7, 6, 3, 5, 9, 3), (7, 6, 5, 3, 5, 7), (7, 6, 5, 9, 3, 3), (7, 6, 6, 6, 5, 3), (7, 7, 3, 4, 5, 7), (7, 7, 6, 5, 5, 3), (7, 8, 2, 4, 5, 7), (7, 8, 3, 3, 5, 7), (7, 8, 4, 6, 5, 3), (7, 8, 5, 7, 3, 3), (7, 9, 2, 3, 5, 7), (7, 9, 4, 5, 5, 3), (7, 9, 4, 7, 3, 3), (7, 9, 8, 3, 3, 3), (8, 3, 3, 5, 7, 7), (11, 2, 2, 4, 7, 7), (12, 3, 2, 4, 5, 7), (12, 3, 3, 3, 5, 7), (12, 3, 4, 6, 5, 3), (12, 3, 5, 7, 3, 3)]`
- **`b` in $C_{13}(33, 7)$ ($44$ terms, max word `(5, 5, 3, 6, 6, 5, 3)`):**
  `[(1, 2, 3, 6, 7, 7, 7), (2, 2, 4, 4, 7, 7, 7), (2, 3, 5, 4, 5, 7, 7), (3, 1, 2, 3, 6, 11, 7), (3, 2, 2, 4, 6, 9, 7), (3, 2, 3, 3, 6, 9, 7), (3, 2, 3, 4, 5, 9, 7), (3, 2, 3, 5, 6, 7, 7), (3, 2, 3, 5, 8, 5, 7), (3, 2, 4, 3, 5, 9, 7), (3, 2, 4, 5, 5, 7, 7), (3, 2, 4, 5, 7, 5, 7), (3, 2, 4, 6, 6, 5, 7), (3, 2, 4, 6, 10, 5, 3), (3, 3, 2, 4, 7, 7, 7), (3, 3, 3, 3, 5, 9, 7), (3, 3, 4, 3, 6, 7, 7), (3, 3, 5, 4, 6, 9, 3), (3, 3, 5, 5, 5, 9, 3), (3, 3, 6, 3, 4, 7, 7), (3, 3, 6, 3, 6, 9, 3), (3, 3, 6, 6, 9, 3, 3), (3, 4, 2, 3, 5, 9, 7), (3, 4, 3, 3, 6, 7, 7), (3, 4, 3, 4, 7, 5, 7), (3, 4, 4, 5, 5, 5, 7), (3, 4, 4, 5, 9, 5, 3), (3, 4, 5, 3, 4, 7, 7), (3, 4, 5, 5, 4, 5, 7), (3, 4, 5, 6, 3, 5, 7), (3, 4, 6, 5, 3, 5, 7), (3, 4, 6, 6, 6, 5, 3), (3, 4, 6, 7, 5, 5, 3), (3, 4, 7, 4, 3, 5, 7), (3, 4, 8, 3, 3, 5, 7), (3, 4, 8, 5, 5, 5, 3), (3, 4, 8, 9, 3, 3, 3), (4, 2, 2, 4, 7, 7, 7), (4, 4, 2, 4, 5, 7, 7), (4, 5, 2, 3, 5, 7, 7), (5, 5, 3, 3, 5, 9, 3), (5, 5, 3, 5, 3, 5, 7), (5, 5, 3, 5, 9, 3, 3), (5, 5, 3, 6, 6, 5, 3)]`

### Exact sparse $E_2$ rank and verified dual-basis table for `(14, 33, 4..8)`

Every row verified $D_+ D_- = 0$ on **every** source word, exact incoming/outgoing ranks, step-by-step augmented ranks for the basis cycles, exact identity pairing $I_d$ between basis cycles and dual functionals, and orthogonality of every dual functional against **all** original incoming columns of $C_{14}(33, f)$ via hardened `verify_sparse_detector`:

| Bidegree $(N, s, f)$ | $\dim(C_{\text{in}}, C_{\text{mid}}, C_{\text{out}})$ | $(\operatorname{rk} D_-, \operatorname{rk} D_+)$ | $\dim E_2$ | Basis classes | Augmented ranks | Dual functional sizes | Pairing matrix |
| --- | --- | --- | ---: | --- | --- | --- | --- |
| `(14, 33, 4)` | `(86, 865, 4700)` | `(84, 780)` | `1` | `[A]` | `[85]` | `[15]` | `I_1` |
| `(14, 33, 5)` | `(902, 5138, 19788)` | `(818, 4318)` | `2` | `[RA], [Z]` | `[819, 820]` | `[52, 84]` | `I_2` |
| `(14, 33, 6)` | `(5590, 22378, 67513)` | `(4727, 17648)` | `3` | `[R^2 A], [p], [c]` | `[4728, 4729, 4730]` | `[29, 32, 234]` | `I_3` |
| `(14, 33, 7)` | `(25193, 78774, 197074)` | `(20031, 58740)` | `3` | `[Rp], [Rc], [b]` | `[20032, 20033, 20034]` | `[41, 144, 321]` | `I_3` |
| `(14, 33, 8)` | `(91441, 236584, 507692)` | `(68798, 167785)` | `1` | `[R^2 p]` | `[68799]` | `[520]` | `I_1` |

### Traced primitives, derivation certificates, and filtration-9 boundary certificates

All primitives lie in $C_{14}$ (verified $d(\text{primitive}) = \text{target}$ directly as exact chains; complete supports are printed deterministically by `python -m experiments.sphere_adams_comparison --verify-module`):

| Witness / identity | Ambient group | Support size | Role in $\mathbb F_2[\ell, r]$-module proof |
| --- | --- | ---: | --- |
| $V$ with $dV = RZ$ | $C_{14}(34, 5)$ | $59$ terms | Rechecked from Batch 10; gives $r z = 0$ |
| Traced primitive for $R^3 A$ | $C_{14}(34, 6)$ | $322$ terms | Gives $r^3 a = 0$ |
| Traced primitive for $R^2 c + R^2 p$ | $C_{14}(34, 7)$ | $835$ terms | Gives $r(ry) = [R^2 c] = [R^2 p] = t$ |
| Traced primitive for $Rb$ | $C_{14}(34, 7)$ | $235$ terms | Gives $r u = 0$ |
| $D(A)$ with $d(D(A)) = L_0 A + RA$ | $C_{14}(34, 4)$ | $8$ terms | Gives $\ell a = ra$ (and $\ell(ra) = r^2 a$, $\ell(r^2 a) = 0$) |
| $D(Z)$ with $d(D(Z)) = L_0 Z + RZ$ | $C_{14}(34, 5)$ | $24$ terms | Gives $\ell z = rz = 0$ |
| $D(c)$ with $d(D(c)) = L_0 c + Rc$ | $C_{14}(34, 6)$ | $220$ terms | Gives $\ell y = ry$ (and $\ell(ry) = r(ry) = t$) |
| $D(b)$ with $d(D(b)) = L_0 b + Rb$ | $C_{14}(34, 7)$ | $237$ terms | Gives $\ell u = ru = 0$ |
| $J_{15} G$ ($18$ terms), $R J_{15} G$, $R^2 J_{15} G$ | $C_{14}(34, 6..8)$ | $18$ terms each | Direct boundary certificates $d(R^k J_{15} G) = L_0(R^k p)$ for $k = 0, 1, 2$ (gives $\ell x = \ell(rx) = \ell t = 0$, including $f = 9$ with no truncation) |
| $K = A_{15}(R^3 G) + d(A_{15} Y)$ | $C_{14}(34, 8)$ | $109$ terms | Direct boundary certificate $dK = R^3 p$ (gives $rt = 0$ in $f = 9$ with no truncation) |

Explicit small derivation primitives ($D(A)$, $D(Z)$):
- `D(A)` ($8$ terms): `[(8, 7, 11, 8), (8, 7, 12, 7), (8, 8, 11, 7), (9, 7, 11, 7), (12, 7, 7, 8), (12, 7, 8, 7), (12, 8, 7, 7), (13, 7, 7, 7)]`
- `D(Z)` ($24$ terms): `[(6, 9, 11, 7, 1), (6, 9, 11, 8, 0), (6, 9, 12, 7, 0), (6, 10, 11, 7, 0), (7, 6, 5, 7, 9), (7, 6, 5, 9, 7), (7, 6, 7, 7, 7), (7, 7, 5, 7, 8), (7, 7, 5, 8, 7), (7, 7, 6, 7, 7), (7, 9, 11, 7, 0), (8, 6, 5, 7, 8), (8, 6, 5, 8, 7), (8, 6, 6, 7, 7), (10, 9, 7, 7, 1), (10, 9, 7, 8, 0), (10, 9, 8, 7, 0), (10, 10, 7, 7, 0), (11, 3, 5, 7, 8), (11, 3, 5, 8, 7), (11, 3, 6, 7, 7), (11, 4, 5, 7, 7), (11, 9, 7, 7, 0), (12, 3, 5, 7, 7)]`

---

## 5. Complete $10 \times 10$ action matrices, perfect pairing, and section obstruction (§5)

In the ordered $10$-vector basis `(a, ra, z, x, y, r2a, rx, ry, u, t)` (columns act on basis vectors; entry $(i, j)$ is the coordinate of $\ell(e_j)$ or $r(e_j)$ along $e_i$):

### Left action matrix $\ell$ ($10 \times 10$ over $\mathbb F_2$)

| Output $\backslash$ Input | `a` | `ra` | `z` | `x` | `y` | `r2a` | `rx` | `ry` | `u` | `t` |
| --- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| `a` | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| `ra` | **1** | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| `z` | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| `x` | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| `y` | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| `r2a` | 0 | **1** | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| `rx` | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| `ry` | 0 | 0 | 0 | 0 | **1** | 0 | 0 | 0 | 0 | 0 |
| `u` | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| `t` | 0 | 0 | 0 | 0 | 0 | 0 | 0 | **1** | 0 | 0 |

### Right action matrix $r$ ($10 \times 10$ over $\mathbb F_2$)

| Output $\backslash$ Input | `a` | `ra` | `z` | `x` | `y` | `r2a` | `rx` | `ry` | `u` | `t` |
| --- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| `a` | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| `ra` | **1** | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| `z` | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| `x` | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| `y` | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| `r2a` | 0 | **1** | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| `rx` | 0 | 0 | 0 | **1** | 0 | 0 | 0 | 0 | 0 | 0 |
| `ry` | 0 | 0 | 0 | 0 | **1** | 0 | 0 | 0 | 0 | 0 |
| `u` | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| `t` | 0 | 0 | 0 | 0 | 0 | 0 | **1** | **1** | 0 | 0 |

Both matrices satisfy $\ell r = r \ell$, $\ell^2 = \ell r$, $r^3 = 0$, and $\ell r^2 = 0$, matching the even-$N$ theorem for $N = 14$ with $T = \ell + r$ nonzero precisely on $x$ ($Tx = rx$) and $rx$ ($T(rx) = t$).

### Perfect pairing $B \times M \to \mathbb F_2$ and indecomposability of $M$

On $M = \langle x, y, rx, ry, t \rangle$, define $\varphi \in M^*$ as the coordinate functional of $t$, i.e. $\varphi(t) = 1$ and $\varphi(x) = \varphi(y) = \varphi(rx) = \varphi(ry) = 0$. The pairing $\langle f, m \rangle = \varphi(f \cdot m)$ between $B = \mathbb F_2[\ell, r]/(\ell^2 + \ell r, r^3, \ell r^2)$ (ordered monomial basis $1, \ell, r, \ell r, r^2$) and $M$ (ordered basis $x, y, rx, ry, t$) has the exact $5 \times 5$ matrix of **rank $5$** over $\mathbb F_2$:

| $B \backslash M$ | `x` | `y` | `rx` | `ry` | `t` |
| --- | :-: | :-: | :-: | :-: | :-: |
| `1` | 0 | 0 | 0 | 0 | **1** |
| `l` | 0 | 0 | 0 | **1** | 0 |
| `r` | 0 | 0 | **1** | **1** | 0 |
| `lr` | 0 | **1** | 0 | 0 | 0 |
| `r^2` | **1** | **1** | 0 | 0 | 0 |

Because the pairing is nondegenerate ($M \cong B^*$) and $\operatorname{soc}(M) = \ker(\ell|_M) \cap \ker(r|_M) = \mathbb F_2 t$ is $1$-dimensional, $M$ cannot decompose as a direct sum of two nonzero submodules (any direct-sum decomposition would split $\operatorname{soc}(M)$ into two nonzero pieces).

### Exhaustive verification of the $8$ ungraded lifts of $[RG]$

Every ungraded lift of $[RG] \in I$ in $M$ has the form $w = x + c_y y + c_{ry} ry + c_t t$ with $(c_y, c_{ry}, c_t) \in \mathbb F_2^3$:

| $(c_y, c_{ry}, c_t)$ | $w$ | $\ell w$ | $r^2 w$ | Verdict as simultaneous section ($I$ with $\ell_{\mathrm{ind}} = 0$) |
| --- | --- | --- | --- | --- |
| `(0, 0, 0)` | $x$ | $0$ | $t \ne 0$ | Fails $r^2 = 0$ |
| `(0, 0, 1)` | $x + t$ | $0$ | $t \ne 0$ | Fails $r^2 = 0$ |
| `(0, 1, 0)` | $x + ry$ | $t \ne 0$ | $t \ne 0$ | Fails induced left-linearity ($\ell = 0$) and $r^2 = 0$ |
| `(0, 1, 1)` | $x + ry + t$ | $t \ne 0$ | $t \ne 0$ | Fails induced left-linearity ($\ell = 0$) and $r^2 = 0$ |
| `(1, 0, 0)` | $x + y$ | $ry \ne 0$ | $0$ | Valid right section $s_R$; fails induced left-linearity ($\ell = 0$) |
| `(1, 0, 1)` | $x + y + t$ | $ry \ne 0$ | $0$ | Valid ungraded right lift; fails induced left-linearity ($\ell = 0$) |
| `(1, 1, 0)` | $x + y + ry$ | $ry + t \ne 0$ | $0$ | Valid ungraded right lift; fails induced left-linearity ($\ell = 0$) |
| `(1, 1, 1)` | $x + y + ry + t$ | $ry + t \ne 0$ | $0$ | Valid ungraded right lift; fails induced left-linearity ($\ell = 0$) |

---

## 6. Chart verification counts by stage and stem-33 $S^{14}$ comparison (§6)

Pinned Baer CSV files from `https://github.com/hbaer/uass` commit `1338044f5c79e69a5c7906097a2c704f3ec26882`:

| Page | File | Verified Git blob SHA-1 | Parsed rows | Retained rows |
| --- | --- | --- | ---: | ---: |
| `E2` | `E2_76.csv` | `e14fb9862794945c71242f22db114e81b6cf2840` | `103,460` | `3,049` |
| `E3` | `E3_76.csv` | `7569cddf674257fdd9b9416178168b1fba1a2598` | `71,068` | `2,209` |
| `E4` | `E4_76.csv` | `bbef9836e79739a0664116dcf99d814048159ce8` | `62,070` | `2,086` |
| `E5` | `E5_76.csv` | `4e45a070a3d382450898d21d40081cba9ef5be3a` | `56,370` | `1,969` |
| `E6` | `E6_76.csv` | `5c2041c2360353159a937eb8fe9ce83fb4abad0a` | `56,364` | `1,969` |
| `E7` | `E7_76.csv` | `2a611295b88519455abbcd97768f2d9e009d923e` | `56,364` | `1,969` |
| `E8` | `E8_76.csv` | `dcc02e07eb5a5b6e501a201a9f950832398ae406` | `56,364` | `1,969` |
| **Total** | **7 files** | **All 7 matched** | **`462,060`** | **`15,220`** (`3,332` distinct names) |

Verified stem-33 $S^{14}$ module chart rows and absences (`check_s14_module_charts`, executed in `verify_all_charts` and `--verify-module "$charts"`):
- `E2` `14_33_6_2`: `representative = '12 3 5 7 3 3'`, `h0target = '14_33_7_1'`, `H = ''`, `drinfo = '2'`, `drtarget = '14_32_8'`.
- `E2` `14_33_7_1`: `representative = '12 3 5 7 3 3 0'`, `h0target = '14_33_8'`, `H = ''`, `drinfo = ''`, `drtarget = ''`.
- `E2` `14_33_7_2`: `representative = '5 5 3 6 6 5 3'`, `h0target = ''`, `H = ''`, `E = '15_33_7_1'`, `drinfo = ''`, `drtarget = ''`.
- `E3`–`E8` `14_33_7_1`: `representative = '5 5 3 6 6 5 3'`, `h0target = ''`, `H = ''`, `E = '15_33_7'`, `drinfo = ''`, `drtarget = ''`.
- Absences verified: `14_33_6_2` and `14_33_7_2` are absent on every page `E3`–`E8`.
- `14_33_6_1` verified on every page `E2`–`E8` to have both `h0target = ''` and `H = ''`.
- **Why repeated suffixes do not identify classes across pages:** Baer's exporter renumbers surviving classes sequentially within each $(N, s, f)$ bidegree on each page. After `14_33_7_1` (`12 3 5 7 3 3 0`, matching $Rc$) disappears from `E3`, the surviving class `14_33_7_2` (`5 5 3 6 6 5 3`, matching $b$) is relabeled to `14_33_7_1` on `E3`–`E8`. Thus suffix `_1` refers to two different classes on `E2` vs `E3`–`E8`; neither chart labels nor suffixes serve as chain certificates.
- **Negative chart controls tested** (in `test_s14_module_charts_and_cli_controls`): a stale suffix (`14_33_7_9`) and a mutated differential target (`14_33_6_2.drtarget`) both raise `AssertionError`, and `python -O -m experiments.sphere_adams_comparison --verify-module` fails with nonzero exit and `"needs assertions"` (without printing `"Verified"`).

---

## 7. Complete serial verification matrix (separated by revision and environment)

All runs were executed strictly serially. Core, optional, and SagePod totals overlap and are never added together.

### A. `BASE` (`0c7bba49565feecc73a1f47d4cc56c61a6286ef8`)

| Suite / check | Environment & command | Result |
| --- | --- | --- |
| Core `verify_batch12_core "$BASE"` | Core `.venv` (`Python 3.13.5`): `pip check`, `pytest -o addopts='' -q -ra`, `ruff` (both commands), `mypy` (30 files), `bandit`, `--print-witnesses`, `--print-lifting-witnesses`, `--verify-products`, file & module charts + `-O` rejections | **`1068 passed, 25 skipped, 186 subtests passed`** (`1650.35s`; total script `53m27s`; exact 25 skips: `18 sage.all`, `5 networkx`, `2 dask`); all linters, witnesses, charts, and `-O` controls exited `0` |
| Separate fresh optional 4-file selection | Fresh `/tmp/opt-base12.*` (`-e '.[dev]' 'dask[bag]' networkx`, `dask 2026.11.0`, `networkx 3.7`): `pytest -o addopts='' -q -ra tests/test_horn_experiment_validation.py tests/test_face_and_horn_experiments.py tests/test_graph_boundary_experiments.py tests/test_experiment_entrypoints.py -k 'not test_weight_256'` | **`60 passed, 2 deselected`** (`257.51s`, `0 skipped`) — see §8 for two prior WSL2-load retries |
| Fresh `BASE` wheel & isolated smoke | Fresh `/tmp/wheel-base12.*`, wheel `simplicialtensors-0.1.0-py3-none-any.whl`: **`116,461` bytes**, SHA-256 `34e2797bfd915b14aed97b566d1e1fcfdff200e4dd61b76d6b825f642bf20fbe` | `pip check` OK in both venvs; `python -I tests/wheel_smoke.py --mode core` passed (30 files; `--mode optional` failed with expected `RuntimeError`); `--mode optional` passed (30 files; `--mode core` failed with expected `RuntimeError`); `horn_map_reduce` reported **`144` missing indices** |

### B. `TESTED` (`2a9b689dde5b5d87e51a6f4c9ea5cdc1d7287299`)

| Suite / check | Environment & command | Result |
| --- | --- | --- |
| Core `verify_batch12_core "$TESTED"` | Core `.venv` (`Python 3.13.5`): `pip check`, `pytest -o addopts='' -q -ra`, both `ruff`, `mypy` (30 files), `bandit`, `--print-witnesses`, `--print-lifting-witnesses`, `--verify-products`, `--verify-module`, `-O --verify-module`, file & module charts + `-O` controls | **`1073 passed, 25 skipped, 186 subtests passed`** (`1135.46s`; total script `38m40s`; `+5` new tests over `BASE`, exact same 25 skips: `18 sage.all`, `5 networkx`, `2 dask`); all linters, CLI verifiers, and `-O` controls passed |
| Separate fresh optional 4-file selection | Fresh `/tmp/opt-tested12.B9IiYQHc` (`-e '.[dev]' 'dask[bag]' networkx`, `dask 2026.11.0`, `networkx 3.7`): exact 4-file command with `-k 'not test_weight_256'` | **`60 passed, 2 deselected`** (`146.15s`, `0 skipped`) on first attempt |
| Fresh `TESTED` wheel & isolated smoke | Fresh `/tmp/wheel-tested12.l5UhsiHX`, wheel `simplicialtensors-0.1.0-py3-none-any.whl`: **`116,461` bytes**, SHA-256 `1310cefc77324300f531ce880b61b0536a0950524a48b7fd593e4417380c83c7` | `pip check` OK in both venvs; `python -I tests/wheel_smoke.py --mode core` passed (30 files; opposite `--mode optional` exited `1` with expected `RuntimeError`); `--mode optional` passed (30 files; opposite `--mode core` exited `1` with expected `RuntimeError`); `horn_map_reduce` reported **`144` missing indices** |
| Clean detached worktree replay | Fresh `git worktree add --detach /tmp/replay-tested12.R5wHKlDQ/tree 2a9b689dde5b5d87e51a6f4c9ea5cdc1d7287299`, fresh `.venv` (`pip install -e '.[dev]'`), `verify_batch12_core "$TESTED"`, `--verify-products "$charts"`, `--verify-module "$charts"` | **`1073 passed, 25 skipped, 186 subtests passed`** (`847.30s`; total replay `28m37s`); all linters, offline + chart `--verify-products` and `--verify-module`, and `-O` controls passed; `git status --porcelain` clean before and after (`REPLAY_CLEAN_OK`); worktree removed |
| Separate nine-file SagePod archive replay | Running container `sagepod` (`localhost/sagepod-sagemath:10.10-pycryptosat`, `SageMath 10.10`, `Python 3.13.5`, `NumPy 2.4.4`, `SciPy 1.17.1`, `SymPy 1.14.0`, `pytest 9.0.2`), clean `git archive --format=tar 2a9b689dde5b5d87e51a6f4c9ea5cdc1d7287299`, inside container only `unset PYTHONFAULTHANDLER` and `export PYTHONPATH="$work/src:$work"`, `/sage/sage -python -m pytest -p no:faulthandler -o addopts="" -q -ra` on the 9 files from [wsl2_development.md](wsl2_development.md#optional-sagemath-replay-with-sagepod) | **`250 passed, 0 skipped, 0 failed`** (`54.74s`, exit `0`) |
| Draft report documentation/metadata check | Core `.venv` on `TESTED` with this report draft present: `python -m pytest -o addopts='' -q tests/test_documentation_links.py tests/test_package_metadata.py` | **`10 passed`** (`2.62s`, exit `0`; rerun on final text before commit) |

### C. Hosted GitHub Actions status by exact commit SHA (checked via GitHub REST API before push)

| Revision | Exact SHA | Workflow run ID | Status / Conclusion | URL |
| --- | --- | --- | --- | --- |
| Prior Batch 11 report | `a697cdf2d42a5f96c9547dc7d0b6ab320501c540` | `51527266778` | `completed` / `success` (`push`, `2026-12-24T06:31:07Z`) | `https://github.com/flengyel/SimplicialTensors/actions/runs/51527266778` |
| `BASE` (Batch 11 review + Batch 12 assignment) | `0c7bba49565feecc73a1f47d4cc56c61a6286ef8` | `51536826523` | `completed` / `success` (`push`, `2026-12-24T07:32:41Z`) | `https://github.com/flengyel/SimplicialTensors/actions/runs/51536826523` |
| `TESTED` | `2a9b689dde5b5d87e51a6f4c9ea5cdc1d7287299` | — | **Absent** before push (local commit not yet pushed) | — |
| `REPORT` | *(relayed after commit and push)* | — | **Pending** post-push trigger on `origin/main` | — |

---

## 8. Interruptions, deviations, and limitations

- **Transient WSL2 CPU-load timeouts during `BASE` optional verification and Topic 2 development (resolved):** During `BASE` optional 4-file verification, elevated background host load (`load average ~11–13` on 4 vCPUs) caused `test_horn_constraint_scripts_exact_sets_and_cli_with_dask` to exceed its 120s subprocess timeout twice (`59 passed, 1 failed`). Running the exact unmodified command again once load eased passed cleanly (`60 passed, 2 deselected in 257.51s`), and the `TESTED` optional 4-file run passed on the first attempt (`60 passed, 2 deselected in 146.15s`). Similarly, during Topic 2 test development under the same load, `test_print_witnesses_cli_and_optimize_rejection` transiently hit its 120s subprocess timeout; its timeout was raised to 240s in `tests/test_sphere_adams_comparison.py` (without changing any mathematical assertion).
- **Local Python version coverage:** Local WSL2 verification runs on `Python 3.13.5` only; `Python 3.10`, `3.11`, and `3.12` are covered only by hosted GitHub Actions CI after push.
- **Hosted CI not yet run on `TESTED`/`REPORT`:** Because `TESTED` and `REPORT` are committed locally before pushing, their hosted GitHub Actions runs are absent/pending until after push and will be reported by exact SHA status in the relay message.
- **No modifications outside Batch 12 scope:** Zero changes to `src/`, benchmark code/tests, other experiments/tests, packaging, CI, manuscripts, notebooks, research notes, generated outputs, or earlier handoff documents. Stopping after push and remote readback for coordinator review before any Batch 13.
