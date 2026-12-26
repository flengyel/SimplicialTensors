# Reproducing the unstable Adams comparisons

[Five unstable sphere groups at the prime two](../research/unstable_sphere_groups_at_two.md) gives the order and extension arguments. `experiments/sphere_adams_comparison.py` combines two finite checks using Python 3.10+ and the standard library only:

1. An **offline mod-two lambda-algebra $E_2$ computation** verifying low-filtration stem-34 dimensions and maps, the power-of-two chain-section criterion for the algebraic Hopf map, the stem-33 doubling cancellation on $S^{16}$, the $h_0$-torsion lifting obstruction on $S^{15}$ and its connecting-map / second-Hopf analysis on $S^{14}$, the derivation $D$, chain homotopy $J_n$, left-multiplication sphere lowering $L C_N \subseteq C_{N-1}$ and universal/parity relations for $T = \ell + r$, the $\mathcal A$-extension classification $\operatorname{Ext}^1_{\mathcal A}(I, K) \cong \operatorname{Hom}_F(I/rI, K/rK) \oplus \operatorname{Hom}_F(I[r], K[r])$, the right-section flag criterion, the left-split normal form up to end isomorphisms and matched blocks $M_{d, e} \cong (F[\ell, T]/(\ell T, \ell^e, T^{d+1}))^*$, four small realizations on $S^4$ and $S^6$, three-sphere Hopf submodules on $S^4, S^8, S^{16}$ with their five proper tails and explicit algebraic isomorphism $M_{2, 3}(+3) \cong M$, full filtration 4–8 groups on $S^{14}$ establishing the simultaneous $\mathbb F_2[\ell, r]$-module, five-dimensional indecomposable summand $M \cong B^*$, Hopf section obstruction across $M$, $V$, and arbitrary source enlargements, the $S^{15}$ odd-sphere check, explicit boundary primitives, and dual linear functional / sparse detector witnesses independently of the CSV `label` column.
2. **Chart checks on Baer's pinned $E_2$–$E_8$ CSV tables** confirming blob hashes before parsing, per-file unique `name` values and numeric degree-column agreement across all 462,060 parsed rows before filtering and across all 15,220 retained page/name pairs (3,332 distinct `name` strings) at aggregate comparison entry, strict semicolon target parsing, $E_2$ multiplicities, page-by-page suspension, product, connecting, Hopf, `label`, and exported $d_2$ entries, $E_8$ bounds, high-filtration cutoffs, and late-differential inputs.

## Independent mod-two lambda-algebra $E_2$ computation

In the full unstable mod-two lambda complex $C_n(s, f)$ for $S^n$ ([Bousfield–Curtis, §§2.3 and 7](https://math.mit.edu/~hrm/palestine/bousfield-curtis-spectral-sequence.pdf#page=3); [Baer, §2](https://arxiv.org/html/2609.23984v1#S2); [Baer's basis, algebraic EHP sequence, and composition conventions](https://github.com/jfbaer/adams-ehp/blob/765bf2f13b8022a7e3c016ba419d778b9a8901df/paper/lambda.tex#L238-L285); first-differential conventions in [baer_integral_lambda.md](baer_integral_lambda.md)), a basis word $(i_1, \ldots, i_f)$ has $f$ nonnegative indices summing to $s$, with $i_1 < n$ and $i_{k+1} \le 2i_k$. Zero and even endings are included; the empty word occurs only at $(s, f) = (0, 0)$, and negative stem or filtration gives zero. The differential $d$ has degree $(-1, 1)$ over $\mathbb F_2$, and $E_2^{s,f}(S^n)$ denotes its homology. Right multiplication $R$ appends a zero on the right; it represents right composition with $h_0 = [\lambda_0]$ and commutes with $d$ because $d\lambda_0 = 0$. Left multiplication $L_0$ prepends a zero and straightens via the lambda Adem relations. The script reuses `admissible`, `reduce_word`, and `d1` from `experiments/baer_integral_lambda.py` (not its odd-ending `ordinary_basis`):

$$
d\lambda_i = \sum_{j=1}^{\lfloor i/2\rfloor} \binom{i - j}{j} \lambda_{i-j}\lambda_{j-1},
\qquad
\lambda_a \lambda_{2a+1+e} = \sum_{0 \le 2k < e} \binom{e - k - 1}{k} \lambda_{a+e-k}\lambda_{2a+1+k} \quad (e \ge 0)
$$

with coefficients reduced modulo $2$ (empty sum $0$ at $e = 0$).

**Validation domains of word and operator helpers** (every check runs on raw input words **before** XOR cancellation, while preserving legitimate zeros, legitimate duplicates, and the empty unit `()`):
- *Raw coordinate types only (`type(coord) is int and coord >= 0`):* formal appending (`right_h0(chain, power)`, where `power` must be an exact nonnegative `int`, rejecting `bool`, `float`, and negative values, appending `power` zeroes without assuming admissibility or a sphere bound), free differentiation (`derivation_D_free`, acting on free words before any straightening), and unrestricted quotient/straightening helpers (`left_h0`, `lambda_differential`, and `derivation_D(..., sphere=None)`). Preconditions: inputs are iterables of tuples of exact nonnegative integers; straightening reduces violations via the lambda Adem relations.
- *Raw coordinate types, admissibility ($i_{k+1} \le 2 i_k$), and sphere first-index bound:* `hopf_section(n, ...)` (domain $C_{2n-1}$, $n \ge 2$), `suspend_chain(..., target_n)` (domain $C_{\text{target\_n}}$, $\text{target\_n} \ge 1$), `hopf_map(n, ...)` (domain $C_n$, $n \ge 1$), `derivation_D(..., sphere=N)` (domain $C_N$, $N \ge 1$), and `theta_map`, `operator_A`, `operator_B`, `homotopy_J` (domain $C_{2n-3}$, $n \ge 3$).
- *Raw coordinate types and membership in a specified bidegree basis:* indexed witness helpers (`encode_chain`, `verify_primitive_witness`, `find_boundary_primitive`, `verify_functional_witnesses`, `compute_functional_witnesses`, `equal_mod_boundaries`, `rank_with_extra_cycles`, `construct_sparse_detector`) and no-basis-allocation raw-word bidegree verifiers (`verify_sparse_detector`, `verify_sparse_dual_basis`), which require exact positive `int` sphere $n \ge 1$ and nonnegative `int` stem and filtration, checking exact letters, admissibility, first bound, length, and sum on every raw word of both arguments before XOR (preserving iterators, the unit `()` in $(0, 0)$ with empty filtration-0 source, zero chains, and valid repetitions). **Only** the single detector verifier `verify_sparse_detector` takes an `expected_value` pairing bit (`exact int` in `{0, 1}`). The dual verifier `verify_sparse_dual_basis` checks raw supports, exact identity pairing $I_d$, and incoming-column annihilation on the **supplied** families only (so it accepts empty families when both inputs are empty); completeness by dimension (`len == dim_E2`) is checked by the caller.

In the lower-level sparse and incoming solvers (`compute_lambda_incoming`, `compute_lambda_e2_sparse`, `recover_quotient_cycles_sparse`), `verify_d_squared` defaults to `True` (checking $D_+ D_- = 0$ on every source word) and can be disabled by direct callers; all six Batch 11 product rows and all five Batch 12 module rows execute with `verify_d_squared=True` enabled.

### When the algebraic EHP chain sequence splits

**Claim.** For $n \ge 2$ put $m = n - 1$. The short exact sequence

$$
0 \longrightarrow C_{n-1}(s, f) \xrightarrow{E} C_n(s, f)
 \xrightarrow{H_n} C_{2n-1}(s - m, f - 1) \longrightarrow 0
$$

admits a bigraded chain section of $H_n$ in all degrees, with the indicated shift, **if and only if** $n$ is a power of two.

*Proof.* Here $E$ includes admissible words by raising the first-index bound, and $H_n$ removes a leading $m$ and kills all words with $i_1 < m$ (including the empty word). Prefixing $m$ defines a linear section $S_n$ because any admissible tail $w$ in $C_{2n-1}$ is either empty or begins with at most $2n - 2 = 2m$, so $(m)w$ is admissible in $C_n$. Partitioning the basis by $i_1 < m$ versus $i_1 = m$ gives exactness at every bidegree.

- **Chain-map property of $H_n$:** Fix a positive integer $N$ and consider the bounds $i_k \le N - 1 + \sum_{j < k}(i_j + 1)$. Every admissible word starting below $N$ satisfies them. Straightening preserves them: for an adjacent violating pair $(a, b)$ with $a \le L$ and $b \le L + a + 1$ ($b = 2a + 1 + e$), every contributing replacement $(c, 2a + 1 + k)$ with $c = b - a - 1 - k$ ($0 \le 2k < e$) satisfies $c \le L$ and $2a + 1 + k \le 2c \le L + c + 1$, and later sums $\sum(i_j + 1)$ are unchanged. With $N = m$, every pair $(m - j, j - 1)$ ($1 \le j \le m/2$) in $d\lambda_m$ leaves bound $m - 1 + (m - j + 1) + j = 2m$ on the first index of any tail $w \in C_{2n-1}$. Hence $(d\lambda_m)w$ straightens into $C_{n-1}$, and $d(S_n w) = (d\lambda_m)w + S_n(dw)$ implies $H_n d = d H_n$.
- **Parity test over $\mathbb F_2$:** Writing $a = \sum_r a_r 2^r$ in binary ($a_r \in \{0, 1\}$), Frobenius gives $(1 + T)^a = \prod_{a_r = 1}(1 + T^{2^r})$ over $\mathbb F_2$, so $\binom{a}{b}$ is odd iff every set bit of $b$ is also set in $a$.
- **Sufficiency ($n = 2^r$):** Here $m = 2^r - 1$ has all ones in binary, so for $1 \le j \le m/2$, $m - j$ is the bitwise complement of $j$. Thus $\binom{m-j}{j}$ is even, $d\lambda_m = 0$, $d(S_n w) = S_n(dw)$, and $R S_n = S_n R$; the direct sum passes to homology respecting $R$.
- **Necessity ($n$ not a power of two):** Put $j = 2^{v_2(n)}$. Because $n/j \ge 3$ is odd, $2j \le m$ and $m - j \equiv -1 \pmod{2j}$, so bit $j$ is set in $m - j$ and $\binom{m-j}{j}$ is odd. The pairs $(m - k, k - 1)$ ($1 \le k \le m/2$) are distinct and admissible, giving $d\lambda_m \ne 0$. In the target complex, the empty word $() \in C_{2n-1}(0, 0)$ is a cycle with zero incoming space $C_{2n-1}(1, -1) = 0$, so $[()] \ne 0$ in $E_2^{0,0}(S^{2n-1})$. Its only possible lift in $C_n(m, 1)$ is $(m)$ (whose own incoming space is $C_n(m + 1, 0) = 0$), and $(m)$ is not a cycle. Hence $H_n$ fails even surjectivity on $E_2^{0,0}(S^{2n-1})$. $\square$

This theorem concerns the algebraic complexes $C_n$ and their homology $E_2(S^n)$. It supplies no topological section.

### Low-filtration stem-34 ranks, representatives, and Hopf kernel

For each full bidegree $(n, s, f)$, the script constructs $C_n(s+1, f-1) \xrightarrow{D_-} C_n(s, f) \xrightarrow{D_+} C_n(s-1, f+1)$, verifies basis membership and $D_+ D_- = 0$ on every incoming basis word, combines equal terms by XOR before bitset encoding, and computes exact $\mathbb F_2$ ranks by Gaussian elimination:

| $n$ | $s$ | $f$ | Source | Middle | Target | $\operatorname{rank} D_-$ | $\operatorname{rank} D_+$ | $\dim E_2$ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 29, 30, 31 each | 19 | 3 | 14 | 80 | 272 | 13 | 66 | 1 |
| 27 | 21 | 3 | 15 | 97 | 362 | 14 | 82 | 1 |
| 10 | 34 | 4 | 27 | 470 | 3367 | 27 | 443 | 0 |
| 11 | 34 | 4 | 39 | 587 | 3894 | 39 | 548 | 0 |
| 14 | 34 | 4 | 85 | 902 | 5138 | 83 | 818 | 1 |
| 15 | 34 | 4 | 100 | 990 | 5451 | 97 | 892 | 1 |
| 16 | 34 | 4 | 114 | 1070 | 5723 | 110 | 958 | 2 |

Stem $34$ also satisfies $\dim E_2(S^n, 34, f) = 0$ for all $f \in \{1, 2, 3\}$ and $n \in \{10, 11, 14, 15, 16\}$. With $u = (5, 7, 7)$, $v = (7, 7, 7)$, $a = (13, 7, 7, 7)$, $b = (7, 9, 11, 7)$, $z = a + b$, and $t = (15, 5, 7, 7)$, direct evaluation gives $du = dv = dt = 0$ and $da = db = (7, 5, 7, 7, 7) \ne 0$, hence $dz = 0$ while the single word $a$ is **not** a cycle. Checking $H_n d = d H_n$ on all source and middle basis words gives $H_{14}(z) = v$, $H_{15}(Ez) = 0$, $H_{16}(E^2 z) = 0$, and $H_{16}(t) = H_{16}(t + E^2 z) = u$, proving $\operatorname{im}(E) = \langle [E^2 z] \rangle = \ker(H_{16})$ at $S^{16}(34, 4)$.

### Stem-33 doubling cancellation on $S^{16}$

Because $16 = 2^4$, $S_{16}$ splits $C_{16} = E C_{15} \oplus S_{16} C_{31}$ as chain complexes respecting $R$. In `verify_stem33_chain_identities()`, the program checks the disjoint split and $R$-compatibility on all stem-33 $S^{16}$ source and middle bases through filtration six (`(34, 2)` through `(33, 6)`), and checks the differential identities ($dE = Ed$, $dS_{16} = S_{16} d$, $H_{16} d = d H_{16}$, $Rd = dR$, plus $H_{15} d = d H_{15}$ on $S^{15}$) on all source and middle bases through filtration five and on the filtration-six incoming source bases `C_{16}(34, 5)` and `C_{15}(34, 5)` (in filtration six itself, only the incoming differentials and named cycles are differentiated so no large outgoing filtration-six matrix is formed).

| $n$ | $s$ | $f$ | Source | Middle | Target | $\operatorname{rank} D_-$ | $\operatorname{rank} D_+$ | $\dim E_2$ |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 31 | 18 | 2 | 1 | 13 | 65 | 1 | 11 | 1 |
| 31 | 18 | 3 | 13 | 73 | 233 | 12 | 60 | 1 |
| 31 | 18 | 4 | 80 | 272 | 636 | 66 | 204 | 2 |
| 31 | 18 | 5 | 313 | 776 | 1438 | 239 | 536 | 1 |
| 14 | 33 | 4 | 86 | 865 | 4700 | 84 | 780 | 1 |
| 15 | 33 | 4 | 100 | 945 | 4972 | 97 | 846 | 2 |
| 15 | 33 | 5 | 990 | 5451 | 20564 | 892 | 4557 | 2 |
| 16 | 33 | 3 | 4 | 113 | 962 | 4 | 108 | 1 |
| 16 | 33 | 4 | 113 | 1018 | 5205 | 109 | 906 | 3 |
| 16 | 33 | 5 | 1070 | 5723 | 21200 | 958 | 4761 | 4 |

Set $\eta = (11, 7) \in C_{31}(18, 2)$, $\xi = S_{16}\eta = (15, 11, 7) \in C_{16}(33, 3)$, $X = R\xi = (15, 11, 7, 0) \in C_{16}(33, 4)$, and the filtration-four cycles

$$
A = (12, 7, 7, 7) + (8, 7, 11, 7) \in C_{14}(33, 4), \qquad
B = (6, 9, 11, 7) + (10, 9, 7, 7) + (14, 5, 7, 7) \in C_{15}(33, 4),
$$

suppressing inclusions into higher spheres. Note the degree shifts between primitives and their differentials:

- The four-term primitive $Y = (15, 1, 1, 2) + (15, 2, 2, 0) + (15, 4, 0, 0) + (19, 0, 0, 0)$ lies in $C_{31}(19, 4)$ (filtration $4$), while its differential $dY = R^3\eta$ lies in $C_{31}(18, 5)$ (filtration $5$). Applying $S_{16}$ gives $S_{16} Y \in C_{16}(34, 5)$ (filtration $5$) with differential $d(S_{16} Y) = R^3\xi = R^2 X \in C_{16}(33, 6)$ (filtration $6$).
- The 69-term primitive $W$ lies in $C_{15}(34, 5)$ (filtration $5$), while its differential $dW = R^2 B$ and the nonzero second product $R^2 A$ lie in $C_{15}(33, 6)$ (filtration $6$).
- On $S^{16}$, using the ordered filtration-four basis $[X + A], [A], [B]$ (raising incoming rank $109 \to 112$) and first products $[R(X+A)], [RA], [RB]$ (raising $958 \to 961$, three of four dimensions), we have $X = (X + A) + A$, $[R^2(X + A)] = [R^2 A] \ne 0$, and $[R^2 X] = [d(S_{16} Y)] = 0$, so the two nonzero filtration-six contributions cancel modulo $2$.

### Obstruction to lifting $h_0$-torsion on $S^{15}$ and the connecting map to $S^{14}$

Work over the graded polynomial ring $\mathbb F_2[r]$ with $r$ of degree $1$ acting by $R$. From the short exact sequence $0 \to C_{14}(s, f) \xrightarrow{E} C_{15}(s, f) \xrightarrow{H_{15}} C_{29}(s - 14, f - 1) \to 0$, define graded modules in stem $33$: $M_f = E_2^{33, f}(S^{15})$, $N_f = E_2^{19, f - 1}(S^{29})$, $K = \ker(H_{15} : M \to N) = \operatorname{im} E$, and $I = \operatorname{im} H_{15}$, giving $0 \to K \to M \to I \to 0$.

**Cyclic lifting obstruction.** Let $y \in I_f$ be homogeneous with $R^k y = 0$ ($k \ge 1$), and choose any lift $x \in M_f$ with $H_{15}(x) = y$. Then $H_{15}(R^k x) = R^k y = 0$, so $R^k x \in K_{f + k}$. Any other lift has the form $x + z$ with $z \in K_f$, changing $R^k x$ by $R^k z \in R^k K_f$. Hence

$$
\partial_k(y) = R^k x + R^k K_f \in K_{f + k} / R^k K_f
$$

is independent of the choice of lift $x$ and defines an $\mathbb F_2$-linear map on $\ker(R^k : I_f \to I_{f + k})$. By definition, $\partial_k(y) = 0$ iff $R^k x = R^k z$ for some $z \in K_f$, i.e. iff the lift $x' = x + z$ satisfies $R^k x' = 0$. When $y \ne 0$ and $k$ is the **least** positive exponent with $R^k y = 0$, the elements $y, Ry, \ldots, R^{k-1} y$ lie in distinct filtrations $f, f + 1, \ldots, f + k - 1$ and are therefore linearly independent over $\mathbb F_2$; thus $\mathbb F_2[r] y \cong \mathbb F_2[r]/(r^k)$ has precisely the relation $r^k y = 0$ and its $\mathbb F_2[r]$-multiples, so $\partial_k(y) = 0$ is equivalent to the existence of a graded $\mathbb F_2[r]$-module section over $\mathbb F_2[r] y$. Checking a larger exponent $k' > k$ can miss the obstruction because $R^{k'} x'$ may vanish even when $R^k x' \ne 0$.

On $S^{15}$ with $u = (5, 7, 7) \in C_{29}(19, 3)$ and $T = (5, 8, 7) + (5, 7, 8) + (6, 7, 7) \in C_{29}(20, 3)$:
- Direct evaluation verifies $dT = Ru$ in $C_{29}(19, 4)$, so $R[u] = 0$ (least exponent $k = 1$).
- We have $H_{15} A = 0$, $H_{15} B = u$, $K_4 = \langle [A] \rangle$, $K_5 = M_5 = \langle [RA], [RB] \rangle$, and the dual functional on $C_{15}(33, 5)$ kills all incoming boundaries and $RA$ while evaluating to $1$ on both $RB$ and $R(B + A)$. Hence
  $$
  \partial_1([u]) = [RB] + \langle [RA] \rangle \ne 0, \qquad \partial_2([u]) = 0.
  $$
  No graded—or even ungraded—$\mathbb F_2[r]$-section of $H_{15}$ exists over $\langle [u] \rangle$ (the degree-four component of any putative lift killed by $R$ would be a homogeneous lift killed by $R$). By contrast, $dW = R^2 B$ (with $[R^2 A] \ne 0$) gives $\partial_2([u]) = 0$: testing $R^2$ alone misses the obstruction. Unlike $S_{16}$, $S_{15}$ does not commute with $d$ (e.g., $dS_{15}(u) = (7, 6, 5, 7, 7) \ne 0$), though failure of the prefix to commute with $d$ does not by itself prove $\partial_1([u]) \ne 0$ on homology.

**Desuspension, connecting homomorphism, and second Hopf map.** Keep $S = S_{15}$:

1. **Desuspending the obstruction:** $Z = RB + d(ST)$ satisfies $H_{15} Z = 0$ as a chain, giving a 6-term cycle in $C_{14}(33, 5)$ (`(6,9,11,7,0) + (7,6,5,7,8) + (7,6,5,8,7) + (7,6,6,7,7) + (10,9,7,7,0) + (11,3,5,7,7)`) with $E[Z] = [RB]$. $[RA], [Z]$ form a basis of $E_2^{33,5}(S^{14})$, so $E : E_2^{33,5}(S^{14}) \to E_2^{33,5}(S^{15})$ is an isomorphism. For fixed $[B]$, $[Z]$ is independent of the choice of primitive $T$ (tested on $T' = T + d(15, 6)$ via an 8-term primitive on $S^{14}$ for $Z' + Z$); replacing $B$ by $B + A$ shifts $[Z]$ by $[RA]$.
2. **Boundary on $S^{14}$:** With $L = (5, 7, 9) + (5, 8, 8) + (6, 7, 8) + (6, 8, 7) \in C_{29}(21, 3)$, we verify $dL = H_{15} W + RT$ in $C_{29}(20, 4)$. Then $V = W + S(RT) + d(SL) \in C_{15}(34, 5)$ satisfies $H_{15} V = 0$ as a chain (59 terms in $C_{14}(34, 5)$) and $dV = dW + d(S(RT)) = R^2 B + R(d(ST)) = RZ$ directly without moving $d$ through $S$. The 62-term choice $W' = W + d(SL)$ satisfies $H_{15} W' + RT = 0$ as a chain and $dW' = R^2 B$.
3. **Connecting homomorphism $P_{15}$:** Put $S = S_{15}$ and $H = H_{15}$. For **any** primitive $W \in C_{15}(34, 5)$ with $dW = R^2 B$, set $a = HW + RT \in C_{29}(20, 4)$. Because $H$ and $R$ commute with $d$, $da = H(dW) + R(dT) = R^2 u + R^2 u = 0$, so $a$ is a cycle. The chain $U = W + S(RT) \in C_{15}(34, 5)$ lifts $a$ ($HU = HW + RT = a$) and has differential $dU = dW + d(S(RT)) = R^2 B + R\,d(ST) = RZ \in C_{14}(33, 6)$ (note $H(dU) = 0$ as a chain, with **no** extra $dW$ inside the bracket). To see independence of lift and representative, let $U' \in C_{15}(34, 5)$ lift $a + dh$ for any $h \in C_{29}(21, 3)$; then $H(U' + U + d(Sh)) = (a + dh) + a + dh = 0$, so $U' + U + d(Sh) \in C_{14}(34, 5)$ and $dU' = dU + d(U' + U + d(Sh))$ agrees with $dU$ modulo boundaries in $C_{14}(33, 6)$ (including for the defining lift $U' = Sa$). Hence
   $$
   P_{15}[a] = [dU] = [RZ] \quad \text{in } E_2^{33, 6}(S^{14}).
   $$
   On both the 69-term primitive $W$ and the 62-term primitive $W' = W + d(SL)$, regression checks confirm $H(dU) = 0$ as a chain, whereas adding an extraneous $dW$ gives $H(dU + dW) = R^2 u = (5, 7, 7, 0, 0) \ne 0$ as a chain (so $dU + dW$ does not even lie in $C_{14}$). Choosing homogeneous $h = (15, 6, 0) \in C_{29}(21, 3)$ gives homogeneous lifts $U' = U + d(Sh) \in C_{15}(34, 5)$ (sizes $80$ and $69$) with Hopf images $a + dh \in C_{29}(20, 4)$ (sizes $14$ and $2$) and $dU' = RZ$ (unlike $(15, 6) \in C_{29}(21, 2)$, which is valid for shifting $T \in C_{29}(20, 3)$ but would mix filtration $4$ into filtration $5$ if used for $U$). Now define $G = (3, 5, 9, 3) + (5, 3, 5, 7) + (5, 9, 3, 3) + (6, 6, 5, 3)$, which generates the 1-dimensional groups $E_2^{20,4}(S^{27})$ and $E_2^{20,4}(S^{29})$ (detected in both by `(2,3,6,9) + (3,5,9,3)`, whose two words each appear only in `d((4,6,11))`). Its connecting image $p = \Theta_{15} G \in C_{14}(33, 6)$ has 13 terms, $[p] \ne 0$ on $S^{14}$, and its suspension $Ep = d(S_{15} E^2 G) \in C_{15}(33, 6)$ is a boundary on $S^{15}$. Keep the cycles $Z \in C_{14}(33, 5)$ and $p \in C_{14}(33, 6)$—neither of which bounds on $S^{14}$—strictly separate from the primitives and what each primitive bounds: $dT = Ru$, $dL = H_{15} W + RT$, $dV = RZ$, $dW = dW' = R^2 B$ (with $H_{15} W' + RT = 0$), $Ep = d(S_{15} E^2 G)$, and $dQ = L_0 G + RG$. Exactness gives $\ker(E : E_2^{33,6}(S^{14}) \to E_2^{33,6}(S^{15})) = \langle [p] \rangle$. Injectivity of $P_{15}$ on $E_2^{20,4}(S^{29}) = \langle [G] \rangle$ together with $dV = RZ$ forces $[H_{15} W + RT] = 0$ for every primitive $W$ of $R^2 B$.
4. **Second Hopf map identity:** For $n \ge 3$, $m = n - 1$, and any admissible word $g \in C_{2n-3}$,
   $$
   H_{n-1}\big((d S_n + S_n d) E^2 g\big) = ((m - 1) \bmod 2)\, L_0 g.
   $$
   Indeed, $(d S_n + S_n d) E^2 g = (d\lambda_m) g$ already lies in $C_{n-1}$ (the domain of $H_{n-1}$). For $j \ge 2$, the pair $(m - j, j - 1)$ and tail $g$ (first index $\le 2n - 4 = 2m - 2$) satisfy the straightening bounds with $N = m - 1$ (bound on first tail index is $(m - 2) + (m - j + 1) + j = 2m - 1 > 2m - 2$), so all $j \ge 2$ terms straighten into $C_{n-2}$ and are killed by $H_{n-1}$. The $j = 1$ term is $\binom{m-1}{1} \lambda_{m-1}\lambda_0 g = ((m - 1) \bmod 2)\,\lambda_{m-1}(0)g$. Reducing $(0)g$ first gives $L_0 g$ whose terms satisfy the straightening bound for $N = 2m - 1$ (since $g$ starts at most at $2m - 2$, every reduced term of $(0)g$ starts at most at $2m - 2$), so prefixing $m - 1$ requires no further reduction and $H_{n-1}$ strips the leading $m - 1$ to yield $((m - 1) \bmod 2)\,L_0 g$. The script tests this identity on all 1,355 words for $3 \le n \le 16$, $0 \le s \le 8$, $0 \le f \le 3$ and all 362 words of $C_{27}(20, 4)$ at $n = 15$. Applying it to $G$ gives $H_{14} p = L_0 G \ne RG$ as chains, while the 16-term Batch 10 primitive $Q \in C_{27}(21, 4)$ verifies $dQ = L_0 G + RG$. The single 8-coordinate detector on $C_{27}(20, 5)$ (`(1,2,3,5,9) + (2,3,5,7,3) + (2,3,5,8,2) + (2,3,6,9,0) + (3,4,7,3,3) + (3,4,7,4,2) + (3,5,9,2,1) + (3,5,9,3,0)`) kills all 414 incoming columns and evaluates to $1$ on each of $L_0 G$ and $RG$ (two evaluations of one detector on a one-dimensional group, not a two-element dual basis); pulling it back along $H_{14}$ to $C_{14}(33, 6)$ kills all 5,590 incoming columns and evaluates to $(1, 0)$ on $(p, R^2 A)$, distinct from the full dual pair with pairing matrix $I_2$.

| $(n, s, f)$ | Three dimensions | Ranks of $D_-, D_+$ | $\dim E_2$ | Cycles and augmented rank |
| --- | --- | --- | ---: | --- |
| `(27, 20, 4)` | 97, 362, 937 | 82, 279 | 1 | $G \to 83$ |
| `(27, 20, 5)` | 414, 1124, 2305 | 324, 799 | 1 | $RG \to 325$, then $H_{14} p \to 325$ |
| `(29, 19, 3)` | 14, 80, 272 | 13, 66 | 1 | $u \to 14$ |
| `(29, 19, 4)` | 88, 313, 776 | 74, 239 | 0 | $Ru \to 74$ |
| `(29, 20, 4)` | 97, 362, 937 | 82, 279 | 1 | $HW + RT \to 82$, then $G \to 83$ |
| `(14, 33, 5)` | 902, 5138, 19788 | 818, 4318 | 2 | $RA, Z \to 819, 820$ |

Filtration-six incoming-only checks (no outgoing matrix built; named cycles differentiated directly):

| $(n, s, f)$ | Source, middle | $\operatorname{rank} D_-$ | Append $p$ | Append $R^2 A$ | Append $RZ$ | With $R^2 A$ | With $R^2 A, R^2 B$ |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `(14, 33, 6)` | 5590, 22378 | 4727 | 4728 | 4729 | 4729 | — | — |
| `(15, 33, 6)` | 5952, 23315 | 5007 | 5007 | 5008 | 5008 | 5008 | 5008 |
| `(16, 33, 6)` | 6265, 24091 | 5246 | — | — | — | 5247 | 5247 |

### Derivation $D$, homotopy $J_n$, and left/right $h_0$ actions on $[p]$

**1. The derivation $D$ and its obstruction to desuspension.** On the free associative $\mathbb F_2$-algebra generated by $\{\lambda_i : i \ge 0\}$, define the free derivation $D(1) = 0$ on the empty unit $1 = ()$ (length $0$) and $D\lambda_i = \lambda_{i+1}$ on length-$1$ generators (in particular, $D(1) = 0$ on the unit is distinct from $D\lambda_1 = \lambda_2$ on the generator $\lambda_1$).

- *Descent to the lambda algebra.* Set $\rho_{a,e} = \lambda_a\lambda_{2a+1+e} + S_{a,e}$, where $S_{a,e} = \sum_{0 \le 2j < e} \binom{e-1-j}{j} \lambda_{a+e-j}\lambda_{2a+1+j}$. Define $F_e(t) = \sum_{0 \le 2j < e} \binom{e-1-j}{j} t^j \in \mathbb F_2[t]$, so $F_0 = 0$, $F_1 = 1$, and Pascal's identity gives $F_{e+1} = F_e + t F_{e-1}$ for $e \ge 1$. For $e = 0$, $D\rho_{a,0} = \lambda_{a+1}\lambda_{2a+1} + \lambda_a\lambda_{2a+2} = \rho_{a,1}$; for $e = 1$, $D\rho_{a,1} = \lambda_a\lambda_{2a+3} + \lambda_{a+2}\lambda_{2a+1} = \rho_{a,2}$. For $e \ge 2$,
  $$
  F_{e+1} + t^2 F_{e-2} = F_e + t(F_{e-1} + t F_{e-2}) = F_e + t F_e = (1 + t) F_e.
  $$
  Restricting the $\mathbb F_2$-linear substitution $t^j \mapsto \lambda_{a+e+1-j}\lambda_{2a+1+j}$ to the finite span $0 \le j \le a + e + 1$ (which contains all terms of $F_e, t F_e, F_{e+1}, t^2 F_{e-2}$) carries $(1+t)F_e$ to $D S_{a,e}$, $F_{e+1}$ to $S_{a,e+1}$, and $t^2 F_{e-2}$ to $S_{a+1,e-2}$. Combining with $D(\lambda_a\lambda_{2a+1+e}) = \lambda_a\lambda_{2a+2+e} + \lambda_{a+1}\lambda_{2(a+1)+1+(e-2)}$ proves $D\rho_{a,e} = \rho_{a,e+1} + \rho_{a+1,e-2}$ in the free algebra for all $e \ge 2$. Since $D$ is a derivation, it preserves the two-sided ideal of straightening relations and descends to the lambda algebra.
- *Quotient commutator $dD + Dd = L_0 + R$.* This identity holds **in the quotient** lambda algebra (not in the free algebra: at $\lambda_1$ the formal right side has an extra $\lambda_0\lambda_1$, which vanishes by the relation $\rho_{0,0} = 0$). In characteristic $2$, both $dD + Dd$ and $L_0 + R$ are derivations on the quotient, so it suffices to check generators $\lambda_i$. For $i = 0$, $(dD + Dd)\lambda_0 = d\lambda_1 = 0 = \lambda_0^2 + \lambda_0^2 = (L_0 + R)\lambda_0$. For $i > 0$,
  $$
  dD\lambda_i + Dd\lambda_i
  = \sum_{k=1}^{\lfloor(i+1)/2\rfloor} \binom{i+1-k}{k}\lambda_{i+1-k}\lambda_{k-1}
  + \sum_{j=1}^{\lfloor i/2\rfloor} \binom{i-j}{j}\big(\lambda_{i+1-j}\lambda_{j-1} + \lambda_{i-j}\lambda_j\big).
  $$
  The coefficient of $\lambda_i\lambda_0$ is $\binom{i}{1} + \binom{i-1}{1} \equiv 1 \pmod 2$. For $1 \le k < i$, Pascal's identity gives coefficient $\binom{i-k}{k+1} + \binom{i-k-1}{k+1} + \binom{i-k}{k} \equiv \binom{i-k-1}{k} + \binom{i-k}{k} \equiv \binom{i-1-k}{k-1} \pmod 2$ at $\lambda_{i-k}\lambda_k$ (and at $k = i$ all contributions vanish), which matches the straightened product $\lambda_0\lambda_i = \sum_{0 \le 2r < i-1} \binom{i-2-r}{r}\lambda_{i-1-r}\lambda_{1+r}$ under $r = k - 1$.
- *Unstable domains and suspension obstruction.* Raising the first index of an admissible word $w \in C_N(s, f)$ keeps it admissible in $C_{N+1}(s+1, f)$; raising a noninitial index $i_{k+1}$ weakens $i_{k+2} \le 2 i_{k+1}$ and can violate $i_{k+1} + 1 \le 2 i_k$ only when $i_{k+1} = 2 i_k$, creating $(i_k, 2i_k+1) = \rho_{i_k,0} = 0$. Hence $D : C_N(s, f) \to C_{N+1}(s+1, f)$, and for $N \ge 2$ only terms starting with $N-1$ raise to $N$, giving $H_{N+1} D = E^2 H_N$. Because $(0)w$ satisfies the straightening bounds for $N$ whenever $w \in C_N$, $L_0$ preserves $C_N$. Thus on $C_N$, $dD + Dd = E(L_0 + R)$ holds in $C_{N+1}$. For any cycle $x \in C_N$, $Dx \in C_{N+1}$ lifts $E^2 H_N x$ and satisfies $d(Dx) = E(L_0 x + R x)$, giving
  $$
  (L_0 + R)[x] = P_{N+1} E^2 H_N[x] \quad \text{on } S^N.
  $$
  One suspension always suffices and can be necessary: for $x = \lambda_1 \in C_2(1, 1)$, $dx = 0$, $L_0 x = 0$, and $Rx = \lambda_1\lambda_0$ has empty incoming space $C_2(2, 1) = 0$ (so $Rx$ is nonzero on $S^2$), whereas on $S^3$, $D\lambda_1 = \lambda_2 \in C_3(2, 1)$ satisfies $d\lambda_2 = \lambda_1\lambda_0 = E(Rx)$ (keeping $D(1) = 0$ exclusively for the empty unit $1 = ()$).

The script verifies the free descent identity before reduction on all $861$ pairs ($0 \le a \le 20, 0 \le e \le 40$), the generator commutator through $i = 100$ ($101$ generators), and the unstable identities on all $1,205$ small words ($2 \le N \le 15, 0 \le s \le 8, 0 \le f \le 3$), all $362$ words of $C_{27}(20, 4)$, and (in `--verify-products`) all $22,378$ words of $C_{14}(33, 6)$.

**2. Chain homotopy $J_n$ on connecting classes.** For $n \ge 3$ and $g \in C_{2n-3}(s, f)$, put $\epsilon = (n - 2) \bmod 2$, $\Theta_n = (d S_n + S_n d)E^2 : C_{2n-3} \to C_{n-1}$, $A_n = S_n E^2$, $B_n = S_n E D$, and
$$
J_n = D\Theta_n + \epsilon\big(R A_n + d B_n + B_n d\big).
$$
Term by term, $J_n g$ lies in $C_n(s + n - 1, f + 2)$. Applying $H_n$ yields
$$
H_n D\Theta_n = E^2 H_{n-1}\Theta_n = \epsilon E^2 L_0, \qquad
H_n(R A_n) = E^2 R, \qquad
H_n(d B_n + B_n d) = E(dD + Dd) = E^2(L_0 + R),
$$
so $H_n J_n = \epsilon E^2 L_0 + \epsilon(E^2 R + E^2(L_0 + R)) = 0$ and $J_n$ lands in $C_{n-1}(s + n - 1, f + 2)$. Since $d\Theta_n = \Theta_n d$, $d^2 = 0$, and $d A_n + A_n d = \Theta_n$ in $C_n$ (and $E : C_{n-1} \hookrightarrow C_n$ is injective),
$$
d J_n + J_n d = (dD + Dd)\Theta_n + \epsilon R(d A_n + A_n d) = L_0\Theta_n + (1 + \epsilon) R\Theta_n.
$$
Passing to homology on cycles in $C_{2n-3}$ (preserving the $E^2$ restriction) gives
$$
L_0 P_n E^2 = 0 \quad (\text{odd } n), \qquad L_0 P_n E^2 = R P_n E^2 \quad (\text{even } n).
$$
Both **chain** identities ($H_n J_n = 0$ and $d J_n + J_n d = L_0 \Theta_n + (1 + \epsilon) R \Theta_n$) are verified on all $1,355$ small words ($3 \le n \le 16, 0 \le s \le 8, 0 \le f \le 3$) and all $362$ words of $C_{27}(20, 4)$, explicitly including noncycles; omitting $B_n d$ fails $H_3 J_3 = 0$ already at the noncycle $n = 3, g = (2)$ because $D d(2) = (1, 1) + (2, 0) \ne 0$.

**2b. Left multiplication lowers the sphere bound ($L C_N \subseteq C_{N-1}$) and universal/parity relations.** Write $L = L_0, R$ for left and right multiplication by $\lambda_0$ on chains, and $\ell, r$ for the commuting degree-$(0, 1)$ homology operators they induce. For $N \ge 2$:
- **Sphere-lowering theorem ($L C_N \subseteq C_{N-1}$):** For any admissible word $(a_0, \ldots, a_{f-1}) \in C_N$ starting below $N$, the bound at position $i$ is $a_i \le N - 1 + \sum_{j < i}(a_j + 1)$ by induction using $a_i \le 2 a_{i-1}$. Prepending $0$ pays for lowering $N$ by $1$, including on the empty word $()$ (giving $(0) \in C_{N-1}(0, 1)$), so every index of $(0)w$ satisfies the $C_{N-1}$ bound $(N - 2) + \sum_{j < i}(a'_j + 1)$. Let $B$ denote this new local bound at the first position of a violating pair $(a, 2a + 1 + e)$ ($e \ge 0$). The next bound gives $2a + 1 + e \le B + a + 1$, hence $a + e \le B$. For each surviving Adem term, $0 \le 2k < e$ and
  $$
  c = a + e - k \le B, \qquad 2a + 1 + k \le 2c \le B + c + 1.
  $$
  The two entries have unchanged sum, so later bounds persist; for $e = 0$ there are no terms. Every surviving step strictly increases lexicographic order at fixed length and sum, so reduction terminates. Thus $L C_N \subseteq C_{N-1}$ and $H_N L = 0$. The bound is sharp at $L(2) = (1, 1) \in C_2 \setminus C_1$ on $S^3$.
- **Consequences on chains and homology:** Because $L C_N \subseteq C_{N-1} = \ker H_N$, we have $H_N L = 0$ on chains (and $H_N R = R H_N$). Setting $U = P_{N+1} E^2$ and $T = \ell + r = U H_N$, the chain identity $H_N \Theta_{N+1} = ((N - 1) \bmod 2) L$ gives $H_N U = ((N - 1) \bmod 2) \ell_{2N-1}$ on homology (double suspension matters and $H_N P_{N+1}$ need not vanish: at $N = 2$ on the unit $() \in C_3(0, 0)$, $\Theta_3(()) = (1, 0)$ has $H_2 \Theta_3(()) = (0)$, nonzero in $E_2^{0, 1}(S^3)$). Since $T\ell = U H_N \ell = 0$ and the actions commute, $\ell T = 0$, $\ell^2 = \ell r$, and $T^2 = rT$ for **both** parities of $N \ge 2$. Applying $H_N$ to $T = U H_N$ gives $r H_N = ((N - 1) \bmod 2) \ell_{2N-1} H_N$:
  - **Even $N$:** The ordinary target left action $\ell_{2N-1}$ restricts to $r$ on the image $I = \operatorname{im}(H_N)$, whereas the quotient action induced from the source is zero. These agree precisely when $r I = 0$.
  - **Odd $N$:** $r H_N = 0$, hence $rT = 0$ by right linearity of $U$, $T^2 = 0$, and $\ell^2 = \ell r = r^2$.

`verify_left_lowering_and_hopf_identities()` checks these identities on all $1,205$ chain words ($2 \le N \le 15, 0 \le s \le 8, 0 \le f \le 3$), all $1,355$ second-Hopf input words in $C_{2N-1}$ ($2 \le N \le 15, 0 \le s \le 8, 0 \le f \le 3$), and all $30$ nonzero small homology sources in $2 \le N \le 5, 0 \le s \le 6, 0 \le f \le 2$, plus the explicit witnesses $[(0, 0)] \ne 0$, $L(2) = (1, 1)$ on $S^3$, $L(2, 4) = (1, 2, 3)$ on $S^3$, and $H_2 P_3 E^2[()] = [(0)] \ne 0$ on $S^3$. (As throughout this guide, finite checks test identities whose proofs are supplied separately.)

### Classification of Hopf-quotient extensions and four small realizations

Fix $N \ge 2$ and a stem $s$. The target of $H_N$ has stem $s - N + 1$ and filtration $f - 1$; regrade its image $I = qV$ into degree $f$ so $q = H_N|_V : V \to I$ has degree $0$ on a simultaneous submodule $V$ with kernel $K = \ker q$. Require $V$ to be graded when using graded exact sequences. Note that an invariant (stable) subspace need not be graded: for instance, in the first small realization `(4, 9, 3)` below, both actions kill $w$ and $k$ in consecutive degrees, so the line through $w + k$ is $\mathcal A$-invariant yet inhomogeneous.

**Fixed-end classification theorem.** Set $u = \ell$ and write
$$
\mathcal A = F[u, T]/(uT), \qquad r = u + T.
$$
On $K = \ker q$ the actions $(u, T)$ are $(r_K, 0)$, and on $I = qV$ they are $(0, r_I)$ (the induced quotient left action). The following proof works for **arbitrary** $F[r]$-modules $K, I$ (no finiteness or nilpotency is needed). Write $J[r] = \ker r_J$. In the graded case use degree-$0$ exact sequences and equivalences and degree-$1$ maps in the two Hom spaces below.

*Proof.* Choose an $F$-linear section $s : I \to V$ of $q$ (degree $0$ if graded). Identifying $V \cong K \oplus I$ via $s$, the actions take the form
$$
u(k, i) = (r_K k + B i, 0), \qquad T(k, i) = (C i, r_I i),
$$
where $B = u s : I \to K$ and $C = T s - s r_I : I \to K$. Then $T u = 0$ holds automatically, and $u T = 0$ holds precisely when $r_K C = B r_I$. Conversely, every pair $(B, C)$ satisfying $r_K C = B r_I$ defines an extension of $I$ by $K$. Changing the section by $h : I \to K$ ($s \mapsto s + h$) adds $(r_K h, h r_I)$ to $(B, C)$, and every equivalence of extensions fixing $K$ and $I$ has this triangular form in the chosen coordinates.

The relation $r_K C = B r_I$ makes $B$ descend to $\beta : I/rI \to K/rK$ and carries $C|_{I[r]} = \gamma$ into $K[r]$; both are invariant under section changes $(r_K h, h r_I)$. In terms of any lift $w \in V$ of $v \in I$, they are $\beta(\bar v) = \overline{u w}$ and (for $rv = 0$) $\gamma(v) = T w$. Pushout along $g : K \to K'$ postcomposes $(B, C)$ with $g$, and pullback along $f : I' \to I$ precomposes $(B, C)$ with $f$, inducing the corresponding maps on quotients and kernels and proving naturality. The Baer sum pulls two extensions back along the diagonal of $I$ and pushes out along addition on $K$, hence adds the pairs $(B, C)$ and therefore adds $(\beta, \gamma)$.

- *Surjectivity:* Choose a linear lift of $\beta$ to $K$ and precompose with $I \to I/rI$ to obtain $B$ with $B r_I = 0$. Extend $\gamma$ linearly to $I$ with values in $K[r]$ to obtain $C$ with $r_K C = 0$. Then $r_K C = 0 = B r_I$ realizes $(\beta, \gamma)$.
- *Injectivity (two changes of vector-space section):* Suppose $\beta = 0$ and $\gamma = 0$. Then $B(I) \subseteq r_K K$, so choose a linear map $h : I \to K$ with $r_K h = B$. Changing the section by $h$ kills $B$ and replaces $C$ by $C' = C + h r_I$. Now $r_K C' = 0$ (so $C'$ lands in $K[r]$) and $C'|_{I[r]} = \gamma = 0$. Hence the rule $r_I i \mapsto C' i$ is well defined on $r_I I$; extend it linearly to $h' : I \to K[r]$. Changing the section by $h'$ kills $C'$ while preserving $B = 0$ (since $r_K h' = 0$).
- *Graded version:* Every vector-space lift and extension above can be chosen degree by degree, with $B, C$ of degree $1$ and $h, h'$ of degree $0$.

Thus, using only vector-space splittings (which need not be natural),
$$
\operatorname{Ext}^1_{\mathcal A}(I, K)
\cong \operatorname{Hom}_F(I/rI, K/rK) \oplus \operatorname{Hom}_F(I[r], K[r]). \qquad \square
$$

**Finite string decomposition and sections.** Now assume $I$ is finite dimensional with nilpotent $r$. Choose a homogeneous basis of $I[r]$ adapted to the descending filtration $I[r] \cap r^j I$, and lift each depth-$j$ basis vector homogeneously along $r^j$; its string has length $j + 1$. In any proposed nonzero linear relation among these string vectors, take the greatest distance from a participating term to its endpoint and apply that power of $r$; this leaves a nonempty sum of distinct endpoint basis vectors, proving independence. The total number of vectors is
$$
\sum_{j \ge 0} \dim(I[r] \cap r^j I) = \sum_{j \ge 0} (\dim r^j I - \dim r^{j+1} I) = \dim I.
$$
The same argument without degrees works ungraded.

For each string generator $v$ of exact length $d$ with lift $w \in V$, set $a = r^d w \in K$ and $b = u w \in K$. Then $r a = r^d b$, and the coordinates at the two ends of the string are $(\bar b, a + r^{d-1} b) = (\beta(\bar v), \gamma(r^{d-1} v))$. Conversely, given prescribed $(\beta, \gamma)$, choose a lift $b \in K$ of $\beta(\bar v)$ and set $a = \gamma(r^{d-1} v) + r^{d-1} b$ for each string generator. Using **one common copy of $K$** together with all the new strings, send the last vector $r^{d-1} w$ of each string by $r$ to its $a$ and set $u(r^i w) = r^i b$ for $0 \le i < d$. The compatibility $r a = r^d b$ gives commutation at the last vector (including $d = 1$), $u^2 = r u$ holds because $u V \subseteq K$, and the quotient has the specified string basis. Equal coordinates give $b' + b = r h$ and $a' + a = r^d h$ with the same $h \in K$; shifting each string generator by $h$ and its translates by $r^i h$ works independently on all strings to give an equivalence fixing $K$.

- A **left section** exists iff $\beta = 0$ (by the first change of section $h$ above).
- A **right section** exists iff $a \in r^d K$ for every chosen string (adjusting its generator lift to kill $r^d w$ and using its translates; the length $d$ must be minimal).
- A **common (simultaneous) section** exists iff $\beta = 0$ and $\gamma = 0$. Differences of common sections are precisely $\operatorname{Hom}_F(I/rI, K[r])$ (degree $0$ in the graded case), since $u f = 0$ forces $r_K f = 0$ and $f r_I = 0$.
- In a graded sequence, sending $v \in I_i$ to the degree-$i$ component of $s(v)$ for any ungraded section $s$ yields a graded section of the same type: $q$ preserves degree, and each degree-$1$ intertwining equation descends by projection to degree $i + 1$.
- On any Hopf quotient, $\gamma = U|_{I[r]}$ ($U = P_{N+1} E^2$): a nonzero $\gamma(v)$ therefore **persists** under enlarging the source $V$ to any larger simultaneous submodule—even the full inverse image of the quotient string—as long as that quotient element remains in the image.

`verify_finite_extension_orbits()` tests this classification independently on $K = F[r]/(r^3) \oplus F[r]/(r)$ and cyclic quotients $I = F[r]/(r^d)$ ($d = 1, 2, 3, 4$): for each $d$, all $256$ pairs yield $64$ compatible pairs, $16$ lift-change orbits of size $4$ matching the $16$ invariant fibers, with $4$ right-splitting, $4$ left-splitting, and $1$ simultaneous-splitting orbit (verified by independent direct section search, plus incompatible-pair, nonminimal-exponent, and nonzero-lift-change controls).

**Four small realizations on $S^4$ and $S^6$.** `verify_four_small_realizations()` realizes all four equivalence classes for one-dimensional $K = Fk, I = Fv$ ($d = 1$) using full $1$-dimensional $E_2$ groups in filtrations $f, f+1$, with closure primitives for $LC, RC$ in $C_N(s+1, f+1)$ (filtration $f+1$, differentials in $C_N(s, f+2)$), target $S^{2N-1}$ groups of dimensions $1, 0$, verified detectors deriving action and obstruction bits directly before checking expectations, action primitives, explicit $\Theta_{N+1}(H_N W)$ boundaries, and direct section searches:

| $(N, s, f)$ | $W$ | $C$ | $H_N W$ | $(\ell w, rw)$ | $(\beta, \gamma)$ | Sections (left, right, both) |
| --- | --- | --- | --- | --- | --- | --- |
| `(4, 9, 3)` | `(3, 3, 3)` | `(1, 2, 3, 3)` | `(3, 3)` | `(0, 0)` | `(0, 0)` | yes, yes, yes |
| `(6, 7, 3)` | `(2,2,3)+(4,2,1)+(5,1,1)` | `(1,1,2,3)+(2,2,2,1)+(4,1,1,1)` | `(1, 1)` | `(k, k)` | `(1, 0)` | no, no, no |
| `(6, 11, 3)` | `(5, 3, 3)` | `(3, 2, 3, 3)` | `(3, 3)` | `(0, k)` | `(0, 1)` | yes, no, no |
| `(4, 4, 2)` | `(3, 1)` | `(2, 1, 1)` | `(1)` | `(k, 0)` | `(1, 1)` | no, **yes**, no |

Note that in `(4, 4, 2)`, $RW = d(3, 2)$ gives a right section even though $\gamma = 1 \ne 0$ (while $LW = C$ obstructs left and simultaneous sections). In `(6, 11, 3)` and `(4, 4, 2)`, the boundary is $\Theta_{N+1}(H_N W) + C$, so $\Theta_{N+1}(H_N W)$ alone represents $k \ne 0$.

**3. Exact right exponent of $[p]$ and sparse $\mathbb F_2$ computation.** For $G \in C_{27}(20, 4)$ and $p = \Theta_{15} G \in C_{14}(33, 6)$ (distinguishing the $43$-term primitive $Y_{R^3 G} \in C_{27}(21, 6)$ below from the earlier $4$-term Batch 9 primitive $Y \in C_{31}(19, 4)$, and the $109$-term primitive $K_{R^3 p} \in C_{14}(34, 8)$ from an extension kernel $K = \ker q$):
- $DG \in C_{27}(21, 4)$ has $16$ terms with $d(DG) = L_0 G + RG$. It is distinct as a chain from the $16$-term Batch 10 primitive $Q$: their $4$-term difference $DG + Q = (3,6,5,7) + (5,8,5,3) + (6,7,5,3) + (7,6,5,3)$ is the boundary $d((6,9,7) + (14,5,3))$.
- $Dp$ has $71$ terms on $S^{15}$; $J_{15} G \in C_{14}(34, 6)$ has $18$ terms with $H_{15}(J_{15} G) = 0$ and $d(J_{15} G) = L_0 p$ ($29$ terms), proving $L_0[p] = 0$. Since $L_0 R = R L_0$, $d(R^k J_{15} G) = L_0(R^k p)$ extends the left-annihilation certificate along the entire right cyclic module.
- A verified $41$-term detector on $C_{27}(20, 6)$ annihilates all $1,338$ incoming columns and detects $R^2 G$ and $R L_0 G = H_{14}(Rp)$ (which differ by $d(R DG)$); its pullback $S_{14}(\ell_{R^2 G})$ ($41$ terms) annihilates all $25,193$ incoming columns of $C_{14}(33, 7)$ and detects $Rp$.
- A verified $43$-term primitive $Y_{R^3 G} \in C_{27}(21, 6)$ satisfies $d Y_{R^3 G} = R^3 G$. Hence $H_{14}(R^2 p) = R^2 L_0 G = d(R^2 DG + Y_{R^3 G})$ is a **seven-term boundary** (including $(2, 3, 5, 7, 3, 0, 0)$, bounded by the $51$-term primitive $R^2 DG + Y_{R^3 G}$), so $H_{14}[R^2 p] = 0$ in homology while $H_{14}(R^2 p) \ne 0$ as a chain; this does **not** decide $[R^2 p]$.
- On $C_{14}(33, 8)$, a verified $520$-term sparse detector annihilates all $91,441$ incoming columns and takes value $1$ on $R^2 p$, proving $R^2[p] \ne 0$.
- Finally, $K_{R^3 p} = A_{15}(R^3 G) + d(A_{15} Y_{R^3 G}) \in C_{14}(34, 8)$ ($109$ terms) satisfies $H_{15} K_{R^3 p} = 0$ and $d K_{R^3 p} = R^3 p$, proving $R^3[p] = 0$. Because $[p], R[p], R^2[p]$ are nonzero in distinct filtrations $6, 7, 8$, they are linearly independent over $\mathbb F_2$, so the right $\mathbb F_2[r]$-submodule generated by $[p]$ is $\mathbb F_2[r]/(r^3)$.

To handle the large spaces without dense matrices or wide bitsets, `compute_lambda_e2_sparse` enumerates admissible words in increasing lexicographic order, streams source differentials as sparse `set[int]` index sets (verifying basis membership and $D_+ D_- = 0$ on every source word), eliminates by the largest index retaining one sparse set per pivot, discards pivots after each map finishes, and bounds the `d1`/`reduce_word` caches. Detectors are built by reducing a cycle modulo incoming pivots, setting the largest free remainder index to $1$ (other free coordinates $0$), solving pivot equations in increasing index order, and rechecking the resulting functional against every original unreduced incoming column.

| $(N, s, f)$ | Source, middle, target | Incoming, outgoing | $\dim E_2$ | Augmented rank |
| --- | --- | ---: | ---: | --- |
| `(27, 21, 4)` | 105, 414, 1,124 | 90, 324 | 0 | $DG + Q \to 90$ |
| `(27, 20, 6)` | 1,338, 2,879, 4,885 | 968, 1,910 | 1 | $R^2 G \to 969$ |
| `(27, 20, 7)` | 3,557, 6,337, 9,097 | 2,400, 3,937 | 0 | $R^3 G \to 2,400$ |
| `(14, 33, 6)` | 5,590, 22,378, 67,513 | 4,727, 17,648 | 3 | $p \to 4,728$, then $R^2 A \to 4,729$ |
| `(14, 33, 7)` | 25,193, 78,774, 197,074 | 20,031, 58,740 | 3 | $Rp \to 20,032$ |
| `(14, 33, 8)` | 91,441, 236,584, 507,692 | 68,798, 167,785 | 1 | $R^2 p \to 68,799$ |

In $(14, 33, 6)$, the independent pair $[p], [R^2 A]$ raises the incoming rank by $2$ inside a $3$-dimensional group and therefore does not span $E_2^{33,6}(S^{14})$.

### Simultaneous $\mathbb F_2[\ell, r]$-module in stem 33 on $S^{14}$ (filtrations 4–8) and Hopf section obstruction

**Reproducible basis recovery without chart labels.** For $f = 6, 7$ in $C_{14}(34, f-1) \xrightarrow{D_-} C_{14}(33, f) \xrightarrow{D_+} C_{14}(32, f+1)$:
1. Process source words in increasing lexicographic order, verifying $D_+ D_- = 0$ on every source word and reducing each incoming column by its largest remaining index (saving the first nonzero pivot at each unused leading word).
2. Because elimination is triangular by largest index, the **nonpivot** middle words represent a basis of $C_{14}(33, f) / \operatorname{im} D_-$, and $D_+ D_- = 0$ makes $D_+$ well defined on this quotient.
3. Process only the nonpivot middle words in increasing lexicographic order, reducing their outgoing columns by largest target index while recording only the immediate earlier nonpivot pivot-creator indices used at each reduction (no dense change-of-basis matrix). Each zero remainder expands in decreasing source-index order with parity cancellation to an explicit cycle in $C_{14}(33, f)$, verified directly in the original complex.
4. Taking $c$ as the second dependency in $f = 6$ ($45$ terms, largest word $(12, 3, 5, 7, 3, 3)$) and $b$ as the first dependency in $f = 7$ ($44$ terms, largest word $(5, 5, 3, 6, 6, 5, 3)$) yields two cycles lying in $C_{13}$.

| $f$ | Source, middle, target | Ranks in, out | Ordered representatives | Augmented ranks | Dual basis sizes |
| ---: | --- | --- | --- | --- | --- |
| 4 | 86, 865, 4,700 | 84, 780 | $A$ | 85 | `[15]` |
| 5 | 902, 5,138, 19,788 | 818, 4,318 | $RA, Z$ | 819, 820 | `[52, 84]` |
| 6 | 5,590, 22,378, 67,513 | 4,727, 17,648 | $p, c, R^2 A$ | 4,728, 4,729, 4,730 | `[29, 32, 234]` |
| 7 | 25,193, 78,774, 197,074 | 20,031, 58,740 | $Rp, Rc, b$ | 20,032, 20,033, 20,034 | `[41, 144, 321]` |
| 8 | 91,441, 236,584, 507,692 | 68,798, 167,785 | $R^2 p$ | 68,799 | `[520]` |

Every dual basis is constructed by adjoining the other basis cycles to the incoming pivots before solving for each detector, then verified independently for raw bidegree membership before XOR, exact identity pairing matrix $I_d$, and annihilation of **all original incoming columns** (including zero-reduced ones). Sparse incoming dependency tracing recovers and redifferentiates homogeneous primitives for $R^3 A$ in $C_{14}(34, 6)$ ($322$ terms), $R^2 c + R^2 p$ in $C_{14}(34, 7)$ ($835$ terms), and $Rb$ in $C_{14}(34, 7)$ ($235$ terms). For $v \in \{A, Z, c, b\} \subset C_{13}$, direct checks verify $Dv \in C_{14}$ ($8, 24, 220, 237$ terms) with $d(Dv) = Lv + Rv$, and both products on the top class $R^2 p$ are certified directly as boundaries in $C_{14}(33, 9)$ ($dK = R^3 p$ and $d(R^2 J_{15} G) = L(R^2 p)$) with no truncation assumption at filtration $9$.

**Module structure, indecomposability, duality, and Hopf section obstruction.** Put $F = \mathbb F_2$, $a = [A]$, $z = [Z]$, $x = [p]$, $y = [c]$, $u = [b]$, and $t = r^2 x = r^2 y$. On the $10$-dimensional direct sum of filtrations $4$–$8$ (making no claim about additional filtrations outside $4$–$8$):
1. The direct sum decomposes as $\langle a, ra, r^2 a \rangle \oplus F z \oplus F u \oplus M$, where $a$ generates a length-$3$ string with $\ell = r$, both actions kill $z$ and $u$, and on $M = \langle x, y, rx, ry, t \rangle$ we have $\ell x = 0, \ell y = ry, \ell(rx) = 0, \ell(ry) = t, rt = \ell t = 0$. The two $10 \times 10$ action matrices commute and satisfy the even-sphere relations $\ell T = 0, \ell^2 = \ell r, T^2 = r T$.
2. As a right $F[r]$-module, $M = \langle x, rx, t \rangle \oplus \langle x + y, r(x + y) \rangle$ splits ($3 + 2$). Under both actions together, the simultaneous socle $\ker \ell \cap \ker r$ is the $1$-dimensional line $F t$; applying maximal nonvanishing powers first of $r$ and then of $\ell$ carries every nonzero vector of $M$ to $t$, so every nonzero $F[\ell, r]$-submodule meets $F t$ and $M$ is **indecomposable**, even after forgetting the grading.
3. With $B = F[\ell, r]/(\ell^2 + \ell r, r^3, \ell r^2)$ (spanned by $1, \ell, r, \ell r, r^2$), pairing $B \times M \to F$ by $\langle b', m \rangle = \operatorname{coeff}_t(b' \cdot m)$ has rank $5$, satisfies $(b \varphi)(b') = \varphi(b b')$ for both $\ell$ and $r$, identifies the exact annihilator of $M$ as $(\ell^2 + \ell r, r^3, \ell r^2)$, and reverses the grading ($B_i^* \leftrightarrow M_{8 - i}$).
4. Restricting $H_{14}$ (which shifts $(s, f)$ by $(-13, -1)$) to $M$ gives $H_{14} x = [RG]$, $H_{14}(rx) = [R^2 G] \ne 0$, $H_{14} t = 0$ (via the seven-term boundary $H_{14}(R^2 p) = d(R^2 DG + Y_{R^3 G})$), and $H_{14} y = H_{14}(ry) = 0$ (already on chains), so $\ker(H_{14}|_M) = F[r] y$ and the image $I \cong M / F[r] y$ is $2$-dimensional with $r[RG] = [R^2 G], r^2[RG] = 0$. For the right action alone, $s_R([RG]) = x + y$ defines a section ($r^2(x + y) = t + t = 0$). The induced left action on $I = M / F[r] y$ is zero ($\ell \bar x = \overline{\ell x} = 0$), whereas the usual target left action on $E_2^{20,*}(S^{27})$ has $\ell[RG] = [R^2 G] \ne 0$, so $H_{14}|_M$ is **not** left linear into the usual target. Even for the induced zero left action, **no simultaneous $F[\ell, r]$-section exists, even ungraded:** any lift of $[RG]$ in $M$ has the form $w = x + c_y y + c_{ry} ry + c_t t$; killing $\ell w = c_y ry + c_{ry} t$ requires $c_y = c_{ry} = 0$, whereas killing $r^2 w = (1 + c_y) t$ requires $c_y = 1$, a contradiction (also confirmed exhaustively over all $8$ lifts and all $32$ vectors in $M$).

**Extension classification in stem 33 on $S^{14}$ (both $M$ and $V$) and odd-sphere check on $S^{15}$.**
- On the $10$-dimensional source $V = E_2^{33, 4..8}(S^{14})$ (distinct from the $59$-term primitive $V_{RZ} \in C_{14}(34, 5)$ with $dV_{RZ} = RZ$), $H_{14}$ sends $x \mapsto v = [RG]$, $rx \mapsto rv = [R^2 G]$, and kills the remaining eight basis classes ($t = [R^2 p]$ via the seven-term boundary $H_{14}(R^2 p) = d(R^2 DG + Y_{R^3 G})$, and the other seven already on chains). Both $M$ and $V$ have $\beta = 0$ and $\gamma(rv) = U(rv) = [\Theta_{15}(R^2 G)] = t \ne 0$ (verified from $x$, $x + y$, and all $8$/$256$ ungraded lifts). Because $\gamma(rv) \ne 0$, no simultaneous section exists even after enlarging the source to the entire inverse image of $\langle v, rv \rangle$. Direct enumeration of all section maps $(w_0, w_1)$ confirms:

| Source | Grading required | Possible first images | All pairs | Left linear | Right linear | Both |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| $M$ | yes | 2 | 4 | 1 | 1 | 0 |
| $M$ | no | 8 | 64 | 4 | 4 | 0 |
| $V$ | yes | 4 | 16 | 4 | 2 | 0 |
| $V$ | no | 256 | 65,536 | 256 | 64 | 0 |

- For the ordinary target left action on $E_2^{20, *}(S^{27})$, $\ell v = rv \ne 0$ while $H_{14}\ell = 0$ everywhere, so $H_{14}$ is not left linear and admits no left-linear right inverse either.
- On the odd sphere $S^{15}$, $16 = 2^4$ gives a chain section $S_{16}$ for $H_{16}$, so $P_{16} = 0$ and $\ell = r$ on $E_2(S^{15})$ (witnessed on chains by the $8$-term $D(A)$ and $11$-term $D(B) + S_{16}(5, 7, 7)$ in $C_{15}$). For the submodule generated by $[A], [B]$ mapping onto $\langle v_{29} \rangle = \langle [(5, 7, 7)] \rangle$ under $H_{15}$ (distinct from $v = [RG]$ on $S^{27}$), `verify_s15_odd_sphere_extension()` verifies independent $RA, RB$ (`892 -> 893 -> 894`), boundary $R^2 B = dW$ (`69` terms), nonzero $R^2 A$ (`5007 -> 5008`), $\gamma = 0$, $\beta(\bar v_{29}) = [RB] \bmod rK \ne 0$, and $0$ left, right, or simultaneous sections among all $16$ ungraded lifts.

### Right-section flag criterion, left-split normal form, and three-sphere Hopf submodules

Work over $F = \mathbb F_2$ with $\mathcal A = F[\ell, r]/(\ell^2 + \ell r)$ and $T = \ell + r$. Take a degree-zero exact sequence (or its ungraded counterpart)
$$
0 \longrightarrow K \longrightarrow V \xrightarrow{q} I \longrightarrow 0, \qquad \ell|_K = r_K, \qquad \ell_I = 0,
$$
where $K$ and $I$ are finite-dimensional (graded) $F[r]$-modules with nilpotent $r$. Write $J[r^d] = \ker r_J^d$ and keep the induced zero left action on $I$ throughout.

#### 1. Top and socle flags and the right-section criterion

For any finite-dimensional nilpotent $F[r]$-module $J$, define the ascending **top flag** on $J/rJ$ and descending **socle flag** on $J[r]$ (subspaces, distinct from connecting maps and chain sections):
$$
P_0(J) = 0, \qquad P_d(J) = (J[r^d] + rJ) / rJ \subseteq J/rJ, \qquad
S_d(J) = J[r] \cap r^{d-1} J \subseteq J[r] \qquad (d \ge 1).
$$

**Canonical isomorphism $\delta_d^J$.** For each $d \ge 1$, choosing a representative $x \in J[r^d]$ of a class in $P_d(J)$ and applying $r^{d-1}$ induces a canonical isomorphism
$$
\delta_d^J : P_d(J) / P_{d-1}(J) \xrightarrow{\;\sim\;} S_d(J) / S_{d+1}(J)
$$
of degree $d - 1$.

*Proof.* Since $x \in J[r^d]$, $r^{d-1} x \in J[r] \cap r^{d-1} J = S_d(J)$. If $x, x' \in J[r^d]$ represent the same class in $P_d(J)/P_{d-1}(J)$, then $x' - x \in J[r^{d-1}] + rJ$, so $x' - x = u + r y$ with $u \in J[r^{d-1}]$ and $y \in J$. Applying $r^{d-1}$ gives $r^{d-1}(x' - x) = r^d y$ (as $r^{d-1} u = 0$); because $r^{d-1}(x' - x) \in J[r]$, this difference lies in $J[r] \cap r^d J = S_{d+1}(J)$, proving well-definedness (including representative ambiguity by elements of $rJ$). Every $z \in S_d(J)$ has the form $z = r^{d-1} x$ with $x \in J$; since $rz = 0$, $x \in J[r^d]$ and $\delta_d^J(\bar x) = z + S_{d+1}(J)$, giving surjectivity. If $r^{d-1} x \in S_{d+1}(J)$, then $r^{d-1} x = r^d y$ for some $y \in J$, so $x - ry \in J[r^{d-1}]$ and $x \in J[r^{d-1}] + rJ$, i.e. $\bar x \in P_{d-1}(J)$, giving injectivity. Because $r$ has degree $+1$, $\delta_d^J$ shifts degree by $d - 1$. $\square$

**Right-section flag criterion.** Let $(\beta, \gamma)$ be the fixed-end invariants of $0 \to K \to V \xrightarrow{q} I \to 0$. A right ($F[r]$-linear) section of $q$ exists **if and only if** for all $d \ge 1$,
$$
\beta P_d(I) \subseteq P_d(K), \qquad \gamma S_d(I) \subseteq S_d(K), \qquad \delta_d^K \beta_d = \gamma_d \delta_d^I
$$
on the induced quotient maps $\beta_d : P_d(I)/P_{d-1}(I) \to P_d(K)/P_{d-1}(K)$ and $\gamma_d : S_d(I)/S_{d+1}(I) \to S_d(K)/S_{d+1}(K)$.

*Proof.*
- *Necessity:* Let $s : I \to V$ be an $F[r]$-linear section of $q$ (degree $0$ if graded). Put $b = \ell s : I \to K$. Since $q\ell = 0$ and $\ell r = r\ell$, $b$ is $F[r]$-linear (degree $1$ if graded) with $\overline{b(v)} = \beta(\bar v)$ on $I/rI$ and $b(v) = \ell s(v) = (\ell + r) s(v) = \gamma(v)$ on $I[r]$ (where $r_V s(v) = s(r_I v) = 0$). Because $b$ commutes with $r$, $b(I[r^d]) \subseteq K[r^d]$, $b(rI) \subseteq rK$, and $b(I[r] \cap r^{d-1} I) \subseteq K[r] \cap r^{d-1} K$, yielding $\beta P_d(I) \subseteq P_d(K)$ and $\gamma S_d(I) \subseteq S_d(K)$. For $x \in I[r^d]$, $r_K^{d-1} b(x) = b(r_I^{d-1} x) = \gamma(r_I^{d-1} x)$, proving $\delta_d^K \beta_d = \gamma_d \delta_d^I$.
- *Sufficiency:* Decompose $I = \bigoplus_m F[r] v_m$ and $K = \bigoplus_n F[r] k_n$ into (homogeneous) strings of lengths $d_m$ and $e_n$. For a source generator $v_m$ of length $d = d_m$, the flag inclusions write $\beta(\bar v_m) = \sum_{e_n \le d} \beta_{n,m} \bar k_n$ and $\gamma(r^{d-1} v_m) = \sum_{e_n \ge d} \gamma_{n,m} r^{e_n - 1} k_n$, and $\delta_d^K \beta_d = \gamma_d \delta_d^I$ asserts $\beta_{n,m} = \gamma_{n,m}$ whenever $e_n = d$. Define $b : I \to K$ on generators by
  $$
  b(v_m) = \sum_{e_n \le d} \beta_{n,m} k_n + \sum_{e_n > d} \gamma_{n,m} r^{e_n - d} k_n.
  $$
  Because $r^d k_n = 0$ for $e_n \le d$ and $r^d(r^{e_n - d} k_n) = r^{e_n} k_n = 0$ for $e_n > d$, $b$ extends uniquely to an $F[r]$-linear map $I \to K$. In the graded case, nonzero $\beta_{n,m}$ ($e_n \le d$) gives $|k_n| = |v_m| + 1$, and nonzero $\gamma_{n,m}$ ($e_n > d$) gives $|k_n| + e_n - 1 = |v_m| + d - 1 + 1$, so $|r^{e_n - d} k_n| = |k_n| + e_n - d = |v_m| + 1$; thus $b$ has degree $1$. Reducing modulo $rK$ drops the $e_n > d$ terms and recovers $\beta(\bar v_m)$; applying $r^{d-1}$ kills $e_n < d$, uses $\beta_{n,m} = \gamma_{n,m}$ at $e_n = d$, and recovers $\gamma(r^{d-1} v_m)$. On $W = K \oplus I$ with diagonal $r(k, i) = (r_K k, r_I i)$ and $\ell(k, i) = (r_K k + b i, 0)$, the $\mathcal A$-axioms hold ($r$-linearity of $b$ gives $\ell r = r\ell$, and $\ell^2 = \ell r$), the canonical right section $i \mapsto (0, i)$ exists, and the invariants are $(\beta, \gamma)$. By the fixed-end classification theorem, $W \cong V$ fixing $K$ and $I$ (degree $0$ if graded), transporting the right section into the original sequence. $\square$

- **Special case $\beta = 0$ (left-split):** Left splitting is equivalent to $\beta = 0$. When $\beta = 0$, the flag criterion simplifies to the **strict** socle flag condition $\gamma S_d(I) \subseteq S_{d+1}(K)$ for all $d \ge 1$ (since $\beta_d = 0$ forces $\gamma_d = 0$ on $S_d(I)/S_{d+1}(I)$). A common section then exists iff $\gamma = 0$.
- **Degree-zero projection:** For a graded exact sequence, given any ungraded linear section $s : I \to V$, projecting $s_0(v) = (s(v))_i$ on $v \in I_i$ preserves $q s_0 = \mathrm{id}_I$ (since $q$ has degree $0$) and preserves each degree-$1$ intertwining equation ($\ell_V s = 0$, $r_V s = s r_I$, or both) by taking the degree-$(i + 1)$ component.
- **Why diagonal blocks or ranks cannot replace the full criterion:** On $I = K = J_1 \oplus J_2$, a top map $\beta(g_1) = g_2$ with $\gamma = 0$ has zero diagonal blocks yet violates $\beta P_1(I) \subseteq P_1(K)$; symmetrically, $\beta = 0$ with $\gamma(r g_2) = g_1$ has zero diagonal blocks yet violates $\gamma S_2(I) \subseteq S_2(K)$. On $I = K = J_2 \oplus J_2$, taking $\beta = I_2$ and $\gamma = \left(\begin{smallmatrix} 0 & 1 \\ 1 & 0 \end{smallmatrix}\right)$ satisfies both flag inclusions and has equal ranks ($2 = 2$), yet fails $\delta_2^K \beta_2 = \gamma_2 \delta_2^I$ and has no right section.

#### 2. Normal form when $\beta = 0$ (allowing end isomorphisms)

Now assume $\beta = 0$ and classify exact sequences up to **commuting diagrams of isomorphisms** (allowing automorphisms of both $I$ and $K$; this classifies extensions with their maps, not arbitrary middle modules with maps forgotten). In the graded case, $\gamma : I[r] \to K[r]$ has degree $1$ and decomposes independently over pairs of degrees $(h, h + 1)$.

- **Lifting flag-preserving socle automorphisms:** Let $\phi : J[r] \xrightarrow{\sim} J[r]$ preserve $S_d(J)$ for all $d \ge 1$ (degree $0$ if graded). In a (homogeneous) string basis $x_1, \ldots, x_t$ of lengths $d_1, \ldots, d_t$ with socle basis $z_i = r^{d_i - 1} x_i$, write $\phi(z_i) = \sum_{d_j \ge d_i} c_{j,i} z_j$ and set $\tilde\phi(x_i) = \sum_{d_j \ge d_i} c_{j,i} r^{d_j - d_i} x_j$. Then $r^{d_i} \tilde\phi(x_i) = 0$ gives an $F[r]$-endomorphism restricting to $\phi$ on $J[r]$ (degree $0$ if graded, since $|z_j| = |z_i| \implies |x_j| + d_j - d_i = |x_i|$). Any nonzero $v \in \ker \tilde\phi$ would have maximal $m \ge 0$ with $0 \ne r^m v \in J[r] \cap \ker \tilde\phi = \ker \phi = 0$, contradiction; hence $\tilde\phi$ is an $F[r]$-automorphism of $J$.
- **Effective row/column reduction and completeness of rank data:** Under $G \mapsto P G Q$ with $P \in \operatorname{Aut}_{\mathrm{flag}}(K[r])$ and $Q \in \operatorname{Aut}_{\mathrm{flag}}(I[r])$, adding row $a$ into row $b$ is allowed iff $e_b \ge e_a$ (same degree if graded), and adding column $j$ into column $i$ is allowed iff $d_j \ge d_i$ (same degree if graded). At each step, pick a longest remaining nonzero source column $j^*$ and a shortest target row $a^*$ in its support. Every other nonzero entry in column $j^*$ has $e_b \ge e_{a^*}$ (cleared by allowed row operations), and every other nonzero entry in row $a^*$ has $d_i \le d_{j^*}$ (cleared by allowed column operations without disturbing previous pivots). Tracking $P, P^{-1}, Q, Q^{-1}$ reduces $\gamma$ to a partial matching of string endpoints and recovers $\gamma = P^{-1} M_{\mathrm{match}} Q^{-1}$. Because $P$ preserves $S_{e+1}(K)$ and $Q$ preserves $S_d(I)$, the ranks
  $$
  \rho_{d, e} = \operatorname{rank}\!\big(S_d(I) \xrightarrow{\gamma} S_1(K) \longrightarrow S_1(K)/S_{e+1}(K)\big) \qquad (\rho_{d, 0} = 0)
  $$
  equal $\sum_{d' \ge d,\, 1 \le e' \le e} m_{d', e'}$ on the reduced matching, where $m_{d, e}$ is the multiplicity of matches from source length $d$ to target length $e$. Taking the 2D difference yields
  $$
  m_{d, e} = \rho_{d, e} - \rho_{d+1, e} - \rho_{d, e-1} + \rho_{d+1, e-1}
  $$
  (per source socle degree $h$ in the graded case), proving completeness of the rank data $\{\rho_{d, e}\}$.
- **Matched blocks $M_{d, e}$ ($d, e \ge 1$):** Each matched pair $(d, e)$ gives a $(d + e)$-dimensional exact sequence with kernel generated by $y$ of length $e$, quotient generated by $qw$ of length $d$, relations $\ell y = ry$, $\ell w = 0$, $r^d w = r^{e-1} y$, and degree alignment $|w| + d = |y| + e - 1 = s_{\mathrm{top}}$. Put $B_{d, e} = F[\ell, T]/(\ell T, \ell^e, T^{d+1})$ with basis $\{T^d, \ldots, T, \ell^{e-1}, \ldots, \ell, 1\}$ (for $e = 1$, $\{T^d, \ldots, T, 1\}$). On the linear dual $B_{d, e}^*$ with transpose multiplication actions $(a\cdot \varphi)(b) = \varphi(a b)$ and dual grading $\deg(m^*) = s_{\mathrm{top}} - \deg(m)$, setting $w = (T^d)^*$ and $y = (\ell^{e-1})^*$ (with $y = 1^*$ when $e = 1$) gives $\ell w = 0$, $r^j w = (T^{d-j})^*$ ($0 \le j < d$), $r^d w = 1^*$, $\ell^j y = r^j y = (\ell^{e-1-j})^*$ ($0 \le j < e$), and $r^{e-1} y = 1^* = r^d w$, establishing $M_{d, e} \cong B_{d, e}^*$. Because $\ker \ell \cap \ker r = \ker \ell \cap \ker T = F \cdot 1^*$ is one-dimensional and $\ell, T$ are nilpotent, every nonzero submodule meets $F \cdot 1^*$, so $M_{d, e}$ is **indecomposable even ungraded**. Its strict condition holds iff $e > d$, in which case $w + r^{e - 1 - d} y$ generates a (graded) right section; since $\gamma(r^{d-1} qw) = r^{e-1} y \ne 0$, no matched block has a common section.

**Bounded finite checks (`verify_j1_j2_exhaustive_extensions`, `verify_j1_j2_j3_socle_orbits`):**
1. For $I = K = J_1 \oplus J_2$ ($J_d = F[r]/(r^d)$), all $256$ pairs of $2 \times 2$ $(\beta, \gamma)$ matrices build actual $6$-dimensional extensions whose invariants recover $(\beta, \gamma)$, match `check_right_section_flag_criterion`, and yield the exact independent $512$-section histogram `(0, 0, 0): 226`, `(64, 0, 0): 14`, `(0, 32, 0): 14`, `(64, 32, 0): 1`, `(64, 32, 16): 1`.
2. For $I = K = J_1 \oplus J_2 \oplus J_3$ with $\beta = 0$, all $512$ socle matrices partition under the $8 \times 8$ flag automorphisms into $34$ orbits matching the rank-data fibers as sets, with exactly one partial permutation matrix per orbit, orbit sizes $1, 2, 4, 8, 16, 32, 64$ occurring $2, 3, 6, 8, 8, 5, 2$ times, and $8$ matrices in $5$ orbits satisfying the strict condition (including $0$). All nine matched blocks $M_{d, e}$ ($1 \le d, e \le 3$) verify duality, indecomposability, and section criteria.

#### 3. Hopf submodules on $S^4$, $S^8$, and $S^{16}$ and isomorphism $M_{2, 3}(+3) \cong M$

For $N \in \{4, 8, 16\}$, set $m = N/2 - 1$, $s = N - 1 + m$, $A_N = (N - 1, m) \in C_N(s, 2)$, $Y_N = L A_N \in C_{N-1}(s, 3)$, and $v_N = (m) \in C_{2N-1}(m, 1)$ (regraded to degree $2$). Straightening gives $Y_4 = (2, 1, 1)$ ($D = 1$), $Y_8 = (4, 3, 3)$ ($D = 3$), and $Y_{16} = (8, 7, 7) + (14, 5, 3)$ ($D = 4$). `verify_three_sphere_hopf_submodules()` computes all $25$ exact homology rows (checking $D_+ D_- = 0$ on **every** original incoming column) and verifies separating detectors for every selected nonzero translate:

| $(N, s)$ | $f$ | Chain dimensions | Ranks | $\dim E_2$ |
| --- | ---: | --- | --- | ---: |
| `(4, 4)` | 2, 3, 4 | `(0,2,4)`, `(2,5,4)`, `(6,6,4)` | `(0,1)`, `(2,2)`, `(4,2)` | 1, 1, 0 |
| `(7, 1)` | 1, 2 | `(0,1,1)`, `(1,1,1)` | `(0,0)`, `(1,0)` | 1, 0 |
| `(8, 10)` | 2, 3, 4, 5, 6 | `(0,4,19)`, `(4,21,44)`, `(23,54,77)`, `(67,105,108)`, `(139,162,130)` | `(0,3)`, `(4,15)`, `(18,34)`, `(45,59)`, `(81,80)` | 1, 2, 2, 1, 1 |
| `(15, 3)` | 1, 2, 3, 4 | `(0,1,2)`, `(1,3,2)`, `(3,4,2)`, `(6,4,2)` | `(0,0)`, `(1,1)`, `(2,1)`, `(3,1)` | 1, 1, 1, 0 |
| `(16, 22)` | 2..7 | `(0,8,83)`, `(8,86,392)`, `(90,435,1311)`, `(484,1534,3529)`, `(1784,4305,8105)`, `(5215,10277,16354)` | `(0,7)`, `(8,76)`, `(80,351)`, `(394,1138)`, `(1340,2964)`, `(3646,6631)` | 1, 2, 4, 2, 1, 0 |
| `(31, 7)` | 1..5 | `(0,1,5)`, `(1,5,11)`, `(6,14,18)`, `(17,25,23)`, `(35,36,24)` | `(0,0)`, `(1,3)`, `(4,9)`, `(10,14)`, `(21,15)` | 1, 1, 1, 1, 0 |

- **Exact right length $D$ and primitives:** Each of $A_N, Y_N, v_N$ has exact right length $D$ (note $[R^3 Y_8] = 0$ in the $1$-dimensional group $E_2^{10, 6}(S^8)$, and $[R^2 A_{16}], [R Y_{16}]$ occupy two of four dimensions in $E_2^{22, 4}(S^{16})$). Finding $Z \in C_{2N-1}(m + 1, D)$ with $dZ = R^D v_N$ ($1, 3, 12$ terms) and applying the power-of-two chain section $S_N$ gives $d(S_N Z) = R^D A_N$ and $d(L S_N Z) = R^D Y_N$. Because $Y_N \in C_{N-1}$, $D(Y_N) \in C_N(s + 1, 3)$ satisfies $d(D Y_N) = L Y_N + R Y_N$, and $LR = RL$ translates this across all powers $R^k D(Y_N)$. Explicit primitives also bound $\Theta_{N+1}(R^{D-1} v_N) + R^{D-1} Y_N$ ($0, 2, 11$ terms). On $S^8$ and $S^{15}$ the independent controls $L Y_8 + R Y_8 = d((4, 3, 4) + (4, 4, 3))$ and $R^3(3) = d((1, 1, 2) + (2, 2, 0) + (4, 0, 0))$ verify directly.
- **Full $W$ and five proper tails:** On $W = F[r] a \oplus F[r] y$ ($a = [A_N], y = [Y_N]$) with $q = H_N|_W : W \to I = F[r] v$, $\ell a = y$, $\ell y = ry$, $\beta(\bar v) = \bar y$, and $\gamma(r^{D-1} v) = r^{D-1} y$; $W$ has a right section via $a$ and no left or common section. For $1 \le j < D$, the inverse image of $r^j I$ inside $W$ is $M_{D-j, D}$ with kernel $F[r] y$ (length $D$), left lift $w = r^j a + r^{j-1} y$, right lift $r^j a$, $\beta = 0$, and unchanged $\gamma(r^{D-1} v) = U(r^{D-1} v) = r^{D-1} y \ne 0$ (which persists on enlarging to the ambient inverse image, precluding a common section). The five proper tails have $(d, e) = (2, 3), (1, 3)$ on $S^8$ and $(3, 4), (2, 4), (1, 4)$ on $S^{16}$ (none on $S^4$). Direct enumeration of all linear sections confirms the lift-space count formulas:

| Sequence | Grading | First images | All maps | Left | Right | Common |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Full $W$ | graded | $1$ | $2^{D-1}$ | $0$ | $1$ | $0$ |
| Full $W$ | ungraded | $2^D$ | $2^{D^2}$ | $0$ | $2^D$ | $0$ |
| Tail $d = D - j$ | graded | $2$ | $2^d$ | $1$ | $1$ | $0$ |
| Tail $d = D - j$ | ungraded | $2^D$ | $2^{Dd}$ | $2^d$ | $2^d$ | $0$ |

  *(Derivation from lift spaces: for full $W$, $K$ sits in degrees $3, \ldots, D + 2$ while $I$ sits in $2, \ldots, D + 1$, giving $1$ graded lift for $v$ and $2$ for each $r^i v$ ($i \ge 1$), hence $2^{D-1}$ total graded maps and unique graded right section $s(r^i v) = r^i a$; ungraded, $|K| = 2^D$ per basis vector gives $2^{D^2}$ maps and $2^D$ right sections $s(v) = a + k$ since $r^D K = 0$. For a proper tail $1 \le j < D$, $r^j I$ sits in degrees $2 + j, \ldots, D + 1 \subseteq [3, D + 1]$, so every degree meets $K$ in dimension $1$, giving $2^d$ graded maps, unique graded left section $r^i w$, and unique graded right section $r^{j+i} a$ (since $r^d(r^{j-1} y) = r^{D-1} y \ne 0$); ungraded, each of $d$ lifts adds $K[r]$ ($2$ choices) for left sections ($2^d$ total) and $s(r^j v) = r^j a + k$ requires $k \in K[r^d]$ ($2^d$ choices) for right sections.)*
- **Explicit algebraic isomorphism $M_{2, 3}(+3) \cong M$:** For $N = 8, j = 1$, shifting all degrees of the tail $M_{2, 3}$ in $E_2^{10, 3..5}(S^8)$ by $+3$ sends $w = ra + y \mapsto x = [p]$, $y \mapsto [c]$, $rw \mapsto rx$, $ry \mapsto r[c]$, and $r^2 y \mapsto t = [R^2 p]$, giving an isomorphism of graded $\mathcal A$-extensions onto the stem-33 summand $M \subset E_2^{33, 6..8}(S^{14})$. Under the change of variables $T = \ell + r$, $(\ell T, \ell^3, T^3) = (\ell^2 + \ell r, \ell r^2, \ell r^2 + r^3) = (\ell^2 + \ell r, r^3, \ell r^2)$ in $F[\ell, r]$, identifying $M_{2, 3}^* \cong F[\ell, T]/(\ell T, \ell^3, T^3)$ with the earlier algebra $B = F[\ell, r]/(\ell^2 + \ell r, r^3, \ell r^2)$. This is an isomorphism of algebraic extensions on $E_2$; no geometric identification, extrapolation beyond $S^4, S^8, S^{16}$, hidden homotopy extension, or topological differential is asserted.

### Regenerating witnesses deterministically on demand

Run any offline witness mode (without `-O` and without downloading charts):

```sh
python3 -m experiments.sphere_adams_comparison --print-witnesses
python3 -m experiments.sphere_adams_comparison --print-lifting-witnesses
python3 -m experiments.sphere_adams_comparison --verify-products
python3 -m experiments.sphere_adams_comparison --verify-module
python3 -m experiments.sphere_adams_comparison --verify-extensions
python3 -m experiments.sphere_adams_comparison --verify-flags
```

`--print-witnesses` prints $Y$ ($C_{31}(19,4)$), $S_{16} Y$, the 69-term $W$, the 2-term $\xi$ detector `[(15, 11, 7), (15, 15, 3)]`, and support-size summaries for all 12 stem-33 bidegrees; `--print-lifting-witnesses` prints $T, Z$, the 8-term primitive for $Z' + Z$, $L$, the 59-term $V$, 62-term $W'$, 13-term $p$, 16-term $Q$, the 2-term and 8-term detectors, the 8-term pullback detector, and full verified functional supports for all requested bidegrees; `--verify-products` runs the complete derivation, homotopy, and sparse filtration 6–8 calculation and prints the full rank table, explicit primitives ($DG$, $DG+Q$, $Dp$, $J_{15} G$, $L_0 p$, $Y$, $R^2 DG + Y$, $K$), and exact supports of the $41$-term and $520$-term detectors; `--verify-module` runs the complete nonpivot basis recovery, filtration 4–8 dual bases, all ten ordered basis supports (in filtration-six order $p, c, R^2 A$), all verified primitives ($V_{RZ}$, $DG$, $Y_{R^3 G}$, $R^2 DG + Y_{R^3 G}$, $R^i J_{15} G$ for $0 \le i \le 2$, $K_{R^3 p}$, $R^3 A$, $R^2 c + R^2 p$, $Rb$, $D(A), D(Z), D(c), D(b)$, plus the ten supplementary primitives $W$, $Q$, $\mathrm{prim}_{DG+Q}$, $R DG$, $R DA$, $R^2 DA$, $R Dc$, $Db + \mathrm{prim}_{Rb}$, $DZ + V_{RZ}$, and $R^2 DA + \mathrm{prim}_{R^3 A}$), $10 \times 10$ action matrices, rank-$5$ perfect pairing, and direct $\ell w, r^2 w$ evaluation on all $8$ ungraded lifts; `--verify-extensions` runs the left-lowering proofs, finite orbit classification, four small realizations, stem-33 extension invariants and exhaustive section counts on $M$ and $V$, and the $S^{15}$ odd-sphere check; `--verify-flags` runs the right-section flag criterion, left-split normal form checks on $J_1 \oplus J_2$ and $J_1 \oplus J_2 \oplus J_3$, all $25$ three-sphere rows on $S^4, S^8, S^{16}$ with detectors, primitives, full $W$, five proper tails, section counts, and the explicit $M_{2, 3}(+3) \cong M$ isomorphism (avoiding the large stem-33 solve when run standalone, and comparing directly against the computed stem-33 module when combined). Combining `--verify-products`, `--verify-module`, `--verify-extensions`, and `--verify-flags` shares the filtration-eight calculation so $C_{14}(33, 8)$ is solved once while preserving every check and exact output order (`products`, `module`, `extensions`, `flags`, then charts if `"$charts"` is given). To inspect all Batch 9 functional supports programmatically:

```python
from experiments.sphere_adams_comparison import verify_stem33_doubling
for bideg, funcs in sorted(verify_stem33_doubling().functionals.items()):
    print(bideg, [sorted(f) for f in funcs])
```

## Fetching and verifying Baer's pinned Adams charts

Retrieve `E2_76.csv` through `E8_76.csv` from the [pinned Adams-EHP chart directory](https://github.com/jfbaer/adams-ehp/tree/765bf2f13b8022a7e3c016ba419d778b9a8901df/charts/data). From the repository root:

```sh
charts=$(mktemp -d)
revision=765bf2f13b8022a7e3c016ba419d778b9a8901df
for page in 2 3 4 5 6 7 8
do
    file="E${page}_76.csv"
    curl -fsSL "https://raw.githubusercontent.com/jfbaer/adams-ehp/${revision}/charts/data/${file}" -o "${charts}/${file}" || exit
done
python3 experiments/sphere_adams_comparison.py "$charts"
python3 -m experiments.sphere_adams_comparison "$charts"
python3 -m experiments.sphere_adams_comparison --verify-products "$charts"
python3 -m experiments.sphere_adams_comparison --verify-module "$charts"
python3 -m experiments.sphere_adams_comparison --verify-extensions "$charts"
python3 -m experiments.sphere_adams_comparison --verify-flags "$charts"
python3 -m experiments.sphere_adams_comparison --verify-products --verify-module --verify-extensions --verify-flags "$charts"
```

Do not pass `-O` to Python; assertions are required and `main()` exits nonzero without printing a success message when `__debug__` is false.

**Parsing integrity and retained-row revalidation:** `read_chart` (and `read_chart_with_counts`) hashes the raw file bytes against the pinned Git blob SHA-1 before parsing those exact bytes. Before filtering or inserting rows, it enforces **per-file** uniqueness of `name` values across all **462,060** parsed rows (`103,460 + 71,068 + 62,070 + 56,370 + 3 × 56,364`) and verifies that the numeric `n`, `stem`, and `Adams filtration` columns agree with the first three components of `name` (distinguishing the exporter's per-page basis `name` from its separately looked-up `label` field). At aggregate comparison entry (`verify_all_charts`, and inside each structured checker `check_low_filtration_charts`, `check_stem33_doubling_charts`, `check_s15_lifting_charts`, `check_s14_products_charts`, `check_s14_module_charts`), `validate_retained_charts` revalidates **every** retained page/name pair across all seven pages—**15,220** retained page/name pairs (`3,049`, `2,209`, `2,086`, and four times `1,969`; **3,332** distinct `name` strings)—against its dictionary key and three numeric columns before comparison can succeed. (Standalone low-level helpers such as `check_tails` do not scan all retained rows on their own; the aggregate entry point `verify_all_charts` supplies that guarantee.) `targets(row, column)` requires a blank target to be the literal empty field `""` and raises `ValueError` on a lone semicolon (`";"`) or any empty component in a semicolon-separated list (`"a;;b"`, `"a;"`, `";a"`), while preserving genuine multiple targets.

**Checks run on every page (`E2` through `E8`):**
- Low-filtration stem-34 maps: `14_34_4 -> 15_34_4 -> 16_34_4_0` (`E`), `14_34_4 -> 27_21_3` and `16_34_4_1 -> 31_19_3` (`H`), and blank `H` on `15_34_4` and `16_34_4_0`.
- Stem-33/18 doubling maps: `16_33_3` (`H -> 31_18_2`, `h0target -> 16_33_4_0;16_33_4_1`), `16_33_4_i -> 16_33_5_i` ($i=0,1$), `14_33_4 -> 15_33_4_0` (`E`), `15_33_4_1 -> 29_19_3` (`H`), `15_33_4_i -> 15_33_5_i` (`h0target`) and `16_33_4_(i+1)` (`E`), blank `h0target` on `15_33_5_1`, `31_18_2 -> 31_18_3`, `16_33_4_0 -> 31_18_3` (`H`), plus the changing-suffix entries below.
- $S^{15}$ lifting-obstruction and connecting-map entries: `27_20_4 -> 28_20_4 -> 29_20_4` (`E`), `27_20_4 -> 27_20_5` (`h0target`), `14_33_6_0 -> 27_20_5` (`H`), blank `h0target` on `29_19_3`, `14_33_4 -> 14_33_5_0 -> 14_33_6_1` (`h0target`), blank `h0target` on `14_33_5_1`, `14_33_5_0 -> 15_33_5_0` and `14_33_5_1 -> 15_33_5_1` (`E`), `29_20_4 -> 14_33_6_0` (`P`), blank `E` on `14_33_6_0`, and `14_33_6_1` (`E`) in the table below.
- $S^{14}$ filtration 6–8 product, module, and exported-$d_2$ entries: on all pages `E2`–`E8`, `27_20_5.h0target = 27_20_6`, blank `27_20_6.h0target`, `27_20_5 -> 28_20_5 -> 29_20_5` and `27_20_6 -> 28_20_6 -> 29_20_6` (`E`), `29_20_5.P = 14_33_7_0`, `14_33_6_0.h0target = 14_33_7_0`, `14_33_7_0.H = 27_20_6`, blank `14_33_7_0.E`, and blank `14_33_6_1.h0target` and `14_33_6_1.H`; on `E2`, `14_33_7_0.h0target = 14_33_8`, `29_20_6.P = 14_33_8`, `14_34_6_0` (`drinfo = 2, drtarget = 14_33_8`), plus the four literal rows in the second table below (all with blank `H`); on `E3`–`E8`, blank `14_33_7_0.h0target`, blank `29_20_6.P`, and `14_34_6_0`, `14_33_8`, `14_33_6_2`, and `14_33_7_2` absent.

| Page | Name | `label` | `h0target` | `E` | `drinfo`, `drtarget` |
| --- | --- | --- | --- | --- | --- |
| 2 | `14_33_6_2` | `12 3 5 7 3 3` | `14_33_7_1` | `15_33_6_1` | `2`, `14_32_8_0` |
| 2 | `14_33_7_1` | `10 2 3 5 7 3 3` | `14_33_8` | `15_33_7_0` | `2`, `14_32_9_0` |
| 2 | `14_33_7_2` | `5 5 3 6 6 5 3` | blank | `15_33_7_1` | both blank |
| 3–8 | `14_33_7_1` | `5 5 3 6 6 5 3` | blank | `15_33_7` | both blank |

Notice why a repeated suffix does **not** identify a class across pages: on `E2`, `14_33_7_1` carries label `10 2 3 5 7 3 3` and supports a nonzero exported $d_2$ (`14_32_9_0`), whereas after `E2` that class is gone and the exporter reuses the name `14_33_7_1` on `E3`–`E8` for the surviving class that was named `14_33_7_2` on `E2` (label `5 5 3 6 6 5 3`). Use neither CSV labels nor suffixes as chain certificates; exported $d_2$ arrows do not constitute an independent differential proof or a topological extension.

| Source and operation | Page 2 | Pages 3–8 |
| --- | --- | --- |
| `16_33_5_0` and `16_33_5_1`, `h0target` | `16_33_6_1` | `16_33_6` |
| `31_18_3` (`h0target`) and `16_33_5_0` (`H`) | `31_18_4_1` | `31_18_4` |
| `15_33_5_0` (`h0target`) and `14_33_6_1` (`E`) | `15_33_6_0` | `15_33_6` |
| `15_33_5_1` (`E`) and `16_33_4_2` (`h0target`) | `16_33_5_3` | `16_33_5_2` |
| `14_33_7_0` (`h0target`) and `29_20_6` (`P`) | `14_33_8` | blank (`14_33_8` absent) |
| `14_34_6_0` (`drinfo`, `drtarget`) | `2`, `14_33_8` | `14_34_6_0` absent |

**Checks specific to $E_8$ and late differentials:** $E_8$ stem-34 minima $(6, 6, 4, 4)$ on $(S^{10}, S^{11}, S^{15}, S^{16})$, the $E_8$ $S^{29}$ stem-19 filtration list $(3, 9, 10, 11)$, high-filtration cutoffs on `E2`, and late-differential bounds. Because $d_r$ increases filtration by $r$, any $r \ge 9$ differential from stem $34$ ($f \ge 4$) lands in stem $33$ at $f + r \ge 13$, leaving only filtrations `16, 17` verified by suspension through $S^{36}$.

In the reference CSV exporter, see the [product](https://github.com/jfbaer/adams-ehp/blob/765bf2f13b8022a7e3c016ba419d778b9a8901df/python/ehp_adams.py#L1430-L1443), [map](https://github.com/jfbaer/adams-ehp/blob/765bf2f13b8022a7e3c016ba419d778b9a8901df/python/ehp_adams.py#L1480-L1506), and [uncertainty](https://github.com/jfbaer/adams-ehp/blob/765bf2f13b8022a7e3c016ba419d778b9a8901df/python/ehp_adams.py#L1541-L1549) fields. Because an exception during export can leave a field blank, a blank entry in a CSV does **not** by itself prove that a product or map vanishes; vanishing on $E_2$ is proved here by explicit primitives ($dT = Ru$, $dW = R^2 B$, $dV = RZ$, $Ep = d(S_{15} E^2 G)$). Multiple targets in `E` or `h0target` denote their mod-two sum, and `nulldif` can retain possible differentials from earlier pages whose page number equals the filtration difference.

## Scope and interpretation limits

Keep four layers distinct:

1. **Mod-two lambda $E_2$ calculation:** Proves exact $E_2$ dimensions (including filtrations $6$–$8$ on $S^{14}$), the power-of-two chain-section theorem for $H_n$, the $S^{15}$ cyclic lifting obstruction ($\partial_1([u]) \ne 0$ vs $\partial_2([u]) = 0$), the derivation $D$, chain homotopy $J_n$, $L_0[p] = 0$, $\mathbb F_2[r]\cdot[p] \cong \mathbb F_2[r]/(r^3)$, explicit primitives ($Y, S_{16} Y, W, T, L, V, W', Q, DG, J_{15} G, Y_{R^3 G}, K$), and dual linear functional / sparse detector witnesses offline.
2. **Maps and differentials in later finite tables ($E_2$–$E_8$):** Verifies the exported chart tables at the pinned revision, showing which $E_2$ maps and filtration-six cancellation persist across pages 2 through 8 and reading the exported $d_2$ from `14_34_6_0` to `14_33_8`. Keep the proved $E_2$ statement distinct from that exported $d_2$: given the export, the unique nonzero target class in $E_2^{33,8}(S^{14})$ is $R^2[p]$ by our dimension calculation and detector, while the export supplies the differential itself—no chain identification from a suffix, independent proof of $d_2$, hidden extension, homotopy order, or priority claim follows.
3. **Survival to $E_\infty$:** Establishing that the relevant stem-33 classes survive all differentials uses known 32-stem and stable orders in [Five unstable sphere groups at the prime two](../research/unstable_sphere_groups_at_two.md). Let $x \in \pi_{49}(S^{16})_{(2)}$ be a topological lift of the surviving filtration-three class (`16_33_3`); once the graded cancellation in filtration six holds at $E_\infty$, it implies $8x \in F^7 \pi_{49}(S^{16})_{(2)}$ for the decreasing Adams filtration $F$.
4. **Topological extension argument:** Proving $8x = 0$ (and the five cyclic decompositions) uses further topology—desuspending $8x$ and evaluating $H_{15}$ via Mukai's theorem or the Moore-space argument in [Five unstable sphere groups at the prime two](../research/unstable_sphere_groups_at_two.md#splitting-the-extension-on-the-16-sphere). Do not identify a chain representative from a CSV label, or infer a homotopy order, a hidden extension, or priority from the lambda-algebra calculation alone.
