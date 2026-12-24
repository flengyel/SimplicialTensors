# Reproducing the unstable Adams comparisons

[Five unstable sphere groups at the prime two](../research/unstable_sphere_groups_at_two.md) gives the order and extension arguments. `experiments/sphere_adams_comparison.py` combines two finite checks using Python 3.10+ and the standard library only:

1. An **offline mod-two lambda-algebra $E_2$ computation** verifying low-filtration stem-34 dimensions and maps, the power-of-two chain-section criterion for the algebraic Hopf map, the stem-33 doubling cancellation on $S^{16}$, the $h_0$-torsion lifting obstruction on $S^{15}$ and its connecting-map / second-Hopf analysis on $S^{14}$, the derivation $D$, chain homotopy $J_n$, general even/odd relations for $T = \ell + r$, full filtration 4–8 groups on $S^{14}$ establishing the simultaneous $\mathbb F_2[\ell, r]$-module, five-dimensional indecomposable summand $M \cong B^*$, and Hopf section obstruction, explicit boundary primitives, and dual linear functional / sparse detector witnesses independently of the CSV `label` column.
2. **Chart checks on Baer's pinned $E_2$–$E_8$ CSV tables** confirming blob hashes before parsing, unique row names and numeric degree-column agreement across all 462,060 parsed rows before filtering and across all 15,220 retained page/name pairs (3,332 distinct name strings) at aggregate comparison entry, strict semicolon target parsing, $E_2$ multiplicities, page-by-page suspension, product, connecting, Hopf, label, and exported $d_2$ entries, $E_8$ bounds, high-filtration cutoffs, and late-differential inputs.

## Independent mod-two lambda-algebra $E_2$ computation

In the full unstable mod-two lambda complex $C_n(s, f)$ for $S^n$ ([Bousfield–Curtis, §§2.3 and 7](https://math.mit.edu/~hrm/palestine/bousfield-curtis-spectral-sequence.pdf#page=3); [Baer, §2](https://arxiv.org/html/2609.23984v1#S2); [Baer's basis, algebraic EHP sequence, and composition conventions](https://github.com/jfbaer/adams-ehp/blob/765bf2f13b8022a7e3c016ba419d778b9a8901df/paper/lambda.tex#L238-L285); first-differential conventions in [baer_integral_lambda.md](baer_integral_lambda.md)), a basis word $(i_1, \ldots, i_f)$ has $f$ nonnegative indices summing to $s$, with $i_1 < n$ and $i_{k+1} \le 2i_k$. Zero and even endings are included; the empty word occurs only at $(s, f) = (0, 0)$, and negative stem or filtration gives zero. The differential $d$ has degree $(-1, 1)$ over $\mathbb F_2$, and $E_2^{s,f}(S^n)$ denotes its homology. Right multiplication $R$ appends a zero on the right; it represents right composition with $h_0 = [\lambda_0]$ and commutes with $d$ because $d\lambda_0 = 0$. Left multiplication $L_0$ prepends a zero and straightens via the lambda Adem relations. The script reuses `admissible`, `reduce_word`, and `d1` from `experiments/baer_integral_lambda.py` (not its odd-ending `ordinary_basis`):

$$
d\lambda_i = \sum_{j=1}^{\lfloor i/2\rfloor} \binom{i - j}{j} \lambda_{i-j}\lambda_{j-1},
\qquad
\lambda_a \lambda_{2a+1+e} = \sum_{0 \le 2k < e} \binom{e - k - 1}{k} \lambda_{a+e-k}\lambda_{2a+1+k} \quad (e \ge 0)
$$

with coefficients reduced modulo $2$ (empty sum $0$ at $e = 0$).

**Validation domains of word and operator helpers** (every check runs on raw input words **before** XOR cancellation, while preserving legitimate zeros, legitimate duplicates, and the empty unit `()`):
- *Raw coordinate types only (`type(coord) is int and coord >= 0`):* formal appending (`right_h0`, which appends `0` without assuming admissibility or a sphere bound), free differentiation (`derivation_D_free`, acting on free words before any straightening), and unrestricted quotient/straightening helpers (`left_h0`, `lambda_differential`, and `derivation_D(..., sphere=None)`). Preconditions: inputs are iterables of tuples of exact nonnegative integers; straightening reduces violations via the lambda Adem relations.
- *Raw coordinate types, admissibility ($i_{k+1} \le 2 i_k$), and sphere first-index bound:* `hopf_section(n, ...)` (domain $C_{2n-1}$, $n \ge 2$), `suspend_chain(..., target_n)` (domain $C_{\text{target\_n}}$, $\text{target\_n} \ge 1$), `hopf_map(n, ...)` (domain $C_n$, $n \ge 1$), `derivation_D(..., sphere=N)` (domain $C_N$, $N \ge 1$), and `theta_map`, `operator_A`, `operator_B`, `homotopy_J` (domain $C_{2n-3}$, $n \ge 3$).
- *Raw coordinate types and membership in a specified bidegree basis:* indexed witness helpers (`encode_chain`, `verify_primitive_witness`, `find_boundary_primitive`, `verify_functional_witnesses`, `compute_functional_witnesses`, `equal_mod_boundaries`, `rank_with_extra_cycles`, `construct_sparse_detector`) and no-basis-allocation raw-word bidegree verifiers (`verify_sparse_detector`, `verify_sparse_dual_basis`), which require exact positive `int` sphere $n \ge 1$, nonnegative `int` stem and filtration, and exact `int` pairing bit `0`/`1`, checking exact letters, admissibility, first bound, length, and sum on every raw word of both arguments before XOR (preserving iterators, the unit `()` in $(0, 0)$ with empty filtration-0 source, zero chains, and valid repetitions).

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
   On both the 69-term primitive $W$ and the 62-term primitive $W' = W + d(SL)$, regression checks confirm $H(dU) = 0$ as a chain, whereas adding an extraneous $dW$ gives $H(dU + dW) = R^2 u = (5, 7, 7, 0, 0) \ne 0$ as a chain (so $dU + dW$ does not even lie in $C_{14}$). Choosing homogeneous $h = (15, 6, 0) \in C_{29}(21, 3)$ gives homogeneous lifts $U' = U + d(Sh) \in C_{15}(34, 5)$ (sizes $80$ and $69$) with Hopf images $a + dh \in C_{29}(20, 4)$ (sizes $14$ and $2$) and $dU' = RZ$ (unlike $(15, 6) \in C_{29}(21, 2)$, which is valid for shifting $T \in C_{29}(20, 3)$ but would mix filtration $4$ into filtration $5$ if used for $U$). Keep the cycles $Z \in C_{14}(33, 5)$ and $p \in C_{14}(33, 6)$—neither of which bounds on $S^{14}$—strictly separate from the primitives and what each primitive bounds: $dT = Ru$, $dL = H_{15} W + RT$, $dV = RZ$, $dW = dW' = R^2 B$ (with $H_{15} W' + RT = 0$), and $dQ = L_0 G + RG$. Likewise distinguish $p \in C_{14}(33, 6)$ (nonzero in $E_2^{33,6}(S^{14})$) from its suspension $Ep \in C_{15}(33, 6)$, which bounds on $S^{15}$ via $d(S_{15} E^2 G) = Ep$. Now let $G = (3, 5, 9, 3) + (5, 3, 5, 7) + (5, 9, 3, 3) + (6, 6, 5, 3)$, which generates the 1-dimensional groups $E_2^{20,4}(S^{27})$ and $E_2^{20,4}(S^{29})$ (detected in both by `(2,3,6,9) + (3,5,9,3)`, whose two words each appear only in `d((4,6,11))`). Its connecting image $p = d(S_{15} E^2 G) \in C_{14}(33, 6)$ has 13 terms, $[p] \ne 0$ on $S^{14}$, and $Ep = d(S_{15} E^2 G)$ is a boundary on $S^{15}$, so exactness gives $\ker(E : E_2^{33,6}(S^{14}) \to E_2^{33,6}(S^{15})) = \langle [p] \rangle$. Injectivity of $P_{15}$ on $E_2^{20,4}(S^{29}) = \langle [G] \rangle$ together with $dV = RZ$ forces $[H_{15} W + RT] = 0$ for every primitive $W$ of $R^2 B$.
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

**1. The derivation $D$ and its obstruction to desuspension.** On the free associative $\mathbb F_2$-algebra generated by $\{\lambda_i : i \ge 0\}$, define the free derivation $D(1) = 0$ on the empty unit $1 = ()$ and $D\lambda_i = \lambda_{i+1}$ on generators (distinguishing $D(1) = 0$ from $D\lambda_1 = \lambda_2$).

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
  One suspension always suffices and can be necessary: for $x = (1) \in C_2(1, 1)$, $dx = 0$, $L_0 x = 0$, and $Rx = (1, 0)$ has empty incoming space $C_2(2, 1) = 0$ (so $Rx$ is nonzero on $S^2$), whereas on $S^3$, $D(1) = (2) \in C_3(2, 1)$ satisfies $d(2) = (1, 0) = E(Rx)$.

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

**2b. General even/odd relations on homology.** Write $\ell, r$ for the commuting degree-$(0, 1)$ homology operators induced by $L = L_0$ and $R$ (defined on cycles and boundaries because $d\lambda_0 = 0$ and commuting by associativity). For $N \ge 2$, put $T = \ell + r = P_{N+1} E^2 H_N$ on $E_2(S^N)$. Applying the two formulas for $\ell P_n E^2$ at $n = N + 1$ (preserving the $E^2$ restriction) gives:
- **Even $N$ ($n = N + 1$ odd):** $\ell T = \ell P_{N+1} E^2 H_N = 0$; hence $\ell^2 + \ell r = \ell(\ell + r) = 0 \implies \ell^2 = \ell r$, and $T^2 = (\ell + r)T = \ell T + r T = r T$.
- **Odd $N$ ($n = N + 1$ even):** $\ell T = \ell P_{N+1} E^2 H_N = r P_{N+1} E^2 H_N = r T$; hence $\ell^2 + \ell r = \ell T = r T = r\ell + r^2 \implies \ell^2 = r^2$, and $T^2 = (\ell + r)T = r T + r T = 0$.

| Parity of $N \ge 2$ | $\ell T$ | $\ell^2$ | $T^2$ |
| --- | --- | --- | --- |
| $N$ even | $0$ | $\ell r$ | $r T$ |
| $N$ odd | $r T$ | $r^2$ | $0$ |

In particular, $\ell = r$ on $\ker H_N$ in homology (distinct from the chain identity $dD + Dd = E(L + R)$, which requires one suspension in general; on a cycle $v \in C_{N-1}$, the primitive $Dv$ already lies in $C_N$ with $d(Dv) = Lv + Rv$). `verify_lr_general_relations()` verifies $LR = RL$ on all $1,205$ words ($2 \le N \le 15, 0 \le s \le 8, 0 \le f \le 3$) and checks both parity rows on $30$ small computed homology groups ($N \in \{2, 3, 4, 5\}$), including a nonzero $T$ at $N = 2$ ($x = [(1)]$).

**3. Exact right exponent of $[p]$ and sparse $\mathbb F_2$ computation.** For $G \in C_{27}(20, 4)$ and $p = \Theta_{15} G \in C_{14}(33, 6)$:
- $DG \in C_{27}(21, 4)$ has $16$ terms with $d(DG) = L_0 G + RG$. It is distinct as a chain from the $16$-term Batch 10 primitive $Q$: their $4$-term difference $DG + Q = (3,6,5,7) + (5,8,5,3) + (6,7,5,3) + (7,6,5,3)$ is the boundary $d((6,9,7) + (14,5,3))$.
- $Dp$ has $71$ terms on $S^{15}$; $J_{15} G \in C_{14}(34, 6)$ has $18$ terms with $H_{15}(J_{15} G) = 0$ and $d(J_{15} G) = L_0 p$ ($29$ terms), proving $L_0[p] = 0$. Since $L_0 R = R L_0$, $d(R^k J_{15} G) = L_0(R^k p)$ extends the left-annihilation certificate along the entire right cyclic module.
- A verified $41$-term detector on $C_{27}(20, 6)$ annihilates all $1,338$ incoming columns and detects $R^2 G$ and $R L_0 G = H_{14}(Rp)$ (which differ by $d(R DG)$); its pullback $S_{14}(\ell_{R^2 G})$ ($41$ terms) annihilates all $25,193$ incoming columns of $C_{14}(33, 7)$ and detects $Rp$.
- A verified $43$-term primitive $Y \in C_{27}(21, 6)$ satisfies $dY = R^3 G$. Hence $H_{14}(R^2 p) = R^2 L_0 G = d(R^2 DG + Y)$ is a boundary ($51$-term primitive), which does **not** decide $[R^2 p]$.
- On $C_{14}(33, 8)$, a verified $520$-term sparse detector annihilates all $91,441$ incoming columns and takes value $1$ on $R^2 p$, proving $R^2[p] \ne 0$.
- Finally, $K = A_{15}(R^3 G) + d(A_{15} Y) \in C_{14}(34, 8)$ ($109$ terms) satisfies $H_{15} K = 0$ and $dK = R^3 p$, proving $R^3[p] = 0$. Because $[p], R[p], R^2[p]$ are nonzero in distinct filtrations $6, 7, 8$, they are linearly independent over $\mathbb F_2$, so the right $\mathbb F_2[r]$-submodule generated by $[p]$ is $\mathbb F_2[r]/(r^3)$.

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
4. Restricting $H_{14}$ (which shifts $(s, f)$ by $(-13, -1)$) to $M$ gives $H_{14} x = [RG]$, $H_{14}(rx) = [R^2 G] \ne 0$, $H_{14} t = 0$, $H_{14} y = H_{14}(ry) = 0$, so $\ker(H_{14}|_M) = F[r] y$ and the image $I \cong M / F[r] y$ is $2$-dimensional with $r[RG] = [R^2 G], r^2[RG] = 0$. For the right action alone, $s_R([RG]) = x + y$ defines a section ($r^2(x + y) = t + t = 0$). The induced left action on $I = M / F[r] y$ is zero ($\ell \bar x = \overline{\ell x} = 0$), whereas the usual target left action on $E_2^{20,*}(S^{27})$ has $\ell[RG] = [R^2 G] \ne 0$, so $H_{14}|_M$ is **not** left linear into the usual target. Even for the induced zero left action, **no simultaneous $F[\ell, r]$-section exists, even ungraded:** any lift of $[RG]$ in $M$ has the form $w = x + c_y y + c_{ry} ry + c_t t$; killing $\ell w = c_y ry + c_{ry} t$ requires $c_y = c_{ry} = 0$, whereas killing $r^2 w = (1 + c_y) t$ requires $c_y = 1$, a contradiction (also confirmed exhaustively over all $8$ lifts and all $32$ vectors in $M$).

### Regenerating witnesses deterministically on demand

Run any offline witness mode (without `-O` and without downloading charts):

```sh
python3 -m experiments.sphere_adams_comparison --print-witnesses
python3 -m experiments.sphere_adams_comparison --print-lifting-witnesses
python3 -m experiments.sphere_adams_comparison --verify-products
python3 -m experiments.sphere_adams_comparison --verify-module
```

`--print-witnesses` prints $Y$ ($C_{31}(19,4)$), $S_{16} Y$, the 69-term $W$, the 2-term $\xi$ detector `[(15, 11, 7), (15, 15, 3)]`, and support-size summaries for all 12 stem-33 bidegrees; `--print-lifting-witnesses` prints $T, Z$, the 8-term primitive for $Z' + Z$, $L$, the 59-term $V$, 62-term $W'$, 13-term $p$, 16-term $Q$, the 2-term and 8-term detectors, the 8-term pullback detector, and full verified functional supports for all requested bidegrees; `--verify-products` runs the complete derivation, homotopy, and sparse filtration 6–8 calculation and prints the full rank table, explicit primitives ($DG$, $DG+Q$, $Dp$, $J_{15} G$, $L_0 p$, $Y$, $R^2 DG + Y$, $K$), and exact supports of the $41$-term and $520$-term detectors; `--verify-module` runs the complete Batch 12 nonpivot basis recovery, filtration 4–8 dual bases, traced primitives, derivation primitives, $10 \times 10$ action matrices, rank-$5$ perfect pairing, and exhaustive Hopf section obstruction checks. Passing `"$charts"` alongside `--verify-products` or `--verify-module` additionally compares the computed dimensions against numeric `E2` chart multiplicities. To inspect all Batch 9 functional supports programmatically:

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
```

Do not pass `-O` to Python; assertions are required and `main()` exits nonzero without printing a success message when `__debug__` is false.

**Parsing integrity and retained-row revalidation:** `read_chart` (and `read_chart_with_counts`) hashes the raw file bytes against the pinned Git blob SHA-1 before parsing those exact bytes. Before filtering or inserting rows, it rejects duplicate `name` values across all **462,060** parsed rows (`103,460 + 71,068 + 62,070 + 56,370 + 3 × 56,364`) and verifies that the numeric `n`, `stem`, and `Adams filtration` columns agree with the first three components of `name`. At aggregate comparison entry (`verify_all_charts`, and inside each structured checker `check_low_filtration_charts`, `check_stem33_doubling_charts`, `check_s15_lifting_charts`, `check_s14_products_charts`, `check_s14_module_charts`), `validate_retained_charts` revalidates **every** retained page/name pair across all seven pages—**15,220** pairs (`3,049`, `2,209`, `2,086`, and four times `1,969`; **3,332** distinct name strings)—against its dictionary key and three numeric columns before comparison can succeed. (Standalone low-level helpers such as `check_tails` do not scan all retained rows on their own; the aggregate entry point `verify_all_charts` supplies that guarantee.) `targets(row, column)` requires a blank target to be the literal empty field `""` and raises `ValueError` on a lone semicolon (`";"`) or any empty component in a semicolon-separated list (`"a;;b"`, `"a;"`, `";a"`), while preserving genuine multiple targets.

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
