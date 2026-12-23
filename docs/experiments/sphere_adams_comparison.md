# Reproducing the unstable Adams comparisons

[Five unstable sphere groups at the prime two](../research/unstable_sphere_groups_at_two.md) gives the order and extension arguments. `experiments/sphere_adams_comparison.py` combines two finite checks using Python 3.10+ and the standard library only:

1. An **offline mod-two lambda-algebra $E_2$ computation** verifying low-filtration stem-34 dimensions and maps, the power-of-two chain-section criterion for the algebraic Hopf map, the stem-33 doubling cancellation on $S^{16}$, the $h_0$-torsion lifting obstruction on $S^{15}$ and its connecting-map / second-Hopf analysis on $S^{14}$, explicit boundary primitives, and dual linear functional witnesses independently of the CSV `label` column.
2. **Chart checks on Baer's pinned $E_2$–$E_8$ CSV tables** confirming blob hashes before parsing, unique row names and numeric degree-column agreement before filtering and during comparison, $E_2$ multiplicities, page-by-page suspension, product, connecting, and Hopf entries, $E_8$ bounds, high-filtration cutoffs, and late-differential inputs.

## Independent mod-two lambda-algebra $E_2$ computation

In the full unstable mod-two lambda complex $C_n(s, f)$ for $S^n$ ([Bousfield–Curtis, §§2.3 and 7](https://math.mit.edu/~hrm/palestine/bousfield-curtis-spectral-sequence.pdf#page=3); [Baer, §2](https://arxiv.org/html/2609.23984v1#S2); [Baer's basis, algebraic EHP sequence, and composition conventions](https://github.com/jfbaer/adams-ehp/blob/765bf2f13b8022a7e3c016ba419d778b9a8901df/paper/lambda.tex#L238-L285); first-differential conventions in [baer_integral_lambda.md](baer_integral_lambda.md)), a basis word $(i_1, \ldots, i_f)$ has $f$ nonnegative indices summing to $s$, with $i_1 < n$ and $i_{k+1} \le 2i_k$. Zero and even endings are included; the empty word occurs only at $(s, f) = (0, 0)$, and negative stem or filtration gives zero. The differential $d$ has degree $(-1, 1)$ over $\mathbb F_2$, and $E_2^{s,f}(S^n)$ denotes its homology. Right multiplication $R$ appends a zero on the right; it represents right composition with $h_0 = [\lambda_0]$ and commutes with $d$ because $d\lambda_0 = 0$. Left multiplication $L_0$ prepends a zero and straightens via the lambda Adem relations. The script reuses `admissible`, `reduce_word`, and `d1` from `experiments/baer_integral_lambda.py` (not its odd-ending `ordinary_basis`):

$$
d\lambda_i = \sum_{j=1}^{\lfloor i/2\rfloor} \binom{i - j}{j} \lambda_{i-j}\lambda_{j-1},
\qquad
\lambda_a \lambda_{2a+1+e} = \sum_{0 \le 2k < e} \binom{e - k - 1}{k} \lambda_{a+e-k}\lambda_{2a+1+k} \quad (e \ge 0)
$$

with coefficients reduced modulo $2$ (empty sum $0$ at $e = 0$). All witness and operator helpers validate raw tuple coordinates (`type(coord) is int and coord >= 0`) and basis membership **before** XOR cancellation so malformed or out-of-space words cannot be hidden by duplication.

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
3. **Connecting homomorphism $P$:** For any cycle $g \in C_{29}(20, 4)$, $H_{15}(d(Sg)) = d(H_{15} Sg) = dg = 0$, so $d(Sg) \in C_{14}(33, 6)$ is a cycle defining the connecting homomorphism $P[g] = [d(Sg)] \in E_2^{33,6}(S^{14})$ (independent of lift and representative by standard diagram chase in the short exact sequence of chain complexes). The cycle $G = (3, 5, 9, 3) + (5, 3, 5, 7) + (5, 9, 3, 3) + (6, 6, 5, 3)$ generates the 1-dimensional groups $E_2^{20,4}(S^{27})$ and $E_2^{20,4}(S^{29})$ (detected in both by `(2,3,6,9) + (3,5,9,3)`, whose two words each appear only in `d((4,6,11))`). Its connecting image $p = d(S_{15} E^2 G) \in C_{14}(33, 6)$ has 13 terms, $[p] \ne 0$ on $S^{14}$, and $Ep = d(S_{15} E^2 G)$ is a boundary on $S^{15}$, so exactness gives $\ker(E : E_2^{33,6}(S^{14}) \to E_2^{33,6}(S^{15})) = \langle [p] \rangle$. Since $P[H_{15} W + RT] = [d(S(H_{15} W + RT))] = [d(W + S(RT)) + dW] = [RZ]$ for any primitive of $R^2 B$, injectivity of $P$ and $dV = RZ$ force $H_{15} W + RT$ to be a boundary for every primitive $W$ of $R^2 B$. (We do not infer that $[p]$ and $[R^2 A]$ span all of $E_2^{33,6}(S^{14})$.)
4. **Second Hopf map identity:** For $n \ge 3$, $m = n - 1$, and any admissible word $g \in C_{2n-3}$,
   $$
   H_{n-1}\big((d S_n + S_n d) E^2 g\big) = ((m - 1) \bmod 2)\, L_0 g.
   $$
   Indeed, $(d S_n + S_n d) E^2 g = (d\lambda_m) g$ already lies in $C_{n-1}$ (the domain of $H_{n-1}$). For $j \ge 2$, the pair $(m - j, j - 1)$ and tail $g$ (first index $\le 2n - 4 = 2m - 2$) satisfy the straightening bounds with $N = m - 1$ (bound on first tail index is $(m - 2) + (m - j + 1) + j = 2m - 1 > 2m - 2$), so all $j \ge 2$ terms straighten into $C_{n-2}$ and are killed by $H_{n-1}$. The $j = 1$ term is $\binom{m-1}{1} \lambda_{m-1}\lambda_0 g = ((m - 1) \bmod 2)\,\lambda_{m-1}(0)g$. Reducing $(0)g$ first gives $L_0 g$ whose terms satisfy the straightening bound for $N = 2m - 1$ (since $g$ starts at most at $2m - 2$, every reduced term of $(0)g$ starts at most at $2m - 2$), so prefixing $m - 1$ requires no further reduction and $H_{n-1}$ strips the leading $m - 1$ to yield $((m - 1) \bmod 2)\,L_0 g$. The script tests this identity on all 1,355 words for $3 \le n \le 16$, $0 \le s \le 8$, $0 \le f \le 3$ and all 362 words of $C_{27}(20, 4)$ at $n = 15$. Applying it to $G$ gives $H_{14} p = L_0 G \ne RG$ as chains, while a 16-term primitive $Q \in C_{27}(21, 4)$ verifies $dQ = L_0 G + RG$. The 8-coordinate functional on $C_{27}(20, 5)$ (`(1,2,3,5,9) + (2,3,5,7,3) + (2,3,5,8,2) + (2,3,6,9,0) + (3,4,7,3,3) + (3,4,7,4,2) + (3,5,9,2,1) + (3,5,9,3,0)`) kills all 414 incoming columns and takes value $1$ on both $L_0 G$ and $RG$; pulling it back along $H_{14}$ to $C_{14}(33, 6)$ kills all 5,590 incoming columns and separates $p$ (value $1$) from $R^2 A$ (value $0$, as $H_{14}(R^2 A) = 0$).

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

### Regenerating witnesses deterministically on demand

Run either offline witness mode (without `-O` and without downloading charts):

```sh
python3 -m experiments.sphere_adams_comparison --print-witnesses
python3 -m experiments.sphere_adams_comparison --print-lifting-witnesses
```

`--print-witnesses` prints $Y$, $S_{16} Y$, the 69-term $W$, the 2-term $\xi$ detector `[(15, 11, 7), (15, 15, 3)]`, and support-size summaries for all 12 stem-33 bidegrees; `--print-lifting-witnesses` prints $T, Z$, the 8-term primitive for $Z' + Z$, $L$, the 59-term $V$, 62-term $W'$, 13-term $p$, 16-term $Q$, the 2-term and 8-term detectors, the 8-term pullback detector, and full verified functional supports for all requested bidegrees. To inspect all Batch 9 functional supports programmatically:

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
```

Do not pass `-O` to Python; assertions are required and `main()` exits nonzero without printing a success message when `__debug__` is false.

**Parsing integrity:** `read_chart` hashes the raw file bytes against the pinned Git blob SHA-1 before parsing those same bytes. Before filtering or inserting rows, it rejects duplicate `name` values across the entire file and verifies that the numeric `n`, `stem`, and `Adams filtration` columns agree with the first three components of `name`. Comparison functions cross-check retained source and target rows' numeric columns again and count `E2` multiplicities from numeric fields.

**Checks run on every page (`E2` through `E8`):**
- Low-filtration stem-34 maps: `14_34_4 -> 15_34_4 -> 16_34_4_0` (`E`), `14_34_4 -> 27_21_3` and `16_34_4_1 -> 31_19_3` (`H`), and blank `H` on `15_34_4` and `16_34_4_0`.
- Stem-33/18 doubling maps: `16_33_3` (`H -> 31_18_2`, `h0target -> 16_33_4_0;16_33_4_1`), `16_33_4_i -> 16_33_5_i` ($i=0,1$), `14_33_4 -> 15_33_4_0` (`E`), `15_33_4_1 -> 29_19_3` (`H`), `15_33_4_i -> 15_33_5_i` (`h0target`) and `16_33_4_(i+1)` (`E`), blank `h0target` on `15_33_5_1`, `31_18_2 -> 31_18_3`, `16_33_4_0 -> 31_18_3` (`H`), plus the changing-suffix entries below.
- $S^{15}$ lifting-obstruction and connecting-map entries: `27_20_4 -> 28_20_4 -> 29_20_4` (`E`), `27_20_4 -> 27_20_5` (`h0target`), `14_33_6_0 -> 27_20_5` (`H`), blank `h0target` on `29_19_3`, `14_33_4 -> 14_33_5_0 -> 14_33_6_1` (`h0target`), blank `h0target` on `14_33_5_1`, `14_33_5_0 -> 15_33_5_0` and `14_33_5_1 -> 15_33_5_1` (`E`), `29_20_4 -> 14_33_6_0` (`P`), blank `E` on `14_33_6_0`, and `14_33_6_1` (`E`) in the table below.

| Source and operation | Page 2 | Pages 3–8 |
| --- | --- | --- |
| `16_33_5_0` and `16_33_5_1`, `h0target` | `16_33_6_1` | `16_33_6` |
| `31_18_3` (`h0target`) and `16_33_5_0` (`H`) | `31_18_4_1` | `31_18_4` |
| `15_33_5_0` (`h0target`) and `14_33_6_1` (`E`) | `15_33_6_0` | `15_33_6` |
| `15_33_5_1` (`E`) and `16_33_4_2` (`h0target`) | `16_33_5_3` | `16_33_5_2` |

**Checks specific to $E_8$ and late differentials:** $E_8$ stem-34 minima $(6, 6, 4, 4)$ on $(S^{10}, S^{11}, S^{15}, S^{16})$, the $E_8$ $S^{29}$ stem-19 filtration list $(3, 9, 10, 11)$, high-filtration cutoffs on `E2`, and late-differential bounds. Because $d_r$ increases filtration by $r$, any $r \ge 9$ differential from stem $34$ ($f \ge 4$) lands in stem $33$ at $f + r \ge 13$, leaving only filtrations `16, 17` verified by suspension through $S^{36}$.

In the reference CSV exporter, see the [product](https://github.com/jfbaer/adams-ehp/blob/765bf2f13b8022a7e3c016ba419d778b9a8901df/python/ehp_adams.py#L1430-L1443), [map](https://github.com/jfbaer/adams-ehp/blob/765bf2f13b8022a7e3c016ba419d778b9a8901df/python/ehp_adams.py#L1480-L1506), and [uncertainty](https://github.com/jfbaer/adams-ehp/blob/765bf2f13b8022a7e3c016ba419d778b9a8901df/python/ehp_adams.py#L1541-L1549) fields. Because an exception during export can leave a field blank, a blank entry in a CSV does **not** by itself prove that a product or map vanishes; vanishing on $E_2$ is proved here by explicit primitives ($dT = Ru$, $dW = R^2 B$, $dV = RZ$, $Ep = d(S_{15} E^2 G)$). Multiple targets in `E` or `h0target` denote their mod-two sum, and `nulldif` can retain possible differentials from earlier pages whose page number equals the filtration difference.

## Scope and interpretation limits

Keep four layers distinct:

1. **Mod-two lambda $E_2$ calculation:** Proves exact $E_2$ dimensions, the power-of-two chain-section theorem for $H_n$, the $S^{15}$ cyclic lifting obstruction ($\partial_1([u]) \ne 0$ vs $\partial_2([u]) = 0$), the connecting-map and second-Hopf identities, explicit primitives ($Y, S_{16} Y, W, T, L, V, W', Q$), and dual linear functional witnesses offline.
2. **Maps in later finite tables ($E_2$–$E_8$):** Verifies the exported chart tables at the pinned revision, showing that the checked $E_2$ maps and filtration-six cancellation persist across pages 2 through 8.
3. **Survival to $E_\infty$:** Establishing that the relevant stem-33 classes survive all differentials uses known 32-stem and stable orders in [Five unstable sphere groups at the prime two](../research/unstable_sphere_groups_at_two.md). Let $x \in \pi_{49}(S^{16})_{(2)}$ be a topological lift of the surviving filtration-three class (`16_33_3`); once the graded cancellation in filtration six holds at $E_\infty$, it implies $8x \in F^7 \pi_{49}(S^{16})_{(2)}$ for the decreasing Adams filtration $F$.
4. **Topological extension argument:** Proving $8x = 0$ (and the five cyclic decompositions) uses further topology—desuspending $8x$ and evaluating $H_{15}$ via Mukai's theorem or the Moore-space argument in [Five unstable sphere groups at the prime two](../research/unstable_sphere_groups_at_two.md#splitting-the-extension-on-the-16-sphere). Do not identify a chain representative from a CSV label, or infer a homotopy order, a hidden extension, or priority from the lambda-algebra calculation alone.
