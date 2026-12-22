# Reproducing the unstable Adams comparisons

[Five unstable sphere groups at the prime two](../research/unstable_sphere_groups_at_two.md) gives the order and extension arguments. `experiments/sphere_adams_comparison.py` combines two finite checks using Python 3.10+ and the standard library only:

1. An **offline mod-two lambda-algebra $E_2$ computation** verifying low-filtration stem-34 dimensions and maps, the power-of-two chain-section criterion for the algebraic Hopf map, the stem-33 doubling cancellation on $S^{16}$, explicit boundary primitives, and dual linear functional witnesses independently of the CSV `label` column.
2. **Chart checks on Baer's pinned $E_2$–$E_8$ CSV tables** confirming blob hashes, $E_2$ multiplicities, page-by-page suspension, product, and Hopf entries, $E_8$ stem-34 minima, high-filtration cutoffs, and late-differential inputs.

## Independent mod-two lambda-algebra $E_2$ computation

In the full unstable mod-two lambda complex $C_n(s, f)$ for $S^n$ ([Bousfield–Curtis, §§2.3 and 7](https://math.mit.edu/~hrm/palestine/bousfield-curtis-spectral-sequence.pdf#page=3); [Baer, §2](https://arxiv.org/html/2609.23984v1#S2); [Baer's basis, algebraic EHP sequence, and composition conventions](https://github.com/jfbaer/adams-ehp/blob/765bf2f13b8022a7e3c016ba419d778b9a8901df/paper/lambda.tex#L238-L285); first-differential conventions in [baer_integral_lambda.md](baer_integral_lambda.md)), a basis word $(i_1, \ldots, i_f)$ has $f$ nonnegative indices summing to $s$, with $i_1 < n$ and $i_{k+1} \le 2i_k$. Zero and even endings are included; the empty word occurs only at $(s, f) = (0, 0)$, and negative stem or filtration gives zero. The differential $d$ has degree $(-1, 1)$ over $\mathbb F_2$, and $E_2^{s,f}(S^n)$ denotes its homology. The operator $R$ appends a zero on the right; it represents right composition with $h_0 = [\lambda_0]$ and commutes with $d$ because $d\lambda_0 = 0$. The script reuses `admissible`, `reduce_word`, and `d1` from `experiments/baer_integral_lambda.py` (not its odd-ending `ordinary_basis`):

$$
d\lambda_i = \sum_{j=1}^{\lfloor i/2\rfloor} \binom{i - j}{j} \lambda_{i-j}\lambda_{j-1},
\qquad
\lambda_a \lambda_{2a+1+e} = \sum_{0 \le 2k < e} \binom{e - k - 1}{k} \lambda_{a+e-k}\lambda_{2a+1+k} \quad (e \ge 0)
$$

with coefficients reduced modulo $2$ (empty sum $0$ at $e = 0$).

### When the algebraic EHP chain sequence splits

**Claim.** For $n \ge 2$ put $m = n - 1$. The short exact sequence

$$
0 \longrightarrow C_{n-1}(s, f) \xrightarrow{E} C_n(s, f)
 \xrightarrow{H_n} C_{2n-1}(s - m, f - 1) \longrightarrow 0
$$

admits a bigraded chain section of $H_n$ in all degrees, with the indicated shift, **if and only if** $n$ is a power of two.

*Proof.* Here $E$ includes admissible words by raising the first-index bound, and $H_n$ removes a leading $m$ and kills all words with $i_1 < m$. Prefixing $m$ defines a linear section $S$ because any admissible tail $w$ in $C_{2n-1}$ is either empty or begins with at most $2n - 2 = 2m$, so $(m)w$ is admissible in $C_n$. Partitioning the basis by $i_1 < m$ versus $i_1 = m$ gives exactness at every bidegree.

- **Chain-map property of $H_n$:** For any positive $N$, consider the inequalities $i_k \le N - 1 + \sum_{j < k}(i_j + 1)$. Every admissible word starting below $N$ satisfies them, and straightening preserves them: if an adjacent pair $(a, b)$ violates admissibility and $a \le L$, then $b \le L + a + 1$, so each replacement term $(c, 2a + 1 + k)$ with $c = b - a - 1 - k$ ($k \ge 0$) satisfies $c \le L$, its second index is at most $2c \le L + c + 1$, and later sums $\sum(i_j + 1)$ are unchanged. For any tail $w \in C_{2n-1}$, every summand of $(d\lambda_m)w$ starts with a pair $(m - j, j - 1)$ ($1 \le j \le m/2$) and satisfies these bounds with $N = m$, because the bound on the first index of $w$ is $m - 1 + (m - j + 1) + (j) = 2m$. Hence $(d\lambda_m)w$ straightens into $C_{n-1}$, and $d(Sw) = (d\lambda_m)w + S(dw)$ implies $H_n d = d H_n$.
- **Parity test over $\mathbb F_2$:** Write $a = \sum_r a_r 2^r$ in binary ($a_r \in \{0, 1\}$). Over $\mathbb F_2$ the Frobenius identity gives $(1 + T)^a = \prod_{a_r = 1} (1 + T^{2^r})$. Comparing the coefficient of $T^b$ shows that $\binom{a}{b}$ is odd if and only if every bit set in $b$ is also set in $a$.
- **Sufficiency ($n = 2^r$):** Then $m = 2^r - 1$ consists solely of ones in binary. For every $1 \le j \le m/2$, $m - j$ is the bitwise complement of $j$ within those $r$ bits, so $j$ and $m - j$ share no set bit. Hence $\binom{m-j}{j}$ is even for all $1 \le j \le m/2$, giving $d\lambda_m = 0$. Therefore $d(Sw) = S(dw)$ and $RS = SR$, so $S$ is a bigraded chain section and the direct-sum decomposition passes to homology while respecting $R$.
- **Necessity ($n$ not a power of two):** Put $j = 2^{v_2(n)}$, the largest power of two dividing $n$. Since $n/j \ge 3$ is odd, $j \le m/2$ and $m = (n/j)j - 1 \equiv j - 1 \pmod{2j}$, so $m - j \equiv -1 \pmod{2j}$ has the bit of value $j$ set. Thus $\binom{m-j}{j}$ is odd. The pairs $(m - k, k - 1)$ for $1 \le k \le m/2$ are distinct and admissible, so $d\lambda_m \ne 0$. In $C_n(m, 1)$ the single word $(m)$ is the unique lift of the empty word $() \in C_{2n-1}(0, 0)$, and it is not a cycle; since $C_n(m + 1, 0) = 0$, the empty class has no incoming boundary, so $H_n$ fails even surjectivity on $E_2$. $\square$

This theorem concerns the algebraic complexes $C_n$ and their homology $E_2(S^n)$. It supplies no topological section.

### Low-filtration stem-34 ranks, representatives, and Hopf kernel

For each bidegree $(n, s, f)$, the script constructs $C_n(s+1, f-1) \xrightarrow{D_-} C_n(s, f) \xrightarrow{D_+} C_n(s-1, f+1)$, verifies basis membership and $D_+ D_- = 0$ on every incoming basis word, combines equal terms by XOR before bitset encoding, and computes exact $\mathbb F_2$ ranks by Gaussian elimination:

| $n$ | $s$ | $f$ | Source | Middle | Target | $\operatorname{rank} D_-$ | $\operatorname{rank} D_+$ | $\dim E_2$ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 29, 30, 31 each | 19 | 3 | 14 | 80 | 272 | 13 | 66 | 1 |
| 27 | 21 | 3 | 15 | 97 | 362 | 14 | 82 | 1 |
| 10 | 34 | 4 | 27 | 470 | 3367 | 27 | 443 | 0 |
| 11 | 34 | 4 | 39 | 587 | 3894 | 39 | 548 | 0 |
| 14 | 34 | 4 | 85 | 902 | 5138 | 83 | 818 | 1 |
| 15 | 34 | 4 | 100 | 990 | 5451 | 97 | 892 | 1 |
| 16 | 34 | 4 | 114 | 1070 | 5723 | 110 | 958 | 2 |

In addition, stem $34$ has $\dim E_2(S^n, 34, f) = 0$ for all $f \in \{1, 2, 3\}$ and $n \in \{10, 11, 14, 15, 16\}$.

Put $u = (5, 7, 7)$, $v = (7, 7, 7)$, $a = (13, 7, 7, 7)$, $b = (7, 9, 11, 7)$, $z = a + b$, and $t = (15, 5, 7, 7)$. Direct evaluation gives $du = dv = dt = 0$ and $da = db = (7, 5, 7, 7, 7) \ne 0$, hence $dz = 0$ while the single word $a$ is **not** a cycle (showing that a chart `label` such as `13 7 7 7` can omit completing terms). Modulo incoming boundaries, $u$ generates on $S^{29}, S^{30}, S^{31}$, $v$ generates on $S^{27}$, $z$ generates on $S^{14}, S^{15}$, and $(z, t)$ form a basis on $S^{16}$. Checking $H_n d = d H_n$ on all source and middle basis words gives

$$
H_{14}(z) = v, \qquad H_{15}(Ez) = 0, \qquad H_{16}(E^2 z) = 0, \qquad H_{16}(t) = H_{16}(t + E^2 z) = u.
$$

Thus $\operatorname{im}(E) = \langle [E^2 z] \rangle = \ker(H_{16})$ is one-dimensional at $S^{16}(34, 4)$, and $H_{16}$ determines only the nonzero coset $[t] + \langle [E^2 z] \rangle$ modulo the suspended line.

### Stem-33 doubling cancellation and checkable witnesses

Because $16 = 2^4$, the chain section $S$ on $S^{16}$ splits $C_{16} = E C_{15} \oplus S C_{31}$ as chain complexes respecting $R$. Computing the ten full bidegrees in stem $18$ ($S^{31}$) and stem $33$ ($S^{14}, S^{15}, S^{16}$) gives:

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

In filtration six only the incoming differentials $D_-$ and the cycles $A, B$ below are constructed (no large outgoing matrix is formed):

| $(n, s, f)$ | Source | Middle | $\operatorname{rank} D_-$ | With $R^2 A$ | With $R^2 A, R^2 B$ |
| --- | ---: | ---: | ---: | ---: | ---: |
| $(15, 33, 6)$ | 5952 | 23315 | 5007 | 5008 | 5008 |
| $(16, 33, 6)$ | 6265 | 24091 | 5246 | 5247 | 5247 |

Set $\eta = (11, 7)$ on $S^{31}$, $\xi = S\eta = (15, 11, 7)$ on $S^{16}$, $X = R\xi = (15, 11, 7, 0)$, and

$$
A = (12, 7, 7, 7) + (8, 7, 11, 7) \in C_{14}(33, 4), \qquad
B = (6, 9, 11, 7) + (10, 9, 7, 7) + (14, 5, 7, 7) \in C_{15}(33, 4),
$$

suppressing inclusions into higher spheres.

1. **Four-term boundary on $S^{31}$ and its section to $S^{16}$:** Direct checks verify $d\eta = d\xi = dA = dB = 0$, $H_{16}\xi = \eta$, $H_{15}A = 0$, and $H_{15}B = u = (5, 7, 7)$ with $[u] \ne 0$. Dual functional witnesses certify that $\eta, R\eta, R^2\eta$ (and their images $\xi, R\xi, R^2\xi$ under $S$) are nonzero modulo incoming boundaries. In filtration five on $S^{31}$, the four-term chain
   $$
   Y = (15, 1, 1, 2) + (15, 2, 2, 0) + (15, 4, 0, 0) + (19, 0, 0, 0) \in C_{31}(19, 4)
   $$
   satisfies $dY = R^3\eta$ term by term; applying the chain section $S$ gives $d(SY) = R^3\xi = R^2 X$ in $C_{16}(33, 6)$. (The nonzero group $\dim E_2^{18, 5}(S^{31}) = 1$ does not make $[R^3\eta]$ nonzero.)
2. **Identifying the suspended summand on $S^{15}$ and why $dW$ matters:** $[A]$ generates $E_2^{33,4}(S^{14})$, $[A], [B]$ form a basis of $E_2^{33,4}(S^{15})$, and $[RA], [RB]$ form a basis of $E_2^{33,5}(S^{15})$. In $C_{15}(34, 5)$ tracked elimination yields an explicit 69-term admissible chain $W$ with $dW = R^2 B$, while a verified functional $\ell$ on $C_{15}(33, 6)$ satisfies $\ell D_- = 0$ and $\ell(R^2 A) = 1$. Thus $[B]$ is the **unique** class over $[u]$ killed by $R^2$ (matching the empty `h0target` on `15_33_5_1`), whereas the other class over $[u]$ is $[B + A]$, whose second $R$-product is $[R^2 A] \ne 0$.
3. **Cancellation in filtration six on $S^{16}$:** Taking the ordered basis $[X + A], [A], [B]$ of $E_2^{33,4}(S^{16})$ (raising incoming rank $109 \to 112$), their first products $[R(X+A)], [RA], [RB]$ raise incoming rank $958 \to 961$ (three of the four dimensions in $E_2^{33,5}(S^{16})$). In filtration six,
   $$
   X = (X + A) + A, \qquad [R^2(X + A)] = [R^2 A] \ne 0, \qquad [R^2 X] = [d(SY)] = 0.
   $$
   Hence the two nonzero contributions $[R^2(X + A)]$ and $[R^2 A]$ are equal over $\mathbb F_2$ and cancel in $[R^3 \xi] = [R^2 X] = 0$. This is one basis compatible with the graded maps; a chart label does not specify a chain representative.

**Regenerating witnesses deterministically on demand:** Run the offline witness mode (without `-O` and without downloading charts) to recompute and verify $Y$, $SY$, the complete 69-term $W$, and all dual linear functionals (each verified independently against every original incoming column of $D_-$):

```sh
python3 -m experiments.sphere_adams_comparison --print-witnesses
```

For a small functional witness example, on $C_{16}(33, 3)$ the linear functional $\ell$ summing the coordinates at $(15, 11, 7)$ and $(15, 15, 3)$ vanishes on all four incoming columns $d(w)$ for $w \in C_{16}(34, 2)$ (including $d(15, 19) = (15, 15, 3) + (15, 11, 7)$) and satisfies $\ell(\xi) = 1$, certifying $[\xi] \ne 0$.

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

The program verifies each file's full Git blob SHA-1 hash before reading rows (including stem `21` for $S^{27}$), compares all computed $E_2$ dimensions with `E2_76.csv` multiplicities, and checks the following maps on **every** page `E2` through `E8` (including the presence and exact bidegree of each named target):

- Stem-34 low-filtration maps: `14_34_4 -> 15_34_4 -> 16_34_4_0` under `E`, Hopf targets `27_21_3` (from `14_34_4`) and `31_19_3` (from `16_34_4_1`), and empty `H` on `15_34_4` and `16_34_4_0`.
- Stem-33 and stem-18 doubling maps: `16_33_3` has `H` target `31_18_2` and `h0target` mod-two sum `16_33_4_0;16_33_4_1`; `16_33_4_i -> 16_33_5_i` for $i = 0, 1$ with both next products landing in `16_33_6_1` (page 2) / `16_33_6` (pages 3–8); `14_33_4` suspends to `15_33_4_0`; `15_33_4_1` has `H` target `29_19_3`; `15_33_4_i` has product `15_33_5_i` and suspends to `16_33_4_(i+1)`; `15_33_5_0` has product `15_33_6_0` (page 2) / `15_33_6` (pages 3–8); `15_33_5_1` has empty `h0target` and suspends to `16_33_5_3` (page 2) / `16_33_5_2` (pages 3–8), which is also the product of `16_33_4_2`; `31_18_2 -> 31_18_3 -> 31_18_4_1` (page 2) / `31_18_4` (pages 3–8), which is also the `H` target of `16_33_5_0`; and `16_33_4_0` has `H` target `31_18_3`.
- High-filtration and late-differential inputs: $E_8$ stem-34 minima $(6, 6, 4, 4)$ on $(S^{10}, S^{11}, S^{15}, S^{16})$, the $S^{29}$ stem-19 filtration list $(3, 9, 10, 11)$, high-filtration cutoffs, and late-differential bounds. Because a page-$r$ Adams differential $d_r$ increases filtration by $r$, any later differential ($r \ge 9$) out of a stem-34 class of filtration $f \ge 4$ lands in stem $33$ at filtration $f + r \ge 13$, leaving only filtrations `16, 17` checked by suspension through $S^{36}$.

In the reference CSV exporter, see the [product](https://github.com/jfbaer/adams-ehp/blob/765bf2f13b8022a7e3c016ba419d778b9a8901df/python/ehp_adams.py#L1430-L1443), [map](https://github.com/jfbaer/adams-ehp/blob/765bf2f13b8022a7e3c016ba419d778b9a8901df/python/ehp_adams.py#L1480-L1506), and [uncertainty](https://github.com/jfbaer/adams-ehp/blob/765bf2f13b8022a7e3c016ba419d778b9a8901df/python/ehp_adams.py#L1541-L1549) fields; an exception during export can leave a field blank, multiple targets in `E` or `h0target` denote their mod-two sum, and `nulldif` can retain possible differentials from earlier pages whose page number equals the filtration difference.

## Scope and interpretation limits

Keep four layers distinct:

1. **Mod-two lambda $E_2$ calculation:** Proves exact $E_2$ dimensions, the power-of-two chain-section theorem for $H_n$, cycle identities, explicit boundary primitives ($Y$, $SY$, $W$), and dual linear functional witnesses offline.
2. **Maps in later finite tables ($E_2$–$E_8$):** Verifies the exported chart tables at the pinned revision, showing that the $E_2$ maps and filtration-six cancellation persist across pages 2 through 8.
3. **Survival to $E_\infty$:** Establishing that the relevant stem-33 classes survive all differentials uses known 32-stem and stable orders in [Five unstable sphere groups at the prime two](../research/unstable_sphere_groups_at_two.md). Let $x \in \pi_{49}(S^{16})_{(2)}$ be a topological lift of the surviving filtration-three class (`16_33_3`); once the graded cancellation in filtration six holds at $E_\infty$, it implies $8x \in F^7 \pi_{49}(S^{16})_{(2)}$ for the decreasing Adams filtration $F$.
4. **Topological extension argument:** Proving $8x = 0$ (and the five cyclic decompositions) uses further topology — desuspending $8x$ and evaluating $H_{15}$ via Mukai's theorem or the Moore-space argument in [Five unstable sphere groups at the prime two](../research/unstable_sphere_groups_at_two.md#splitting-the-extension-on-the-16-sphere). Do not infer a homotopy order, a hidden extension, an exporter's chosen chain representative, or priority from the lambda-algebra word calculation alone.
