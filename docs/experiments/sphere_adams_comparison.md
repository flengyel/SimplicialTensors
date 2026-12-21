# Reproducing the unstable Adams comparisons

[Five unstable sphere groups at the prime two](../research/unstable_sphere_groups_at_two.md) gives the order and extension arguments. `experiments/sphere_adams_comparison.py` combines two finite checks using Python 3.10+ and the standard library only:

1. An **offline mod-two lambda-algebra $E_2$ computation** verifying low-filtration dimensions, explicit cycle representatives, suspension inclusions, and algebraic Hopf maps independently of the CSV `label` column.
2. **Chart checks on Baer's pinned $E_2$–$E_8$ CSV tables** confirming blob hashes, $E_2$ multiplicities, page-by-page suspension and Hopf entries, $E_8$ stem-34 minima, high-filtration cutoffs, and late-differential inputs.

## Independent mod-two lambda-algebra $E_2$ computation

In the full unstable mod-two lambda complex $C_n(s, f)$ for $S^n$ ([Bousfield–Curtis, §§2.3 and 7](https://math.mit.edu/~hrm/palestine/bousfield-curtis-spectral-sequence.pdf#page=3); [Baer, §2](https://arxiv.org/html/2609.23984v1#S2); first-differential conventions in [baer_integral_lambda.md](baer_integral_lambda.md)), basis elements are admissible words $(i_1, \ldots, i_f)$ of nonnegative integers with $\sum_j i_j = s$, $i_1 \le n - 1$, and $i_{j+1} \le 2i_j$. Even and zero endings are included; the empty word occurs only at $(s, f) = (0, 0)$. The computation reuses `admissible`, `reduce_word`, and `d1` from `experiments/baer_integral_lambda.py` (not its odd-ending `ordinary_basis`):

$$
d\lambda_i = \sum_{j=1}^{\lfloor i/2\rfloor} \binom{i - j}{j} \lambda_{i-j}\lambda_{j-1},
\qquad
\lambda_a \lambda_{2a+1+e} = \sum_{0 \le 2k < e} \binom{e - k - 1}{k} \lambda_{a+e-k}\lambda_{2a+1+k} \quad (e \ge 0)
$$

with coefficients reduced modulo $2$ (empty sum $0$ at $e = 0$). For each bidegree $(n, s, f)$, the script constructs $C_n(s+1, f-1) \xrightarrow{D_-} C_n(s, f) \xrightarrow{D_+} C_n(s-1, f+1)$, verifies basis membership and $D_+ D_- = 0$ on every incoming basis word, combines equal terms by XOR before bitset encoding, and computes exact $\mathbb F_2$ ranks by Gaussian elimination:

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

### Explicit cycle representatives, suspension, and algebraic Hopf maps

Put $u = (5, 7, 7)$, $v = (7, 7, 7)$, $a = (13, 7, 7, 7)$, $b = (7, 9, 11, 7)$, $z = a + b$, and $t = (15, 5, 7, 7)$.

- **Cycles and omitted label terms:** Direct evaluation gives $du = dv = dt = 0$ and $da = db = (7, 5, 7, 7, 7) \ne 0$, hence $dz = da + db = 0$. The single word $a = (13, 7, 7, 7)$ is **not** a cycle; a chart `label` string such as `13 7 7 7` can omit completing terms of a cycle.
- **Generation modulo boundaries:** Adjoining $u$ raises $\operatorname{rank} D_-$ from $13$ to $14$ on $S^{29}, S^{30}, S^{31}$; $v$ raises $14$ to $15$ on $S^{27}$; $z$ raises $83$ to $84$ on $S^{14}$ and $97$ to $98$ on $S^{15}$; and $(z, t)$ together raise $\operatorname{rank} D_-$ from $110$ to $112$ on $S^{16}$.
- **Suspension $E$ and algebraic Hopf map $H_n$:** Suspension includes admissible words by raising the first-index bound $n - 1$. The algebraic Hopf map $H_n : C_n(s, f) \to C_{2n-1}(s - (n - 1), f - 1)$ drops a leading $n - 1$ and annihilates all other admissible words. The script checks $H_n d = d H_n$ on every source and middle basis word for $n \in \{14, 15, 16\}$ at $(s, f) = (34, 4)$, and verifies modulo incoming boundaries:
  $$
  H_{14}(z) = v, \qquad H_{15}(Ez) = 0, \qquad H_{16}(E^2 z) = 0, \qquad H_{16}(t) = u.
  $$
  Because $E_2(S^{16}, 34, 4)$ is two-dimensional with basis $([E^2 z], [t])$ and $H_{16}([E^2 z]) = 0$ while $H_{16}([t]) = [u] \ne 0$, the image of suspension $\operatorname{im}(E) = \langle [E^2 z] \rangle$ equals the one-dimensional kernel $\ker(H_{16})$. Moreover, $H_{16}(t + E^2 z) = u$ as well: $H_{16}$ determines only the nonzero coset $[t] + \langle [E^2 z] \rangle$ modulo the suspended line, so one should not attribute a single chain representative to the chart exporter from the Hopf image alone.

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

The program verifies each file's full Git blob SHA-1 hash before reading rows (including stem `21` for $S^{27}$), compares computed $E_2$ dimensions with `E2_76.csv` multiplicities, checks `14_34_4 -> 15_34_4 -> 16_34_4_0` under `E` and the Hopf targets `27_21_3` (from `14_34_4`), `31_19_3` (from `16_34_4_1`), and empty `H` on `15_34_4` and `16_34_4_0` across pages `E2` through `E8`, checks $E_8$ stem-34 minima $(6, 6, 4, 4)$ on $(S^{10}, S^{11}, S^{15}, S^{16})$, checks the $S^{29}$ stem-19 filtration list $(3, 9, 10, 11)$, and runs the high-filtration cutoff, doubling, suspension, and late-differential checks. Because a page-$r$ Adams differential $d_r$ increases filtration by $r$, any later differential ($r \ge 9$) out of a stem-34 class of filtration $f \ge 4$ must land in stem $33$ at filtration $f + r \ge 13$; the remaining target possibilities therefore reduce to the stem-33 table and suspension comparisons (`16, 17` through $S^{36}$). In the reference data an `E` entry with multiple target names denotes their mod-two sum, and `nulldif` can retain possible differentials from earlier pages whose page numbers equal the filtration difference ([CSV format in the chart exporter](https://github.com/jfbaer/adams-ehp/blob/765bf2f13b8022a7e3c016ba419d778b9a8901df/python/ehp_adams.py#L1363-L1374)).

## Scope and interpretation limits

Keep three layers distinct:

1. **Mod-two lambda $E_2$ calculation:** Proves exact $E_2$ dimensions, cycle identities, and algebraic $E$/$H_n$ maps in the stated bidegrees offline, with no claim of survival to $E_\infty$, homotopy order, or a new sphere-group theorem from word calculations alone.
2. **Later chart data ($E_2$–$E_8$):** Verifies the finite graded chart tables exported at the pinned revision, including the cancellation in filtration six on $S^{16}$ that places $8x$ in filtration at least seven.
3. **Topological extension proof:** The five cyclic decompositions and the vanishing of $8x$ on $S^{16}$ use the separate EHP and desuspension proof in [Five unstable sphere groups at the prime two](../research/unstable_sphere_groups_at_two.md#splitting-the-extension-on-the-16-sphere) together with published homotopy-group inputs.
