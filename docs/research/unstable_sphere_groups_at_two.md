# Five unstable sphere groups at the prime two

Write $G_{n,s}$ for the 2-primary part of $\pi_{n+s}(S^n)$ and $C_j$ for the cyclic group of order $j$. Comparison of Jake Francis Baer's unstable Adams charts with known adjacent and stable groups gives the following values.

| Group | Order | Cyclic decomposition |
| --- | ---: | --- |
| $G_{10,33}$ | $2^5$ | $C_4\oplus C_2^3$ |
| $G_{10,34}$ | $2^6$ | $C_8\oplus C_2^3$ |
| $G_{11,33}$ | $2^7$ | $C_8\oplus C_2^4$ |
| $G_{15,33}$ | $2^9$ | $C_8\oplus C_4\oplus C_2^4$ |
| $G_{16,33}$ | $2^{13}$ | $C_8^2\oplus C_4\oplus C_2^5$ |

For $G_{16,33}$ the chart comparison gives the order. The [extension argument](#splitting-the-extension-on-the-16-sphere) determines the cyclic factors by evaluating a James–Hopf invariant one sphere lower.

The charts and their accompanying article supply the differential and composition data. The comparison uses the 32-stem calculations of Miyauchi and Mukai and the stable calculations of Isaksen, Wang and Xu. The [reproduction instructions](../experiments/sphere_adams_comparison.md) identify the chart revision and the rows used below. [Baer, §§2 and 4](https://arxiv.org/html/2609.23984v1) · [Miyauchi and Mukai](https://doi.org/10.1007/s40590-016-0154-2) · [32-stem list with generators, Appendix B](https://arxiv.org/html/2610.28447v3) · [Isaksen, Wang and Xu, Table 1.1](https://arxiv.org/html/2001.04511)

## Filtration and comparison maps

Use stem $s$ and Adams filtration $f$ to index $E_r^{s,f}(S^n)$. The differential has target $E_r^{s-1,f+r}(S^n)$. Write $F^fG_{n,s}$ for the decreasing filtration on the abutment. The chart's $h_0$ product is right composition with $[\lambda_0]$. This class detects the degree-two map on the domain sphere, as follows by stabilization in stem zero. Hence the $h_0$ product on $E_\infty$ is induced by doubling on $G_{n,s}$. A nonzero product specifies the filtration of the double. When the product vanishes the double lies at least one step deeper than the product's target filtration. [Baer, Propositions 2.1–2.2 and §4.4](https://arxiv.org/html/2609.23984v1) · [Isaksen on the degree-two map](https://euromathsoc.org/magazine/articles/142)

Suspension preserves stem and filtration. The James–Hopf map $H:\pi_d(S^n)\to\pi_d(S^{2n-1})$ for $n\ge 3$ lowers Adams filtration by one. In the 2-local EHP sequence its composite with $P:\pi_d(S^{2n-1})\to\pi_{d-2}(S^{n-1})$ is zero. The map $P$ raises Adams filtration by two, measured from the filtration on $S^{2n-1}$. The chart columns `E`, `H` and `P` give the respective maps on the displayed pages. [Baer, Proposition 2.1](https://arxiv.org/html/2609.23984v1#S2) · [Ravenel, Theorem 3.3.5 and equation (3.3.6)](https://www.sas.rochester.edu/mth/sites/doug-ravenel/mybooks/ravenel3rd.pdf#page=100) · [Pavutnitskiy and Wu, Definition 3.2 and Corollary 3.9](https://msp.org/agt/2019/19-1/agt-v19-n1-p03-s.pdf#page=21)

The chart cutoff suffices in the stems used here. An admissible lambda word of stem $s$ contains at most $s$ positive indices, followed by zero indices. Right multiplication by $\lambda_0$ commutes with the differential and gives a bijection from words of length $f$ to words of length $f+1$ when $f\ge s$. Comparison of the three chain groups in bidegrees $(s+1,f-1)$, $(s,f)$ and $(s-1,f+1)$ shows that the same multiplication induces an isomorphism on homology for $f\ge s+2$. The $E_2$ chart has zero in filtration $s+2$ for the spheres and stems whose support is used below. This establishes vanishing above the listed support. [Baer, equation (2.1)](https://arxiv.org/html/2609.23984v1)

## Survival in stem 33

The following table lists the filtrations in the provisional $E_8$ chart, with multiplicity. The orders of the stem-32 groups are known independently.

| $n$ | $\log_2|G_{n,32}|$ | Stem-32 $E_8$ dimension | Stem-33 filtrations | Minimum stem-34 filtration |
| ---: | ---: | ---: | --- | ---: |
| 10 | 10 | 10 | $6,7,7,16,17$ | 6 |
| 11 | 4 | 4 | $5,6,7,7,9,16,17$ | 6 |
| 15 | 8 | 8 | $4,4,5,5,6,7,12,16,17$ | 4 |
| 16 | 12 | 12 | $3,4,4,4,5,5,5,6,7,11,12,16,17$ | 4 |

For $n=10$, the only provisional arrow through $d_8$ incident on stems 32 and 33 is $d_8$ from stem 33 and filtration 6 to stem 32 and filtration 14. If it were nonzero, the ten stem-32 classes on $E_8$ could yield at most nine classes on $E_\infty$, contrary to the known order $2^{10}$. For $n=11$, the charts already determine all differentials through $d_8$ incident on those two stems.

For $n=15$ and $16$, the first provisional arrow in those stems is $d_3$ from stem 33 and filtration 4 to stem 32 and filtration 7. The stem-32 dimensions on $E_3$ are 9 and 13, respectively. In both spheres a known nonzero $d_4$ goes from filtration 9 in stem 32 to filtration 13 in stem 31, in bidegrees unaffected by the provisional $d_3$. A nonzero $d_3$ would therefore bound the stem-32 dimensions on $E_\infty$ by 7 and 11, contrary to the known dimensions 8 and 12. For $n=16$ the additional provisional $d_7$ from stem 33 and filtration 3 to stem 32 and filtration 10 vanishes because stem 32 has dimension 12 on $E_7$. There are no further provisional arrows through $d_8$ incident on stems 32 and 33 in these two spheres. [Pinned $E_3$, $E_4$, $E_7$ and $E_8$ charts](https://github.com/jfbaer/adams-ehp/tree/765bf2f13b8022a7e3c016ba419d778b9a8901df/charts/data)

The actual $E_8$ dimensions in stem 32 now equal the known $E_\infty$ dimensions. Thus every later differential out of stem 33 vanishes. By the filtrations in the table, a later differential into stem 33 can land only in filtration 16 or 17. Both classes have nonzero images under iterated suspension to $S^{36}$. In that stable range the five stem-33 classes on $E_8$ exhaust the known order $2^5$. A first differential hitting either of the two classes would suspend to one hitting its nonzero permanent image. This is impossible by naturality. Hence all the stem-33 classes in the table survive and give the asserted orders. [Stable stem 33, Table 1.1](https://arxiv.org/html/2001.04511) · [Pinned suspension data](https://github.com/jfbaer/adams-ehp/blob/765bf2f13b8022a7e3c016ba419d778b9a8901df/charts/data/E8_76.csv)

## Doubling in the 33-stem of the 10- and 11-spheres

The stable 33-stem has exponent two. Stabilization is injective on $F^8G_{10,33}$ because its filtration-16 and filtration-17 classes have nonzero stable images. Doubling any element of $F^7G_{10,33}$ gives an element in $F^8$ which stabilizes to zero. It follows that $F^7G_{10,33}$ has exponent two. It has index two in $G_{10,33}$. The nonzero $h_0$ product from filtration 6 to filtration 7 implies that $2G_{10,33}$ has order two, giving $G_{10,33}\cong C_4\oplus C_2^3$. [Product and suspension rows](https://github.com/jfbaer/adams-ehp/blob/765bf2f13b8022a7e3c016ba419d778b9a8901df/charts/data/E8_76.csv#L16602)

For $G_{11,33}$, the subgroup $F^{10}=F^{16}$ likewise injects into the stable group. Thus $2F^9=0$. The two filtration-7 classes are the suspensions of the two filtration-7 classes on $S^{10}$. They therefore have lifts of order two, and $F^7G_{11,33}$ has exponent two. Choose a lift $y$ of the filtration-5 class. The chart gives nonzero $h_0$ products from filtration 5 to 6 and from 6 to 7. Hence $4y\ne0$ and $8y=0$. The classes of $y$ and $2y$ generate the order-four quotient by $F^7$. Therefore $2G_{11,33}=\langle 2y\rangle$ has order four. The group of order $2^7$ is $C_8\oplus C_2^4$. [Suspension of the filtration-7 pair](https://github.com/jfbaer/adams-ehp/blob/765bf2f13b8022a7e3c016ba419d778b9a8901df/charts/data/E8_76.csv#L16737-L16747) · [Product from filtration 5](https://github.com/jfbaer/adams-ehp/blob/765bf2f13b8022a7e3c016ba419d778b9a8901df/charts/data/E8_76.csv#L16047)

## The James–Hopf map in the 34-stem of the 10-sphere

The six $E_8$ classes in filtrations $6,8,13,14,15,18$ of $G_{10,34}$ survive by Baer's order $2^6$. The classes in filtrations 6, 8 and 18 map nontrivially to the corresponding stable classes. The stable group is $C_4\oplus C_2^3$ with five filtration classes at $3,4,6,8,18$. Its $h_0$ product from filtration 3 to 4 puts its sole nonzero double in filtration 4. Thus its subgroup $F^6$ has order eight and exponent two. The stabilization map from $G_{10,34}$ has image $F^6$ by surjectivity on its three filtration quotients. Its kernel $K$ has order eight. [Baer, Table 2](https://arxiv.org/html/2609.23984v1#S4) · [Stable stem 34, Table 1.1](https://arxiv.org/html/2001.04511)

A lift of the filtration-13 class can be adjusted by a filtration-18 element to lie in $K$. The products from filtrations 13 to 14 and from 14 to 15 make the adjusted lift a generator of the cyclic group $K$. The James–Hopf map has target $G_{19,25}$ and sends $G_{10,34}$ into $F^5G_{19,25}=F^{12}G_{19,25}$. The filtration-12 and filtration-13 classes there survive and inject under stabilization into the stable 25-stem, which has exponent two. Indeed Baer's order $2^3$ exhausts the three classes in stem 25 of $S^{19}$, and the two high classes suspend to the two classes of the stable 25-stem. The James–Hopf image of the adjusted generator of $K$ is detected in filtration 12. The adjustment has James–Hopf image in filtration 17, which is zero. It follows that $K\cap\ker H=2K$. Every double in $G_{10,34}$ lies in this intersection, and $2K$ consists of doubles. Thus $2G_{10,34}=2K\cong C_4$ and $G_{10,34}\cong C_8\oplus C_2^3$. [James–Hopf and product row in filtration 13](https://github.com/jfbaer/adams-ehp/blob/765bf2f13b8022a7e3c016ba419d778b9a8901df/charts/data/E8_76.csv#L21869) · [Baer, Tables 2–3](https://arxiv.org/html/2609.23984v1#S4) · [Stable stem 25, Table 1.1](https://arxiv.org/html/2001.04511)

## EHP and the two low towers of the 15-sphere

In $G_{15,33}$ the subgroup $F^{13}=F^{16}$ injects into the stable group. Consequently $F^{12}$ has exponent two. The filtration-7 class is the iterated suspension of the second filtration-7 class from $S^{10}$, so it has a lift of order two. Therefore $F^7G_{15,33}\cong C_2^4$. The pair consisting of stabilization and the James–Hopf map is injective on $F^7$. Stabilization is nonzero on its filtration-7 class and on both high classes. The James–Hopf map sends its filtration-12 class to the filtration-11 class in $G_{29,19}$, which is in the stable range. This exhausts the four filtration quotients and proves injectivity by considering the first nonzero filtration quotient of an element in the kernel. [Filtration-12 Hopf row](https://github.com/jfbaer/adams-ehp/blob/765bf2f13b8022a7e3c016ba419d778b9a8901df/charts/data/E8_76.csv#L20713)

The two filtration-4 classes are indexed by `15_33_4_0` and `15_33_4_1`. Choose a lift $x$ of the first as a suspension from $S^{14}$, so $H(x)=0$. Its two successive nonzero $h_0$ products detect $4x$ in filtration 6. Then $8x\in F^7$, and both comparison maps kill $8x$. Thus $x$ has order eight. The source of the suspension survives since Baer's order for $G_{14,33}$ equals the order of its $E_8$ page. [Suspension and multiplication rows](https://github.com/jfbaer/adams-ehp/blob/765bf2f13b8022a7e3c016ba419d778b9a8901df/charts/data/E8_76.csv#L15517-L15523) · [Baer, Table 2](https://arxiv.org/html/2609.23984v1#S4)

Choose a lift $y$ of the second filtration-4 class. Its nonzero double is detected in filtration 5, and $4y$ lies in $F^7$ because the next $h_0$ product vanishes. Write $G_{29,19}=\langle a\rangle\oplus\langle b\rangle\cong C_2\oplus C_8$ with $a$ detected in filtration 3 and $b$ in filtration 9. Such generators exist because the filtration-9 class supports the two $h_0$ products in the stable order-eight tower. The James–Hopf image of $y$ has the form $a+kb$. Exactness forces $P(a+kb)=0$ in $G_{14,32}$. The four $E_8$ classes for $G_{29,19}$ and the eight for $G_{14,32}$ exhaust the respective known orders. Thus the nonzero $P$ on $E_8$ from filtration 10 of $G_{29,19}$ to filtration 12 of $G_{14,32}$ implies $2P(b)\ne0$. In particular $P(b)$ has order at least four. Since $P(a)$ has order at most two, $k$ is even. Thus $H(4y)=0$, and stabilization also kills $4y$. Injectivity on $F^7$ gives $4y=0$. The classes of $x,y,2x,2y,4x$ form bases of the successive quotients of $G_{15,33}$ of the quotient by $F^7$, with filtrations $4,4,5,5,6$. Therefore $\langle x\rangle\oplus\langle y\rangle\oplus F^7=G_{15,33}$. [Nonzero $P$ on the double of the stable generator](https://github.com/jfbaer/adams-ehp/blob/765bf2f13b8022a7e3c016ba419d778b9a8901df/charts/data/E8_76.csv#L12067) · [Stable stem 19, Table 1.1](https://arxiv.org/html/2001.04511)

## Splitting the extension on the 16-sphere

The 2-primary part of $\pi_{49}(S^{16})$ is $C_8^2\oplus C_4\oplus C_2^5$. The issue is whether a lift of a generator of order eight can have order sixteen. The first two graded doublings are nonzero. The third vanishes. To determine the actual eightfold multiple, desuspend it once and compute its James–Hopf invariant on the 15-sphere.

Write $\mathrm{st}$ for stabilization and $H_n$ for the James–Hopf map out of $S^n$. Put

$$
A=G_{15,33},\qquad B=G_{16,33},\qquad C=G_{31,18}=(\pi_{18}^{\mathrm s})_{(2)}\cong C_8\oplus C_2.
$$

### The short exact sequence

On the surviving classes of $A$, suspension has the following values in $B$. Subscripts distinguish the basis elements at a repeated filtration in [Baer's chart](https://github.com/jfbaer/adams-ehp/blob/765bf2f13b8022a7e3c016ba419d778b9a8901df/charts/data/E8_76.csv#L15522-L15528).

$$
\begin{array}{c|ccccccccc}
 A&4_0&4_1&5_0&5_1&6&7&12&16&17\\
 E&4_1&4_2&5_1&5_2&6&7&12&16&17
\end{array}
$$

Every nonzero element keeps its exact filtration. In particular $E$ is injective and $EA\cap F^fB=E(F^fA)$.

Take lifts $x,y\in B$ of the classes in filtrations $3,11$. The [Hopf image of $x$](https://github.com/jfbaer/adams-ehp/blob/765bf2f13b8022a7e3c016ba419d778b9a8901df/charts/data/E8_76.csv#L14874) is detected in filtration 2 and the [image of $y$](https://github.com/jfbaer/adams-ehp/blob/765bf2f13b8022a7e3c016ba419d778b9a8901df/charts/data/E8_76.csv#L19731) in filtration 10. The four classes of $C$ in filtrations $2,3,4,10$ exhaust its known order. The two successive $h_0$ products from filtration 2 show that $\alpha=H_{16}x$ has order eight, with $4\alpha$ detected in filtration 4. Thus $H_{16}y$ generates a complementary group of order two. Exactness of EHP gives

$$
 0\longrightarrow A\xrightarrow{E} B\xrightarrow{H_{16}}C\longrightarrow0.
$$

The $h_0$ product from filtration 11 vanishes, so $2y\in F^{13}B=F^{16}B$. This subgroup stabilizes injectively. The [stable 33-stem at two](https://arxiv.org/pdf/2001.04511#page=12) has exponent two, so $2y=0$.

### The possible eightfold multiple

On the graded group of $B$ the $h_0$ products from filtration 3 are

$$
 3\longmapsto 4_0+4_1\longmapsto 5_0+5_1\longmapsto 6+6=0.
$$

Thus $8x\in F^7B$. As $H_{16}(8x)=0$, there is a unique $u\in F^7A$ such that $Eu=8x$. It satisfies $\mathrm{st}(u)=0$. The stable kernel on $F^7A$ has order two. Indeed, the filtration-7 class stabilizes nontrivially, the filtration-12 class has zero graded stable image, and $F^{16}A$ maps isomorphically onto the stable part in filtrations 16 and 17. A unique correction in $F^{16}A$ cancels the stable image of a lift at filtration 12. The corrected lift has nonzero $H_{15}$ by the [filtration-12 Hopf row](https://github.com/jfbaer/adams-ehp/blob/765bf2f13b8022a7e3c016ba419d778b9a8901df/charts/data/E8_76.csv#L20713). It remains to prove $H_{15}u=0$.

Choose the sign of the Whitehead square $w=[\iota_{16},\iota_{16}]$ so that $H_{16}w=2\iota_{31}$. Since $\alpha$ is a suspension, $H_{16}(w\alpha)=2\alpha$. For some $b\in A$ we obtain

$$
 2x=w\alpha+Eb,\qquad 8x=w(4\alpha)+E(4b).
$$

The group $4A$ has order two. The tower $4_0\to5_0\to6$ in $A$ shows that the fourth multiple of a suspension from $S^{14}$ generates it. Thus $H_{15}(4b)=0$. It suffices that $w(4\alpha)$ be a double suspension.

### A consequence of Mukai's desuspension theorem

In fact $w(4\alpha)$ is a triple suspension. Apply [Mukai, *Determination of the order of the P-image by Toda brackets*, Proposition 2.2(1)](https://arxiv.org/pdf/0904.1006#page=9) with his $n=12$, $i=45$. By Freudenthal take $\gamma\in\pi_{44}(S^{26})_{(2)}$ with $E^5\gamma=\alpha$. It is a suspension of order eight. The input to the proposition is $\xi=4\gamma$ in $\pi_{i-1}(S^{2n+2})_{(2)}$. Write $M^{25}=S^{24}\cup_2 e^{25}$. The coextension $\widetilde\eta_{24}:S^{26}\to M^{25}$ has [order four](https://arxiv.org/pdf/0904.1006#page=6). Precomposition by $\gamma$ is additive. We have $n\equiv0\bmod4$, $i\le4n$, $2\xi=0$ and

$$
 \widetilde\eta_{24}\xi=(4\widetilde\eta_{24})\gamma=0.
$$

Mukai gives $\delta\in\pi_{46}(S^{13})_{(2)}$ with $P(E^7\xi)=E^3\delta$. Now $E^7\xi=E^2(4\alpha)$ in $\pi_{51}(S^{33})_{(2)}$. The [EHP boundary](https://math.mit.edu/~hrm/papers/lectures-905-906.pdf#page=252) (Miller, Theorem 70.6 and the paragraph following it) is induced by $\Omega^2 S^{33}\to S^{16}$, whose restriction to the bottom sphere is the Whitehead square up to sign. Hence $P(E^2(4\alpha))=\pm w(4\alpha)$.

Consequently $u=\pm E^2\delta+4b$ by injectivity of $E$. Both terms have zero $H_{15}$, so $u=0$. The lifts $x,y$ have orders eight and two. They define a section on the two generators of $C$, proving

$$
 G_{16,33}\cong G_{15,33}\oplus C_8\oplus C_2
 \cong C_8^2\oplus C_4\oplus C_2^5 .
$$

### Direct proof of the required double suspension

For a proof using only the James fibration and a mod-two Moore space, put $M^j=S^{j-1}\cup_2 e^j$ and let $q_j:M^j\to S^j$ collapse the bottom cell. Write $\alpha=E\beta$ with $\beta:S^{48}\to S^{30}$ itself a suspension. The stable cofiber sequence for the degree-two map on $S^{29}$ lifts $4\beta$ along $q_{30}$ because $8\beta=0$. Realize the lift by a suspension $g:S^{48}\to M^{30}$ with $q_{30}g=4\beta$. Indeed $M^{29}$ is 27-connected and $47\le54$, so the stable lift desuspends to $S^{47}\to M^{29}$, and the equality in $\pi_{48}(S^{30})_{(2)}$ is stable.

For any based $X$, the [James fibration](https://www.sas.rochester.edu/mth/sites/doug-ravenel/mypapers/ehp.pdf#page=4) induces the operation $H_n:[\Sigma X,S^n]\to[\Sigma X,S^{2n-1}]$. Its kernel consists of suspensions. As $q_{31}=E q_{30}$, we have $H_{16}(w q_{31})=(2\iota_{31})q_{31}=0$ by the cofiber sequence. Apply $[M^{30},-]$ to $S^{15}\to\Omega S^{16}\to\Omega S^{31}$ to obtain $v:M^{30}\to S^{15}$ with $Ev=wq_{31}$.

The restriction of $H_{15}v:M^{30}\to S^{29}$ to the bottom cell has degree annihilated by two in $\mathbb Z_{(2)}$. Thus $H_{15}v=cq_{30}$ for $c\in\pi_{30}(S^{29})_{(2)}\cong C_2$. Since $g$ is a suspension, $H_{15}(vg)=(H_{15}v)g$. Since $\beta$ is a suspension, $c(4\beta)=(4c)\beta=0$. Therefore $E(vg)=w(4\alpha)$ and $H_{15}(vg)=0$, as required.

### Scope of the calculation

[Yang and Wu, p. 5](https://arxiv.org/pdf/2406.08621#page=5) explicitly describe the range $10\le n\le27$ as work in progress by Y. Hirato, T. Miyauchi, J. Mukai and J. Yang. [Baer, Table 3](https://github.com/jfbaer/adams-ehp/blob/765bf2f13b8022a7e3c016ba419d778b9a8901df/paper/E8_bounds_true.tex#L242-L244) gives $11\le\log_2|G_{16,33}|\le13$. [Baer, §1.4](https://github.com/jfbaer/adams-ehp/blob/765bf2f13b8022a7e3c016ba419d778b9a8901df/paper/lambda.tex#L231-L233) also announces joint work with Balderrama, Belmont and Isaksen on the metastable groups through stem 66. That range includes the present case. The comparison with the 32-stem fixes the order before the extension argument. The calculation here makes no claim of priority.
