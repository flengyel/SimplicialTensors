# Counting signed inverse faces in the Lie cube

A cochain can be tested on all incoming boundaries by working backwards from the brackets where it has a nonzero value. Keeping the order of the letters lets opposite signs cancel during the count. In the two larger examples below, this also reduces the number of boundary columns needed to *find* a cochain detecting a given cycle.

Fix the cut model of the simplicial sphere $S^r$. Let $A$ be its reduced free simplicial abelian group, and let $C=NL^3 A$ be the normalized chain complex of its ordinary third Lie power. A letter in degree $d$ is indexed by an $r$-element subset of $\{1,\ldots,d\}$. An ordered triple of letters is normalized when their union contains every cut. The Lie basis consists of the standard brackets indexed by normalized Lyndon triples. [Cut models and order-three cycles](odd_cubic_cutoffs.md)

## Pulling a cochain back along the boundary

Let $h:C_{d-1}\to R$ be a cochain with $R=\mathbb Z$ or $\mathbb F_3$. We seek the value of $h\partial$ on each basis bracket in degree $d$.

1. Extend $h$ to a functional $H$ on ordered tensor words. Set $H$ to zero on words that are not Lyndon. The expansion of a standard bracket $[w]$ begins with $w$ with coefficient one, followed by lexicographically larger words on the same multiset of letters. Working backwards on each supported multiset therefore determines $H(w)$ from $H([w])=h([w])$.
2. For each ordered word $u$ supporting $H$ and each interior face $d_i$, enumerate the normalized ordered words $v$ with $d_i v=u$. The inverse choices for the three letters are independent before normalization. Add $(-1)^i H(u)$ to the entry for $v$ and discard zeros after summation. An endpoint face kills a letter in every normalized source word.
3. Evaluate the surviving functional on each standard bracket whose multiset occurs in its support. All other brackets evaluate to zero because bracket expansion preserves the multiset.

For any source bracket $b$, step 2 sums the signed contributions to $H(\partial b)$. Step 1 gives $H(\partial b)=h(\partial b)$ since the boundary of a Lie bracket is a Lie element. Thus the construction computes the entire transpose on the chosen cochain. Changing from a count of candidate multisets to a signed count of ordered inverse images preserves the differential.

## Verification and discovery

Write $q=r+3$ and $d=q+1$. For each of three stored detectors the mod-three transpose is zero. The coarse count gives the number of columns whose multiset could meet the support of the detector. The ordered-word column counts nonzero entries *after* summing face and cochain coefficients modulo three. The last column counts evaluations on bracket expansions. Verification by the signed method constructs no full incoming boundary columns for the cocycle test.

| $r$ | All incoming columns | Coarse candidate columns | Surviving ordered words | Brackets evaluated |
|---:|---:|---:|---:|---:|
| 2 | 30 | 6 | 3 | 2 |
| 3 | 1,890 | 166 | 77 | 50 |
| 4 | 29,190 | 944 | 492 | 318 |

Dropping alternate entries of each detector gives a control with 4, 61 and 367 nonzero transpose coordinates modulo three, respectively. Direct forward substitution on every incoming bracket agrees coordinate by coordinate with inverse enumeration for all six cochains, both integrally and modulo three.

Detector discovery starts with a cycle $z$ and the equation $h(z)=1$ over $\mathbb F_3$. For each trial $h$, the signed transpose lists exactly the violated constraints. Only those columns need to be constructed in full for the next elimination step. Using the same elimination order gives precisely the same final detector as the earlier procedure.

| $r$ | Rounds | Full columns, multiset candidates | Full columns, signed inverse faces |
|---:|---:|---:|---:|
| 2 | 10 | 18 | 18 |
| 3 | 8 | 532 | 336 |
| 4 | 9 | 3,060 | 1,674 |

The signed method pays for the tensor extension, enumeration of ordered inverse images and restriction to brackets. For $r=4$, timing the cocycle test alone with a supplied detector took 0.137 seconds for the multiset method with direct substitution and 0.038 seconds for the signed method. Starting with the cycle alone, discovery took 1.685 and 1.214 seconds respectively. These are medians from five fresh Python processes per method on one host, with inputs prepared before timing. The column counts are independent of machine speed.

## An integral cohomology class

The stored detector has a specified integral lift $\tilde h:C_q\to\mathbb Z$ with values $0,1,-1$. Its integral coboundary is divisible by three. Put $k=\tilde h\partial/3$. This represents the image of the detector under the connecting homomorphism for $0\to\mathbb Z\xrightarrow{3}\mathbb Z\to\mathbb F_3\to0$. The calculation gives 1, 20 and 110 nonzero coordinates of $k$ for $r=2,3,4$. Applying the signed transpose again gives zero in each example.

For the integral chains $y\in C_{q+1}$ and $z\in C_q$ satisfying $\partial y=3z$, we have $k(y)=\tilde h(z)$. These three integer pairings are $2,-2,2$. Every integral coboundary takes a multiple of three on $y$, whereas $3k=\tilde h\partial$ is itself a coboundary. Hence $[k]$ has exact order three in $H^{q+1}(C;\mathbb Z)$. The sphere-group interpretation of the original homology detectors uses a separate lifting argument. [Passage from the Lie cube to the sphere](odd_cubic_cutoffs.md#passage-from-the-lie-cube-to-the-sphere)

## The cubic class for $\pi_9(S^6)$

For the simplicial $5$-sphere, the cubic boundary $\partial:C_9\to C_8$ has 35,840 rows and 245,070 columns. Transfer two cycles from the simplicial $2$-sphere by adjoining a common first cut three times, changing the sign of the cycle at each step. One seed is the earlier 45-term cycle. The other has four terms and comes from dividing the integral boundary of a lifted signed shuffle by three. Both transferred pairs satisfy $\partial y=3z$ and $\partial z=0$. [Construction of the shuffle seed](cut_gaussian_boundaries.md)

| Terms in $z$ | Search rounds | Full columns used to find $h$ | Support of $h$ | Support of $k$ |
|---:|---:|---:|---:|---:|
| 45 | 8 | 3,118 | 242 | 1,320 |
| 4 | 7 | 4,797 | 242 | 1,327 |

The four-term cycle is shorter to specify. The longer cycle requires fewer column queries with the chosen pivots. For each output the equation $h\partial=0$ modulo three was checked in two ways. Signed pullback leaves 1,701 ordered words and evaluates 1,102 brackets. Independent forward substitution tests all 3,108 columns whose multisets can reach the support of $h$. The other columns vanish by the multiset condition. This degree was verified sparsely. Each cycle satisfies $h(z)=1$ modulo three, so both have exact order three in $H_8(C;\mathbb Z)$.

To interpret the calculation on the sphere, take Milnor's free simplicial group $G=F[S^5]$, with abelianization $A$. Write $\gamma_jG$ for its lower central series and $P_j=G/\gamma_{j+1}G$. The successive quotients are the simplicial Lie powers $L^j A$. Curtis's connectivity estimate gives $\pi_7(\gamma_5G)=0$. Hence $\pi_7(\gamma_4G)$ injects into $H_7(NL^4A)$. Multiplication by four on $L^4A$ factors through $A^{\otimes 4}$, whose normalized homology is concentrated in degree 20 by the shuffle equivalence. Thus four kills $\pi_7(\gamma_4G)$. The connecting image of $[z]\in\pi_8(L^3A)$ is also killed by three, so $[z]$ lifts to $\pi_8(\gamma_3G)$. [Curtis, Theorems 7.2 and 7.5](https://math.mit.edu/~hrm/palestine/curtis-simplicial-homotopy.pdf#page=59) · [Dynkin–Specht–Wever identity](https://arxiv.org/abs/2407.20718)

The lift has nonzero image at three in $\pi_8 G=\pi_9(S^6)$. Indeed, $P_2$ is an extension of $A$ by $\Lambda^2 A$. The homotopy of $A$ is concentrated in degree 5. After localization at three, $\Lambda^2 A$ splits off $A^{\otimes 2}$, whose homology is concentrated in degree 10. Consequently $\pi_9(P_2)_{(3)}=0$, and $\pi_8(L^3A)_{(3)}\to\pi_8(P_3)_{(3)}$ is injective. The lift projects to the image of $[z]$ in this last group. By Freudenthal suspension, $\pi_9(S^6)$ is the third stable stem. Its known three-primary part is cyclic of order three, so either calculation detects a generator of that part. [Stable stems, Table 1](https://arxiv.org/pdf/2001.04247#page=3)

## Reproduction

From the repository root, run the first command for the two cochains and the integral class. The second also searches for the detectors and compares both cochains with all incoming columns by direct face substitution in the three smaller cases. The third runs the two sparse searches for the simplicial 5-sphere.

~~~sh
PYTHONPATH=src python3 experiments/cubic_adjoint_enumeration.py
PYTHONPATH=src python3 experiments/cubic_adjoint_enumeration.py --full --discover
PYTHONPATH=src python3 experiments/cubic_adjoint_enumeration.py --next
~~~
