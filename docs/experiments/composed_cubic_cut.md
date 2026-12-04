# A weight-nine obstruction with cut count 94

At the prime three, the top cubic class $a\in\pi_{11}Q_2(F[S^4])$ lifts through $Q_{94}$. Here $F[S^r]$ is Milnor's free simplicial group on the $r$-sphere, and $Q_t$ retains Magnus words with fewer than $t$ pairs of coincident cuts. The [weight-nine obstruction calculation](cubic_obstruction_cutoffs.md) gives the upper bound 112 for the first failed lift. The following construction narrows the interval to $95\le T\le112$. It gives an explicit *Lie* cycle for the obstruction. Its passage to a group cycle uses the [existing lift and double-suspension argument](suspended_cubic_obstruction.md).

## Composing the cubic operation

Let $A_r$ be the reduced free simplicial abelian group on $S^r$. The homology group $H_5(NL^3 A_2)$ is cyclic of order three. Use two representatives of generators. The outer representative $v$ is the [four-bracket integral Bockstein](cut_gaussian_boundaries.md). The inner representative $u$ consists of six standard Lyndon brackets, listed with their coefficients in the script. Its unique double cut is at position 2. The script verifies that both representatives have each face zero and pair nontrivially with a mod-three cochain which annihilates every incoming column. In the expansion of $u$, all 24 ordered words have cut multiplicities $(1,2,1,1,1)$.

A degree-five simplex with zero faces defines a simplicial map $A_5\to L^3 A_2$ by sending the fundamental simplex to $u$. In degree eight a generator of $A_5$ has cut positions $D=(d_1,\ldots,d_5)$ with $d_1<\cdots<d_5$. Its image is the copy of $u$ in which a letter with cuts $(i,j)$ acquires cuts $(d_i,d_j)$. Prepend three common cuts to $v$ to form its suspension $P^3v$ in $L^3 A_5$. Substituting those copies of $u$ into $P^3v$ and evaluating the brackets gives a weight-nine integral Moore cycle $z$ in degree eight.

Under reduction modulo three, each input generator gives $\lambda_1$ up to a unit. Substitution after suspension is the composition operation on Lie powers. The allowable word $(\lambda_1,\lambda_1)$ has degree $2+(4-1)+(4-1)=8$ at weight nine. The description by iterated composition identifies the mod-three class of $z$ with this basis element up to a unit. Thus its integral class generates $H_8(NL^9 A_2)_{(3)}\cong\mathbb Z/3$. The calculation of faces verifies the representatives; this identification uses the theorem on operations. [Mikhailov, §3.1, (3.4), §4.1 and Theorem 5.4](https://arxiv.org/html/1808.00681#S5.SS2) · [Ivanov, Mikhailov and Wu, §3.4 and Theorem 3.7 on composition](https://arxiv.org/pdf/1503.08314#page=13)

## Computing the cut count

Every outer letter in $P^3v$ begins with the three cuts $1,2,3$. Each substituted inner term has multiplicities $1,2,1$ there. Consequently those positions in $z$ have multiplicities $3,6,3$. In the remaining five positions the multiplicities are those of the original outer word, namely one double and four singles. Each term therefore has cut count
$$
\binom32+\binom62+\binom32+\binom22=22.
$$
The full integral tensor expansion has 221,184 nonzero coefficients. The signed sum for each of the nine individual faces is zero.

Take a group Moore cycle in $\gamma_9F[S^2]$ as in the [double-suspension argument](suspended_cubic_obstruction.md#a-group-cycle-for-the-obstruction). Its leading class agrees with that of $z$ up to a three-local unit. After multiplying by an integer prime to three if needed, correct the leading representative by lifting the intervening Moore boundary. This gives a group cycle with weight-nine term a unit multiple of $z$ at three. Applying $P^2$ adds two positions of multiplicity nine to its leading terms, for a total of $22+2\binom92=94$. A term of any weight $w\ge10$ in degree eight of the old sphere has $2w\ge20$ cut incidences among eight positions. Even allowing empty positions its least possible count is at least $4\binom32+4\binom22=16$. The two new positions add at least $2\binom{10}{2}=90$. Thus higher weights begin at count at least 106. The quotient $Q_{94}$ kills the whole suspended group cycle, and the connecting homomorphism lifts $a$ as before. The leading terms are visible in $Q_{95}$. A filling there would extend this lift. To establish failure at that cutoff one would have to exclude all lifts of $a$.

Run the computation from the repository root.

~~~sh
PYTHONPATH=src python3 experiments/composed_cubic_cut.py
~~~
