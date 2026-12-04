# A two-block shuffle detects the first odd-primary sphere class

Let $p$ be an odd prime. In degree $2p-1$, every normalized tensor word of weight $p$ in the simplicial two-sphere has one cut occupied by two factors and $2p-2$ cuts occupied by one factor each. On sets of these sizes there are equally many partitions into $k$ blocks and permutations with $k$ cycles, for every $k$. Evaluating the two Stirling numbers separately on each cut gives the same answer for every word. There is another set on which to vary the species: the $p$ factor labels of a fixed matching.

Take the matching with cut pairs $(i,p+i)$ for $1\le i\le p$. Write $c(v)$ for the coefficient of the ordering $v$ of this matching in an integral top Lie chain $c$. Partition the labels into two nonempty blocks and choose a linear order on each. Write $W$ for the shuffles preserving both orders. Then

$$
\sum_{v\in W}c(v)=0.
$$

Indeed, use the coproduct on the tensor algebra for which each letter $x$ satisfies $\Delta x=x\otimes 1+1\otimes x$. A commutator of primitive elements is primitive. In the coproduct of the multilinear Lie component on these letters, the coefficient of the ordered first block tensored with the ordered second block is therefore zero. Expanding the coproduct gives the stated sum. For a permutation with two cycles, use the two cycle supports as blocks and sum the identities obtained by rotating each cycle. These are the second- and first-kind Stirling structures, respectively. [Definitions of the Stirling numbers](https://dlmf.nist.gov/26.8#i)

## The singleton calculation

Choose the singleton $m=(p+1)/2$ and put the complement in increasing order. The $p$ endpoint words $v_0,\ldots,v_{p-1}$ successively insert $m$ into the complement, starting on the left. For $p=5$ they are $31245,13245,12345,12435,12453$. To go between consecutive endpoints, exchange the two corresponding opening cuts by adjacent swaps, then do the same with the closing cuts. For the exchange of $m$ and $i$, each half takes $2|m-i|-1$ swaps. The total over $i\ne m$ is $(p-1)^2$ swaps for both halves together.

Each swap gives one degree-$(2p-1)$ row with precisely two parents, both with the same face sign. The signed alternating sum of the boundary coefficients along an even path from $v_{t-1}$ to $v_t$ is $c(v_t)-c(v_{t-1})$. Define $\lambda$ by taking this sum on path $t$ with multiplicity $p-t$. With $\partial$ the normalized boundary, telescoping gives

$$
\lambda(\partial c)=\sum_{t=0}^{p-1}c(v_t)-p\,c(v_0)=-p\,c(v_0).
$$

Hence $\lambda$ modulo $p$ annihilates every incoming Lie boundary. For the [integral shuffle lift](prime_shuffle_bockstein.md), the cycle is $z=\partial y/p$. Its pairing with $\lambda$ is $-y(v_0)=\pm1$, since the largest letter is last in $v_0$. This detects the known order-$p$ class in the cut quotient used in the [comparison with the sphere](prime_shuffle_bockstein.md#the-first-detecting-cut-quotient).

| Prime $p$ | Coordinates in the cyclic test | Nonzero coordinates in the singleton test | Integral pairing with $z$ |
|---:|---:|---:|---:|
| 3 | 8 | 4 | $+1$ |
| 5 | 32 | 16 | $-1$ |
| 7 | 72 | 36 | $+1$ |
| 11 | 200 | 100 | $+1$ |
| 13 | 288 | 144 | $-1$ |
| 17 | 512 | 256 | $-1$ |
| 19 | 648 | 324 | $+1$ |

The [experiment](../../experiments/odd_prime_stirling_shuffles.py) checks the full transpose on the incident top words and evaluates the pairing independently with the library's faces. The general bound is half the [cyclic test's bound](odd_prime_cut_species.md#a-cocycle-from-cyclic-permutations). Whether fewer coordinates suffice remains open.

## Varying the number of blocks

The shuffle identity extends to $k\ge2$ blocks by taking the $k$-fold coproduct. A primitive element has zero coefficient on a tensor with all $k$ factors nonempty. For each set partition use the increasing order inherited by each block. For a permutation with $k$ cycles, sum over all rotations of each cycle. At $p=5$ the program checks the identity on all 24 integral multilinear Lie basis brackets for every structure in the table.

| Blocks or cycles $k$ | Set partitions $S(5,k)$ | Permutations with $k$ cycles, $\lvert s(5,k)\rvert$ |
|---:|---:|---:|
| 2 | 15 | 50 |
| 3 | 25 | 35 |
| 4 | 10 | 10 |
| 5 | 1 | 1 |

For the fixed blocks $\{1,2\}$ and $\{3,4,5\}$ there are 10 shuffles. Allowing all rotations of the cycles $(1\,2)$ and $(3\,4\,5)$ gives 60. Connecting the endpoints in lexicographic order gives 78 and 396 nonzero coordinates modulo five, respectively. The integral pairings are $-2$ and $-12$. Both detect the class. Here adding cyclic orders increases the cost of that particular construction.

~~~sh
PYTHONPATH=src python3 experiments/odd_prime_stirling_shuffles.py
~~~
