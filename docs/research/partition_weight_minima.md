# Minimum total weight distinguishing set partitions by squared block sums

## 1. Definition

Assign a positive integer weight to each element of a finite set. For each set partition, add the weights in each block, square these block sums, and add the squares. The problem is to minimize the total weight subject to different set partitions giving different results.

Let \([n]=\{1,\ldots,n\}\), where \(n\geq1\). A **set partition** of \([n]\) is an unordered collection of nonempty, pairwise disjoint subsets whose union is \([n]\). These subsets are its **blocks**. Write \(\Pi_n\) for the set of all such partitions.

Choose positive integers \(w_1,\ldots,w_n\). The weight \(w_i\) is attached to element \(i\), and the same weights are used for every partition. For \(\pi\in\Pi_n\), define

\[
r_B=\sum_{i\in B}w_i\quad(B\in\pi),
\qquad
N_w(\pi)=\sum_{B\in\pi}r_B^2.
\]

The sequence is

\[
a(n)=\min\left\{\sum_{i=1}^n w_i:
 w_i\in\mathbb Z_{>0},\quad
 N_w(\pi)\ne N_w(\sigma)\text{ whenever }
 \pi,\sigma\in\Pi_n\text{ and }\pi\ne\sigma\right\}.
\tag{1}
\]

Thus \(N_w\) must be injective on \(\Pi_n\): each of its values determines exactly one partition. The number of blocks is unrestricted. There is no restriction on equality among the weights in the definition. The minimum exists for every \(n\), as proved in Section 4.

The first seven terms, starting with \(a(1)\), are

\[
1,\ 2,\ 6,\ 16,\ 39,\ 103,\ 337.
\]

Set partitions and their generation are standard combinatorial objects; see Knuth [1, Section 7.2.1.5]. The partitions here are partitions of a fixed set of distinct elements. They are not identified when their block sizes agree.

## 2. Elements, labels, and colors

In the phrase “a set of \(n\) labeled elements,” a **label** is simply the name of an element. Here the labels are the integers \(1,\ldots,n\). The word introduces no additional mathematical structure, so the definition above uses “element of \([n]\).”

A **coloring** is a function \(c:[n]\to[n]\), with the values of \(c\) regarded as color names. Unused colors are allowed. Its nonempty fibers

\[
\{c^{-1}(j):j\in[n],\ c^{-1}(j)\ne\varnothing\}
\]

form a set partition. Conversely, every set partition can be obtained this way. Two colorings determine the same partition exactly when they have the same equality relation:

\[
c(i)=c(j)\quad\Longleftrightarrow\quad d(i)=d(j)
\qquad\text{for all }i,j\in[n].
\]

Equivalently, one coloring is obtained from the other by a permutation of the color names. No graph or condition of proper coloring is involved.

In coloring notation the statistic is

\[
N_w(c)=\sum_{j=1}^n
 \left(\sum_{i:\,c(i)=j}w_i\right)^2,
\]

where an empty sum is zero. For weights satisfying (1), this value determines which elements have the same color; it does not determine the names assigned to the colors. The weight is attached to an element, not to a color.

For example, the colorings \((\text{red},\text{red},\text{blue})\) and \((\text{blue},\text{blue},\text{red})\) both give the partition \(\{\{1,2\},\{3\}\}\). The coloring \((\text{red},\text{blue},\text{red})\) gives the different partition \(\{\{1,3\},\{2\}\}\).

## 3. Examples and computed minima

For \(n=1\), there is only one partition, so \(a(1)=1\). For \(n=2\), the two values differ by \(2w_1w_2>0\). The weights \((1,1)\) therefore give \(a(2)=2\).

For \(n=3\), take \(w=(1,2,3)\).

| Set partition | Block sums | Sum of their squares |
|---|---|---:|
| \(\{\{1\},\{2\},\{3\}\}\) | \(1,2,3\) | \(14\) |
| \(\{\{1,2\},\{3\}\}\) | \(3,3\) | \(18\) |
| \(\{\{1,3\},\{2\}\}\) | \(4,2\) | \(20\) |
| \(\{\{1\},\{2,3\}\}\) | \(1,5\) | \(26\) |
| \(\{\{1,2,3\}\}\) | \(6\) | \(36\) |

The five values are distinct. If two weights are equal and a third element is available, joining that third element to either of the equal-weight elements gives two different partitions with the same value. Consequently, three weights satisfying (1) must be distinct, and their sum is at least \(1+2+3=6\). Hence \(a(3)=6\).

The following table gives all minimizing tuples in nondecreasing order. Permutations of these tuples give the remaining minimizing assignments to \([n]\).

| \(n\) | \(a(n)\) | All nondecreasing minimizing tuples |
|---:|---:|---|
| 1 | 1 | \((1)\) |
| 2 | 2 | \((1,1)\) |
| 3 | 6 | \((1,2,3)\) |
| 4 | 16 | \((1,2,4,9)\), \((1,2,5,8)\), \((1,3,5,7)\) |
| 5 | 39 | \((1,2,4,9,23)\) |
| 6 | 103 | \((1,2,5,15,26,54)\), \((1,2,5,15,28,52)\) |
| 7 | 337 | \((5,6,7,30,39,92,158)\) |

The entries from \(n=4\) through \(n=7\) are established by exhaustive integer search using the reductions proved in Section 5. The supplied computation record contains the programs, commands, output, and all values of \(N_w\) for the displayed tuples.

For \(n=8\), the present result is only

\[
501\leq a(8)\leq2425.
\]

The lower bound is a complete exclusion of total weight at most 500. The upper bound is supplied by

\[
(46,88,159,203,385,480,527,537),
\]

which gives 4140 distinct values, one for each partition of \([8]\). Neither endpoint is asserted to be \(a(8)\).

## 4. Existence and elementary bounds

Expanding the squares gives

\[
N_w(\pi)=\sum_{i=1}^n w_i^2+2R_w(\pi),
\qquad
R_w(\pi)=\sum_{\substack{1\leq i<j\leq n\\i,j\text{ in the same block of }\pi}}w_iw_j.
\tag{2}
\]

The first sum is independent of \(\pi\). Thus \(N_w\) is injective exactly when \(R_w\) is injective.

Take \(w_i=2^{2^{i-1}}\). For distinct unordered pairs \(\{i,j\}\), the products

\[
w_iw_j=2^{\,2^{i-1}+2^{j-1}}
\]

are different powers of two. The binary expansion of \(R_w(\pi)\) therefore determines exactly which pairs of elements belong to a common block. Those pairs determine the partition. These weights satisfy (1), proving the finite upper bound

\[
a(n)\leq\sum_{i=1}^n2^{2^{i-1}}.
\tag{3}
\]

Let \(B_n=|\Pi_n|\) be the \(n\)-th Bell number, OEIS A000110. Another finite upper bound, used by the reference program, is

\[
a(n)\leq nB_n^2.
\tag{4}
\]

For a proof, choose the weights independently and uniformly from \(\{1,\ldots,M\}\), where \(M=B_n^2\). Two different partitions differ on whether some pair \(i,j\) belongs to a common block. Their difference of pair sums in (2) is a polynomial with coefficient \(1\) or \(-1\) on \(w_iw_j\). After the other weights are fixed, its coefficient of \(w_i\) can vanish for at most one value of \(w_j\). For each other value of \(w_j\), at most one value of \(w_i\) gives a collision. Hence the collision probability is at most \(2/M\). Summing over the \(\binom{B_n}{2}\) pairs of partitions bounds the probability of any collision by \((B_n-1)/B_n<1\). Some choice of the weights therefore has no collision, and its total is at most \(nM\). For \(n=1\) there are no pairs of partitions and the bound is immediate.

If the total weight is \(L\), every \(N_w(\pi)\) is an integer between \(L\) and \(L^2\), and every such value is congruent to \(L\) modulo 2. Injectivity therefore implies

\[
B_n\leq1+\frac{L^2-L}{2}.
\tag{5}
\]

A separate lower bound follows by considering partitions with at most two blocks. There are \(2^{n-1}\) of these for \(n\geq1\): complementary subsets describe the same partition, with the empty subset describing the one-block partition. Their values have the form

\[
s^2+(L-s)^2,\qquad 0\leq s\leq\lfloor L/2\rfloor.
\]

There are at most \(\lfloor L/2\rfloor+1\) possible values. Hence

\[
a(n)\geq2^n-2.
\tag{6}
\]

## 5. Exhaustive computation

### Generation of partitions

Start with the unique partition of the empty set. After the first \(k\) elements have been placed in blocks, element \(k+1\) either forms a new singleton block or enters exactly one existing block. This generates each set partition exactly once. A canonical ordering of blocks is the order of their least elements.

For checking a tuple, one program maintains the block sums and evaluates \(N_w\) directly. A second program maintains \(R_w\). If the new weight is \(x\), the latter value stays unchanged for a new singleton block and increases by \(xb\) when the element enters an existing block of weight \(b\). The equality in (2) proves that the two tests are equivalent.

### Reductions in the search over weights

Permuting the weights only permutes the partitions, so it suffices to consider nondecreasing tuples. For \(n\geq3\), equal weights are impossible by the argument in Section 3, and the tuples can be required to be strictly increasing. The case \(n=2\) must retain repeated weights.

Every subtuple of a tuple satisfying (1) must distinguish the partitions of its own elements. A collision on a subtuple would remain a collision after all omitted elements were added as singleton blocks. This justifies rejecting a partial tuple as soon as its partition values collide.

Every proper subtuple must also have distinct subset sums. To prove this, suppose two different subsets have equal weight. Removing their intersection gives disjoint nonempty subsets \(A,B\) with equal weight. Choose an element \(c\) outside the subtuple. The partitions containing the blocks

\[
A\cup\{c\},\ B
\qquad\text{and}\qquad
A,\ B\cup\{c\},
\]

with every other element singleton, are different but have the same squared block sums. This is a contradiction. The word “proper” is essential: \((1,2,3)\) is valid although \(1+2=3\). Accordingly, the subset-sum test is not applied to the completed tuple.

If \(r\) weights remain to be chosen in a strictly increasing tuple and the next one is \(x\), their total is at least

\[
rx+\frac{r(r-1)}2.
\]

This bounds the next weight in a search with a prescribed total or upper bound on the total. Once a tuple has been found, its total can replace the upper bound; branches attaining equality must still be retained to find every minimum.

The search includes every possible first weight. Fixing \(w_1=1\) would discard the unique sorted minimum for \(n=7\). It also searches all permissible partial tuples, rather than only extensions of earlier minimizing tuples.

### Completeness and arithmetic

The Python reference program considers possible totals in increasing order up to (4). At each total it considers every increasing tuple not excluded by the preceding necessary conditions. It accepts a tuple exactly when all its partition values are distinct. Thus the first accepted total is \(a(n)\), and (4) guarantees termination with unlimited resources. It computes the Bell numbers from

\[
B_0=1,\qquad
B_{k+1}=\sum_{j=0}^k\binom{k}{j}B_j.
\]

To obtain this recurrence, choose the \(j\) elements outside the block containing a distinguished element, and partition those \(j\) elements. Python integer arithmetic is exact; the running time grows rapidly.

The accompanying C++ programs provide faster reproductions of the finite searches reported here. Their documented commands use total bounds at most 500, where every intermediate integer is within the stated machine ranges. A completed run at bound \(C\) either gives a minimum and its minimizing tuples or proves \(a(n)>C\). A run stopped by a time limit does not establish a lower bound. The independent C++ search evaluates squared block sums directly and does not use the subset-sum reduction.

## 6. Copies and matrix multiplication tensors

The weights have a direct interpretation as numbers of copies. Replace element \(i\) by the \(w_i\) distinct elements

\[
(i,1),\ldots,(i,w_i).
\]

The resulting set is

\[
X_w=\{(i,t):i\in[n],\ 1\leq t\leq w_i\},
\qquad |X_w|=\sum_iw_i=L.
\]

A block \(B\) of the original partition becomes a block of \(r_B\) copies. There are \(r_B^2\) ordered pairs of copies within that block, including pairs with equal entries. Thus \(N_w(\pi)\) is the number of ordered pairs belonging to a common block of the induced partition of \(X_w\).

This is also the dimension of a concrete matrix algebra. Index the rows and columns of a real \(L\) by \(L\) matrix by the elements of \(X_w\), and allow a matrix entry to be nonzero only when its row and column belong to the same block. These matrices form an algebra, isomorphic after ordering the blocks to

\[
A_{w,\pi}=\prod_{B\in\pi}\operatorname{Mat}_{r_B}(\mathbb R),
\qquad
\dim_{\mathbb R}A_{w,\pi}=\sum_{B\in\pi}r_B^2=N_w(\pi).
\tag{7}
\]

Here \(\operatorname{Mat}_r(\mathbb R)\) denotes the algebra of real \(r\) by \(r\) matrices with ordinary matrix multiplication; the product in (7) has componentwise multiplication.

For one matrix block, let \(E_{ab}\) be the matrix with entry 1 in row \(a\), column \(b\), and zeros elsewhere. Let \(E_{ab}^*\) be the linear functional extracting that entry. The **coefficient tensor** of matrix multiplication is an array with three indices, specifying an entry of the first input matrix, an entry of the second input matrix, and an entry of the output matrix. Its coefficient is 1 at \(((a,b),(b,c),(a,c))\) for \(1\leq a,b,c\leq r\), and 0 elsewhere. This records the formula \((AB)_{ac}=\sum_{b=1}^r A_{ab}B_{bc}\). In tensor notation it is

\[
T_r=\sum_{a,b,c=1}^{r}E_{ab}^*\otimes E_{bc}^*\otimes E_{ac}.
\]

The multiplication tensor of (7) is consequently

\[
T(w,\pi)=\bigoplus_{B\in\pi}T_{r_B}.
\tag{8}
\]

The direct sum places different matrix blocks in separate summands of each of the three tensor factors. Equation (8) specifies the tensor completely from \(w\) and \(\pi\).

The total number of copies is \(L\); the number of additional copies beyond one per element is \(L-n\). The sequence minimizes the former. Neither quantity is the geometric invariant considered next.

## 7. The Euclidean tensor interpretation

Place the three factors of (8) at three fixed, noncollinear points \(x_1,x_2,x_3\) of the Euclidean plane. These are the sites of the two matrix inputs and the matrix output. They are independent of the \(n\) elements being partitioned. Put

\[
d_{ij}=\|x_i-x_j\|,
\qquad W=\frac{d_{12}+d_{23}+d_{31}}2>0.
\]

For three tensor factors over \(\mathbb R\), a **spectral point** is a function \(F\) assigning a nonnegative real number to each tensor. It is additive under direct sums, multiplicative under tensor products with corresponding factors grouped, and nonincreasing when a linear map is applied separately to each tensor factor. Its values at the zero tensor and at a nonzero one-dimensional tensor are respectively 0 and 1. The set of these functions is Strassen's **asymptotic spectrum of tensors** [2].

The Euclidean construction in [3, Theorem 1.1] supplies such a spectral point \(F\), together with a logarithmic invariant

\[
H(T)=W\log_2 F(T).
\]

Its normalization has the following precise meaning. The two-factor diagonal tensor \(\sum_{j=1}^r e_j\otimes e_j\), placed at sites \(x_i,x_j\) and with a one-dimensional factor at the third site, has \(H\)-value \(d_{ij}\log_2r\). Here \(e_1,\ldots,e_r\) is a basis of \(\mathbb R^r\). The cited paper calls this tensor a wire and calls \(H\) its price. Those terms refer to this mathematical normalization.

The tensor \(T_r\) is a tensor product of three such diagonal tensors, one on each edge of the triangle, after grouping the two factors at each site. Indeed, expanding this product gives

\[
\sum_{a,b,c=1}^{r}
(e_a\otimes e_b)\otimes
(e_b\otimes e_c)\otimes
(e_a\otimes e_c),
\]

which becomes \(T_r\) under the indicated basis identifications. Multiplicativity of \(F\) makes \(H\) additive on this product, so

\[
H(T_r)=(d_{12}+d_{23}+d_{31})\log_2r
       =2W\log_2r,
\qquad F(T_r)=r^2.
\]

Additivity of \(F\) on the direct sum (8) now gives

\[
F(T(w,\pi))=\sum_{B\in\pi}r_B^2=N_w(\pi),
\qquad
H(T(w,\pi))=W\log_2N_w(\pi).
\tag{9}
\]

Because \(W>0\), the function \(t\mapsto W\log_2t\) is strictly increasing. Therefore a single exact value of \(H(T(w,\pi))\), with the weights fixed and known, determines \(\pi\) exactly when the weights satisfy (1). This proves the stated relation to a single identifying Euclidean measurement. All computations of the sequence itself use the integer \(N_w(\pi)\); the logarithm is not evaluated numerically.

The geometric interpretation in (9) uses the Euclidean theorem in [3]. Definition (1), the existence proof, and the integer computations do not depend on that theorem. Also, \(H\) is not the usual Euclidean norm of the array of tensor coefficients: in the displayed matrix bases, \(T_r\) has \(r^3\) coefficients equal to 1, whereas \(F(T_r)=r^2\).

## References

[1] Donald E. Knuth, *The Art of Computer Programming*, Volume 4A: *Combinatorial Algorithms, Part 1*, Addison-Wesley, 2011, Section 7.2.1.5, “Generating all set partitions,” starting on p. 415. [Publisher's contents and front matter](https://ptgmedia.pearsoncmg.com/imprint_downloads/informit/bookreg/9780201038040/9780201038040_v4A_pages_i-16.pdf). This is background on set partitions and their enumeration, not a source for the extremal values in the table.

[2] Volker Strassen, “The asymptotic spectrum of tensors,” *Journal für die reine und angewandte Mathematik* **384** (1988), 102–152. [DOI: 10.1515/crll.1988.384.102](https://doi.org/10.1515/crll.1988.384.102). This is the general spectral framework.

[3] OpenAI, *Euclidean geometry in the asymptotic spectrum of tensors*, preprint, 24 November 2026, Theorem 1.1 and the Introduction's discussion of graph tensors. [Preprint at a fixed revision](https://github.com/openai/math/blob/0a7d702ba75db81ba09de7600adeefcd637588c1/preprints/Euclidean-geometry-in-the-asymptotic-spectrum-of-tensors-November-24-2026/paper.pdf). The spectral calculation in Section 7 is derived from the stated normalization and direct-sum and tensor-product laws.

[4] The OEIS Foundation, [A000110: Bell numbers](https://oeis.org/A000110).
