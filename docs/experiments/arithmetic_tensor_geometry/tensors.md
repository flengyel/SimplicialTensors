# Local maps, cut ranks and interpolation

[Main guide](run_atg.md) · [Python source](../../../experiments/arithmetic_tensor_geometry/tensors.py) · [Tests](../../../tests/test_atg_tensors.py)

Two of the tensors in Problem 2.5 have cut rank four at every site.
Can one order the basis at each site so that the simplicial boundary
vanishes? For the shared four-valued label the answer is yes. For
the triangle of three binary wires it is no.

With the package installed, run the following command from the checkout
root to reproduce both calculations.

~~~sh
python -m experiments.arithmetic_tensor_geometry.run_atg --chapter 2
~~~

Use the same command with chapter 1, 3 or 5 for the other examples.
The inputs are fixed. NumPy handles the arrays, SymPy handles exact
interpolation, and the package computes the ranks and boundaries.
All ranks are over $\mathbb Q$ unless specified otherwise.

## Conventions

Each site has an ordered basis $e_0,e_1,\ldots$. A local map acts
linearly on the factor at one site. Its column $i$ is the image
of $e_i$. A wire of size $d$ between two sites is the tensor
$\sum_{i=0}^{d-1}e_i\otimes e_i$. A label of size $d$ shared by three
sites is $D(d)=\sum_{i=0}^{d-1}e_i\otimes e_i\otimes e_i$.
A singleton cut puts one site's index on the rows of a matrix and
all other indices together on the columns. Its cut rank is the rank
of that matrix. The output lists these ranks in site order.

## Chapter 1. Two local maps

**`middle_site`, pp. 17 and 19.** Binary wires $AB$ and $BC$ supply
independent bits $i,j$. In site order $A,B,C$ the corresponding basis
indices are $(i,2i+j,j)$. The map at $B$ takes $e_{2i+j}$ to $e_i$
when $i=j$ and to zero otherwise. The surviving entries give $D(2)$.
The ranks change from $(2,4,2)$ to $(2,2,2)$. Reversing this operation
by local maps would increase the second cut rank, which is impossible
because the maps act by matrix multiplication on the two sides of the cut.

**`contraction`, Problem 1.1, p. 18.** Applying the row $(1,0,-1,2)$
at the last site of $D(4)$ leaves the diagonal matrix with those
entries. Retain coordinates $0,2,3$ on both sides and multiply the
three rows by $1,-1,1/2$ respectively to obtain the identity of order
three. Modulo two, the original matrix has only two nonzero entries
and rank two.

## Chapter 2. The tensors in Problem 2.5

**`matching_cuts`, pp. 22 and 108.** Compare $D(4)$ with the triangle
$T$ whose binary wires $AB,BC,CA$ carry $x,y,z$, respectively. In
lexicographic order the local pairs are $(x,z),(x,y),(y,z)$, so

$$
T=\sum_{x,y,z\in\{0,1\}}
e_{2x+z}\otimes e_{2x+y}\otimes e_{2y+z}.
$$

Each singleton cut of either tensor has four nonempty rows with
disjoint supports. All six matrices have rank four. The diagonal
has four nonzero entries and the triangle has eight.

### An additional simplicial calculation

**`boundary_orbit`** uses the two arrays from the problem. The
simplicial boundary calculation is an extension of the exercise.

For an array $X$ of shape $(4,4,4)$ let $d_i X$ delete index $i$
on all three axes and retain the order of the remaining indices.
The integer boundary is

$$
\partial X=d_0X-d_1X+d_2X-d_3X.
$$

In the specified order, every face of $D(4)$ is $D(3)$, so the four
terms cancel. The boundary of $T$ has cut ranks $(3,3,2)$.
Independent reorderings at the three sites can change the result.
For $p,q,r$ permutations of $0,1,2,3$, set
$X^{p,q,r}_{ijk}=X_{p(i),q(j),r(k)}$. Count the triples for which

$$
\lVert\partial X^{p,q,r}\rVert_F^2
=\sum_{i,j,k=0}^2\bigl((\partial X^{p,q,r})_{ijk}\bigr)^2
$$

takes each value. The experiment visits all $(4!)^3=13{,}824$ triples
for each tensor. Triples giving the same array count separately.
The table omits values absent from both distributions.

| Squared norm | Shared label $D(4)$ | Triangle $T$ |
| ---: | ---: | ---: |
| 0 | 384 | 0 |
| 1 | 576 | 0 |
| 2 | 1,800 | 240 |
| 3 | 2,592 | 0 |
| 4 | 3,936 | 1,104 |
| 5 | 2,880 | 576 |
| 6 | 1,224 | 2,240 |
| 7 | 288 | 1,728 |
| 8 | 144 | 3,584 |
| 9 | 0 | 1,344 |
| 10 | 0 | 2,016 |
| 11 | 0 | 576 |
| 12 | 0 | 336 |
| 14 | 0 | 80 |
| **Total** | **13,824** | **13,824** |

The squared norm vanishes precisely when the boundary is zero.
The minimum for $T$ is two. Changing the initial orders merely
reindexes the triples, so the entire histogram is invariant under
independent basis permutations. The support sizes already distinguish
the arrays under these permutations. The histogram answers the further
question of how many orders give a cycle. The enumeration gives no
criterion for restriction by arbitrary local linear maps.

## Chapter 3. Exact constructions for addition

**`bit_sum`, pp. 23–24.** The occupied triples are $(i,j,i+j)$ for
bits $i,j$. Each input site uses the same three columns
$e_0+e_1,e_0,e_1$. The output columns are $e_1,e_0-e_1,e_2-e_1$.
The program checks every coefficient after applying these maps to
$D(3)$. The output cut has rank three, proving optimality over
$\mathbb R$. With nonnegative entries every nonzero simple summand
has support a Cartesian product contained in the four occupied
triples. Any two indices determine the third, so each such product
is a singleton. Four terms are necessary and the four occupied
entries supply them.

**`three_digit_sum`, Problem 3.4, p. 27.** For three digits from
$\{0,1,2\}$, the output ranges from zero through six. At each
$t=-3,-2,\ldots,3$ all three input sites use the column
$(1,t,t^2)^{\mathsf T}$. These evaluations produce the values of
$t^{i+j+k}$ for digits $i,j,k$. Multiplication by the inverse
Vandermonde matrix recovers the coefficient vector $e_{i+j+k}$.
All 27 input triples are checked. The seven output multiplicities
are $1,3,6,7,6,3,1$. The output cut has rank seven, so the seven
columns are optimal.

## Chapter 5. Two copies of the first coefficient

**`two_copies`, pp. 35–37, Problems 3.2 and 5.4.** Discard the
output for sum two in the bit table and exchange the two remaining
output slices. The result $W$ has a one at the three triples with
exactly one nonzero bit, and zeros elsewhere. Its two slices span
the space of matrices

$$
\begin{pmatrix}a&b\\b&0\end{pmatrix}.
$$

The determinant is $-b^2$, so the space contains only one line of
rank-one matrices. Two simple tensor summands would give a spanning
pair of rank-one matrices because the output cut has rank two. This
is impossible. The three occupied cells give a decomposition of
length three.

Put $F(t)=(e_0+t e_1)^{\otimes 3}-e_0^{\otimes 3}$. Its constant
coefficient is zero and its linear coefficient is $W$. The coefficient
of $t^2$ in $F(t)\otimes F(t)$ is $W\otimes W$. Grouping both copies
at each site gives an array of shape $(4,4,4)$. The program evaluates
this degree-six polynomial at $1,\ldots,7$, returns the exact rational
weights for extracting the quadratic coefficient, and verifies all
64 entries against the direct tensor product. Nine entries are nonzero.
