# Rank-shifted tensors and graph chains

The module [rank_shifted.py](../../src/simplicial_tensors/rank_shifted.py) represents rational tensors sparsely in a fixed rank-shifted simplicial module. For fixed nonnegative shifts $c=(c_1,\ldots,c_k)$, degree $p$ has shape $(p+c_1+1,\ldots,p+c_k+1)$. Only labels $0,\ldots,p$ index faces and degeneracies. Tail coordinates add no simplicial maps.

`SparseTensor(p, c, entries)` stores a read-only map from coordinate tuples to exact `Fraction` coefficients. Omitted coordinates have coefficient zero. The class supports faces, degeneracies, positive-degree boundaries, normalization, degreewise outer products, and zero extension to larger shifts. Its degree-zero face and boundary methods raise `ValueError` because the zero target of the unaugmented differential has no tensor representation.

## Graph representation

`graph_embedding(vertex_count, edges, shift=None)` returns vertex and edge
tensors whose generated simplicial submodule has normalized complex isomorphic
to the graph's oriented incidence complex. Vertex labels are $1,\ldots,v$. Loops, repeated edges, isolated vertices, and the empty graph are allowed.

Number the edges separately from $1$ to $e$, writing $u_j\to w_j$ for edge $j$. Choose $r\ge\max(v,e)$, which is the default shift. The vertex and edge tensors are

$$
a_t=E_{(0,t,t)},\qquad
T_j=E_{(0,u_j+1,u_j+1)}+E_{(1,w_j+1,w_j+1)}+E_{(0,1,j+1)}.
$$

They satisfy $d_1T_j=a_{u_j}$ and $d_0T_j=a_{w_j}$. The normalized edge is $b_j=T_j-s_0a_{u_j}$, so

$$
d_0b_j=a_{w_j}-a_{u_j}.
$$

The marker coordinate $(0,1,j+1)$ makes the normalized edges linearly independent. All higher generators are degenerate. The normalized complex is therefore the graph's incidence complex in degrees 1 and 0. A tensor can also be viewed as a family of matrices indexed by its third coordinate.

The functions `graph_incidence_matrix` and `graph_chain_homology` in [graph_ops.py](../../src/simplicial_tensors/graph_ops.py) read the differential from these normalized tensor faces. The latter returns dimensions over $\mathbb Q$, or over $\mathbb F_p$ when a prime modulus is supplied.

~~~python
from simplicial_tensors.graph_ops import graph_chain_homology, graph_incidence_matrix
from simplicial_tensors.rank_shifted import graph_embedding

path = graph_embedding(3, [(1, 2), (2, 3)])
assert graph_incidence_matrix(path).tolist() == [[-1, 0], [1, -1], [0, 1]]
assert graph_chain_homology(path).homology_dimensions == (1, 0)
~~~

[The homology experiment](../experiments/homology_basis.md) computes paths, cycles, disconnected graphs, and the Petersen graph. The Petersen result has normalized dimensions $(10,15)$, incidence rank 9, and Betti numbers $(1,6)$.

## Adjacency calculations

The remaining `graph_ops` functions use a different graph representation. They accept a nonempty zero-diagonal symmetric zero-one adjacency matrix.

- `boundary_rank_distribution` counts ranks over $\mathbb F_2$ of its simplicial boundary matrix over all vertex orderings. Enumeration takes factorial time.
- `deletion_homology_mod2` computes homology of the deletion-only spans of induced adjacency matrices. It does not close under degeneracies.
- `adjacency_h1_relations` computes the nonnegative generator of the integral relation ideal on the normalized degree-one class. For a graph with an edge, the tensor-generated first homology is $\mathbb Z/(g)$, where $g$ is the returned integer. An edgeless graph generates the zero module.

These adjacency calculations differ from ordinary graph homology. A path on three vertices has ordinary Betti numbers $(1,0)$, whereas its adjacency-generated tensor module has zero rational homology and a nonzero first homology group over $\mathbb F_2$.

## Sparse chain models

`generated_chain_complex` and `sparse_generated_homology` in
[tensor_chain_complex.py](../../src/simplicial_tensors/tensor_chain_complex.py)
use a sparse generator's declared degree and shifts. Their
[chain-model interface](chain_complex.md) exposes bases, differentials, and
ambient lifts without allocating a dense ambient tensor.

`graph_incidence_matrix(embedding, *, modulus=None)` returns the normalized
edge-boundary matrix in the supplied vertex basis. If $V$ has the vertex tensors
as columns and $B$ has the normalized edge boundaries as columns, it solves
$VX=B$ over the selected field and returns $X$ as a SymPy matrix. The vertex
tensors must be independent in that field, and each boundary must lie in their
span. Vertex tensors have degree zero, edge tensors have degree one, and all
share the same axis shifts.

Rational coefficients are reduced modulo the supplied prime before solving.
Every denominator must be invertible, including those in coordinates that do
not contribute to a boundary. Finite-field matrix entries are canonical integer
residues. A vertex basis independent over the rationals can become dependent
modulo a prime and is then rejected.

`graph_chain_homology` uses connected components when the coordinate-unit vertex
basis and normalized edge boundaries match the graph's endpoint data. Otherwise
it computes the exact rank of $X$ in the selected field. Factory-generated
embeddings use the connected-component calculation; a supplied alternative
vertex basis uses its own coordinates. For a manually modified model, each
supplied edge tensor represents a formal degree-one generator, and the result
is the homology of that tensor-incidence complex. Its rank can depend on the
coefficient field; it need not have the ordinary Betti numbers of the graph
named by the metadata.

## Ordered sphere tensors

In degree $q$, a nonbasepoint simplex of the standard simplicial $r$-sphere
has $r$ increasing cuts in $\{1,\ldots,q\}$. View them as the boundaries of
$r+1$ nonempty intervals of vertices. A simplex is represented in an unshifted
sparse tensor by the ordered tensor product of those interval indicator
vectors. A face deletes a vertex in each factor. If a factor becomes empty,
the image is the basepoint. A degeneracy repeats a vertex.

The [sphere_cuts module](../../src/simplicial_tensors/sphere_cuts.py) obtains
the vertex pullbacks from `SparseTensor.face` and `SparseTensor.degeneracy`.
It retains just the resulting cut positions, so it need not expand products
of interval vectors. The same pullbacks enumerate the preimages of a cut set
under one face. In `normalized_word_boundary`, a factor is an ordered
tuple of cuts. The result is a map from ordered words of such factors to
integer coefficients. The normalization is the quotient by words with a
common missing cut. The differential is the alternating sum of faces.

`contraction_preimages` enumerates the signed source words that contribute to a
specified coefficient of the [ordered cut contraction](../research/curtis_moore_lifts_at_five.md#coefficient-fibers-of-the-primitive).

Degrees, simplicial indices, and cuts must be exact integers (accepting Python,
NumPy, and SymPy integers, and rejecting Booleans and floating-point values
with `TypeError`). Cuts, words, probe factors, and assignment rows must be
ordered positional sequences or iterators (mappings and unordered sets raise
`TypeError`). Within a degree-$q$ factor, cuts must be strictly increasing
entries of $\{1,\ldots,q\}$ (empty tuples are valid); `cut_face_preimages`
takes target cuts in $\{1,\ldots,q-1\}$ for $q\ge1$. Faces, inverse faces,
normalized boundaries, and contraction probes require $q\ge1$, while
`cut_degeneracy` allows $q\ge0$. Whole words are validated before discarding
basepoints or degenerate inputs.

The [lie_boundary_probes module](../../src/simplicial_tensors/lie_boundary_probes.py)
provides `LieBoundaryProbes` to evaluate left-commutator boundary polynomials on
factored cut probes in target degree $q\ge0$ (source degree $q+1$). Every cut
choice is validated before deduplication. `evaluate(assignments, modulus)`
requires an integer modulus $2\le m\le128$ and exactly `weight` one-dimensional
rows of exact integers (matching `len(alphabet)`), rejecting masked rows with
missing values (`ValueError`) and reducing signed and arbitrary-precision
integers modulo $m$ before fixed-width recurrence arithmetic.
