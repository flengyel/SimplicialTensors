"""Check the sparse tensor formula for difference wedges and a Curtis boundary.

Run from the SimplicialTensors root with PYTHONPATH=src. All checks are
integral. Each weight-six monomial is a 54-axis tensor, kept in factors.
"""
from functools import reduce
from itertools import combinations, product

from simplicial_tensors.rank_shifted import SparseTensor


def interval_tensor(degree, cuts):
    """The actual tensor product of the cut simplex's interval indicators."""
    endpoints = (0, *cuts, degree + 1)
    intervals = (
        SparseTensor(degree, (0,), {(k,): 1 for k in range(a, b)})
        for a, b in zip(endpoints, endpoints[1:])
    )
    return reduce(SparseTensor.outer, intervals)


def difference_tensor(degree, indices):
    """Expand the wedge of (e_j - e_(j-1)) in interval tensor coordinates."""
    rank = len(indices)
    value = SparseTensor.zero(degree, (0,) * (rank + 1))
    for shifts in product((0, 1), repeat=rank):
        cuts = tuple(i - s for i, s in zip(indices, shifts))
        if cuts[0] == 0 or len(set(cuts)) != rank:
            continue
        value = value + (-1) ** sum(shifts) * interval_tensor(degree, cuts)
    return value


def marked_vertex_tensor(degree, indices):
    """Compute the same array directly from its marked vertices.

    At an increasing coordinate a_0,...,a_r the raw cut t has entry
    prod_l [a_(l-1) < t_l <= a_l]. Taking the difference at t_l = j_l
    in each factor gives prod_l ([a_(l-1) = j_l-1] - [a_l = j_l-1]).
    Thus every marked j_l-1 must occur. If the extra vertex occurs at
    position k, exactly r-k factors have a negative sign.
    """
    marks = tuple(i - 1 for i in indices)
    entries = {}
    for vertex in range(degree + 1):
        if vertex not in marks:
            position = tuple(sorted((*marks, vertex)))
            entries[position] = (-1) ** (len(marks) - position.index(vertex))
    return SparseTensor(degree, (0,) * (len(indices) + 1), entries)


def verify_formula():
    cases = [(5, indices) for rank in range(1, 6)
             for indices in combinations(range(1, 6), rank)]
    cases.extend([(10, (1, 2, 4, 5, 6, 8, 9, 10)),
                  (16, (2, 4, 6, 8, 10, 12, 14, 16))])
    for degree, indices in cases:
        result = difference_tensor(degree, indices)
        assert result == marked_vertex_tensor(degree, indices)
        assert result.nnz == degree + 1 - len(indices)
    print(f"Marked-vertex formula independently verified on {len(cases)} difference wedges.")


def verify_boundary():
    starts = (1, 9, 17, 25, 33, 40)
    inputs = [tuple(range(start, start + 8)) for start in starts]
    factors = [difference_tensor(47, indices) for indices in inputs]
    assert all(t == marked_vertex_tensor(47, indices) for t, indices in zip(factors, inputs))
    for vertex in range(47):
        killed = [i for i, t in enumerate(factors) if not t.face(vertex)]
        assert killed == [i for i, indices in enumerate(inputs) if vertex + 1 in indices]
        assert killed

    downstairs = [factor.face(47) for factor in factors]
    for image, indices in zip(downstairs[:5], inputs[:5]):
        assert image == difference_tensor(46, indices)
    assert downstairs[-1] == interval_tensor(46, tuple(range(39, 47)))

    # One nine-tuple in each factor seen by no other factor. In this
    # 54-axis coordinate the only contributing monomial in the left comb
    # is the six factors in their starting order, with coefficient +1.
    witnesses = []
    for i, factor in enumerate(downstairs):
        witness = next(w for w in factor.entries
                       if all(j == i or w not in t.entries for j, t in enumerate(downstairs)))
        witnesses.append(witness)
    coefficient = 1
    for factor, witness in zip(downstairs, witnesses):
        coefficient *= factor.coefficient(witness)
    assert coefficient == 1
    print("Nonzero entries in the six upstairs factors:", [t.nnz for t in factors])
    print("Nonzero entries in the six downstairs factors:", [t.nnz for t in downstairs])
    print("Last-face sixth factor equals the interval tensor for cuts 39 through 46.")
    print("A 54-axis coordinate of the last-face bracket equals", coefficient, "at", witnesses)


if __name__ == "__main__":
    verify_formula()
    verify_boundary()
