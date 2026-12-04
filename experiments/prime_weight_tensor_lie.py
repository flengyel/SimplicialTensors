"""Compute the weight-five Lie homology at five from the cyclic Sylow subgroup."""

from itertools import permutations


PRIME = 5
LABELS = tuple(range(PRIME))
COMBS = tuple(permutations(LABELS[1:]))
SIZE = len(COMBS)
UNIT_VECTORS = tuple(tuple(int(i == j) for i in range(SIZE)) for j in range(SIZE))


def combination(left, right, scale):
    return tuple((a + scale * b) % PRIME for a, b in zip(left, right))


def apply(matrix, vector):
    return tuple(sum(column[i] * a for column, a in zip(matrix, vector)) % PRIME
                 for i in range(SIZE))


def eliminate(columns):
    """Return the rank and a basis of the kernel over F_5."""
    pivots = {}
    kernel = []
    for column, unit in zip(columns, UNIT_VECTORS):
        relation = unit
        while any(column):
            i = next(i for i, value in enumerate(column) if value)
            if i not in pivots:
                pivots[i] = column, relation
                break
            pivot, previous = pivots[i]
            factor = -column[i] * pow(pivot[i], -1, PRIME)
            column = combination(column, pivot, factor)
            relation = combination(relation, previous, factor)
        else:
            kernel.append(relation)
    return len(pivots), kernel


def rank(columns):
    # This wrapper also accepts more than SIZE columns.
    bases = {}
    for column in columns:
        while any(column):
            i = next(i for i, value in enumerate(column) if value)
            if i not in bases:
                bases[i] = column
                break
            pivot = bases[i]
            column = combination(column, pivot, -column[i] * pow(pivot[i], -1, PRIME))
    return len(bases)


def comb_expansion(order):
    terms = {(order[0],): 1}
    for j in order[1:]:
        terms = ({word + (j,): c for word, c in terms.items()}
                 | {(j,) + word: -c for word, c in terms.items()})
    return terms


def permutation_matrix(permutation, twist):
    columns = []
    for suffix in COMBS:
        order = tuple(permutation[i] for i in (0,) + suffix)
        terms = comb_expansion(order)
        columns.append(tuple(twist * terms.get((0,) + key, 0) % PRIME for key in COMBS))
    return tuple(columns)


def cyclic_matrices():
    shift = permutation_matrix(tuple((i + 1) % PRIME for i in LABELS), 1)
    scale = permutation_matrix(tuple(2 * i % PRIME for i in LABELS), -1)
    delta = tuple(combination(col, unit, -1) for col, unit in zip(shift, UNIT_VECTORS))
    norm = []
    for unit in UNIT_VECTORS:
        v = apply(shift, unit)
        total = unit
        for _ in range(PRIME - 1):
            total = combination(total, v, 1)
            v = apply(shift, v)
        assert v == unit
        norm.append(total)

        v = unit
        for _ in range(4):
            v = apply(scale, v)
        assert v == unit
        assert apply(scale, apply(shift, unit)) == apply(shift, apply(shift, apply(scale, unit)))
    return delta, tuple(norm), scale


def cohomology_dimensions(limit):
    delta, norm, scale = cyclic_matrices()
    rank_delta, kernel_delta = eliminate(delta)
    rank_norm, kernel_norm = eliminate(norm)
    assert (rank_delta, rank_norm) == (19, 4)
    assert all(not any(apply(delta, v)) for v in norm)
    assert all(not any(apply(norm, v)) for v in delta)
    # In degree zero use invariants under S_5 itself. The cyclic shift
    # and the transposition of 0 and 1 generate S_5.
    swap = permutation_matrix((1, 0, 2, 3, 4), -1)
    dimensions = [len(kernel_delta) - rank(
        combination(v, apply(swap, v), -1) for v in kernel_delta
    )]
    for e in range(1, limit + 1):
        kernel = kernel_norm if e % 2 else kernel_delta
        image = delta if e % 2 else norm
        image_rank = rank_delta if e % 2 else rank_norm
        scalar = pow(3, (e + 1) // 2, PRIME)
        shifted = [combination(v, apply(scale, v), -scalar) for v in kernel]
        # Take the kernel of 1 minus the normalizer action on ker / im.
        dimensions.append(len(kernel) - rank([*image, *shifted]))
        assert len(kernel) - image_rank == 1
    return dimensions


def main():
    max_e = 34
    dimensions = cohomology_dimensions(max_e)
    assert dimensions[:9] == [0, 0, 0, 0, 1, 1, 0, 0, 0]
    assert all(dimensions[e] == dimensions[e - 8] for e in range(9, max_e + 1))

    # Positive-degree integral cohomology is killed by 5. The mod-5
    # coefficient sequence recovers its dimensions from the previous degree.
    integral = [0]
    for dim in dimensions[:-1]:
        integral.append(dim - integral[-1])
    assert all(dim in (0, 1) for dim in integral)
    assert [45 - e for e, dim in enumerate(integral) if dim] == [40, 32, 24, 16]
    print(f"Lie module dimension: {SIZE}")
    print("H_q(N L^5(A)) at five, 11 <= q <= 45")
    print("Z/5 in degrees 16, 24, 32, 40; zero in the other degrees.")


if __name__ == "__main__":
    main()
