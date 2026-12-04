"""Check the integral commutator shuffle for the identity of S^(r+1).

Use exterior brackets [A, B] with A < B as coordinates in the quadratic
Lie group. In degree 2r the r-cut sets A and B must be complementary.
In degree 2r-1 they overlap at one position.
"""
from argparse import ArgumentParser
from collections import defaultdict, deque
from itertools import combinations
from math import comb

from simplicial_tensors.sphere_cuts import normalized_word_boundary


def shuffle_sign(first):
    """Sign of the shuffle putting these positions in the first block."""
    return (-1) ** sum(position - i for i, position in enumerate(first, 1))


def integral_kernel(rows, size):
    """Solve the two-term boundary equations over Z, fixing coordinate zero to 1."""
    neighbors = [[] for _ in range(size)]
    for terms in rows.values():
        assert len(terms) == 2
        (i, a), (j, b) = terms
        assert i != j and abs(a) == abs(b) == 1
        # a*x[i] + b*x[j] = 0.
        sign = -a * b
        neighbors[i].append((j, sign))
        neighbors[j].append((i, sign))

    signs = {0: 1}
    queue = deque(signs)
    consistent = True
    while queue:
        i = queue.popleft()
        for j, sign in neighbors[i]:
            candidate = sign * signs[i]
            if j not in signs:
                signs[j] = candidate
                queue.append(j)
            elif signs[j] != candidate:
                consistent = False
    assert len(signs) == size
    # In a connected component, a contradictory sign forces 2*x[0] = 0.
    return [signs[i] for i in range(size)] if consistent else []


def check_square(r):
    if r < 2:
        raise ValueError("choose r >= 2")
    n = 2 * r
    positions = set(range(1, n + 1))
    rows = defaultdict(list)
    square = []
    # The first member of the lexicographically oriented pair contains cut 1.
    for tail in combinations(range(2, n + 1), r - 1):
        left = (1, *tail)
        right = tuple(sorted(positions.difference(left)))
        column = len(square)
        square.append(shuffle_sign(left) - shuffle_sign(right))
        # Antisymmetry gives the bracket boundary from one ordered tensor call.
        for (a, b), coefficient in normalized_word_boundary((left, right), n).items():
            assert len(set(a).intersection(b)) == 1  # This face dies in Q_1.
            row, orientation = ((a, b), 1) if a < b else ((b, a), -1)
            rows[row].append((column, orientation * coefficient))

    dimension = comb(n, r) // 2
    # Choose the shared position, then one of the two complementary remainders.
    target_dimension = (n - 1) * comb(n - 2, r - 1) // 2
    assert len(square) == dimension and len(rows) == target_dimension
    assert all(sum(square[i] * value for i, value in terms) == 0
               for terms in rows.values())
    generator = integral_kernel(rows, dimension)
    if r % 2:
        assert square == [2 * value for value in generator]
    else:
        assert not generator and not any(square)

    return dimension, target_dimension, int(bool(generator)), sum(map(bool, square)), square[0]


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("r", nargs="*", type=int, default=[2, 3, 4, 5, 7])
    print("r  columns  target_rows  full_kernel_rank  nonzero_square_coordinates  first_coefficient")
    for r in parser.parse_args().r:
        print(r, *check_square(r), sep="  ")
