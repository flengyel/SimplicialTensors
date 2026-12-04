"""Check the integral shuffle Bockstein in degrees 5 and 9 of the Lie powers of the simplicial 2-sphere."""
import argparse
from collections import Counter, defaultdict
from itertools import combinations, permutations
from math import comb, factorial

from cut_pair_lie_benchmark import lyndon_coordinates
from odd_cubic_cutoffs import basis, dual_values
from simplicial_tensors.sphere_cuts import normalized_word_boundary


def matchings(positions):
    """Increasing lists of unordered pairs partitioning the given positions."""
    if not positions:
        yield ()
        return
    first = positions[0]
    for index in range(1, len(positions)):
        for rest in matchings(positions[1:index] + positions[index + 1:]):
            yield ((first, positions[index]),) + rest


def orientation(pairs):
    flattened = tuple(j for pair in pairs for j in pair)
    return (-1)**sum(a > b for i, a in enumerate(flattened) for b in flattened[i + 1:])


def right_comb(word):
    """Expand [x_1,[x_2,...,[x_{p-1},x_p]...]] in ordered tensors."""
    expansion = {(word[-1],): 1}
    for letter in reversed(word[:-1]):
        output = Counter()
        for term, c in expansion.items():
            output[(letter,) + term] += c
            output[term + (letter,)] -= c
        expansion = output
    return expansion


def comb_data(p):
    orders = list(permutations(range(p)))
    combs = {order: right_comb(order) for order in orders if order[-1] == p-1}
    total = Counter()
    for comb_terms in combs.values():
        total.update(comb_terms)
    place = [(-1)**(p-j-1) * comb(p-1, j) for j in range(p)]
    assert all(value % p == 1 for value in place)
    assert all(total[order] == place[order.index(p-1)] for order in orders)
    return orders, combs, place


def top_boundary_groups(p):
    """Group ∂y by its multiset of letters and the image of the largest source letter."""
    boundary = defaultdict(Counter)
    top_count = 0
    for pairs in matchings(tuple(range(1, 2*p + 1))):
        top_count += 1
        sign = orientation(pairs)
        for image, value in normalized_word_boundary(pairs, 2*p).items():
            target = tuple(sorted(image))
            distinguished = target.index(image[-1])
            boundary[target][distinguished] += sign * value
    return top_count, boundary


def lie_coordinates(chain, combs):
    # In a right comb with fixed last letter, only the leading tensor word
    # ends in this letter. Its coefficient in any Lie chain is the coordinate.
    coordinates = {order: chain[order] for order in combs if chain.get(order)}
    rebuilt = Counter()
    for order, value in coordinates.items():
        for word, c in combs[order].items():
            rebuilt[word] += value * c
    assert all(rebuilt[order] == chain.get(order, 0) for order in set(chain) | set(rebuilt))
    return coordinates


def direct_boundary(p, orders, combs):
    """Take each ordered tensor boundary separately, indexing outputs by small integers."""
    degree = 2 * p
    letter_ids = {letter: i for i, letter in enumerate(combinations(range(1, degree), 2))}

    def index(word):
        code = 0
        for letter in word:
            code = len(letter_ids) * code + letter_ids[letter]
        return code

    unweighted = Counter()
    for terms in combs.values():
        unweighted.update(terms)
    values = Counter()
    count = 0
    for pairs in matchings(tuple(range(1, degree + 1))):
        sign = orientation(pairs)
        for order in orders:
            word = tuple(pairs[i] for i in order)
            scalar = sign * unweighted[order]
            for target, c in normalized_word_boundary(word, degree).items():
                values[index(target)] += scalar * c
            count += 1
    return {key: c for key, c in values.items() if c}, index, count


def bockstein(p, full=False):
    orders, combs, place = comb_data(p)
    top_count, groups = top_boundary_groups(p)
    total = Counter()
    second_boundary = Counter()
    cubic_tensor = Counter()
    if full:
        remaining, index, columns = direct_boundary(p, orders, combs)
    for target, multiplicities in groups.items():
        assert len(set(target)) == p
        assert sum(multiplicities.values()) == 0  # ∂ of the undecorated shuffle
        if not any(multiplicities.values()):
            continue
        z = {}
        for order in orders:
            value = sum(n * place[order.index(a)] for a, n in multiplicities.items())
            assert value % p == 0
            if value:
                z[order] = value // p
        if full:
            for order, c in z.items():
                assert remaining.pop(index(tuple(target[i] for i in order))) == p * c
        coordinates = lie_coordinates(z, combs)
        if p == 3:
            cubic_tensor.update({tuple(target[i] for i in order): c for order, c in z.items()})
        total['targets'] += bool(z)
        total['tensors'] += len(z)
        total['combs'] += len(coordinates)
        total['unit_tensors'] += sum(abs(c) == 1 for c in z.values())
        for face, sign in normalized_word_boundary(target, 2*p-1).items():
            for order, c in z.items():
                second_boundary[tuple(face[i] for i in order)] += sign * c
    if full:
        assert not remaining and columns == top_count * factorial(p)
        print(f'  All {columns:,} ordered top boundaries agree with the grouped calculation.')
    assert not any(second_boundary.values())
    if p == 3:
        cubic_lyndon = lyndon_coordinates(cubic_tensor)
        cubic_basis = basis(2, 5)
        total['dual'] = sum(c * cubic_lyndon.get(cubic_basis[i], 0)
                            for i, c in dual_values(2).items()) % 3
        assert total['dual'] in (1, 2)
    return top_count, len(groups), total


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--full', action='store_true', help='also check each ordered source directly')
    args = parser.parse_args()
    for p in (3, 5):
        top, targets, support = bockstein(p, args.full)
        expected = {3: (15, 30, 4, 16, 4), 5: (945, 3780, 192, 18432, 3456)}
        assert (top, targets, support['targets'], support['tensors'], support['combs']) == expected[p]
        assert top * 2**p * factorial(p) == factorial(2*p)
        print(f'p={p}: {top} matchings, {top*factorial(p)} ordered top tensors, '
              f'{targets} target multisets')
        print(f'  z supported on {support["targets"]} multisets, {support["tensors"]} ordered '
              f'tensors ({support["unit_tensors"]} with unit coefficient), '
              f'{support["combs"]} integral right combs. ∂z=0.')
        if p == 3:
            print(f'  Pairing with the stored cubic detector = {support["dual"]} modulo 3.')


if __name__ == '__main__':
    main()
