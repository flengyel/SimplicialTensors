"""Count normalized weight-nine Lyndon brackets by pair count in degree ten of S^4."""
from collections import Counter
from itertools import combinations, product
from math import comb, factorial

from simplicial_tensors.sphere_cuts import cut_word_face, normalized_word_boundary
from sphere_fiber_filtration import cut_pair_count
from sphere_tensor_fibers import bracket, expand, field_rank, is_lyndon


def add_letter(histogram, cuts):
    """Distribute the distinct cuts of the new letter over occupancy classes."""
    chosen = []

    def distribute(i, remaining, ways):
        if remaining == 0:
            result = list(histogram) + [0]
            for size, count in enumerate(chosen):
                result[size] -= count
                result[size + 1] += count
            yield tuple(result), ways
        elif i < len(histogram):
            for take in range(min(remaining, histogram[i]) + 1):
                chosen.append(take)
                yield from distribute(i + 1, remaining - take, ways * comb(histogram[i], take))
                chosen.pop()

    yield from distribute(0, cuts, 1)


def ordered_census(r, degree, weight):
    """Count words of labeled r-subsets on a fixed union, keyed by the pair count."""
    states = {(degree,): 1}
    for _ in range(weight):
        following = Counter()
        for histogram, words in states.items():
            for target, ways in add_letter(histogram, r):
                following[target] += words * ways
        states = following
    result = Counter()
    for histogram, words in states.items():
        if histogram[0] == 0:
            charge = sum(count * comb(size, 2) for size, count in enumerate(histogram))
            result[charge] += words
    inclusion_exclusion = sum((-1)**(degree-k) * comb(degree, k) * comb(k, r)**weight
                              for k in range(degree + 1))
    assert sum(result.values()) == inclusion_exclusion
    return result


def ninth_power_census(r, degree):
    ordered = ordered_census(r, degree, 9)
    thirds = ordered_census(r, degree, 3)
    primitive = ordered.copy()
    # Repeating a triple of letters three times replaces m_j by 3*m_j.
    for charge, count in thirds.items():
        primitive[9*charge + 9*r] -= count
    assert all(value >= 0 and value % 9 == 0 for value in primitive.values())
    return ordered, Counter({k: value // 9 for k, value in primitive.items() if value})


def direct_check(r, degree):
    words = Counter()
    brackets = Counter()
    faces = 0
    for word in product(combinations(range(1, degree + 1), r), repeat=9):
        occupancy = Counter(x for letter in word for x in letter)
        if len(occupancy) != degree:
            continue
        level = cut_pair_count(word)
        words[level] += 1
        if is_lyndon(word):
            brackets[level] += 1
        for i in range(1, degree):
            target = cut_word_face(word, degree, i, normalized=True)
            if target is not None:
                faces += 1
                assert cut_pair_count(target) == level + occupancy[i]*occupancy[i+1]
    assert faces
    assert (words, brackets) == ninth_power_census(r, degree)


def strictly_raising_split(sizes):
    """Find adjacent split sizes whose remerge has uniquely least pair increment."""
    if min(sizes) >= 2:
        index = sizes.index(min(sizes))
        return index, 1
    for index, size in enumerate(sizes):
        for left in range(1, size):
            right = size - left
            lifted = sizes[:index] + (left, right) + sizes[index + 1:]
            if all(j == index or a*b > left*right
                   for j, (a, b) in enumerate(zip(lifted, lifted[1:]))):
                return index, left
    return None


def minimum_pairs(incidences, positions):
    q, remainder = divmod(incidences, positions)
    return (positions - remainder)*comb(q, 2) + remainder*comb(q + 1, 2)


def singleton_profiles(incidences, degree, weight, level):
    """Ordered positive occupancies with a singleton and given pair count."""
    def visit(remaining, slots, budget, prefix):
        if slots == 0:
            if remaining == 0 and budget == 0 and 1 in prefix:
                yield prefix
            return
        if not slots <= remaining <= slots*weight or budget < minimum_pairs(remaining, slots):
            return
        for size in range(1, min(remaining - slots + 1, weight) + 1):
            yield from visit(remaining - size, slots - 1, budget - comb(size, 2),
                             prefix + (size,))

    yield from visit(incidences, degree, level, ())


def first_unresolved_size(r, degree, weight):
    incidences = r*weight
    level = minimum_pairs(incidences - 1, degree - 1)
    while level <= degree*comb(weight, 2):
        for profile in singleton_profiles(incidences, degree, weight, level):
            if strictly_raising_split(profile) is None:
                return level, profile
        level += 1
    raise ValueError("All normalized occupancies passed the strict split test.")


def lift_bracketing(word, lifted):
    """Use the target's standard bracketing, allowing repeated leaves to split differently."""
    if len(word) == 1:
        return {lifted: 1}
    index = next(i for i in range(1, len(word)) if is_lyndon(word[i:]))
    return bracket(lift_bracketing(word[:index], lifted[:index]),
                   lift_bracketing(word[index:], lifted[index:]))


def verify_integral_pivot(word, degree, split=None):
    assert is_lyndon(word)
    occupancy = Counter(x for cuts in word for x in cuts)
    sizes = tuple(occupancy[j] for j in range(1, degree + 1))
    index, left = split if split is not None else strictly_raising_split(sizes)
    assert 0 < left < sizes[index]
    column = index + 1
    selected = {i for i, letter in enumerate(word) if column in letter}
    first = set(sorted(selected)[:left])
    lifted = tuple(tuple(x + (x > column or (x == column and i not in first)) for x in letter)
                   for i, letter in enumerate(word))
    source = lift_bracketing(word, lifted)
    level = cut_pair_count(word)
    image = Counter()
    for term, coefficient in source.items():
        for target, value in normalized_word_boundary(term, degree + 1).items():
            if cut_pair_count(target) <= level:
                image[target] += coefficient * value
    assert {w: c for w, c in image.items() if c} == {
        w: (-1)**column * c for w, c in expand(word).items()
    }
    return any(word[i] == word[j] and lifted[i] != lifted[j]
               for i in first for j in selected - first)


def check_splits():
    balanced = [tuple(sorted((4*i + j) % 10 + 1 for j in range(4))) for i in range(9)]
    near = balanced.copy()
    near[1] = (5, 6, 8, 9)  # Move one incidence between columns of size three.
    for word, level in ((balanced, 48), (near, 49)):
        target = tuple(sorted(word))
        assert cut_pair_count(target) == level
        repeated = verify_integral_pivot(target, 10)
        if level == 48:
            assert repeated
            counts = Counter(j for letter in target for j in letter)
            column = next(j for j in range(1, 11) if counts[j] == 4)
            verify_integral_pivot(target, 10, (column - 1, 2))

    # Compare integral pivots with the independent full mod-three boundary matrix.
    from cut_pair_lie_benchmark import basis, full_column
    target_basis = basis(3, weight=4, cutoff=9)
    for word in target_basis:
        verify_integral_pivot(word, 3)
    index = {word: i for i, word in enumerate(target_basis)}
    columns = []
    for word in basis(4, weight=4):
        image = full_column(word, 4)
        columns.append({index[w]: c for w, c in image.items() if w in index})
    rank = field_rank(columns, 3)
    assert rank == len(target_basis)
    print(f'Two-cut control: {len(columns)} source brackets, {len(target_basis)} target '
          f'brackets through ν=8, mod-3 rank {rank}, each integral pivot verified.')

    level, witness = first_unresolved_size(4, 10, 9)
    assert level == 51
    print(f'Weight nine: every ordered profile below ν={level} has a strict split. '
          f'The first profile without one is {witness}.')


def main():
    check_splits()
    direct_check(1, 3)
    direct_check(2, 3)
    ordered, lyndon = ninth_power_census(4, 10)
    assert (min(lyndon), max(lyndon)) == (48, 111)
    # At the maximum every letter has three common cuts and one further cut.
    assert ordered[111] == comb(10, 3) * 7 * factorial(9) // factorial(3)
    print(f'Ordered words: {sum(ordered.values()):,}; Lyndon brackets: {sum(lyndon.values()):,}.')
    for charge in (48, 111):
        print(f'ν={charge}: {ordered[charge]:,} ordered words, {lyndon[charge]:,} Lyndon brackets.')
    print('ν  Normalized Lyndon brackets')
    for charge, count in sorted(lyndon.items()):
        print(f'{charge}  {count}')


if __name__ == '__main__':
    main()
