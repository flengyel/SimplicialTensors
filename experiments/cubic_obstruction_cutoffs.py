"""Count normalized weight-nine Lyndon brackets by pair count in degree ten of S^4."""
from collections import Counter
from itertools import combinations, product
from math import comb, factorial

from simplicial_tensors.sphere_cuts import cut_word_face
from sphere_fiber_filtration import cut_pair_count
from sphere_tensor_fibers import is_lyndon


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


def main():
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
