"""Check the shuffle data for the full, integral weight-256 Lie Bockstein."""

from itertools import combinations
from math import comb, prod

from sympy import Matrix

from baer_double_cut_probe import lift_coefficient, shuffle_coefficient
from baer_species_coordinates import merged_shuffle_coordinate
from baer_species_higher_targets import singleton_splits
from baer_integral_lambda import admissible, d1
from simplicial_tensors.sphere_cuts import normalized_word_boundary


def complementary_shuffles(size):
    cuts = tuple(range(1, 2 * size + 1))
    for left in combinations(cuts, size):
        right = tuple(i for i in cuts if i not in left)
        yield (left, right), shuffle_coefficient(left, right)


def quadratic_control():
    """Full integral boundary from degree four to three of L² A₂."""
    # Use [a,b] with a<b as exterior-square basis. Its coefficient in any
    # Lie chain is the coefficient of the ordered tensor word (a,b).
    lifts = [(word, s) for word, s in complementary_shuffles(2) if word[0] < word[1]]
    rows = list(combinations(combinations(range(1, 4), 2), 2))
    boundary = Matrix.zeros(len(rows), len(lifts))
    for j, ((a, b), _) in enumerate(lifts):
        forward = normalized_word_boundary((a, b), 4)
        reverse = normalized_word_boundary((b, a), 4)
        for i, word in enumerate(rows):
            boundary[i, j] = forward.get(word, 0) - reverse.get(word, 0)
    y = Matrix([s for _, s in lifts])
    twice_z = boundary * y
    assert abs(boundary.det()) == 2 and all(value % 2 == 0 for value in twice_z)
    assert boundary.inv() * (twice_z / 2) == y / 2 and all(abs(s) == 1 for s in y)
    print(f'L² A₂ control: determinant {boundary.det()}, unique rational filling {tuple(y / 2)}.')


def check_integral_substitution():
    """The full degree-18 top shuffle used for the initial substitution."""
    signs = {sum(1 << (i - 1) for i in left): sign
             for (left, _), sign in complementary_shuffles(9)}
    assert len(signs) == comb(18, 9)
    assert all(signs[((1 << 18) - 1) ^ mask] == -sign for mask, sign in signs.items())
    # Merging adjacent cuts on different sides identifies exactly the two
    # orders 01 and 10. A merge on the same side kills that factor.
    pairs = 0
    for j in range(17):
        for mask, sign in signs.items():
            if ((mask >> j) & 3) == 1:
                assert signs[mask ^ (3 << j)] == -sign
                pairs += 1
    assert pairs == 17 * comb(16, 8)
    print(f'Integral top shuffle on A₉: {len(signs):,} ordered coefficients, '
          f'{pairs:,} cancelling face pairs.')


def check_full_cycle():
    indices = (18, 2, 1, 1, 1, 1, 2)
    target, stages = merged_shuffle_coordinate(9, 43, indices)
    assert stages == [(9, 0), (18, 0), (2, 34), (1, 37), (1, 38), (1, 39), (1, 40), (2, 40)]
    assert 2 ** len(stages) == 256 and 18 + sum(indices) == 44
    # Check the signed substitution on both parents of the actual merged
    # coordinate. Contract each consecutive quadratic pair to its source letter.
    terms = []
    for face, parent in singleton_splits(target, 43, 70186):
        pairs = list(zip(parent[::2], parent[1::2]))
        assert all(set(a).isdisjoint(b) for a, b in pairs)
        letters = [tuple(sorted(a + b)) for a, b in pairs]
        sign = prod(shuffle_coefficient(a, b) for a, b in pairs)
        value = sign * lift_coefficient(letters, stages[1:], 44)
        assert value == lift_coefficient(parent, stages, 44)
        terms.append((-1)**face * value)
    assert terms == [1, 1]

    # Mikhailov, Prop. 5.1: positive words index the mod-two basis.
    # Exactly the odd-ending words span the image of integral reduction.
    words = {w for w in admissible(44 - 18, 7, 18) if all(w)}
    image = {w for w in words if w[-1] % 2}
    assert indices in words and indices not in image
    count_next = sum(w[-1] % 2 for w in admissible(43 - 18, 7, 18) if all(w))
    assert (len(words), len(image), len(words - image), count_next) == (15553, 8632, 6921, 6921)
    print(f'Degree 44 on A₁₈: {len(words):,} basis words, {len(image):,} in the integral image; '
          f'the coefficient at {indices} vanishes on that image.')


def check_sphere_differential():
    # The prefix has an integral lift, so the last quadratic Bockstein
    # replaces its final 2 by 1. Substitution of α₉ supplies the first 9.
    word = (9, 18, 2, 1, 1, 1, 1, 1)
    witness = (9, 17, 1, 1, 1, 1, 1, 1, 1)
    output = d1(word)
    assert sum(word) == 34 and len(output) == 14 and witness in output
    hopf_image = {w[1:] for w in output if w[0] == 9}
    assert hopf_image == d1(word[1:]) and witness[1:] in hopf_image
    # A combination containing this word can have zero differential.
    combination = d1((9, 18, 4, 1, 1, 1, 1))
    assert word in combination
    twice = set()
    for term in combination:
        twice.symmetric_difference_update(d1(term))
    assert not twice
    print(f'First sphere differential: {len(output)} terms, coefficient 1 at {witness}.')


if __name__ == '__main__':
    quadratic_control()
    check_integral_substitution()
    check_full_cycle()
    check_sphere_differential()
