"""Gaussian inverse-face counts and an integral lift of the cubic shuffle at three."""
from collections import Counter, defaultdict
from functools import cache
from itertools import combinations, product
from math import comb, factorial

from odd_cubic_cutoffs import basis, boundary, dual_values, pairing, prepend_cut, seed_chains
from simplicial_tensors.sphere_cuts import normalized_word_boundary


def cut_words(r, degree, weight):
    """Ordered tensor basis modulo common degeneracies."""
    for word in product(combinations(range(1, degree + 1), r), repeat=weight):
        if len(set().union(*word)) == degree:
            yield word


def ordered_fibers(word, degree):
    return [tuple(i for i, cuts in enumerate(word) if j in cuts)
            for j in range(1, degree + 1)]


def inversions(fibers):
    """Count inversions after concatenating each block in increasing label order."""
    seen = Counter()
    count = 0
    for block in fibers:
        count += sum(n for x, n in seen.items() for b in block if x > b)
        seen.update(block)
    return count


@cache
def gaussian_binomial(n, s):
    """Coefficients of the Gaussian binomial in ascending powers."""
    if s == 0 or s == n:
        return (1,)
    left = gaussian_binomial(n - 1, s)
    right = gaussian_binomial(n - 1, s - 1)
    offset = n - s
    coefficients = [0] * max(len(left), offset + len(right))
    for i, value in enumerate(left):
        coefficients[i] += value
    for i, value in enumerate(right, offset):
        coefficients[i] += value
    return tuple(coefficients)


@cache
def split_polynomial(n):
    counts = Counter()
    for s in range(1, n):
        for exponent, value in enumerate(gaussian_binomial(n, s)):
            counts[exponent] += value
    return counts


def signed_coefficient(fibers):
    """Coefficient of one target in the boundary of the weighted source sum."""
    answer = Counter()
    shift = inversions(fibers)
    for face, block in enumerate(fibers, 1):
        for exponent, value in split_polynomial(len(block)).items():
            answer[shift + exponent] += (-1)**face * value
    return {i: c for i, c in answer.items() if c}


def stirling_word_count(r, weight, degree):
    """Newton coefficient of binom(x,r)^weight via both Stirling basis changes."""
    falling = [1]
    for root in range(r):
        result = [0] * (len(falling) + 1)
        for i, value in enumerate(falling):
            result[i] -= root * value
            result[i + 1] += value
        falling = result
    expanded = [1]
    for _ in range(weight):
        result = [0] * (len(expanded) + r)
        for i, left in enumerate(expanded):
            for j, right in enumerate(falling):
                result[i + j] += left * right
        expanded = result
    second_kind = [1] + [0] * degree
    count = 0
    for value in expanded:
        count += value * second_kind[degree]
        second_kind = [0] + [second_kind[k - 1] + k * second_kind[k]
                             for k in range(1, degree + 1)]
    count, remainder = divmod(count * factorial(degree), factorial(r)**weight)
    assert remainder == 0
    return count


def check_summed_boundary(r, degree):
    """Construct every signed column independently using the tensor library."""
    actual = defaultdict(Counter)
    source_count = 0
    for word in cut_words(r, degree, 3):
        exponent = inversions(ordered_fibers(word, degree))
        for target, value in normalized_word_boundary(word, degree).items():
            actual[target][exponent] += value
        source_count += 1
    assert source_count == stirling_word_count(r, 3, degree)

    distribution = Counter()
    for word in cut_words(r, degree - 1, 3):
        expected = signed_coefficient(ordered_fibers(word, degree - 1))
        assert expected == {i: c for i, c in actual[word].items() if c}
        value = sum(c * (-1)**i for i, c in expected.items())
        distribution[abs(value)] += 1
    target_count = sum(distribution.values())
    assert target_count == stirling_word_count(r, 3, degree - 1)
    print(f'S^{r}, tensor d{degree}: {source_count} sources, {target_count} targets; '
          f'absolute coefficients at -1: {dict(sorted(distribution.items()))}')


def cubic_shuffle_lift(r):
    """Integral Lyndon coefficients lifting the signed top shuffle modulo three."""
    if r < 2 or r % 2:
        raise ValueError('the six permutations must have the same sign: choose even r >= 2')
    degree = 3 * r
    positions = set(range(1, degree + 1))
    chain = {}
    for tail in combinations(range(2, degree + 1), r - 1):
        a = (1, *tail)
        rest = sorted(positions.difference(a))
        for b_tail in combinations(rest[1:], r - 1):
            b = (rest[0], *b_tail)
            c = tuple(sorted(positions.difference(a, b)))
            sign = (-1)**inversions(ordered_fibers((a, b, c), degree))
            chain[a, b, c] = sign
            chain[a, c, b] = -sign
    return chain


def cubic_bockstein(r):
    """Compute the boundary of the lift; verify the independent support and signs."""
    degree = 3 * r
    lift = cubic_shuffle_lift(r)
    triple = boundary(lift, degree)
    cycle = {}
    for word, value in triple.items():
        a, b, c = word
        assert a < b < c and a[0] < b[0] == c[0]
        sign = (-1)**(b[0] + inversions(ordered_fibers(word, degree - 1)))
        assert value == 3 * sign
        cycle[word] = sign
    assert len(cycle) == comb(2*r - 2, r - 1) * comb(3*r - 2, r - 1) // 2
    assert not boundary(cycle, degree - 1)
    print(f'S^{r}, cubic d{degree}: {len(lift)} integral lift terms; '
          f'{len(cycle)} Bockstein terms, signs {dict(sorted(Counter(cycle.values()).items()))}')
    return lift, cycle


def check_transferred_seed():
    """Check the four-term seed against each previously verified sphere detector."""
    lift, cycle = cubic_bockstein(2)
    previous_lift, previous_cycle = seed_chains()
    for r in (2, 3, 4):
        degree = r + 3
        if r > 2:
            lift = prepend_cut(lift, 1)
            cycle = prepend_cut(cycle, -1)
            previous_lift = prepend_cut(previous_lift, 1)
            previous_cycle = prepend_cut(previous_cycle, -1)
        # Their sum is divisible by three already on chains, so these two
        # Bocksteins differ by sign and an explicit integral boundary.
        assert lift.keys() == previous_lift.keys()
        sums = {w: value + previous_lift[w] for w, value in lift.items()}
        assert all(value % 3 == 0 for value in sums.values())
        correction = {w: value // 3 for w, value in sums.items() if value}
        difference = Counter(cycle)
        difference.update(previous_cycle)
        assert boundary(correction, degree + 1) == {w: c for w, c in difference.items() if c}
        assert boundary(lift, degree + 1) == {w: 3*c for w, c in cycle.items()}
        assert not boundary(cycle, degree)
        rows = basis(r, degree)
        h = {rows[i]: value for i, value in dual_values(r).items()}
        evaluation = pairing(h, cycle)
        assert evaluation == {2: 1, 3: 2, 4: 1}[r]
        print(f'pi_{degree + 1}(S^{r + 1}): {len(cycle)} cubic terms, h(z)={evaluation} mod 3')


def main():
    check_summed_boundary(3, 7)
    check_summed_boundary(4, 8)
    check_transferred_seed()
    cubic_bockstein(4)


if __name__ == '__main__':
    main()
