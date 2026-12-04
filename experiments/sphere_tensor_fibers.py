"""Count tensor fibers and check sparse Lie boundary witnesses."""

from collections import Counter, defaultdict
from functools import cache
from itertools import permutations, product
from math import comb, factorial, gcd, prod
from random import Random

from simplicial_tensors.sphere_cuts import cut_word_face


def add(left, right, scale=1):
    out = defaultdict(int, left)
    for word, coefficient in right.items():
        out[word] += scale * coefficient
    return {word: coefficient for word, coefficient in out.items() if coefficient}


def multiply(left, right):
    out = defaultdict(int)
    for a, coef_a in left.items():
        for b, coef_b in right.items():
            out[a + b] += coef_a * coef_b
    return out


def bracket(left, right):
    return add(multiply(left, right), multiply(right, left), -1)


def is_lyndon(word):
    return all(word < word[i:] for i in range(1, len(word)))

@cache
def expand(word):
    if len(word) == 1:
        return {word: 1}
    split = next(i for i in range(1, len(word)) if is_lyndon(word[i:]))
    return bracket(expand(word[:split]), expand(word[split:]))

@cache
def basis(degree, weight):
    return [
        word
        for word in product(range(1, degree + 1), repeat=weight)
        if len(set(word)) == degree and is_lyndon(word)
    ]


def coordinates(polynomial, degree, weight):
    coeffs = {}
    for i, word in enumerate(basis(degree, weight)):
        coefficient = polynomial.get(word, 0)
        if coefficient:
            coeffs[i] = coefficient
            polynomial = add(polynomial, expand(word), -coefficient)
    assert not polynomial
    return coeffs


def face(degree, i, polynomial, normalize):
    out = defaultdict(int)
    for word, coefficient in polynomial.items():
        cuts = tuple((j,) for j in word)
        image = cut_word_face(cuts, degree, i, normalized=normalize)
        if image is not None:
            out[tuple(cut[0] for cut in image)] += coefficient
    return {word: coefficient for word, coefficient in out.items() if coefficient}


def boundary_matrix(degree, weight):
    columns = []
    for word in basis(degree, weight):
        image = {}
        for i in range(degree + 1):
            image = add(image, face(degree, i, expand(word), True), (-1)**i)
        columns.append(coordinates(image, degree - 1, weight))
    return columns


def axpy_mod(row, other, coefficient, prime):
    for key, value in other.items():
        new_value = (row.get(key, 0) + coefficient * value) % prime
        if new_value:
            row[key] = new_value
        else:
            row.pop(key, None)


def search(columns, candidate, nrows, prime):
    rows = [dict() for _ in range(nrows)]
    for j, col in enumerate(columns):
        for i, value in col.items():
            if value % prime:
                rows[i][j] = value % prime
    rng = Random(709)
    best = None
    for _ in range(200):
        active = list(range(nrows))
        rng.shuffle(active)
        pivots = {}
        for i in active:
            boundary_values, support = rows[i].copy(), {i: 1}
            while boundary_values:
                head = min(boundary_values)
                if head not in pivots:
                    pivots[head] = boundary_values, support
                    break
                pivot, witness = pivots[head]
                factor = -boundary_values[head] * pow(pivot[head], -1, prime)
                axpy_mod(boundary_values, pivot, factor, prime)
                axpy_mod(support, witness, factor, prime)
            else:
                response = sum(value * candidate.get(j, 0)
                               for j, value in support.items()) % prime
                if response and (best is None or len(support) < len(best)):
                    scale = pow(response, -1, prime)
                    best = {j: (c * scale) % prime for j, c in support.items()}
    assert best is not None
    assert all(sum(c * col.get(i, 0) for i, c in best.items()) % prime == 0
               for col in columns)
    assert sum(c * candidate.get(i, 0) for i, c in best.items()) % prime == 1
    return best


def field_rank(columns, prime):
    pivots = {}
    for column in columns:
        residual = {i: value % prime for i, value in column.items() if value % prime}
        while residual:
            i = min(residual)
            if i not in pivots:
                pivots[i] = residual
                break
            pivot = pivots[i]
            factor = -residual[i] * pow(pivot[i], -1, prime)
            axpy_mod(residual, pivot, factor, prime)
    return len(pivots)


def check_integral_homology(outgoing, incoming, prime):
    for column in incoming:
        image = defaultdict(int)
        for i, value in column.items():
            for j, coefficient in outgoing[i].items():
                image[j] += value * coefficient
        assert not any(image.values())

    # A unit entry gives a unimodular row/column elimination. Remove unit
    # factors until one column remains, then take its content.
    active = [column.copy() for column in incoming]
    while len(active) > 1:
        j, i, unit = next(
            (j, i, value)
            for j, column in enumerate(active)
            for i, value in column.items()
            if abs(value) == 1
        )
        pivot = active.pop(j)
        pivot.pop(i)
        for column in active:
            factor = -column.pop(i, 0) * unit
            if factor:
                for k, value in pivot.items():
                    coefficient = column.get(k, 0) + factor * value
                    if coefficient:
                        column[k] = coefficient
                    else:
                        column.pop(k, None)
    assert gcd(*active[0].values()) == prime
    assert field_rank(outgoing, 2) == len(outgoing) - len(incoming)
    print("Integral homology Z/" + str(prime))


def roots(degree):
    return [{(1,): 1}] + [{(i,): -1, (i + 1,): 1} for i in range(1, degree)]


def benchmark(degree, weight, prime, cycle):
    assert all(not face(degree, i, cycle, False) for i in range(degree + 1))
    candidates = coordinates(cycle, degree, weight)
    columns = boundary_matrix(degree + 1, weight)
    nrows = len(basis(degree, weight))
    witness = search(columns, candidates, nrows, prime)
    check_integral_homology(boundary_matrix(degree, weight), columns, prime)
    # Verify on the uncompressed alternating boundary of each basis tensor.
    for word in basis(degree + 1, weight):
        src = expand(word)
        image = {}
        for i in range(degree + 2):
            image = add(image, face(degree + 1, i, src, True), (-1)**i)
        value = sum(c * coordinates(image, degree, weight).get(k, 0)
                    for k, c in witness.items())
        assert value % prime == 0
    print(f"weight={weight} prime={prime} rows={nrows} columns={len(columns)} "
          f"support={len(witness)} witness={sorted(witness.items())}", flush=True)


def overlap_multisets(masks, excess, start=0):
    if excess == 0:
        yield ()
        return
    for index in range(start, len(masks)):
        mask = masks[index]
        cost = mask.bit_count() - 1
        if cost <= excess:
            for tail in overlap_multisets(masks, excess - cost, index):
                yield (mask,) + tail


def fibers(factors, cuts_per_factor, length):
    singletons = [1 << i for i in range(factors)]
    masks = [mask for mask in range(1, 1 << factors) if mask.bit_count() > 1]
    for overlaps in overlap_multisets(masks, factors * cuts_per_factor - length):
        counts = Counter(overlaps)
        for mask in singletons:
            counts[mask] = cuts_per_factor - sum(bool(label & mask) for label in overlaps)
        if min(counts.values()) >= 0:
            yield counts


def multinomial(counts):
    return factorial(sum(counts.values())) // prod(factorial(n) for n in counts.values())


def marked_face_count(profile, i, left, right, source_fixed, target_fixed):
    """Count words admitting a specified ordered merge at source gap i."""
    if not left or not right or left & right:
        return 0
    if i in target_fixed and target_fixed[i] != left | right:
        return 0
    fixed = dict(source_fixed)
    assignments = [(i, left), (i + 1, right)]
    assignments.extend((j + (j > i), mask) for j, mask in target_fixed.items() if j != i)
    for position, mask in assignments:
        if fixed.setdefault(position, mask) != mask:
            return 0
    remaining = profile.copy()
    remaining.subtract(fixed.values())
    return multinomial(remaining) if min(remaining.values()) >= 0 else 0


def signed_marked_count(profile, left, right, source_fixed, target_fixed):
    """Sum (-1)^(i+1) times the marked count over all internal faces."""
    length = profile.total()
    breaks = {0, length - 1}
    for j in source_fixed:
        breaks.update((j - 1, j, j + 1))
    for j in target_fixed:
        breaks.update((j, j + 1))
    breaks = sorted(i for i in breaks if 0 <= i < length)
    return sum(
        (-1)**(start + 1) * marked_face_count(
            profile, start, left, right, source_fixed, target_fixed
        )
        for start, end in zip(breaks, breaks[1:])
        if (end - start) % 2
    )


def check_small_marked_counts():
    profile = Counter((1, 1, 2, 2, 4))
    words = set(permutations(profile.elements()))
    source_fixed = {0: 1, 3: 2}
    target_fixed = {0: 1, 1: 3, 3: 4}
    for left, right in ((1, 2), (2, 1), (1, 4), (4, 2)):
        direct = 0
        for i in range(profile.total() - 1):
            count = 0
            for word in words:
                if word[i:i + 2] != (left, right):
                    continue
                if any(word[j] != mask for j, mask in source_fixed.items()):
                    continue
                target = word[:i] + (left | right,) + word[i + 2:]
                if all(target[j] == mask for j, mask in target_fixed.items()):
                    count += 1
            assert count == marked_face_count(profile, i, left, right, source_fixed, target_fixed)
            direct += (-1)**(i + 1) * count
        assert direct == signed_marked_count(profile, left, right, source_fixed, target_fixed)


def covering_word_count(length, cuts):
    """Evaluate the terminating hypergeometric sum by inclusion-exclusion."""
    return sum(
        (-1)**j * comb(length, j) * prod(comb(length - j, r) for r in cuts)
        for j in range(length - max(cuts) + 1)
    )


def check_fiber_counts():
    check_small_marked_counts()
    source_fibers = list(fibers(5, 9, 42))
    target_fibers = list(fibers(5, 9, 41))
    source_size = sum(multinomial(profile) for profile in source_fibers)
    assert len(source_fibers) == 325
    assert source_size == covering_word_count(42, (9,) * 5)
    forward = sum(
        multinomial(profile) * sum(
            x * y for a, x in profile.items() for b, y in profile.items() if a & b == 0
        ) // (42 * 41)
        for profile in source_fibers
    )
    backward = sum(
        multinomial(profile) * sum(n * ((1 << a.bit_count()) - 2) for a, n in profile.items())
        // 41
        for profile in target_fibers
    )
    # For a fixed gap, choose the union of the two disjoint masks and
    # split it into a nonempty left and right part.
    fixed_gap = sum(
        comb(5, size) * (2**size - 2)
        * covering_word_count(40, (8,) * size + (9,) * (5 - size))
        for size in range(2, 6)
    )
    assert forward == backward == fixed_gap

    profile = next(profile for profile in source_fibers if all(profile[i] == 1 for i in (3, 12, 20)))
    source_fixed = {0: 1, 1: 2, 2: 4, 24: 2, 25: 8}
    target_fixed = {0: 3, 1: 4, 16: 1, 17: 16}
    for left, right, expected in ((1, 2, -1089868463933530305024000), (2, 1, 0)):
        total = signed_marked_count(profile, left, right, source_fixed, target_fixed)
        assert total == expected
        assert total == sum(
            (-1)**(i + 1) * marked_face_count(
                profile, i, left, right, source_fixed, target_fixed
            )
            for i in range(41)
        )
    print(f"{len(source_fibers)} profiles, {source_size:,} words")
    print(f"{fixed_gap:,} words admitting a merge at a fixed gap")
    print(f"{41 * fixed_gap:,} pairs of a word and a nonzero internal face")
    print("Signed marked pair (1, 2): -1089868463933530305024000. Reverse pair: 0.")


def local_pair_weight(word):
    """Count the adjacent ordered masks (2,4) and (3,4) in a tensor word."""
    masks = [0] * 3
    for factor, cut in enumerate(word):
        masks[cut - 1] |= 1 << factor
    return sum((left, right) in {(2, 4), (3, 4)} for left, right in zip(masks, masks[1:]))


def check_local_witness(cycle):
    def evaluate(tensor):
        return sum(c * local_pair_weight(word) for word, c in tensor.items()) % 2

    for word in basis(4, 4):
        image = {}
        for i in range(5):
            image = add(image, face(4, i, expand(word), True), (-1)**i)
        assert evaluate(image) == 0
    assert evaluate(cycle) == 1
    print("The two local ordered-pair predicates also detect the weight-four cycle.")


def main():
    check_fiber_counts()
    x = roots(3)
    alpha = bracket(bracket(x[0], x[2]), bracket(x[1], x[2]))
    benchmark(3, 4, 2, alpha)
    check_local_witness(alpha)

    x = roots(5)
    alpha = {}
    for i, j, k, l, sign in (
        (0, 1, 2, 3, 1), (0, 2, 1, 3, -1), (0, 3, 1, 2, 1),
        (1, 2, 0, 3, 1), (1, 3, 0, 2, -1), (2, 3, 0, 1, 1),
    ):
        term = bracket(
            bracket(bracket(x[i], x[4]), bracket(x[j], x[4])),
            bracket(x[k], x[l]),
        )
        alpha = add(alpha, term, sign)
    benchmark(5, 6, 3, alpha)


if __name__ == "__main__":
    main()
