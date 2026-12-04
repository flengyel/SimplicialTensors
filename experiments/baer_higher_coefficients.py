"""Integral Bockstein representatives and finite-coefficient bounds in Baer's stems."""
from collections import Counter
from math import comb

from baer_double_cut_probe import (
    balanced_bracket, face_preimages, lift_coefficient, split_in_halves,
)
from baer_integral_lambda import check_complex
from cut_gaussian_boundaries import gaussian_binomial, ordered_fibers
from filtered_sphere_fibers import commutator, magnus_coefficients, product
from sphere_fiber_filtration import cut_pair_count
from two_primary_cut_bounds import normalized_extrema


def allowable_lifts(dimension, weight, degree):
    """Even-ending sequences in degree degree+1 with their suspension pair counts."""
    def extend(slots, limit, remaining, prefix, pairs):
        if slots == 1:
            if remaining == 0 and prefix[-1] % 2 == 0:
                yield pairs, prefix
            return
        for index in range(1, min(limit, remaining) + 1):
            yield from extend(slots // 2, 2 * index, remaining - index,
                              prefix + (index,), pairs + comb(slots, 2) * (limit - index))

    return sorted(extend(weight, dimension, degree + 1 - dimension, (), 0))


def shuffle_stages(r, indices):
    # An odd sphere contributes the integral complementary bracket alpha_r.
    stages = [(r, 0)] if r % 2 else []
    limit = 2 * r if r % 2 else r
    prefix = 0
    for index in indices:
        prefix += limit - index
        stages.append((index, prefix))
        limit = 2 * index
    return stages


def test_first_coordinate(r, degree, indices):
    """Evaluate the first merged singleton pair against a specific Lie boundary."""
    stages = shuffle_stages(r, indices)
    last, prefix = stages[-1]
    assert last == 2 and prefix + 3 == degree
    common = tuple(range(1, prefix + 1))
    words = [common + (prefix + 1, pos) for pos in (prefix + 2, prefix + 3)]
    for size, start in reversed(stages[:-1]):
        children = []
        for word in words:
            assert len(word) == start + 2 * size
            halves = split_in_halves([word[start:]])
            children.extend(word[:start] + half for half in halves)
        words = children
    probe = tuple(words)
    incoming_degree = degree + 1
    terms = []
    enumerated = 0
    inversions = Counter()
    for face, word in face_preimages(probe, incoming_degree):
        left = [i for i, letter in enumerate(word) if face in letter]
        right = [i for i, letter in enumerate(word) if face + 1 in letter]
        if left and right:
            enumerated += 1
        signed = (-1)**face * lift_coefficient(word, stages, incoming_degree)
        if signed:
            terms.append((face, signed, word))
            inversions[sum(i > j for i in left for j in right)] += signed
    fibers = ordered_fibers(probe, degree)
    assert enumerated == sum(2**len(fiber) - 2 for fiber in fibers)
    assert enumerated == {14: 210, 15: 248}[r]
    assert len(terms) == 2 and terms[0][:2] == terms[1][:2]
    assert terms[0][0] == prefix + 1 and abs(terms[0][1]) == 1
    boundary = balanced_bracket(terms[0][2])
    boundary_coordinate = sum((-1)**face * boundary.get(word, 0)
                              for face, word in face_preimages(probe, incoming_degree))
    assert abs(boundary_coordinate) == 1
    sign = terms[0][1]
    assert inversions == {i: sign * c for i, c in enumerate(gaussian_binomial(2, 1))}
    print(f"  {enumerated} normalized inverse faces; two in the lift, "
          f"with split polynomial {sign:+}(1+u).")
    return cut_pair_count(probe), terms[0][1], boundary_coordinate


def integral_bounds():
    # The low weights isolate the candidate coefficients. The higher weights
    # use the independent ordinary lambda-algebra check in baer_integral_lambda.
    for r, q, w, expected in (
        (9, 42, 32, (245, 938, 903)),
        (9, 43, 64, (984, 4042, 3692)),
        (10, 43, 64, (7651, 4970, 4590)),
        (14, 47, 8, (48, 94, 95)),
        (15, 48, 8, (6, 110, 111)),
        (9, 42, 128, (2329, 17258, 15471)),
        (9, 43, 256, (6921, 70186, 61056)),
        (10, 43, 128, (26749, 21546, 18705)),
        (14, 47, 16, (433, 506, 485)),
    ):
        dim, slots = (2*r, w//2) if r % 2 else (r, w)
        lifts = allowable_lifts(dim, slots, q)
        lowest, first = lifts[0]
        assert lifts[1][0] > lowest
        bounds = [lowest + 1, normalized_extrema(r, q, w+1)[0]]
        if r % 2:
            # The other summand suspends an even-sphere Lie cycle at this weight.
            suspended = allowable_lifts(r-1, w, q-1)
            if suspended:
                bounds.append(comb(w, 2) + suspended[0][0] + 1)
        cutoff = min(bounds)
        assert (len(lifts), lowest, cutoff) == expected
        print(f"S^{r+1}, degree {q+1}, weight {w}: {len(lifts)} sequences; "
              f"first {first}, lift count {lowest}, zero through Q_{cutoff}.")
        if w == 8:
            count, coefficient, boundary = test_first_coordinate(r, q, first)
            assert count == cutoff
            if r == 15:
                # The lambda differential excludes the first term for a sphere lift.
                assert lifts[1] == (116, (15, 4))
                assert bounds[1:] == [126, 123]
                assert min(lifts[1][0] + 1, *bounds[1:]) == 117
            print(f"  Count {count}: Bockstein {coefficient:+}, Lie boundary {boundary:+}.")


def check_sixteen_sphere_coset():
    # check_complex also verifies that (15,11,7) generates the quotient.
    assert check_complex(15, 33, 3) == (2, 54, 3, 2)
    lifts = {indices: pairs for pairs, indices in allowable_lifts(30, 4, 48)}
    leading = lifts[(11, 8)] + 1
    next_weight = normalized_extrema(15, 48, 9)[0]
    upper = normalized_extrema(15, 48, 8)[1] + 1
    assert (leading, next_weight, upper) == (129, 126, 284)
    print(f"S^16, degree 49: leading Lie representative has count >= {leading}; "
          f"the filtration-three class is first detected between Q_{next_weight+1} and Q_{upper}.")


def modular_minimum(r, q, filtration, bits):
    weight = 2**max(filtration - bits + 1, 0)
    return normalized_extrema(r, q, weight)[0] if r * weight >= q else 0


def modular_bounds():
    # Under the Magnus map the fourth power of a weight-two commutator
    # attains the three word-length bounds simultaneously.
    a, b = ((1, 2), 1), ((1, 3), 1)
    h = commutator((a,), (b,))
    power = product(h, h, h, h)
    expansion = magnus_coefficients(power, 8)
    assert [min(len(word) for word, value in expansion.items() if word and value % modulus)
            for modulus in (2, 4, 8)] == [8, 4, 2]
    for j in range(9):
        for bits in range(1, 5):
            first = next(i for i in range(1, 2**j + 1) if comb(2**j, i) % 2**bits)
            assert first == 2**max(j - bits + 1, 0)
    for r, q, filtration, expected in (
        (9, 42, 7, (15228, 3666, 846)), (9, 43, 15, (1011167523, 252755019, 63170327)),
        (10, 43, 7, (18415, 4445, 1036)), (14, 47, 4, (426, 83, 9)),
        (15, 48, 3, (96, 12, 0)),
    ):
        bounds = tuple(modular_minimum(r, q, filtration, bits) for bits in (1, 2, 3))
        assert bounds == expected
        print(f"S^{r+1}, degree {q+1}, filtration {filtration}: "
              f"restricted-weight bounds at moduli 2, 4, 8: {bounds}.")


if __name__ == "__main__":
    integral_bounds()
    check_sixteen_sphere_coset()
    modular_bounds()
