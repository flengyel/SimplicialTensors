"""Gaussian enumeration by inversions of ordered position fibers in the Lie cube.

Evaluate signed integral tensor boundaries using the library. Test every
integral combination of inversion-sign profile sums that belongs to the
cubic Lie lattice against the stored order-three functionals.
"""
from collections import Counter, defaultdict
from itertools import permutations

from cut_gaussian_boundaries import gaussian_binomial
from cut_pair_lie_benchmark import assembled_column
from odd_cubic_cutoffs import basis, dual_values
from simplicial_tensors.sphere_cuts import normalized_word_boundary
from sphere_tensor_fibers import expand, fibers, is_lyndon


def fiber_masks(word, degree):
    """Record the subset of tensor factors using each of the positions 1,...,d."""
    masks = [0] * degree
    for factor, cuts in enumerate(word):
        for position in cuts:
            masks[position - 1] |= 1 << factor
    return tuple(masks)


def inversions(masks):
    return sum(left > right for i, left in enumerate(masks) for right in masks[i + 1:])


def gaussian_multinomial(profile):
    result = {0: 1}
    total = 0
    for multiplicity in Counter(profile).values():
        coefficients = Counter()
        choose = gaussian_binomial(total + multiplicity, multiplicity)
        for degree, value in result.items():
            for shift, count in enumerate(choose):
                coefficients[degree + shift] += value * count
        result = coefficients
        total += multiplicity
    return result


def profile_boundaries(r):
    degree = r + 4
    # No constant tensor word covers all positions: every cyclic orbit has
    # three distinct rotations and its least rotation is its Lyndon word.
    words_by_profile = defaultdict(list)
    for word in basis(r, degree):
        for start in range(3):
            rotation = word[start:] + word[:start]
            masks = fiber_masks(rotation, degree)
            words_by_profile[tuple(sorted(masks))].append((rotation, inversions(masks)))
    assert set(words_by_profile) == {
        tuple(sorted(h.elements())) for h in fibers(3, r, degree)
    }

    words_seen = face_terms = plain_nonzeros = 0
    for profile, words in words_by_profile.items():
        words_seen += len(words)
        assert Counter(k for _, k in words) == gaussian_multinomial(profile)
        signed = Counter()
        plain = Counter()
        for word, k in words:
            for target, value in normalized_word_boundary(word, degree).items():
                face_terms += 1
                plain[target] += value
                signed[target] += (-1)**k * value
        assert not any(signed.values())
        plain_nonzeros += sum(bool(value) for value in plain.values())
    return len(words_by_profile), words_seen, face_terms, plain_nonzeros


def add_scaled(result, scale, terms):
    for key, value in terms.items():
        combined = result.get(key, 0) + scale * value
        if combined:
            result[key] = combined
        else:
            result.pop(key, None)


def combination(a, first, b, second):
    result = {}
    add_scaled(result, a, first)
    add_scaled(result, b, second)
    return result


def bezout(a, b):
    """Return a positive gcd and two integral Bezout coefficients."""
    if not b:
        return abs(a), 1 if a > 0 else -1, 0
    gcd, s, t = bezout(b, a % b)
    return gcd, t, s - (a // b) * t


def evaluate(row, vector):
    return sum(entry * vector.get(i, 0) for i, entry in row.items())


def integer_kernel(equations, dimension):
    """Intersect a free lattice with one integral linear equation at a time."""
    vectors = [{i: 1} for i in range(dimension)]
    for entries in equations:
        row = dict(entries)
        values = [evaluate(row, vector) for vector in vectors]
        pivot = next((i for i, value in enumerate(values) if value), None)
        if pivot is None:
            continue
        a = values[pivot]
        for j, b in enumerate(values):
            if j == pivot or b == 0:
                continue
            g, s, t = bezout(a, b)
            first, second = vectors[pivot], vectors[j]
            # This determinant-one change replaces row values (a,b) by (g,0).
            vectors[pivot] = combination(s, first, t, second)
            vectors[j] = combination(-(b // g), first, a // g, second)
            a = g
        del vectors[pivot]
    return vectors


def lie_profile_cycles(r):
    degree = r + 3
    lyndon = basis(r, degree)
    detector = {lyndon[i]: c for i, c in dual_values(r).items()}
    profiles = {}
    conditions = set()
    functional = {}
    for multiset in sorted({tuple(sorted(word)) for word in lyndon}):
        words = sorted(set(permutations(multiset)))
        # Introduce a variable for each profile. Within an orbit, each word
        # receives that variable times its inversion sign.
        coefficients = {}
        for word in words:
            masks = fiber_masks(word, degree)
            index = profiles.setdefault(tuple(sorted(masks)), len(profiles))
            coefficients[word] = {index: (-1)**inversions(masks)}
        for word in words:
            leading = coefficients.pop(word)
            if is_lyndon(word):
                add_scaled(functional, detector.get(word, 0), leading)
                for target, c in expand(word).items():
                    if target != word:
                        add_scaled(coefficients[target], -c, leading)
            elif leading:
                conditions.add(tuple(sorted(leading.items())))
    solutions = integer_kernel(sorted(conditions), len(profiles))
    for vector in solutions:
        assert all(evaluate(dict(row), vector) == 0 for row in conditions)
        assert evaluate(functional, vector) % 3 == 0
    return len(profiles), len(solutions)


def check_equal_statistics():
    # These genuine cubic Lyndon columns have identical statistics but
    # different integral boundaries.
    noncycle = ((1, 2, 3, 4), (1, 2, 3, 6), (5, 6, 7, 8))
    cycle = ((1, 2, 3, 4), (1, 2, 4, 5), (5, 6, 7, 8))
    masks = [fiber_masks(word, 8) for word in (noncycle, cycle)]
    assert sorted(masks[0]) == sorted(masks[1])
    assert all(inversions(sequence) == 5 for sequence in masks)
    assert assembled_column(cycle, 8, None) == {}
    assert assembled_column(noncycle, 8, None) == {
        ((1, 2, 3, 4), (1, 2, 3, 5), (4, 5, 6, 7)): 1
    }


def main():
    check_equal_statistics()
    for r in (3, 4):
        census = profile_boundaries(r)
        lattice = lie_profile_cycles(r)
        expected = {
            3: ((7, 5670, 19800, 8052), (13, 4)),
            4: ((22, 87570, 259560, 84840), (19, 6)),
        }
        assert (census, lattice) == expected[r]
        print(f"S^{r}: {census[0]} source profiles, {census[1]} ordered words, "
              f"{census[2]} signed face terms. Boundary nonzeros by profile at "
              f"t=1: {census[3]}; at t=-1: 0.")
        print(f"  {lattice[0]} target profiles, integral Lie lattice rank {lattice[1]}, "
              "mod-three pairing zero on the entire lattice.")


if __name__ == "__main__":
    main()
