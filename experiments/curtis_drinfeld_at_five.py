"""Drinfeld isogeny division and twisted Frobenius evaluation for Lie fillings mod 5.

Run from the SimplicialTensors checkout with
    PYTHONPATH=src python experiments/curtis_drinfeld_at_five.py
"""

from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from itertools import permutations
import random

import numpy as np

from curtis_weight125_unit_probe import build_runs, clear_lower_weights, raw_interval_matrix
from curtis_weight125_horn import (
    REPETITIONS, combine, degeneracy, face, horn_filler, single_face_lift, tensor_expansion,
)
from prime_weight_tensor_lie import apply as act_on_combs
from prime_weight_tensor_lie import cyclic_matrices, rank
from sphere_tensor_fibers import basis, boundary_matrix, bracket, field_rank


PRIME, FIELD_DEGREE = 5, 128
# s^128 = 2. Its roots have order 512, and 5 has order 128 modulo 512.
assert pow(5, 128, 512) == 1 and pow(5, 64, 512) != 1


def zero():
    return np.zeros(FIELD_DEGREE, dtype=np.int64)


def one():
    unit = zero()
    unit[0] = 1
    return unit


def mul(a, b):
    c = np.convolve(a, b)
    c[:FIELD_DEGREE - 1] += 2 * c[FIELD_DEGREE:]
    return c[:FIELD_DEGREE] % PRIME


@lru_cache(None)
def _frobenius_permutation(j):
    exponents = np.arange(FIELD_DEGREE) * pow(5, j, 512)
    positions = exponents % FIELD_DEGREE
    multipliers = np.array([pow(2, int(q), PRIME) for q in exponents // FIELD_DEGREE])
    order = np.argsort(positions)
    return order, multipliers[order]


def frob(a, j):
    perm, weights = _frobenius_permutation(j % FIELD_DEGREE)
    return a[perm] * weights % PRIME


class OreEvaluation:
    """Evaluate a cut letter as a times tau, where tau(x) = x^5."""

    def __init__(self, seed):
        self.seed = seed
        self.assigned = {}

    def letter(self, cut, j=0):
        key = (cut, j)
        if key not in self.assigned:
            if j:
                value = frob(self.letter(cut), j)
            else:
                # Naming each cut in the seed makes independent runs comparable
                # even when the two expressions visit their letters in different orders.
                rng = (random.SystemRandom() if self.seed is None
                       else random.Random(f"{self.seed}:{cut}"))
                value = np.array([rng.randrange(PRIME) for _ in range(FIELD_DEGREE)],
                                 dtype=np.int64)
            self.assigned[key] = value
        return self.assigned[key]

    def word(self, word):
        result = one()
        for j, cut in enumerate(word):
            result = mul(result, self.letter(cut, j))
        return result

    def bracket(self, left, left_weight, right, right_weight):
        return (mul(left, frob(right, left_weight)) - mul(right, frob(left, right_weight))) % PRIME

    def comb(self, order):
        value = self.letter(order[0])
        weight = 1
        for cut, repeats in zip(order[1:], REPETITIONS):
            for _ in range(repeats):
                value = self.bracket(value, weight, self.letter(cut), 1)
                weight += 1
        return value

    def symmetrize(self, shard):
        # Sort permutations by their last letter. A mask specifies which
        # positions have been used, even when their letters are equal.
        sums = [one()]
        for mask in range(1, 1 << len(shard)):
            previous_length = mask.bit_count() - 1
            total = zero()
            for i, cut in enumerate(shard):
                if mask & (1 << i):
                    total += mul(sums[mask ^ (1 << i)], self.letter(cut, previous_length))
            sums.append(total % PRIME)
        return sums[-1]


def field_element(coordinates):
    element = zero()
    for index, value in coordinates.items():
        element[index] = value % PRIME
    return element


@dataclass
class IsogenyFactor:
    column: int
    pivot: np.ndarray
    pivot_fourth: np.ndarray


class ImageIsogeny:
    """Successive quotients by F_5-lines in a finite field of characteristic 5.

    If v=P(b) is nonzero, postcompose P with X^5-v^4 X. This kills
    the image line of b and adds exactly one dimension to the kernel.
    Over F_(5^m), these maps commute with rho_U = tau^m.
    """

    def __init__(self, columns):
        self.columns = columns
        self.factors = []
        for index, column in enumerate(columns):
            pivot = self.remainder(column)
            if pivot.any():
                square = mul(pivot, pivot)
                fourth = mul(square, square)
                self.factors.append(IsogenyFactor(index, pivot, fourth))

    def remainder(self, value, factors=None):
        if factors is None:
            factors = self.factors
        for factor in factors:
            fifth_power = frob(value, 1)
            linear_term = mul(factor.pivot_fourth, value)
            value = (fifth_power - linear_term) % PRIME
        return value

    def solve(self, target):
        """Recover coefficients in the input columns, or return None."""
        if self.remainder(target).any():
            return None
        result = {}
        remaining = target.copy()
        for index in reversed(range(len(self.factors))):
            factor = self.factors[index]
            image = self.remainder(remaining, self.factors[:index])
            # This image lies on the line generated by the saved pivot.
            coordinate = int(np.flatnonzero(factor.pivot)[0])
            inverse = pow(int(factor.pivot[coordinate]), -1, PRIME)
            scalar = int(image[coordinate]) * inverse % PRIME
            assert np.array_equal(image, scalar * factor.pivot % PRIME)
            if scalar:
                result[factor.column] = scalar
                remaining = (remaining - scalar * self.columns[factor.column]) % PRIME
        assert not remaining.any()
        return dict(sorted(result.items()))


def check_simplicial_boundary():
    """Solve all rows of d_4 in L^5 of the integral simplicial circle mod 5."""
    raw_columns = boundary_matrix(4, 5)
    assert len(raw_columns) == 48
    assert len(basis(3, 5)) == 30
    columns = [field_element(column) for column in raw_columns]
    decoder = ImageIsogeny(columns)
    assert len(decoder.factors) == field_rank(raw_columns, PRIME) == 24
    assert all(not decoder.remainder(column).any() for column in columns)

    # The solver receives a specified cycle and has no supplied preimage.
    cycle = {0: 3, 1: 2, 11: 2, 14: 4, 15: 3, 18: 3, 20: 3, 28: 3}
    outgoing = boundary_matrix(3, 5)
    cycle_boundary = np.zeros(len(basis(2, 5)), dtype=np.int64)
    for index, scalar in cycle.items():
        for row, value in outgoing[index].items():
            cycle_boundary[row] += scalar * value
    assert not (cycle_boundary % PRIME).any()

    target = field_element(cycle)
    solution = decoder.solve(target)
    assert solution is not None
    # Verify directly using the original library columns, independently of P.
    boundary = zero()
    for index, scalar in solution.items():
        for row, value in raw_columns[index].items():
            boundary[row] += scalar * value
    assert np.array_equal(boundary % PRIME, target)
    print("Weight-five simplicial boundary: 48 columns, 30 rows, rank 24.")
    print(f"All 30 boundary coordinates verified for the filling {solution}.")


def check_nonboundary_cycle():
    """Reject a homology class in the weight-five cyclic Lie-module complex."""
    difference, norm, _ = cyclic_matrices()
    columns = [field_element(dict(enumerate(column))) for column in difference]
    decoder = ImageIsogeny(columns)
    assert all(not any(act_on_combs(norm, column)) for column in difference)
    assert all(not decoder.remainder(column).any() for column in columns)
    assert len(decoder.factors) == rank(difference) == 19
    assert rank(norm) == 4
    # e_j is left-normed with first input 0 and lexicographic suffix j.
    cycle = field_element({0: 1, 1: 4, 10: 1})
    comb_coefficients = tuple(map(int, cycle[:24]))
    assert not any(act_on_combs(norm, comb_coefficients))
    assert rank([*difference, comb_coefficients]) == 20
    assert decoder.solve(cycle) is None
    print("Weight-five cyclic Lie module: N(z)=0 for z=e0-e1+e10.")
    print("rank(sigma-1)=19; adjoining z gives rank 20.")


def sparse_target(letters):
    """An independent 125-fold tensor expansion with the first five letters nested right."""
    a, b, c, d, e, f, h = letters
    tail = {(e,): 1}
    for letter in (d, c, b, a):
        tail = bracket({(letter,): 1}, tail)
    # In characteristic five, taking a right commutator 5^j times
    # with x equals taking it once with x^(5^j).
    for block in ((f,) * 5, (h,) * 25):
        for _ in range(4):
            tail = bracket(tail, {block: 1})
    return {word: coeff % 5 for word, coeff in tail.items() if coeff % 5}


def check_filling_by_isogenies():
    letters = ((1, 2, 3, 4, 5, 6, 7, 46),
               *(tuple(range(i, i + 8)) for i in (7, 14, 21, 28, 35, 39)))
    a, b, c, d, e, f, h = letters
    # Each seed has just face 46. Subtract its degeneracy to impose the
    # Moore conditions. Keep the signed last face for independent decoding.
    lifts = []
    images = []
    for perm in permutations((b, c, d, e)):
        order = (a, *perm, f, h)
        seed = single_face_lift(order, 46)
        image = face(seed, 47, 46)
        lifts.append(combine(seed, degeneracy(image, 46, 46), -1))
        images.append(combine({}, face(lifts[-1], 47, 47), -1))

    target = sparse_target(letters)
    assert len(target) == 400
    ore = OreEvaluation(20261203)

    def evaluate_image(image):
        return sum((coefficient * ore.comb(order)
                    for order, coefficient in image.items()), zero()) % 5

    columns = [evaluate_image(image) for image in images]
    # Read the independently expanded target through the same evaluation.
    target_value = sum((coefficient * ore.word(word)
                        for word, coefficient in target.items()), zero()) % 5
    decoder = ImageIsogeny(columns)
    assert len(decoder.factors) == len(columns)
    solution = decoder.solve(target_value)
    assert solution is not None and len(solution) == 8

    recovered = {}
    for j, coefficient in solution.items():
        recovered = combine(recovered, lifts[j], coefficient)
    assert all(not face(recovered, 47, i) for i in range(47))
    signed_face = combine({}, face(recovered, 47, 47), -1)
    assert tensor_expansion(signed_face) == target
    print(f"Weight 125 control: {len(columns)} candidate Lie chains; "
          f"{len(solution)} used; 47 zero faces, all {len(target)} tensor terms agree.")
    print("Candidate coefficients (lexicographic permutation indices):", sorted(solution.items()))


def substitution_lengths(word):
    """Possible source lengths when each letter expands into its own 5^i-th power."""
    lengths = [set() for _ in range(len(word) + 1)]
    lengths[0].add(0)
    for start, letter in enumerate(word):
        width = 1
        while start + width <= len(word):
            if any(value != letter for value in word[start:start + width]):
                break
            lengths[start + width].update(length + 1 for length in lengths[start])
            width *= PRIME
    return lengths[-1]


def check_curtis_candidate():
    words = []
    for seed in (0, 1):
        runs = build_runs(seed=seed)
        word = tuple(letter for run in runs for shard in run.shards for letter in shard)
        corrected, _ = clear_lower_weights(raw_interval_matrix(runs))
        assert len(set(word)) == len(word) == 125
        assert corrected[0, -1] == 1
        assert substitution_lengths(word) == {125}
        words.append(word)
    assert substitution_lengths(("a",) * 5) == {1, 5}
    primary, secondary = words
    upper = (primary[0][:-1] + (47,), *primary[1:])
    seed = {upper: 1}
    faces = [face(seed, 47, i) for i in range(48)]
    candidate = combine(seed, horn_filler(faces, 47), -1)
    last = face(candidate, 47, 47)
    assert (len(candidate), len(last)) == (5472, 2736)
    other_multiset = Counter(secondary)
    assert all(Counter(image) != other_multiset for image in last)
    print("Second Curtis marker: measured coefficient 1, trial boundary coefficient 0.")

    ore = OreEvaluation(12547)
    block = lru_cache(None)(ore.symmetrize)
    image_value = zero()
    for image, coefficient in last.items():
        value = block(image[:5])
        for offset in range(5, len(image), 5):
            value = ore.bracket(value, offset, block(image[offset:offset + 5]), 5)
        image_value -= coefficient * value
    image_value %= PRIME
    assert image_value.any()
    print(f"Evaluated the full signed face of the trial chain, using "
          f"{block.cache_info().currsize} distinct five-letter blocks.")
    print("First eight field coordinates:", image_value[:8].tolist())


if __name__ == "__main__":
    generator = zero()
    generator[1] = 1
    a = generator + one()
    square = mul(a, a)
    assert np.array_equal(frob(a, 1), mul(mul(square, square), a))
    assert np.array_equal(frob(a, FIELD_DEGREE), a)
    check_simplicial_boundary()
    check_nonboundary_cycle()
    check_filling_by_isogenies()
    check_curtis_candidate()
