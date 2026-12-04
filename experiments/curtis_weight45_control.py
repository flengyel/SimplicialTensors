"""Weight-45 correction in the Curtis bidegrees for S^9, on a control word."""

from collections import Counter, defaultdict
from itertools import product

from curtis_lambda_at_five import rank
from simplicial_tensors.sphere_cuts import cut_face, normalized_word_boundary
from sphere_tensor_fibers import add, bracket

DEGREE = 47
WEIGHT = 45
PRIME = 5
UNIT = WEIGHT // PRIME


def interval(start):
    return tuple(range(start, start + 8))


def left_comb(letters):
    terms = {(letters[0],): 1}
    for letter in letters[1:]:
        terms = bracket(terms, {(letter,): 1})
    return terms


def left_comb_coefficient(letters, target):
    """Read a single coefficient by removing the left or right endpoint."""
    starts = {0: 1}
    for width in range(len(letters) - 1, 0, -1):
        letter = letters[width]
        previous = defaultdict(int)
        for start, coefficient in starts.items():
            if target[start + width] == letter:
                previous[start] += coefficient
            if target[start] == letter:
                previous[start + 1] -= coefficient
        starts = {start: coefficient for start, coefficient in previous.items() if coefficient}
        if not starts:
            return 0
    return sum(value for start, value in starts.items() if target[start] == letters[0])


def face_46(terms):
    """Compute the normalized boundary when only face 46 survives."""
    images_by_support = {}
    result = defaultdict(int)
    for word, coeff in terms.items():
        support = frozenset(word)
        if support not in images_by_support:
            cuts = sorted(support)
            images = tuple(cut_face(letter, DEGREE, 46) for letter in cuts)
            assert None not in images
            # Every permutation and repetition of this support has the
            # same surviving faces and the same covered cuts on each face.
            assert all(any(cut_face(letter, DEGREE, i) is None for letter in cuts)
                       for i in range(DEGREE + 1) if i != 46)
            assert normalized_word_boundary(tuple(cuts), DEGREE) == {images: 1}
            images_by_support[support] = dict(zip(cuts, images))
        images = images_by_support[support]
        result[tuple(images[letter] for letter in word)] += coeff
    return {word: coeff for word, coeff in result.items() if coeff}


def split_terminal(word):
    """Move one occurrence of cut 46 to 47 and leave the others in place."""
    i = next(i for i, cuts in enumerate(word) if cuts[-1] == 46)
    moved = word[i][:-1] + (47,)
    assert word.count(word[i]) >= 2
    return word[:i] + (moved,) + word[i + 1:]


def scale(terms, multiplier):
    return {word: multiplier * value for word, value in terms.items()}


def main():
    a, b, c, d, e, f, g = map(interval, (1, 8, 15, 22, 29, 36, 39))
    h = tuple(range(1, 8)) + (47,)
    suffix = (c, d, e, f, g, g, h, h)
    source_words = ((a,) + (b,) * 36 + suffix, (b,) + (a,) * 36 + suffix)
    assert all(len(word) == WEIGHT for word in source_words)
    sources = tuple(map(left_comb, source_words))
    images = tuple(face_46(source) for source in sources)
    assert all(images) and not images[0].keys() & images[1].keys()
    cycle = add(scale(images[0], 11), images[1], -6)
    for term in next(iter(images[0])), next(iter(images[1])):
        assert all(any(cut_face(letter, DEGREE - 1, i) is None for letter in set(term))
                   for i in range(DEGREE))

    # Solve on the complete supports of the two independent columns.
    coordinates = sorted(cycle)
    columns = tuple(tuple(col.get(term, 0) % PRIME for term in coordinates) for col in images)
    assert rank(columns) == 2
    rhs = tuple(cycle[term] % PRIME for term in coordinates)
    answers = [scalars for scalars in product(range(PRIME), repeat=len(columns))
               if tuple(sum(a * v for a, v in zip(scalars, row)) % PRIME
                        for row in zip(*columns)) == rhs]
    assert answers == [(1, 4)]
    z = add(sources[0], sources[1], 4)
    residual = add(cycle, face_46(z), -1)
    assert residual and all(coeff % PRIME == 0 for coeff in residual.values())
    beta = {word: coeff // PRIME for word, coeff in residual.items()}
    tensor_primitive = {split_terminal(word): coeff for word, coeff in beta.items()}
    assert len(tensor_primitive) == len(beta)
    assert face_46(tensor_primitive) == beta

    # A Dynkin term is stored as a left-comb instruction, not expanded.
    # Each such instruction has a single surviving face. Applying that
    # face before the bracket gives D_45(beta). Since beta is a Lie chain,
    # the Dynkin--Specht--Wever identity gives D_45(beta) = 45 beta.
    assert add(scale(face_46(z), UNIT), scale(beta, WEIGHT)) == scale(cycle, UNIT)

    # Independently evaluate the Dynkin combs at one ordered coefficient
    # from each multidegree. On these Moore lifts the last face has
    # the opposite sign from the normalized boundary.
    modular_boundary = face_46(z)
    face_images = {letter: cut_face(letter, DEGREE, 46)
                   for lift in tensor_primitive for letter in lift}
    last_face_inputs = [
        (tuple(face_images[letter] for letter in lift), value)
        for lift, value in tensor_primitive.items()
    ]
    for word, expected in zip(source_words, (-11, 6)):
        target = tuple(cut_face(letter, DEGREE, 46) for letter in word)
        counts = Counter(target)
        dynkin_probe = sum(coefficient * left_comb_coefficient(lift, target)
                           for lift, coefficient in last_face_inputs if Counter(lift) == counts)
        assert dynkin_probe == WEIGHT * beta[target]
        assert -cycle[target] == expected
        assert UNIT * modular_boundary[target] + dynkin_probe + UNIT * expected == 0

    # The normalized cycle c25 is a nonzero group commutator with every
    # face trivial already before Moore projection.
    z25 = (a,) + (b,) * 19 + (c, d, e, f, interval(40))
    assert len(z25) == 25
    assert left_comb(z25)[z25] == 1
    assert all(any(cut_face(letter, DEGREE, i) is None for letter in set(z25))
               for i in range(DEGREE + 1))

    # For each degree-47 group comb W used above, d_i W=1 for i != 46.
    # The Moore correction W (s_46 d_46 W)^-1 has last face (d_46 W)^-1.
    # In weight 45 the normalized boundary certificate therefore checks
    # that x^9 M(9z+D_45 h beta)^-1 has last face in gamma_46, for
    # x = c25 M(P)^11 M(Q)^-6, where P and Q are the source combs.
    print(f"Degree {DEGREE} to {DEGREE - 1}, weight {WEIGHT}, sphere generators with 8 cuts.")
    print("Two independent boundary columns modulo five. Lift coefficients (1, 4).")
    print(f"Input and residual/5 each have {len(cycle):,} terms.")
    print(f"Exact tensor primitive uses {len(tensor_primitive):,} terms before Dynkin.")
    print("d(9z + D_45 h beta) = 9 alpha. Two independent last-face coefficients become zero.")
    print("Control Moore word: leading coefficient 9 at weight 25; last face in gamma_46.")


if __name__ == "__main__":
    main()
