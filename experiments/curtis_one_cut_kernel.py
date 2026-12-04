"""Clear the part of the one-cut kernel whose marked letter also contains cut 2.

Work in fixed-first left combs. After removing the marked initial cut, a word
has sphere dimensions (7,8,...,8) for the Curtis problem. verify() also uses
smaller sphere dimensions to check the integral chain identity exhaustively.
"""
from collections import Counter
from itertools import combinations, product

from simplicial_tensors.sphere_cuts import cut_word_face, normalized_word_boundary


def first_event_h(word, degree):
    """Contract mixed words whose first factor contains level 1, with >=2 factors."""
    assert len(word) >= 2 and word[0][0] == 1
    pos = word[1][0]
    if all(pos not in cuts for i, cuts in enumerate(word) if i != 1):
        return {}
    result = {}
    while True:
        # Split the first event of factor 1 (the second factor) off to the
        # right of its peers. All other events retain their relative order.
        upper = []
        for i, cuts in enumerate(word):
            shifted = tuple(c + (c > pos or (i == 1 and c == pos)) for c in cuts)
            upper.append(shifted)
        upper = tuple(upper)
        assert upper[0][0] == 1
        assert cut_word_face(upper, degree + 1, pos, normalized=True) == word
        result[upper] = (-1) ** pos
        # Only the next face can again share the earliest event of this factor.
        word = cut_word_face(upper, degree + 1, pos + 1, normalized=True)
        if word is None:
            return result
        pos += 1


def verify_word(word, degree):
    actual = Counter()
    for upper, coeff in first_event_h(word, degree).items():
        for face, sign in normalized_word_boundary(upper, degree + 1).items():
            actual[face] += coeff * sign
    for lower, coeff in normalized_word_boundary(word, degree).items():
        assert lower[0][0] == 1
        for upper, sign in first_event_h(lower, degree - 1).items():
            actual[upper] += coeff * sign
    assert {v: a for v, a in actual.items() if a} == {word: 1}


def restore_mark(word):
    return tuple(((1,) if i == 0 else ()) + tuple(j + 1 for j in cuts)
                 for i, cuts in enumerate(word))


def verify():
    tested = 0
    for shape in ((1, 1), (2, 1), (1, 2, 1), (2, 2, 1)):
        for degree in range(max(shape), sum(shape) + 1):
            options = [list(combinations(range(1, degree + 1), dim)) for dim in shape]
            for word in product(*options):
                if word[0][0] != 1 or len(set().union(*word)) != degree:
                    continue
                verify_word(word, degree)
                tested += 1
    print(f"The integral contraction identity holds on {tested} small basis words.")
    # Weight and degree of the actual problem. These are basis controls,
    # chosen to exercise both the matched and unmatched terms of h.
    for j in (1, 3, 6):
        first = tuple(range(1, 8))
        second = tuple(range(j, j + 8))
        others = tuple(tuple(range(start, start + 8)) for start in (1, 8, 15, 22, 29, 36, 38))
        word = (first, second, *others, *((others[-1],) * (125 - 2 - len(others))))
        assert len(set().union(*word)) == 45
        verify_word(word, 45)
        original = restore_mark(word)
        assert cut_word_face(original, 46, 1, normalized=True) is None
        for upper in first_event_h(word, 45):
            assert cut_word_face(restore_mark(upper), 47, 1, normalized=True) is None
    print("The three weight-125 controls obey the same identity and the kernel constraint.")



def linear_image(chain, operation):
    out = Counter()
    for word, coeff in chain.items():
        for term, a in operation(word).items():
            out[term] += coeff * a
    return {word: coeff % 5 for word, coeff in out.items() if coeff % 5}


def fold_bracket(word):
    terms = {(word[0],): 1}
    for letter in word[1:]:
        out = Counter()
        for prefix, coeff in terms.items():
            out[prefix + (letter,)] += coeff
            out[(letter,) + prefix] -= coeff
        terms = {v: a % 5 for v, a in out.items() if a % 5}
    return terms


def kernel_projection(word):
    red = sum(color for color, _ in word)
    result = Counter({word: 1})
    inv = pow(red, -1, 5)
    for term, coeff in fold_bracket(word).items():
        if term[0][0]:
            result[term] -= inv * coeff
    return {v: a % 5 for v, a in result.items() if a % 5}


def colored_map(word, op):
    colors, cuts = zip(*word)
    return {tuple(zip(colors, v, strict=True)): a for v, a in op(cuts).items()}


def verify_unit_layers():
    from curtis_colored_primitive import tensor_h
    count = 0
    # Two, three and four red circles plus a blue two-sphere.
    for red in (2, 3, 4):
        colors = (1,) * red + (0,)
        found = False
        for rows in product(((1,), (2,), (3,)), repeat=red):
            word = tuple(zip(colors, (*rows, (1, 3)), strict=True))
            if len(set().union(*(cuts for _, cuts in word))) != 3:
                continue
            original = kernel_projection(word)
            assert linear_image(original, fold_bracket) == {}
            cycle = linear_image(original, lambda v: colored_map(v, lambda w: normalized_word_boundary(w, 3)))
            if not cycle:
                continue
            primitive = linear_image(cycle, lambda v: colored_map(v, lambda w: tensor_h(w, 2)))
            primitive = linear_image(primitive, kernel_projection)
            assert linear_image(primitive, fold_bracket) == {}
            assert linear_image(primitive, lambda v: colored_map(v, lambda w: normalized_word_boundary(w, 3))) == cycle
            found = True
            count += 1
            break
        assert found
    print(f"Filled a nonzero model cycle in each of {count} unit layers with the fold constraint checked.")


if __name__ == "__main__":
    verify()
    verify_unit_layers()
