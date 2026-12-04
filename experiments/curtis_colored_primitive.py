"""Check integral Lie primitives obtained by coloring positions and folding the colors.

Run with PYTHONPATH=src from the repository root. The small examples expand the
prism or its faces. The weight-45 computation checks the factors in the chain
formula; it does not expand the full stem-39 source.
"""

from collections import defaultdict
from functools import cache
from itertools import combinations, combinations_with_replacement
from math import comb, prod

from curtis_moore_weight_steps import contract, cut_word, mask_word, tensor_boundary
from simplicial_tensors.sphere_cuts import cut_degeneracy, cut_word_face
from sphere_tensor_fibers import add, bracket, multiply


def map_basis(chain, operation):
    """Linear extension of a map that sends each basis element to a basis element or zero."""
    result = defaultdict(int)
    for element, coefficient in chain.items():
        image = operation(element)
        if image is not None:
            result[image] += coefficient
    return {element: value for element, value in result.items() if value}


def map_linear(chain, operation):
    """Substitute a linear combination for each basis element."""
    result = defaultdict(int)
    for element, coefficient in chain.items():
        for image, value in operation(element).items():
            result[image] += coefficient * value
    return {element: value for element, value in result.items() if value}


def tensor_substitute(chain, operation):
    def substitute(word):
        result = {(): 1}
        for letter in word:
            result = multiply(result, operation(letter))
        return result

    return map_linear(chain, substitute)


def word_degeneracy(word, degree, index):
    return tuple(cut_degeneracy(row, degree, index) for row in word)


def moore_project(chain, degree):
    """Lift normalized quotient chains to the intersection of the first face kernels."""
    for i in range(degree):
        face = map_basis(chain, lambda word: cut_word_face(word, degree, i))
        degenerate = map_basis(face, lambda word: word_degeneracy(word, degree - 1, i))
        chain = add(chain, degenerate, -1)
    return chain


def in_normalized_basis(word, degree):
    return len(set().union(*word)) == degree


def tensor_h(word, degree):
    if not in_normalized_basis(word, degree):
        return {}
    result = contract(mask_word(word, degree), tuple(map(len, word)))
    return {cut_word(masks, len(word)): value for masks, value in result.items()}


@cache
def tensor_endpoint(word, degree):
    """The chain map 1 - dh - hd on one tensor atom."""
    if not in_normalized_basis(word, degree):
        return {}
    if degree < sum(map(len, word)):
        return {}  # The ordered cut contraction is exact below the top degree.
    masks = mask_word(word, degree)
    weight = len(word)
    counts = tuple(map(len, word))
    result = add({masks: 1}, map_linear(contract(masks, counts),
                                         lambda term: tensor_boundary(term, weight)), -1)
    result = add(result, map_linear(tensor_boundary(masks, weight),
                                    lambda term: contract(term, counts)), -1)
    return {cut_word(term, weight): value for term, value in result.items()}


def cylinder_face(term, degree, index):
    atom, interval = term
    image = cut_word_face(atom, degree, index)
    if image is None:
        return None
    return image, interval[:index] + interval[index + 1:]


def cylinder_degeneracy(term, degree, index):
    atom, interval = term
    return word_degeneracy(atom, degree, index), interval[:index + 1] + interval[index:]


@cache
def cylinder(atom, interval):
    """Simplicial homotopy Γ(Φ AW) from the tensor endpoint to the identity."""
    degree = len(interval) - 1
    # AW splits a simplex into front and back faces. The back face in NΔ¹
    # can only be the terminal vertex or the nondegenerate terminal edge.
    if interval[-1] == 0:
        image = tensor_endpoint(atom, degree)
    else:
        image = {atom: 1} if in_normalized_basis(atom, degree) else {}
    if interval[-2:] == (0, 1):
        front = cut_word_face(atom, degree, degree)
        if front is not None:
            image = add(image, tensor_h(front, degree - 1), (-1)**(degree - 1))

    # Denormalize the chain map. At each step subtract s_i d_i from the
    # residual input and evaluate the removed summand by simpliciality.
    result = moore_project(image, degree)
    residual = {(atom, interval): 1}
    for i in range(degree):
        face = map_basis(residual, lambda term: cylinder_face(term, degree, i))
        mapped = map_linear(face, lambda term: cylinder(*term))
        result = add(result, map_basis(mapped, lambda word: word_degeneracy(word, degree - 1, i)))
        residual = add(residual, map_basis(face, lambda term: cylinder_degeneracy(term, degree - 1, i)), -1)
    return result


@cache
def normal_order(colored_word):
    """Lazard normal form in T(W)T(B), where W_j has letters [a,b_1,...,b_j]."""
    if not colored_word:
        return {((), ()): 1}
    marked, letter = colored_word[0]
    rest = normal_order(colored_word[1:])
    if marked:
        return {(((letter,),) + atoms, tail): value for (atoms, tail), value in rest.items()}

    result = defaultdict(int)
    for (atoms, tail), value in rest.items():
        result[atoms, (letter,) + tail] += value
        # b w = w b - [w,b]. Commute b past each atom in turn.
        for i, atom in enumerate(atoms):
            updated = atoms[:i] + (atom + (letter,),) + atoms[i + 1:]
            result[updated, tail] -= value
    return {term: value for term, value in result.items() if value}


def colored_lie_chain(chain, marks):
    result = defaultdict(int)
    for word, coefficient in chain.items():
        for positions in combinations(range(len(word)), marks):
            colored = tuple((i in positions, letter) for i, letter in enumerate(word))
            for term, value in normal_order(colored).items():
                result[term] += value * coefficient
    assert all(not tail for (_, tail), value in result.items() if value)
    return {atoms: value for (atoms, tail), value in result.items() if value}


@cache
def fold_atom(atom):
    result = {(atom[0],): 1}
    for letter in atom[1:]:
        result = bracket(result, {(letter,): 1})
    return result


def prism_summand(colored, degree, i, face=None):
    """Fold the i-th prism term, optionally taking a face before expansion."""
    interval = (0,) * (i + 1) + (1,) * (degree + 1 - i)

    @cache
    def image(atom):
        result = cylinder(word_degeneracy(atom, degree, i), interval)
        if face is not None:
            result = map_basis(result, lambda word: cut_word_face(word, degree + 1, face))
        return map_linear(result, fold_atom)

    return tensor_substitute(colored, image)


def colored_prism(colored, degree):
    result = {}
    for i in range(degree + 1):
        result = add(result, prism_summand(colored, degree, i), (-1)**i)
    return result


def boundary(chain, degree):
    result = {}
    for i in range(degree + 1):
        face = map_basis(chain, lambda word: cut_word_face(word, degree, i))
        result = add(result, face, (-1)**i)
    return result


def iterated_bracket(x, y, weight):
    result = {(y,): 1}
    for _ in range(weight - 1):
        result = bracket(result, {(x,): 1})
    return result


def check_prime_five():
    # Both degree-3 generators die in enough faces for this Lie word to be a cycle.
    degree, weight, marks = 3, 10, 5
    alpha = iterated_bracket((1, 2), (2, 3), weight)
    assert not boundary(alpha, degree)
    colored = colored_lie_chain(alpha, marks)
    expected = add({}, alpha, comb(weight, marks))
    assert tensor_substitute(colored, fold_atom) == expected
    # Taking the faces before multiplication avoids expanding the full prism.
    result = {}
    for i in range(degree + 1):
        for j in range(degree + 2):
            result = add(result, prism_summand(colored, degree, i, j), (-1)**(i + j))
    assert result == expected and comb(weight, marks) == 252
    print(f"Weight 10 on S²: {len(colored)} colored terms; the prism boundary is 252 alpha.")


def check_top_shuffle():
    degree = 4
    x, y, z = ({(letter,): 1} for letter in ((1, 2), (2, 3), (3, 4)))
    alpha = bracket(bracket(x, y), z)
    assert not boundary(alpha, degree)
    colored = colored_lie_chain(alpha, 2)
    endpoint = (0,) * (degree + 1)

    def endpoint_atom(atom):
        return {(word,): value for word, value in cylinder(atom, endpoint).items()}

    projected = tensor_substitute(colored, endpoint_atom)
    assert projected and not tensor_substitute(projected, fold_atom)
    primitive = colored_prism(colored, degree)
    assert boundary(primitive, degree + 1) == add({}, alpha, 3)
    print(f"Top-degree shuffle: {len(projected)} terms before folding, zero after; "
          f"the {len(primitive)}-term prism has boundary 3 alpha.")


def check_unit_primitive():
    # C(6,1) + C(6,2) - C(6,3) = 1; check the whole primitive as a chain.
    degree = 3
    alpha = iterated_bracket((1, 2), (2, 3), 6)
    assert not boundary(alpha, degree)
    primitive = {}
    for marks, sign in ((1, 1), (2, 1), (3, -1)):
        colored = colored_lie_chain(alpha, marks)
        primitive = add(primitive, colored_prism(colored, degree), sign)
    assert boundary(primitive, degree + 1) == alpha
    print(f"Weight 6 on S²: boundary of the {len(primitive)}-term integral primitive equals alpha.")


def check_even_shuffle_on_eight_sphere():
    # With the other factors fixed, interleave the first two sets of eight cuts.
    positions = tuple(range(1, 17))
    shuffle = {}
    for first in combinations(positions, 8):
        second = tuple(i for i in positions if i not in first)
        inversions = sum(position - i for i, position in enumerate(first, start=1))
        shuffle[first, second] = (-1)**inversions
    assert len(shuffle) == 12870 and not map_linear(shuffle, fold_atom)
    print("All 12,870 shuffles of the two 8-cut factors cancel after bracketing.")


def check_weight_forty_five_factors():
    five, nine = comb(45, 5), comb(45, 9)
    assert (five, nine) == (1221759, 886163135)
    # Count each fiber by the occupancies of the nine blocks of five.
    counts = []
    for occupied in combinations_with_replacement(range(9), 5):
        count = prod(comb(5, occupied.count(i)) for i in range(9))
        if len(set(occupied)) > 1:
            assert count % 25 == 0
        counts.append(count)
    assert counts.count(1) == 9 and sum(counts) == five
    assert five % 5 == 4 and 8 * (45 // 5) > 46
    assert 2 * nine - five - 39357878 * 45 == 1
    print(f"Weight 45 on S⁸: C(45,5)={five}, C(45,9)={nine}; "
          "2 C(45,9) - C(45,5) - 39357878 · 45 = 1.")


if __name__ == "__main__":
    check_prime_five()
    check_top_shuffle()
    check_unit_primitive()
    check_even_shuffle_on_eight_sphere()
    check_weight_forty_five_factors()
