"""Verify two exact correction procedures for last faces of Moore words.

Only cut words appearing as substrings of a chosen ordered probe enter the
coefficient calculation. Powers of a group expression stay compressed.
"""

from collections import defaultdict
from functools import cache, reduce
from itertools import product as cartesian_product

from simplicial_tensors.sphere_cuts import contraction_preimages, normalized_word_boundary

from filtered_sphere_fibers import (
    apply_face,
    commutator,
    inverse,
    magnus_coefficient,
    magnus_coefficients,
    moore_representative,
    power_coefficients,
    product,
)
from sphere_tensor_fibers import add, bracket, expand


def matrix_product(left, right):
    """Multiply two strictly upper-triangular coefficient matrices."""
    rows = defaultdict(list)
    for (i, j), value in right.items():
        rows[i].append((j, value))
    result = defaultdict(int)
    for (i, j), value in left.items():
        for k, other in rows.get(j, ()):
            result[i, k] += value * other
    return {entry: value for entry, value in result.items() if value}


def accumulate(terms, matrix, scalar=1):
    for entry, value in matrix.items():
        terms[entry] += scalar * value


def multiply(left, right):
    """Multiply I+left by I+right and return the strictly upper part."""
    result = defaultdict(int, matrix_product(left, right))
    accumulate(result, left)
    accumulate(result, right)
    return {entry: value for entry, value in result.items() if value}


def power(matrix, exponent, cutoff):
    """Return the strictly upper part of (I+matrix)^exponent."""
    if not matrix or not exponent:
        return {}
    first_weight = min(j - i for i, j in matrix)
    coefficients = power_coefficients(exponent, cutoff // first_weight)
    result = defaultdict(int)
    term = matrix
    for k, scalar in enumerate(coefficients[1:], 1):
        if not term:
            break
        accumulate(result, term, scalar)
        if k + 1 < len(coefficients):
            term = matrix_product(term, matrix)
    return {entry: value for entry, value in result.items() if value}


def commutator_matrix(left, right, cutoff):
    result = multiply(power(left, -1, cutoff), power(right, -1, cutoff))
    return multiply(multiply(result, left), right)


def coefficient_matrix(word, probe, nested_brackets=0):
    """Return an evaluator for power maps applied to an iterated commutator."""
    cutoff = len(probe)
    letters = defaultdict(dict)
    for i, cuts in enumerate(probe):
        letters[cuts][i, i + 1] = 1

    @cache
    def evaluate(exponent):
        result = {}
        for cuts, multiplicity in word:
            result = multiply(result, power(letters[cuts], exponent * multiplicity, cutoff))
        if nested_brackets:
            right = power(letters[(1,)], exponent, cutoff)
            for _ in range(nested_brackets):
                result = commutator_matrix(result, right, cutoff)
        return result

    return evaluate


def omit_weight(evaluate, weight, cutoff, base=2):
    """Evaluate P_base(x) x^(-base^weight), where P_base powers every generator."""
    @cache
    def corrected(exponent):
        return multiply(
            evaluate(base * exponent),
            power(evaluate(exponent), -base**weight, cutoff),
        )

    return corrected


def verify_coefficient_matrices():
    a, b = (((1,), 1),), (((2,), 1),)
    raw = product(a, b, inverse(a), b, a)
    for probe in cartesian_product(((1,), (2,)), repeat=4):
        evaluated = coefficient_matrix(raw, probe)(1)
        for i in range(4):
            for j in range(i + 1, 5):
                assert evaluated.get((i, j), 0) == magnus_coefficient(raw, probe[i:j])


def check_weight_steps():
    # A lift of the weight-four Lie cycle for S^2. The last face has leading
    # weight five. Bracketing with g_1 repeatedly raises both weights by 21.
    g1, g2, g3 = ((((i,), 1),) for i in range(1, 4))
    x0, x1, x2 = g1, product(inverse(g1), g2), product(inverse(g2), g3)
    raw = commutator(commutator(x0, x2), commutator(x1, x2))
    assert all(not apply_face(raw, 3, i) for i in range(3))
    boundary = apply_face(raw, 3, 3)

    source_probe = ((1,),) * 22 + ((2,), (2,), (3,))
    first_boundary_probe = ((1,),) * 23 + ((2,), (1,), (2,))
    source = coefficient_matrix(raw, source_probe, nested_brackets=21)
    first_boundary = coefficient_matrix(boundary, first_boundary_probe, nested_brackets=21)
    assert source(1)[0, 25] == 1
    assert first_boundary(1)[0, 26] == -1

    leading_scale = 1
    for layer in range(26, 29):
        # Every substring of this probe is evaluated, through the current
        # filtration layer. The leading source check is integral as well.
        probe = ((1,),) * (layer - 3) + ((2,), (1,), (2,))
        face = coefficient_matrix(boundary, probe, nested_brackets=21)
        for weight in range(26, layer + 1):
            face = omit_weight(face, weight, layer)
        assert not face(1)
        source = omit_weight(source, layer, 25)
        leading_scale *= 2**25 - 2**layer
        assert leading_scale % 5
        assert source(1)[0, 25] == leading_scale

    probe = ((1,),) * 26 + ((2,), (1,), (2,))
    face = coefficient_matrix(boundary, probe, nested_brackets=21)
    for weight in range(26, 29):
        face = omit_weight(face, weight, 29)
    assert face(1) == {(0, 29): 10307301538034328343544856576}
    print("Moore test in F[S^1]: source weight 25, initial last face weight 26.")
    print("Power maps raise the last-face weight to exactly 29, preserving the source at five.")


def cut_word(masks, weight):
    return tuple(tuple(i for i, mask in enumerate(masks, 1) if mask & (1 << j))
                 for j in range(weight))


def mask_word(cuts, degree):
    return tuple(sum(1 << j for j, row in enumerate(cuts) if i in row)
                 for i in range(1, degree + 1))


@cache
def tensor_boundary(masks, weight):
    """Use the common cut-set face operation on one normalized tensor."""
    degree = len(masks)
    return {
        mask_word(term, degree - 1): coefficient
        for term, coefficient in normalized_word_boundary(cut_word(masks, weight), degree).items()
    }


@cache
def sorted_singletons(counts):
    return tuple(1 << i for i, count in enumerate(counts) for _ in range(count))


@cache
def contract(masks, counts):
    """Apply the ordered cut contraction below the top shuffle degree."""
    standard = sorted_singletons(counts)
    if masks == standard:
        return {}
    prefix = next(i for i, mask in enumerate(masks) if mask != standard[i])
    pivot = standard[prefix]
    where = next(i for i in range(prefix, len(masks)) if masks[i] & pivot)
    if masks[where] == pivot:
        return {}

    # Moving the singleton farther right or breaking the sorted prefix
    # gives an acyclic order on the lower cells in the resulting boundary.
    upper = masks[:where] + (masks[where] ^ pivot, pivot) + masks[where + 1:]
    sign = (-1)**(where + 1)
    remaining = tensor_boundary(upper, len(counts)).copy()
    assert remaining.pop(masks) == sign
    output = defaultdict(int, {upper: sign})
    for word, coefficient in remaining.items():
        accumulate(output, contract(word, counts), -sign * coefficient)
    return {word: value for word, value in output.items() if value}


def check_tensor_contraction():
    checked = 0
    for counts in ((1,), (1, 1), (1, 2), (2, 2), (1, 1, 1), (2, 1, 1), (2, 2, 1), (2, 2, 2)):
        for degree in range(1, sum(counts)):
            for word in cartesian_product(range(1, 1 << len(counts)), repeat=degree):
                if tuple(map(len, cut_word(word, len(counts)))) != counts:
                    continue
                result = defaultdict(int)
                for term, coefficient in contract(word, counts).items():
                    accumulate(result, tensor_boundary(term, len(counts)), coefficient)
                for term, coefficient in tensor_boundary(word, len(counts)).items():
                    accumulate(result, contract(term, counts), coefficient)
                assert {term: value for term, value in result.items() if value} == {word: 1}
                checked += 1
    print(f"Contracted {checked} normalized tensor words below their top degrees.")


def check_reverse_contraction():
    checked = largest = 0
    for counts in ((1,), (1, 1), (1, 2), (2, 2), (1, 1, 1), (2, 1, 1),
                   (2, 2, 1), (2, 2, 2), (3, 2, 2)):
        weight = len(counts)

        def cells(length):
            for word in cartesian_product(range(1, 1 << weight), repeat=length):
                if tuple(map(len, cut_word(word, weight))) == counts:
                    yield word

        for degree in range(1, sum(counts)):
            expected = defaultdict(dict)
            for lower in cells(degree):
                for upper, sign in contract(lower, counts).items():
                    expected[upper][cut_word(lower, weight)] = sign
            for upper in cells(degree + 1):
                preimages = dict(contraction_preimages(cut_word(upper, weight), degree + 1))
                assert preimages == expected[upper]
                checked += 1
                largest = max(largest, len(preimages))
    assert checked == 1750 and largest == 16
    print(f"Reverse contraction matched {checked} exact fibers, with at most {largest} terms.")


def group_comb(word):
    return reduce(commutator, (((cuts, 1),) for cuts in word))


def check_dynkin_moore_correction():
    a, b = ({((i,),): 1} for i in (1, 2))
    cycle = bracket(a, bracket(a, b))
    tensor_primitive = defaultdict(int)
    for word, value in cycle.items():
        accumulate(tensor_primitive, contract(mask_word(word, 2), (1, 1, 1)), value)

    group_factors = []
    lie_primitive = {}
    for masks, exponent in tensor_primitive.items():
        word = cut_word(masks, 3)
        lie = {(word[0],): 1}
        for cuts in word[1:]:
            lie = bracket(lie, {(cuts,): 1})
        group = group_comb(word)
        lie_primitive = add(lie_primitive, lie, exponent)
        factors = group if exponent >= 0 else inverse(group)
        group_factors.extend([factors] * abs(exponent))

    image = defaultdict(int)
    for word, value in lie_primitive.items():
        accumulate(image, tensor_boundary(mask_word(word, 3), 3), value)
    assert {cut_word(word, 3): value for word, value in image.items() if value} == {
        word: 3 * value for word, value in cycle.items()
    }

    lift = moore_representative(product(*group_factors), 3)
    assert all(not apply_face(lift, 3, i) for i in range(3))
    face = magnus_coefficients(apply_face(lift, 3, 3), 3)
    assert face == {(): 1, **{word: -3 * value for word, value in cycle.items()}}
    # In gamma_3/gamma_6 the left-comb assignment is additive and
    # commutes with the simplicial operators. Thus the last face of
    # the lifted tensor primitive is the inverse lift of the cycle.
    predicted_factors = []
    for word, exponent in cycle.items():
        group = group_comb(word)
        factors = group if exponent >= 0 else inverse(group)
        predicted_factors.extend([factors] * abs(exponent))
    predicted = magnus_coefficients(inverse(product(*predicted_factors)), 5)
    assert magnus_coefficients(apply_face(lift, 3, 3), 5) == predicted
    print("Dynkin correction: direct and predicted Moore last faces agree through weight five.")


def chain_boundary(chain, degree):
    result = {}
    for word, coefficient in chain.items():
        result = add(result, normalized_word_boundary(word, degree), coefficient)
    return result


def check_five_divisible_weight():
    # Degree two of the normalized weight-ten circle complex. Use the
    # first independent boundary column, in the Lyndon basis in degree three.
    alpha = {tuple((j,) for j in word): value
             for word, value in expand((1,) * 9 + (2,)).items()}
    assert not chain_boundary(alpha, 2)
    column = {tuple((j,) for j in word): value
              for word, value in expand((1,) * 8 + (2, 3)).items()}
    image = chain_boundary(column, 3)
    pivot = next(term for term, value in image.items() if value % 5)
    scalar = alpha.get(pivot, 0) * pow(image[pivot], -1, 5) % 5
    z = {word: scalar * coefficient for word, coefficient in column.items()}
    residual = add(alpha, chain_boundary(z, 3), -1)
    assert residual and all(coefficient % 5 == 0 for coefficient in residual.values())
    beta = {word: coefficient // 5 for word, coefficient in residual.items()}

    dynkin = {}
    for word, value in beta.items():
        for primitive, coefficient in contract(mask_word(word, 2), (1,) * 10).items():
            letters = cut_word(primitive, 10)
            comb = {(letters[0],): 1}
            for cuts in letters[1:]:
                comb = bracket(comb, {(cuts,): 1})
            dynkin = add(dynkin, comb, coefficient * value)
    assert chain_boundary(dynkin, 3) == {word: 10 * value for word, value in beta.items()}
    integral = add(dynkin, z, 2)
    assert chain_boundary(integral, 3) == {word: 2 * value for word, value in alpha.items()}
    print(f"Weight 10 at five: a modular solve leaves {len(beta)} residual terms.")
    print(f"The exact primitive of twice the cycle has {len(integral)} terms.")


if __name__ == "__main__":
    verify_coefficient_matrices()
    check_weight_steps()
    check_tensor_contraction()
    check_reverse_contraction()
    check_dynkin_moore_correction()
    check_five_divisible_weight()
