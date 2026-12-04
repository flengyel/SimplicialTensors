"""Evaluate alphabet quotients of universal free-group lifts at weight 25.

A naive lift inserts the integral top shuffle in the inner position and
the terminal Bockstein in the outer position. Its integer last-face
coefficients detect a failure in weight 25. Taking the Bockstein of the
whole composite gives a corrected leading Lie cycle.
"""

from collections import defaultdict
from functools import cache, reduce
from itertools import combinations, permutations, product as cartesian
from math import prod

from simplicial_tensors.sphere_cuts import contraction_preimages, cut_face_preimages

from curtis_lambda_at_five import LAMBDA, MU, PRIME, basis
from curtis_stem38_source_fibers import (
    INPUT_DIMENSION, bockstein_coefficient, marked_word, shuffle_coefficient,
)
from filtered_sphere_fibers import (
    commutator, delete_vertex, inverse, magnus_coefficient, product,
)


STEM = 39
DEGREE = INPUT_DIMENSION + STEM


def commutator_comb(words):
    return reduce(commutator, words)


def bit_set(cuts):
    return sum(1 << (cut - 1) for cut in cuts)


def cut_set(bits):
    cuts = []
    while bits:
        bit = bits & -bits
        cuts.append(bit.bit_length())
        bits -= bit
    return tuple(cuts)


def disjoint_partitions(cut_sets):
    """Enumerate lexicographic five-part disjoint subfamilies."""
    entries = [(cuts, bit_set(cuts)) for cuts in cut_sets]

    def visit(index, mask, parts):
        missing = PRIME - len(parts)
        if not missing:
            yield mask, parts
        else:
            for i in range(index, len(entries) - missing + 1):
                cuts, bits = entries[i]
                if not bits & mask:
                    yield from visit(i + 1, bits | mask, parts + (cuts,))

    yield from visit(0, 0, ())


def projection_to_letters(letters, degree, face):
    if face is None:
        return {cut: cut for cut in letters}
    result = {pre: cut for cut in letters for pre in cut_face_preimages(cut, degree, face)}
    assert all(delete_vertex(pre, degree, face) == cut for pre, cut in result.items())
    return result


@cache
def shuffle_lift_coefficient(target, mu_index, face, *, outer_mu=False):
    """The coefficients for inner group words on a short ordered interval."""
    if not PRIME <= len(target) < 2 * PRIME:
        raise ValueError("interval length must be at least 5 and below 10")
    base = 2 * mu_index
    outer_base = 2 * (PRIME - mu_index)
    degree = DEGREE + int(outer_mu)
    outer_terminal = tuple(range(PRIME * outer_base + int(outer_mu), degree + 1))
    projection = projection_to_letters(set(target), degree, face)
    alphabet = defaultdict(list)
    for cuts in projection:
        alphabet[cuts[base:]].append(cuts[:base])

    result = defaultdict(int)
    support = set(target)
    for suffix, cores in alphabet.items():
        for mask, parts in disjoint_partitions(sorted(cores)):
            outer = cut_set(mask) + suffix
            if outer[outer_base:] != outer_terminal:
                continue
            images = [projection[core + suffix] for core in parts]
            if set(images) != support:
                # A nonconstant coefficient of the group commutator uses
                # all five input letters before projection.
                continue
            flattened = tuple(cut for core in parts for cut in core)
            sign = (-1) ** sum(a > b for i, a in enumerate(flattened)
                               for b in flattened[i + 1:])
            words = [((cut, 1),) for cut in images]
            for rest in permutations(words[1:]):
                comm = commutator_comb((words[0], *rest))
                if comm:
                    result[outer[:outer_base]] += magnus_coefficient(comm if sign == 1 else inverse(comm), target)
    return {cuts: coefficient for cuts, coefficient in result.items() if coefficient}


def compositions(total, terms):
    if terms == 1:
        yield (total,)
    else:
        for first in range(PRIME, total - (terms - 1) * PRIME + 1):
            for rest in compositions(total - first, terms - 1):
                yield first, *rest


def lift_coefficient(target, mu_index, face=None, *, outer_mu=False):
    """Exact raw free-group Magnus coefficient through degree 29."""
    if not PRIME**2 <= len(target) < (PRIME + 1) * PRIME:
        raise ValueError("this lift evaluator supports weights 25 through 29")
    outer_base = 2 * (PRIME - mu_index)
    outer_coefficient = shuffle_coefficient if outer_mu else bockstein_coefficient
    coefficient = 0
    for lengths in compositions(len(target), PRIME):
        left = 0
        choices = []
        for length in lengths:
            right = left + length
            choices.append(shuffle_lift_coefficient(target[left:right], mu_index, face, outer_mu=outer_mu))
            left = right
            if not choices[-1]:
                break
        else:
            for factors in cartesian(*(choice.items() for choice in choices)):
                outer, weights = zip(*factors)
                if len(set(outer)) == PRIME:
                    coefficient += prod(weights) * outer_coefficient(outer, outer_base)
    return coefficient


def normalized_last_face_coefficient(target, mu_index):
    """Coefficient of the exact Moore last face on a covering word."""
    if len(set().union(*target)) != DEGREE - 1:
        raise ValueError("target must cover every cut of the last face")
    return sum((-1)**(face + DEGREE) * lift_coefficient(target, mu_index, face)
               for face in range(DEGREE + 1))


def integral_bockstein_coefficient(target, mu_index):
    """Top coefficient of the integral cycle ∂(μ-prefix composite)/5."""
    if len(target) != PRIME**2 or len(set().union(*target)) != DEGREE:
        raise ValueError("expected a covering term of weight 25 and degree 47")
    boundary = sum((-1)**face * lift_coefficient(target, mu_index, face, outer_mu=True)
                   for face in range(DEGREE + 2))
    assert boundary % PRIME == 0
    return boundary // PRIME


def naive_boundary_probe(mu_index):
    symbols = (MU, mu_index), (LAMBDA, PRIME - mu_index)
    source = list(marked_word(symbols))
    a, b = (list(source[j]) for j in (2 * PRIME, 2 * PRIME + 1))
    face = a[0]
    assert a[1] == face + 1
    a[1], b[0] = b[0], a[1]
    source[2 * PRIME], source[2 * PRIME + 1] = tuple(sorted(a)), tuple(sorted(b))
    target = tuple(delete_vertex(cuts, DEGREE, face) for cuts in source)
    assert None not in target and len(set().union(*target)) == DEGREE - 1
    return face, target


def inner_comb_coefficient(order, exponent, target):
    word = commutator_comb(tuple(((cuts, 1),) for cuts in order))
    if exponent < 0:
        word = inverse(word)
    return magnus_coefficient(product(*((word,) * abs(exponent))), target)


@cache
def inner_last_face(target, base=2):
    """Last-face coefficient for an inner shuffle on five blocks of size base."""
    alphabet = set(target)
    result = 0
    degree = PRIME * base
    for index in range(degree + 1):
        projection = projection_to_letters(alphabet, degree, index)
        for _, parts in disjoint_partitions(sorted(projection)):
            images = tuple(projection[cuts] for cuts in parts)
            if set(images) == alphabet:
                scale = (-1)**index * shuffle_coefficient(parts, base)
                result += sum(inner_comb_coefficient((images[0], *rest), scale, target)
                              for rest in permutations(images[1:]))
    return result


@cache
def inner_bockstein(target, base=2):
    """Bockstein coefficient for an inner probe covering all its cuts."""
    support = sorted(set(target))
    result = 0
    for rest in permutations(support[1:]):
        order = support[0], *rest
        scale = bockstein_coefficient(order, base)
        if scale:
            result += inner_comb_coefficient(order, scale, target)
    return result


def compact_boundary_coefficient(target):
    """Query C(D)-5^5 C(B) on the covering probes below."""
    assert len(set().union(*target)) == DEGREE - 1
    total = 0
    supported_splits = []
    for lengths in compositions(len(target), PRIME):
        blocks = []
        start = 0
        for length in lengths:
            blocks.append(target[start:start + length])
            start += length
        outer = tuple(tuple(sorted(set().union(*block))) for block in blocks)
        if any(len(set(block)) > PRIME or len(cuts) > 15 for cuts, block in zip(outer, blocks)):
            continue
        assert all(len(cuts) == 15 for cuts in outer)
        supported_splits.append(lengths)
        scale = bockstein_coefficient(tuple(cuts[:8] for cuts in outer), 8)
        if not scale:
            continue
        reindexed = tuple(
            tuple(tuple(cuts.index(cut) + 1 for cut in letter) for letter in block)
            for cuts, block in zip(outer, blocks)
        )
        assert all(letter[2:] == tuple(range(10, 16))
                   for block in reindexed for letter in block)
        cores = tuple(tuple(letter[:2] for letter in block) for block in reindexed)
        assert all(len(set(block)) == PRIME and len(set().union(*block)) == 9
                   for block in cores)
        total += scale * (prod(map(inner_last_face, cores)) - PRIME**PRIME * prod(map(inner_bockstein, cores)))
    assert supported_splits == [(5, 5, len(target) - 20, 5, 5)]
    return total


def compact_probe(central_block):
    ordinary = ((1, 2), (1, 3), (4, 5), (6, 7), (8, 9))
    blocks = ordinary, ordinary, central_block, ordinary, ordinary
    mark = marked_word(((MU, 1), (LAMBDA, 4)))
    outer = tuple(tuple(sorted(set().union(*mark[k:k + PRIME]) - {DEGREE}))
                  for k in range(0, PRIME**2, PRIME))
    return tuple(tuple(cuts[j - 1] for j in letter + tuple(range(10, 16)))
                 for cuts, block in zip(outer, blocks) for letter in block)


def supported_dynkin_shuffles(word, pivot):
    """Keep inverse comb shuffles that admit the five-block size bounds."""
    left = word[1:pivot + 1][::-1]
    right = word[pivot + 1:]
    alphabet = sorted(set(word))
    cut_masks = {cuts: bit_set(cuts) for cuts in alphabet}
    letter_masks = {cuts: 1 << i for i, cuts in enumerate(alphabet)}

    def transitions(i, j, completed, length, cuts, letters):
        remaining = len(word) - 1 - i - j
        if 5 <= length <= 9 and completed < 4 and remaining >= 5 * (4 - completed):
            yield (i, j, completed + 1, 0, 0, 0), None
        if length < 9:
            for side, position, take_left in ((left, i, 1), (right, j, 0)):
                if position == len(side):
                    continue
                cut_set = side[position]
                extended_cuts = cuts | cut_masks[cut_set]
                extended_letters = letters | letter_masks[cut_set]
                if extended_cuts.bit_count() <= 15 and extended_letters.bit_count() <= 5:
                    yield (
                        i + take_left, j + 1 - take_left, completed, length + 1,
                        extended_cuts, extended_letters,
                    ), cut_set

    @cache
    def can_finish(i, j, completed, length, cuts, letters):
        if i + j + 1 == len(word):
            return completed == 4 and 5 <= length <= 9
        return any(can_finish(*next_state) for next_state, _ in
                   transitions(i, j, completed, length, cuts, letters))

    def visit(state, blocks, current):
        i, j, _, _, _, _ = state
        if i + j + 1 == len(word):
            yield (*blocks, current)
            return
        for next_state, cuts in transitions(*state):
            if can_finish(*next_state):
                if cuts is None:
                    yield from visit(next_state, (*blocks, current), ())
                else:
                    yield from visit(next_state, blocks, (*current, cuts))

    first = word[0]
    state = (0, 0, 0, 1, cut_masks[first], letter_masks[first])
    if can_finish(*state):
        yield from visit(state, (), (first,))


def dynkin_primitive_coefficient(upper):
    """One exact coefficient of D_29 h on the selected compact-lift probe.

    Fix the Dynkin pivot j and put that factor first. The inverse comb
    terms are shuffles of the reversed left queue and the right queue,
    with common sign (-1)^j. The contraction fiber is independent of the
    order of the other factors whenever its matching stays within the
    first factor's cuts. The checks below certify that condition for
    this probe and every emitted lower word.
    """
    assert len(upper) == 29 and all(len(row) == INPUT_DIMENSION for row in upper)
    first_seven = set(range(1, INPUT_DIMENSION))
    paths, nonzero = 0, 0
    raw_coefficient = 0
    query = cache(compact_boundary_coefficient)
    for j in range(len(upper)):
        ordered = (upper[j], *upper[:j], *upper[j + 1:])
        assert not first_seven.issubset(ordered[0])
        for lower, sign in contraction_preimages(ordered, DEGREE):
            # Swapping the pivot to the left can lengthen the matching
            # prefix by at most one, so the stopping decision also uses
            # only the first factor.
            assert not first_seven.issubset(lower[0])
            for blocks in supported_dynkin_shuffles(lower, j):
                assert tuple(map(len, blocks)) == (5, 5, 9, 5, 5)
                assert all(len(set(block)) == PRIME for block in blocks)
                unions = tuple(tuple(sorted(set().union(*block))) for block in blocks)
                assert all(len(cuts) == 15 and cuts[8:] == tuple(range(40, 47))
                           for cuts in unions)
                target = sum(blocks, ())
                assert all(a != b for a, b in zip(target, target[1:]))
                value = query(target)
                paths += 1
                nonzero += bool(value)
                raw_coefficient += (-1) ** j * sign * value
    assert (paths, nonzero, raw_coefficient) == (106, 12, 15000)
    scale = prod(2**29 - 2**k for k in (26, 27, 28))
    return raw_coefficient * scale


def check_compact_lift():
    weight_26 = compact_probe(((1, 2), (1, 3), (1, 2), (4, 5), (6, 7), (8, 9)))
    assert compact_boundary_coefficient(weight_26) == -1875
    target = compact_probe(((1, 2), (8, 9), (1, 3), (4, 5), (6, 7), (8, 9),
                            (1, 2), (1, 3), (4, 5)))
    assert compact_boundary_coefficient(target) == -3750
    # Split cut column one, reserving the second half for the first factor.
    # The selected word has no adjacent repeats in either source preimage.
    upper = ((2, *(cut + 1 for cut in target[0][1:])),
             *(tuple(cut + (cut > 1) for cut in row) for row in target[1:]))
    preimages = tuple(contraction_preimages(upper, DEGREE))
    assert len(preimages) == 2 and preimages[0] == (target, -1)
    assert all(left != right for word, _ in preimages for left, right in zip(word, word[1:]))
    scale = prod(2**29 - 2**k for k in (26, 27, 28))
    coefficients = [sign * scale * compact_boundary_coefficient(word)
                    for word, sign in preimages]
    assert coefficients == [190405816589304095016222720000, 0]
    print(f"Compact lift at weight 29: tensor primitive coefficient {sum(coefficients)}.")
    print("The selected primitive coefficient uses two last-face probes.")
    dynkin_coefficient = dynkin_primitive_coefficient(upper)
    assert dynkin_coefficient == 761623266357216380064890880000
    print(f"Compact lift at weight 29: Dynkin primitive coefficient {dynkin_coefficient}.")



def check_calibrated_leading_last_face():
    """Read coefficients of the calibrated alternating lift."""
    mark = marked_word(((MU, 4), (LAMBDA, 1)))
    outer = tuple(tuple(sorted(set().union(*mark[k:k + PRIME]) - {DEGREE}))
                  for k in range(0, PRIME**2, PRIME))
    # The fourth inner shuffle starts in degree 40. Its last face lies
    # in degree 39 without a suspension suffix.
    a, b, c, d, e = (tuple(cut for cut in cuts if cut <= 39)
                     for cuts in marked_word(((LAMBDA, 4),)))
    for expanded, expected in (
        ((a, b, c, d, e, a), -625),
        ((b, e, c, d, c, e, b, c, a), 625),
    ):
        inner = (expanded,) + ((c, d, e, b, a),) * 4
        target = tuple(tuple(cuts[j - 1] for j in letter)
                       for cuts, block in zip(outer, inner) for letter in block)
        assert len(set().union(*target)) == DEGREE - 1
        assert all(left != right for left, right in zip(target, target[1:]))

        supported = []
        for sizes in compositions(len(target), PRIME):
            start = 0
            widths = []
            support_sizes = []
            for size in sizes:
                block = target[start:start + size]
                widths.append(len(set().union(*block)))
                support_sizes.append(len(set(block)))
                start += size
            # The first three lifts use inner generators of degree at most 32.
            assert max(widths) > 32
            if max(widths) <= 39 and max(support_sizes) <= PRIME:
                supported.append(sizes)
        assert supported == [tuple(map(len, inner))]

        outer_coefficient = bockstein_coefficient(tuple(cuts[:2] for cuts in outer), 2)
        last_face = tuple(inner_last_face(block, 8) for block in inner)
        bockstein = tuple(inner_bockstein(block, 8) for block in inner)
        assert outer_coefficient == 1
        assert last_face[1:] == (5, 5, 5, 5) and bockstein == (0, 1, 1, 1, 1)
        # The fourth corrected summand enters the calibrated lift with sign -1.
        value = -outer_coefficient * (prod(last_face) - PRIME**PRIME * prod(bockstein))
        assert value == expected
        print(f"Calibrated alternating source: weight-{len(target)} coefficient {value}.")
        if len(target) == 29:
            # With no adjacent repeats, a generator power contributes
            # only its linear term at every position of this probe.
            corrected = value * prod(2**29 - 2**k for k in (26, 27, 28))
            assert corrected == 31734302764884015836037120000
            print(f"Calibrated last face after the power corrections: {corrected}.")



def calibrated_block_probe(pairs, patterns, *, rotations=None):
    """Evaluate a marked word with six to nine blocks on the calibrated boundary."""
    block_count = len(pairs)
    assert 6 <= block_count <= 9 and len(patterns) == block_count
    if rotations is None:
        rotations = range(block_count)
    assert len(rotations) == block_count
    assert patterns[-1] == "abcde" and all(set(p) == set("abcde") for p in patterns)
    outer = tuple(pair + tuple(range(10, DEGREE)) for pair in pairs)
    template = tuple(tuple(j for j in row if j <= 39)
                     for row in marked_word(((LAMBDA, 4),)))
    blocks = []
    last_faces = []
    bocksteins = []
    for k, cuts, pattern in zip(rotations, outer, patterns):
        # Rotate coordinates 2,...,39, fixing the unique repeated cut 1.
        inner = tuple(tuple(sorted(1 if j == 1 else 2 + (j - 2 + k) % 38
                                   for j in row)) for row in template)
        alphabet = dict(zip("abcde", inner))
        inner = tuple(alphabet[symbol] for symbol in pattern)
        assert PRIME <= len(inner) < 2 * PRIME
        last_faces.append(inner_last_face(inner, 8))
        bocksteins.append(inner_bockstein(inner, 8))
        block = tuple(tuple(cuts[j - 1] for j in row) for row in inner)
        assert set().union(*block) == set(cuts)
        blocks.append(block)

    word = tuple(letter for block in blocks for letter in block)
    assert len(set(word)) == PRIME * block_count
    assert all(left != right for left, right in zip(word, word[1:]))
    assert len(set().union(*word)) == DEGREE - 1
    # An interval of length n in one inner factor uses at most floor(n/5)
    # positive commutator terms, each on at most five letters, inside 40 cuts.
    supported = []
    for arity in range(PRIME, len(word) // PRIME + 1):
        for lengths in compositions(len(word), arity):
            start = 0
            for length in lengths:
                interval = word[start:start + length]
                if (len(set(interval)) > PRIME * (length // PRIME)
                        or len(set().union(*interval)) > 40):
                    break
                start += length
            else:
                supported.append(lengths)
    assert supported == [tuple(map(len, blocks))]
    # Each surviving block covers 39 cuts; the first three lifts use at most 32.

    # First compact factor: an early face preserving the inner dimension
    # must realize the final block on 39 of its 40 cuts. It omits cut 1.
    # Q covers all 40 cuts and d_0 Q = 0. Every later Moore correction
    # misses a cut other than 1. The final block here has length five.
    # An early face that drops an inner vertex kills the Moore generator.
    assert outer[-1] == tuple(range(8, DEGREE))
    for face in range(DEGREE):
        for pair in combinations(range(1, 10), 2):
            image = delete_vertex(pair + tuple(range(10, DEGREE + 1)), DEGREE, face)
            if image is not None and set(outer[-1]) <= set(image):
                assert image[1:] == outer[-1]
    outer_bockstein = inner_bockstein(pairs, 2)
    assert abs(outer_bockstein) == 1
    final_face = prod(last_faces) * outer_bockstein

    # Second compact factor: an early face dropping an inner vertex
    # kills b. At face 47 all inputs lose their terminal vertex; each
    # then starts in weight six. Lower arities were excluded above.
    assert len(word) < (PRIME + 1) * block_count
    # A surjective face retains all 39 cuts in the receiving block.
    @cache
    def outer_shuffle_coefficient(word_of_pairs):
        support = sorted(set(word_of_pairs))
        if len(support) != PRIME or len(set().union(*support)) != 10:
            return 0
        value = 0
        for rest in permutations(support[1:]):
            order = support[0], *rest
            sign = shuffle_coefficient(order, 2)
            value += inner_comb_coefficient(order, sign, word_of_pairs)
        return value

    suffix = tuple(range(11, DEGREE + 1))
    raw_faces = {}
    for face in range(DEGREE + 1):
        choices = [tuple(pre[:2] for pre in cut_face_preimages(cuts, DEGREE, face)
                         if pre[2:] == suffix) for cuts in outer]
        value = sum(outer_shuffle_coefficient(terms) for terms in cartesian(*choices))
        if value:
            raw_faces[face] = value
    assert raw_faces == {1: -inner_last_face(pairs, 2)}
    signed_faces = sum((-1)**(DEGREE + i) * value for i, value in raw_faces.items())
    raw = -(final_face + PRIME**4 * signed_faces * prod(bocksteins))
    return raw, tuple(last_faces), tuple(bocksteins)


def six_block_probe(patterns):
    pairs = ((1, 2), (4, 5), (1, 2), (6, 7), (1, 3), (8, 9))
    return calibrated_block_probe(pairs, patterns)


def check_calibrated_weight_thirty():
    raw, last_faces, bocksteins = six_block_probe(("abcde",) * 6)
    assert last_faces == (5,) * 6 and bocksteins == (1,) * 6
    assert raw == -15000
    powered = raw * prod(2**30 - 2**k for k in (26, 27, 28))
    # Every monomial from one K_29 comb uses at most 29 distinct letters.
    # Products of two nonconstant comb terms begin in weight 58.
    corrected = 29 * powered
    assert corrected == -331306120865389125328227532800000
    print(f"Calibrated weight 30: raw {raw}, after power corrections {powered}.")
    print(f"After the weight-29 correction: {corrected} (comb contribution zero).")


def check_calibrated_weight_thirty_three():
    raw, last_faces, bocksteins = six_block_probe(("abcdea",) * 3 + ("abcde",) * 3)
    assert last_faces == (1, 1, 1, 5, 5, 5) and bocksteins == (0, 0, 0, 1, 1, 1)
    assert raw == -125
    # 30 distinct letters exclude K_29. Unequal neighbors exclude higher
    # powers of a single letter in all six generator power substitutions.
    steps = (26, 27, 28, 30, 31, 32)
    multiplier = 29 * prod(2**33 - 2**k for k in steps)
    corrected = raw * multiplier
    assert corrected == -452118747092525260100263311402521615834732314995159195451392000
    assert corrected % 625 == 500
    assert 29 * prod(2**25 - 2**k for k in steps) % PRIME == 1
    print(f"Calibrated weight 33: raw {raw}, after corrections {corrected}.")

    # Concentrate the extra letters in the first block as a second check.
    other, last_faces, bocksteins = six_block_probe(("abcabcde",) + ("abcde",) * 5)
    assert last_faces == (1, 5, 5, 5, 5, 5) and bocksteins == (0, 1, 1, 1, 1, 1)
    assert other == -3125
    print(f"Second weight-33 probe: raw {other}, after corrections {other * multiplier}.")


def check_calibrated_weight_thirty_seven():
    pairs = ((1, 2), (4, 5), (1, 3), (4, 5), (1, 2), (6, 7), (8, 9))
    short = ("abcde",) * 5
    assert inner_last_face(pairs, 2) == -2
    raw, last_faces, bocksteins = calibrated_block_probe(pairs, ("abacde",) * 2 + short)
    assert last_faces == (2, 2, 5, 5, 5, 5, 5) and bocksteins == (1,) * 7
    assert raw == -(2**2 * 5**5 + 2 * 5**4) == -13750

    # The K_29 and K_33 comb terms vanish on 35 distinct letters.
    # With unequal neighbors all nine power substitutions act by scalars.
    steps = (26, 27, 28, 30, 31, 32, 34, 35, 36)
    multiplier = 29 * 33 * prod(2**37 - 2**k for k in steps)
    corrected = raw * multiplier
    assert corrected % 5**5 == 1875
    assert 29 * 33 * prod(2**25 - 2**k for k in steps) % PRIME == 1
    print(f"Calibrated weight 37: raw {raw}, after corrections {corrected}.")

    # Changing the two long blocks removes the entire second compact factor.
    other, last_faces, bocksteins = calibrated_block_probe(pairs, ("abcdea",) * 2 + short)
    assert last_faces == (1, 1, 5, 5, 5, 5, 5) and bocksteins == (0, 0, 1, 1, 1, 1, 1)
    assert other == -3125
    print(f"Second weight-37 probe: raw {other}, after corrections {other * multiplier}.")


def check_calibrated_weight_forty_one():
    pairs = ((1, 2), (4, 5), (1, 2), (6, 7), (1, 2), (4, 5), (1, 3), (8, 9))
    short = ("abcde",) * 7
    assert inner_last_face(pairs, 2) == 1

    # The first block kills the first factor and detects the second.
    raw, last_faces, bocksteins = calibrated_block_probe(pairs, ("cadbce",) + short)
    assert last_faces == (0,) + (5,) * 7 and bocksteins == (1,) * 8
    assert raw == 5**4

    # Forty distinct letters exclude all three Dynkin combs.
    steps = (26, 27, 28, 30, 31, 32, 34, 35, 36, 38, 39, 40)
    dynkin = 29 * 33 * 37
    multiplier = dynkin * prod(2**41 - 2**k for k in steps)
    corrected = raw * multiplier
    assert corrected % 5**5 == 2500
    assert dynkin * prod(2**25 - 2**k for k in steps) % PRIME == 4
    print(f"Calibrated weight 41: raw {raw}, after corrections {corrected}.")

    # Change only the first block so both compact factors contribute.
    other, last_faces, bocksteins = calibrated_block_probe(pairs, ("abacde",) + short)
    assert last_faces == (2,) + (5,) * 7 and bocksteins == (1,) * 8
    assert other == -(2 * 5**7 - 5**4) == -249 * raw
    assert other * multiplier % 5**5 == 2500
    print(f"Second weight-41 probe: raw {other}, after corrections {other * multiplier}.")


def check_weight_forty_one_correction():
    # Probe the actual last face after the Dynkin step at 41 and powers 42–44.
    pairs = ((1, 2), (4, 5), (1, 2), (6, 7), (1, 3), (4, 5), (1, 2), (6, 7), (8, 9))
    assert inner_bockstein(pairs, 2) == inner_last_face(pairs, 2) == -1
    # Shift the ninth block by 17 to distinguish all 45 letters.
    raw, last_faces, bocksteins = calibrated_block_probe(
        pairs, ("abcde",) * 9, rotations=(*range(8), 17)
    )
    assert last_faces == (5,) * 9 and bocksteins == (1,) * 9
    assert raw == 5**9 - 5**4
    steps = tuple(k for k in range(26, 45) if k % 4 != 1)
    dynkin = 29 * 33 * 37 * 41
    corrected = raw * dynkin * prod(2**45 - 2**k for k in steps)
    assert corrected % 5**5 == 1250
    assert dynkin * prod(2**25 - 2**k for k in steps) % PRIME == 3
    print(f"After clearing weight 41 through 44: weight-45 coefficient {corrected}.")


def check_terminal_split(probes, degree):
    """Verify the degree-47 left-comb witnesses for the twelve raw probes."""
    from collections import Counter

    multisets = [frozenset(Counter(probe).items()) for probe in probes]
    assert len(set(multisets)) == len(probes)
    for probe in probes:
        assert all(cuts[-1] == degree for cuts in probe)
        assert probe.count(probe[0]) == 1
        lift = (probe[0], *(cuts[:-1] + (degree + 1,) for cuts in probe[1:]))
        for face in range(degree + 2):
            images = {cuts: delete_vertex(cuts, degree + 1, face) for cuts in set(lift)}
            if face == degree:
                # The left-nested bracket has self-coefficient one because
                # the first letter occurs once. No other probe has its multiset.
                assert tuple(images[cuts] for cuts in lift) == probe
            elif None not in images.values():
                # All surviving terms have a letter lacking the final cut.
                assert any(image[-1] < degree for image in images.values())
    print(f"Exact terminal-split boundaries give the identity on {len(probes)} marked probes.")


def terminal_product_pair(probe, degree, largest):
    """Use two choices per slot and subtract the word omitting the last cut."""
    lower = []
    for cuts in probe:
        missing = set(range(1, degree)) - set(cuts)
        replacement = (max if largest else min)(missing)
        lower.append(tuple(sorted((*cuts[:-1], replacement))))
    return tuple(zip(probe, lower)), tuple((cuts,) for cuts in lower)


def check_weight625_detector():
    """Look for boundary annihilators on raw and factored weight-625 probes."""
    from numpy.random import default_rng

    from curtis_lambda_at_five import rank
    from simplicial_tensors.lie_boundary_probes import LieBoundaryProbes

    def check(evaluation, size, *, subtract=False):
        rng = default_rng(625)
        rows = []
        for trial in range(1, size + 5):
            row = evaluation.random_row(rng, PRIME)
            if subtract:
                row = tuple((left - right) % PRIME for left, right in zip(row[:size], row[size:]))
            rows.append(row)
            if rank(rows) == size:
                print(f"Random boundary evaluations reach rank {size}/{size} on trial {trial}.", flush=True)
                return
        raise AssertionError(f"boundary rank was {rank(rows)} after {len(rows)} evaluations")

    degree = 46
    probes = tuple(marked_word(word) for word in basis(38, 4, 4))
    check_terminal_split(probes, degree)
    check(LieBoundaryProbes.from_words(probes, degree), len(probes))

    # Three supports of the small lambda-algebra detector give six factored
    # probes by retaining the least or greatest available replacement cut.
    symbols = (
        ((LAMBDA, 1), (MU, 1), (MU, 1), (LAMBDA, 2)),
        ((MU, 1), (LAMBDA, 1), (MU, 1), (LAMBDA, 2)),
        ((MU, 1), (MU, 1), (LAMBDA, 1), (LAMBDA, 2)),
    )
    products, degenerate = zip(*(terminal_product_pair(marked_word(word), degree, largest)
                                 for word in symbols for largest in (False, True)))
    assert all(len(set().union(*(choices[0] for choices in term))) == degree for term in products)
    assert all(len(set().union(*(choices[0] for choices in term))) == degree - 1
               for term in degenerate)
    print(f"Each of the {len(products)} factored probes covers all 625 terminal multiplicities.", flush=True)
    check(LieBoundaryProbes(products + degenerate, degree), len(products), subtract=True)



def main():
    representatives = [marked_word(monomial) for monomial in
                       basis(STEM, 2, INPUT_DIMENSION // 2)]
    matrix = [[lift_coefficient(word, i) for i in range(1, PRIME)]
              for word in representatives]
    identity = [[int(i == j) for i in range(PRIME - 1)] for j in range(PRIME - 1)]
    assert matrix == identity
    print("Naive lifts in weight 25, marked-coefficient matrix:", matrix, flush=True)
    boundary_matrix = []
    for i in range(1, PRIME):
        face, word = naive_boundary_probe(i)
        row = [normalized_last_face_coefficient(word, j) for j in range(1, PRIME)]
        boundary_matrix.append(row)
        print(f"Probe from raw face {face}: Moore last-face row {row}", flush=True)
    assert boundary_matrix == [[PRIME * value for value in row] for row in identity]
    bockstein_matrix = [[integral_bockstein_coefficient(word, i) for i in range(1, PRIME)]
                          for word in representatives]
    assert bockstein_matrix == identity
    print("Integral Bocksteins in weight 25, marked-coefficient matrix:",
          bockstein_matrix, flush=True)
    check_compact_lift()
    check_calibrated_leading_last_face()
    check_calibrated_weight_thirty()
    check_calibrated_weight_thirty_three()
    check_calibrated_weight_thirty_seven()
    check_calibrated_weight_forty_one()
    check_weight_forty_one_correction()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--detector", action="store_true",
                        help="test supports for a weight-625 Magnus detector")
    if parser.parse_args().detector:
        check_weight625_detector()
    else:
        main()
