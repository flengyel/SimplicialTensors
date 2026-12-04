"""One unit coefficient of the Curtis boundary after its support-39 reduction.

Run with PYTHONPATH=src from the SimplicialTensors checkout. This checks the
particular prefix prism in curtis_support_prism, with the fixed lower lifts
in curtis_weight125_outer_masks. The list of generators below specifies an
ordered tensor coefficient, so the test includes all ordinary Lie-chain
contributions to that coefficient.
"""
from collections import Counter
from functools import cache
from hashlib import sha256
from itertools import combinations, permutations, product

from curtis_support_prism import matched_lift
from curtis_weight125_outer_masks import target_coefficients
from curtis_weight125_repeated_probe import ALPHABET, count_orders
from curtis_weight125_terminal_faces import comb_coefficient, lifted_partitions, monotone_image
from simplicial_tensors.sphere_cuts import cut_face_preimages, cut_word_face

DEGREE = 46
THRESHOLD = 39

# Each row gives an early cut pair and the six low-tail cuts of its first
# generator. Its second generator uses the first early cut and the other
# seven positions in 10..22. The last three generators of a block are
# indexed in the existing repeated probe's alphabet.
LOW_ROWS = (
    ((1, 2), (10, 15, 16, 17, 19, 20)),
    ((4, 5), (10, 15, 16, 17, 20, 22)),
    ((1, 3), (10, 14, 15, 18, 19, 22)),
    ((8, 9), (11, 12, 14, 15, 18, 20)),
    ((6, 7), (11, 13, 14, 17, 19, 20)),
    ((4, 5), (10, 12, 15, 16, 17, 22)),
    ((8, 9), (11, 14, 15, 16, 19, 20)),
)
HIGH_TRIPLES = (
    (15, 32, 34), (16, 30, 35), (17, 28, 29), (18, 25, 33),
    (19, 24, 31), (20, 23, 27), (21, 22, 26),
)
RUN_LENGTHS = (2, 4, 2, 2, 2, 2, 4, 2, 3, 2)
RUN_ROWS = (0, 1, 2, 3, 4, 0, 5, 2, 6, 4)
BLOCK_TRIPLES = (1, 6, 4, 6, 5, 2, 3, 0, 1, 4, 5, 0, 5,
                 2, 3, 1, 3, 2, 4, 6, 5, 6, 4, 0, 1)


def marked_reduced_word():
    word = []
    high_indices = iter(BLOCK_TRIPLES)
    for width, row in zip(RUN_LENGTHS, RUN_ROWS, strict=True):
        pair, left_tail = LOW_ROWS[row]
        right_tail = tuple(j for j in range(10, 23) if j not in left_tail)
        low = (pair + left_tail, (pair[0],) + right_tail)
        for offset in range(width):
            high = tuple(ALPHABET[t] for t in HIGH_TRIPLES[next(high_indices)])
            word.extend(high[:offset] + low + high[offset:])
    assert next(high_indices, None) is None
    return tuple(word)


def possible_upper_alphabets(multiplicities, face, threshold):
    """All distinct-letter sets of nondegenerate preimages having large support."""
    stationary = []
    choices = []
    for generator, copies in multiplicities.items():
        lifts = tuple(cut_face_preimages(generator, DEGREE+1, face))
        if len(lifts) == 1:
            stationary.extend(lifts)
            continue
        left, right = lifts
        # If there are multiple copies, either all take the same lift or
        # both lifts occur. The prefix matching depends only on their set.
        choices.append(((left,), (right,), lifts) if copies > 1
                       else ((left,), (right,)))
    for lifted in product(*choices):
        size = len(stationary) + sum(map(len, lifted))
        if size > threshold:
            yield tuple(stationary) + tuple(g for selected in lifted for g in selected)


def is_matched_upper(alphabet, degree, threshold):
    """Test whether any above-threshold word can contribute this prism output."""
    prefixes = sorted({g[:n] for g in alphabet for n in range(1, len(g) + 1)})
    counts = Counter(p[-1] for p in prefixes)
    for level, prefix in enumerate(prefixes, 1):
        if level == prefix[-1] and counts[level] == 1:
            continue
        # matched_lift moves the first misplaced prefix from its peers
        # into the singleton level immediately following them. Every
        # prior prefix is unchanged. Undo that unique possible split.
        cut = prefix[-1]
        if counts[cut] != 1:
            return False
        face = cut - 1
        lower = cut_word_face(alphabet, degree, face, normalized=True)
        if lower is None or len(set(lower)) <= threshold:
            return False
        return matched_lift(lower) == ((-1) ** face, alphabet)
    return False


def check_inverse_matching():
    # Test the singleton criterion against the forward prism on every
    # normalized squarefree alphabet from S^2 in degree five.
    letters = tuple(combinations(range(1, 6), 2))
    tested = positives = 0
    for size in range(3, 5):
        for upper in combinations(letters, size):
            if len(set().union(*upper)) != 5:
                continue
            expected = False
            for face in range(1, 5):
                lower = cut_word_face(upper, 5, face, normalized=True)
                if lower is not None and len(set(lower)) > 2:
                    expected |= matched_lift(lower) == ((-1)**face, upper)
            assert is_matched_upper(upper, 5, 2) == expected
            tested += 1
            positives += expected
    assert 0 < positives < tested


def left_comb_coefficient(image, target):
    """Coefficient at target of [[...[image[0], image[1]],...], image[-1]]."""
    if Counter(image) != Counter(target):
        return 0

    @cache
    def coefficient(left, right):
        if left == right:
            return int(target[left] == image[0])
        leaf = image[right - left]
        # The commutator with the last leaf either appends or prepends it.
        return ((target[right] == leaf) * coefficient(left, right - 1)
                - (target[left] == leaf) * coefficient(left + 1, right)) % 5

    return coefficient(0, len(target) - 1)


def check_elementary_correction(word):
    upper = []
    for letter in word:
        lifts = tuple(cut_face_preimages(letter, DEGREE + 1, 1))
        use_last = 1 in letter and (2 in letter or 3 in letter)
        upper.append(lifts[-1] if use_last else lifts[0])
    upper = tuple(upper)
    assert len(set(upper)) == len(set(word)) == 35
    assert len(set().union(*upper)) == DEGREE + 1
    assert cut_word_face(upper, DEGREE + 1, 1, normalized=True) == word
    assert all(word < word[i:] for i in range(1, len(word)))
    face_coefficients = {}
    for j in range(DEGREE + 2):
        image = cut_word_face(upper, DEGREE + 1, j, normalized=True)
        if image is not None:
            face_coefficients[j] = left_comb_coefficient(image, word)
    assert face_coefficients == {1: 1, 3: 0, 4: 0, 6: 0, 8: 0, 10: 0,
                                 11: 0, 23: 0, 31: 0, 34: 0, 38: 0}
    # The negative sign makes this degree-47 Lie chain cancel the
    # marked unit under subtraction of its alternating boundary.
    correction = -sum((-1)**j * c for j, c in face_coefficients.items()) % 5
    assert correction == 1
    print("Faces of the 35-generator elementary lift:", face_coefficients)
    print("Marked coefficient after subtracting the boundary of the negative left comb: 0.")
    return upper


def check_block_correction(word, upper):
    """Check an ordinary Lie correction on every admissible order of the 25 blocks."""
    shards = tuple(word[k:k+5] for k in range(0, len(word), 5))
    orders = count_orders(shards)
    assert orders == 2132271602244727603200000000000000

    # InnerShuffle uses only these block profiles once six consecutive
    # letters are always distinct. Counts and cut unions are also invariant.
    def profile(block):
        return (monotone_image(c for letter in block for c in letter),
                frozenset(lifted_partitions(block)))
    for shard in shards:
        reference = profile(shard)
        assert all(profile(order) == reference for order in permutations(shard))

    partner = word[:3] + (word[4], word[3]) + word[5:]
    assert all(len(set(partner[k:k+6])) == 6 for k in range(120))
    assert target_coefficients(partner) == (1, 1)
    faces = {i: face for i in range(DEGREE + 2)
             if (face := cut_word_face(upper, DEGREE + 1, i, normalized=True)) is not None}
    assert [i for i, face in faces.items() if Counter(face) == Counter(word)] == [1]
    assert all(left_comb_coefficient(face, partner) == 0 for face in faces.values())

    # Symmetrize each five-letter input, then take the left comb on those
    # 25 Lie inputs. The symmetrization is the sum of the 24 five-letter
    # left combs with fixed first letter modulo 5. With k letters before
    # that letter each coefficient is (-1)^k binomial(4,k) = 1 mod 5.
    # comb_coefficient reads the target only by its sorted five-letter
    # blocks, so this face vector holds for every counted order.
    for target in (word, partner):
        coeff = {i: comb_coefficient(face, target) for i, face in faces.items()}
        assert coeff == {i: int(i == 1) for i in faces}
        assert -sum((-1)**i * c for i, c in coeff.items()) % 5 == 1
    print(f"The negative symmetrized block comb cancels {orders:,} reduced unit coefficients.")

    # Move the third block to the front. Adjust two internal orders to
    # retain the six-distinct-letters condition used by the Curtis evaluator.
    moved = [shards[2], *shards[:2], *shards[3:]]
    moved[2] = tuple(moved[2][j] for j in (0, 1, 3, 4, 2))
    moved[3] = tuple(moved[3][j] for j in (1, 0, 2, 3, 4))
    probe = sum(moved, ())
    assert Counter(probe) == Counter(word)
    assert all(len(set(probe[k:k+6])) == 6 for k in range(120))
    _, initial = target_coefficients(probe)
    added = -sum((-1)**i * comb_coefficient(face, probe)
                 for i, face in faces.items()) % 5
    assert (initial, added, (initial - added) % 5) == (0, 4, 1)
    print("Move the third block first: target 0, trial boundary 4, residual 1 mod 5.")



def verify():
    check_inverse_matching()
    word = marked_reduced_word()
    multiplicities = Counter(word)
    assert len(word) == 125 and Counter(multiplicities.values()) == {4: 22, 3: 11, 2: 2}
    assert all(len(set(word[k:k+6])) == 6 for k in range(120))
    assert all(len(set().union(*word[k:k+5])) == 39 for k in range(0, 125, 5))
    assert target_coefficients(word) == (1, 1)

    # In the normalized complex d0 and d47 kill a generator. For each
    # interior face enumerate every possible degree-47 alphabet N
    # with d_i N equal to the marked alphabet and |N| > 39.
    candidate_count = 0
    for face in range(1, DEGREE + 1):
        for upper in possible_upper_alphabets(multiplicities, face, THRESHOLD):
            candidate_count += 1
            assert not is_matched_upper(upper, DEGREE+1, THRESHOLD)
    assert candidate_count == 3663
    print(f"Checked {candidate_count:,} (interior face, upper alphabet) pairs.")
    print("None can occur in the above-threshold prefix prism.")
    print("Marked coefficient mod 5: Curtis target 1, boundary of its prism 0, reduced target 1.")
    print("Word digest:", sha256(repr(word).encode()).hexdigest())
    upper = check_elementary_correction(word)
    check_block_correction(word, upper)


if __name__ == "__main__":
    verify()
