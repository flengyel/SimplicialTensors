"""A partial weight-125 Lie filling on the first six symmetrized blocks.

Run with PYTHONPATH=src from the SimplicialTensors root. The default run
recomputes the corrected Curtis coefficients from the fiber oracle.
"""
from collections import Counter
from functools import cache
from itertools import permutations

from curtis_weight125_block_normal_form import admissible_order, coefficient
from curtis_weight125_outer_masks import target_coefficients
from curtis_weight125_reduced_unit import is_matched_upper, marked_reduced_word, possible_upper_alphabets
from curtis_weight125_tensor_readout import (
    basis_coefficient,
    interval_axes,
    lift_through_face_one,
    nondegenerate_product,
)
from simplicial_tensors.tensor_ops import face


def six_block_polynomial():
    """Four commutators; the formal integers 0,...,5 label the first six blocks."""
    a, b, c, d, e, f = range(6)
    x = (a, b)
    return (
        (1, ((x, (c, d)), (e, f))),
        (1, (x, (c, ((d, f), e)))),
        (-1, ((x, (d, e)), (c, f))),
        (1, ((x, (c, e)), (d, f))),
    )


def check_tensor_lift(word):
    """Only d_1 can contribute to these components of the signed boundary."""
    counts = Counter(word)
    names = tuple(counts)
    axes = [interval_axes(lift_through_face_one(c), 47) for c in names]
    surviving = {}
    hits = []
    for i in range(48):
        images = [tuple(face(axis, i) for axis in v) for v in axes]
        if not nondegenerate_product(images):
            continue
        # Read the cut names directly from the images of the interval indicators.
        image_names = [tuple(int(axis.argmax()) for axis in v[1:]) for v in images]
        weights = Counter()
        for original, current in zip(names, image_names, strict=True):
            weights[current] += counts[original]
        surviving[i] = (weights, dict(zip(names, image_names, strict=True)))
        if weights == counts:
            hits.append(i)
            assert all(basis_coefficient(c, v) == 1
                       for c, v in zip(names, images, strict=True))
    assert len(surviving) == 11 and hits == [1]
    assert all(surviving[i][0] != surviving[3][0] for i in surviving if i != 3)
    return tuple(surviving[3][1][c] for c in word)


def verify():
    word = marked_reduced_word()
    face_three = check_tensor_lift(word)
    blocks = tuple(word[j:j + 5] for j in range(0, 125, 5))
    profiles = tuple(tuple(sorted(b)) for b in blocks)
    names = tuple(profiles.index(p) for p in profiles)
    assert all(names.count(i) == 1 for i in range(8))
    terms = six_block_polynomial()
    # Append the other 19 blocks on the right as successive left-nested brackets.
    lifted = []
    for scalar, tree in terms:
        for name in names[6:]:
            tree = (tree, name)
        lifted.append((scalar, tree))

    @cache
    def target(order):
        probe = admissible_order(tuple(blocks[j] for j in order))
        return target_coefficients(probe)[1]

    def boundary(order):
        observed = tuple(names[j] for j in order)
        return sum(scalar * coefficient(tree, observed) for scalar, tree in lifted) % 5

    # On the fixed suffix, every suffix block had to be appended on the right,
    # as none has a profile equal to any of the six leading blocks.
    suffix = tuple(range(6, 25))
    distribution = Counter()
    for prefix in permutations(range(6)):
        order = prefix + suffix
        scalar = sum(k * coefficient(t, prefix) for k, t in terms) % 5
        assert scalar == target(order) == boundary(order)
        distribution[scalar] += 1
    assert distribution == {0: 624, 1: 48, 4: 48}
    print("Six-block coefficients in F_5:", dict(sorted(distribution.items())))

    remaining = tuple(i for i in range(25) if i != 2)
    for position in range(25):
        order = remaining[:position] + (2,) + remaining[position:]
        assert target(order) == boundary(order)
    order = (*range(6), 7, 6, *range(8, 25))
    observed = target(order), boundary(order)
    assert observed == (4, 0)
    # The ten other nondegenerate face images enter the residual. The third
    # face is injective on the 35 names, so it has the straight order's
    # internal multiplicities and tree coefficient. Its multidegree occurs
    # at no other face (checked above). The support-39 prism supplies nothing.
    assert len(set(face_three)) == len(set(word)) == 35
    projected_blocks = tuple(face_three[j:j+5] for j in range(0, 125, 5))
    outgoing = admissible_order(projected_blocks)
    assert target_coefficients(outgoing)[1] == 0
    counts = Counter(outgoing)
    assert not any(is_matched_upper(alphabet, 47, 39)
                   for i in range(1, 47)
                   for alphabet in possible_upper_alphabets(counts, i, 39))
    assert boundary(tuple(range(25))) == 1
    print("On the third-face marked word: target 0, signed boundary 1.")
    print("All 720 prefix orders and 25 insertion positions match.")
    print("Exchanging G and H leaves target 4, boundary 0.")


if __name__ == "__main__":
    verify()
