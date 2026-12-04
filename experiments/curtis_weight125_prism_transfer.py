"""Transfer one complete weight-125 multidegree through the support prism.

Let b be the Curtis last face with the lower corrections used by the coefficient
oracle. For one of its nonzero multidegrees D we form b' = b - ∂h(b_D).
Compute three coefficients of b' by enumerating all the ordered preimages of
one marked tensor word at each of the three lower-support target multidegrees.
"""
from collections import Counter, defaultdict
from itertools import combinations, islice, product

from curtis_support_prism import add_multiple, apply_prism, boundary, prism
from curtis_weight125_alternating_cuts import marked_input, multiset
from curtis_weight125_early_orbits import first_period_orders
from curtis_weight125_outer_masks import target_coefficients
from simplicial_tensors.sphere_cuts import cut_word_face


def marked_image(source_names, substitution, word):
    mapping = dict(zip(source_names, substitution, strict=True))
    return tuple(mapping[leaf] for leaf in word)


def marked_preimages(source_names, substitution, target, counts):
    """All orderings of D mapping to target under this marked substitution."""
    groups = defaultdict(list)
    for source, image in zip(source_names, substitution, strict=True):
        groups[image].append(source)
    base = [groups[image][0] for image in target]
    choices = []
    for image, group in groups.items():
        positions = [i for i, leaf in enumerate(target) if leaf == image]
        assert len(positions) == sum(counts[source] for source in group)
        if len(group) == 1:
            continue
        # In this sector every non-singleton fiber is a pair.
        x, y = group
        choices.append([tuple((i, x if i in subset else y) for i in positions)
                        for subset in combinations(positions, counts[x])])
    for variants in product(*choices):
        original = base.copy()
        for variant in variants:
            for i, leaf in variant:
                original[i] = leaf
        yield tuple(original)


def verify():
    _, upper = marked_input()
    seed, sign = next(islice(first_period_orders(upper), 3, None))
    word = cut_word_face(seed, 47, 1, normalized=True)
    assert word is not None and sign == 1 and len(word) == 125
    counts = Counter(word)
    names = tuple(sorted(counts))
    assert len(names) == 40 and target_coefficients(word) == (1, 1)
    lifts = prism(names, 39)
    assert len(lifts) == 1
    faces = boundary(lifts)
    # Equal generator names take equal images under the prism. These ten
    # maps therefore apply to the whole Lie polynomial b_D, in any ordering.
    assert len(faces) == 10 and faces[names] == 1
    targets = {mapping: marked_image(names, mapping, word) for mapping in faces}
    assert len({multiset(target) for target in targets.values()}) == 10
    projected = Counter({names: 1})
    add_multiple(projected, faces, -1)
    add_multiple(projected, apply_prism(boundary({names: 1}), 39), -1)
    assert projected == {mapping: -coefficient for mapping, coefficient in faces.items()
                         if len(set(mapping)) < 40}
    results = []
    computed = {word: (1, 1)}
    for mapping, coefficient in faces.items():
        size = len(set(mapping))
        if size >= 40:
            continue
        target = targets[mapping]
        # At these three targets the blocks cover cuts 12..46. Their masks
        # require one more free bit than for the unprojected marked words.
        initial = target_coefficients(target, constant_from=11)
        assert initial == (0, 0)
        fiber = list(marked_preimages(names, mapping, target, counts))
        assert len(set(fiber)) == len(fiber) and word in fiber
        nonzero = []
        for preimage in fiber:
            if preimage not in computed:
                computed[preimage] = target_coefficients(preimage)
            raw, corrected = computed[preimage]
            assert raw == corrected
            if corrected:
                nonzero.append((preimage, corrected))
        assert nonzero == [(word, 1)]
        residue = (initial[1] - coefficient * sum(c for _, c in nonzero)) % 5
        results.append((size, len(fiber), coefficient, residue))
    assert sorted(results) == [(38, 36, 1, 4), (39, 6, -1, 1), (39, 6, 1, 4)]
    for size, count, sign, residue in results:
        print(f"Support {size}: {count} preimages, signed boundary coefficient {sign}, "
              f"corrected global residue {residue}.")
    print("The 40-generator source multidegree is cancelled. Six other "
          "40-generator face maps remain in this partial correction.")


if __name__ == '__main__':
    verify()
