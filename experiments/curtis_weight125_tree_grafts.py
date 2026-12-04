"""Test one- and two-tree Lie expressions on symmetrized five-letter Curtis blocks over F_5.

Each binary vertex carries the ordinary bracket. Contracting an inner edge
substitutes brackets. This uses grafting, not a dendroidal chain differential.
"""
from collections import defaultdict
from functools import cache
from itertools import combinations, permutations

from curtis_weight125_block_normal_form import admissible_order, coefficient, left_comb
from curtis_weight125_outer_masks import target_coefficients
from curtis_weight125_reduced_unit import marked_reduced_word


def intervals_by_profile(word):
    intervals = defaultdict(list)
    for start in range(len(word)):
        for stop in range(start + 1, len(word) + 1):
            intervals[tuple(sorted(word[start:stop]))].append((start, stop))
    return intervals


def in_incidence_span(edges, values):
    """Over F_5 a graph incidence span consists of vectors summing to 0 per component."""
    neighbors = [[] for _ in values]
    for a, b in edges:
        neighbors[a].append(b)
        neighbors[b].append(a)
    seen = set()
    for i in range(len(values)):
        if i in seen:
            continue
        frontier = [i]
        seen.add(i)
        total = 0
        while frontier:
            j = frontier.pop()
            total += values[j]
            for k in neighbors[j]:
                if k not in seen:
                    seen.add(k)
                    frontier.append(k)
        if total % 5:
            return False
    return True


def substitute(tree, leaf, new_tree):
    if isinstance(tree, int):
        return new_tree if tree == leaf else tree
    return tuple(substitute(child, leaf, new_tree) for child in tree)


def can_neighbor(order, sister):
    """C must be adjacent to a whole subtree with this profile."""
    pos = order.index(2)
    width = len(sister)
    return ((pos >= width and tuple(sorted(order[pos-width:pos])) == sister)
            or tuple(sorted(order[pos+1:pos+1+width])) == sister)


def four_leaf_contractions():
    """Contract the same four-leaf corolla in the edge-array and Lie models."""
    import numpy as np
    from three_vertex_tensor_horn import composite

    # Distinct edge colours in the repository's edge-indexed array presheaf.
    # Label A,B,C,D,r,e,f by 0,...,6. Both inner faces forget e and f.
    a, b, c, d, root, e, f = range(7)
    ab = (e, (a, b))
    cd = (f, (c, d))
    paired = composite(composite((root, (e, f)), ab), cd)
    comb = composite((root, (f, d)), composite((f, (e, c)), ab))
    assert paired == comb == (root, (a, b, c, d))
    # Distinct values in every entry distinguish every coordinate pullback.
    array = np.arange(49).reshape(7, 7)
    def pull_back(corolla):
        output, inputs = corolla
        edges = [*inputs, output]
        return array[np.ix_(edges, edges)]
    assert np.array_equal(pull_back(paired), pull_back(comb))

    # Decorate the vertices by the commutator and read off the word ABDC.
    # Matrix unit (i,i+1) records the letter occupying position i.
    letters = np.zeros((4, 5, 5), dtype=int)
    for i, letter in enumerate((a, b, d, c)):
        letters[letter, i, i + 1] = 1
    def bracket(x, y):
        return x @ y - y @ x
    x, y, z, w = letters
    paired_coefficient = int(bracket(bracket(x, y), bracket(z, w))[0, 4])
    comb_coefficient = int(bracket(bracket(bracket(x, y), z), w)[0, 4])
    assert (paired_coefficient, comb_coefficient) == (-1, 0)
    return paired_coefficient


def verify():
    word = marked_reduced_word()
    blocks = tuple(word[i:i+5] for i in range(0, len(word), 5))
    # Two suffix block profiles recur. Rename each by its first slot so
    # all restrictions below allow both occurrences to contribute together.
    profiles = [tuple(sorted(block)) for block in blocks]
    names = tuple(profiles.index(p) for p in profiles)
    assert names[:6] == tuple(range(6)) and all(names.count(i) == 1 for i in range(6))

    @cache
    def observe(order):
        representative = admissible_order(tuple(blocks[j] for j in order))
        return target_coefficients(representative)[1]

    four_block_order = (0, 1, 3, 2) + tuple(range(4, 25))
    assert observe(four_block_order) == four_leaf_contractions() % 5

    # Delete C, then insert it in all positions of this fixed block word.
    rest = tuple(i for i in range(25) if i != 2)
    insertions = [rest[:j] + (2,) + rest[j:] for j in range(25)]
    values = [observe(order) for order in insertions]
    assert values == [0, 0, 1, 4, 4, 1] + [0] * 19

    intervals = intervals_by_profile([names[i] for i in rest])
    assert len(intervals) == 296
    assert sum(map(len, intervals.values())) == 300
    # Every choice of orders at the other vertices pairs opposite
    # coefficients at the two ends of C's sibling interval.
    assert not any(in_incidence_span(edges, values) for edges in intervals.values())
    # A profile with neither endpoint on the support cannot be skipped a
    # priori: together with a second profile it could join intermediate
    # vertices. Enumerate all pairs (including those not touching support).
    accepted = set()
    for (p, edges_p), (q, edges_q) in combinations(intervals.items(), 2):
        if in_incidence_span(edges_p + edges_q, values):
            accepted.add(tuple(sorted((p, q))))
    assert accepted == {((3,), (5,)), ((3, 4), (4, 5))}

    # A pair of actual graftings, with coefficients +1 on each tree.
    # For the same reduced tree, substitute [C,D] at D or [F,C] at F.
    skeleton = left_comb(names[i] for i in rest)
    trees = (substitute(skeleton, 3, (2, 3)), substitute(skeleton, 5, (5, 2)))

    def prediction(order):
        labels = tuple(names[i] for i in order)
        return sum(coefficient(tree, labels) for tree in trees) % 5

    assert [prediction(order) for order in insertions] == values
    orders = [p + tuple(range(5, 25)) for p in permutations(range(5))]
    errors = sum(prediction(order) != observe(order) for order in orders)
    assert errors == 20
    print('C-insertion profile:', values)
    print('Single-tree sister profiles compatible with the insertion test: 0/296.')
    print('Possible two-tree sister profiles:', sorted(accepted))
    print('Two explicit graftings match all 25 insertions and miss', errors, 'of 120 prefix orders.')
    # Each of the only possible pairs is impossible on another word:
    # interval contiguity is necessary in every term of either tree.
    witnesses = {
        ((3,), (5,)): (2, 4, 0, 1, 3),           # C E A B D F ...
        ((3, 4), (4, 5)): (0, 1, 4, 2, 3),       # A B E C D F ...
    }
    assert set(witnesses) == accepted
    for pair, prefix in witnesses.items():
        order = prefix + tuple(range(5, 25))
        assert observe(order) == 4
        assert all(not can_neighbor(tuple(names[i] for i in order), s) for s in pair)
    print('The two nonzero witness words rule out both sister-profile pairs.')
    print('At least three scalar-weighted bracket trees on these fixed blocks are required.')


if __name__ == '__main__':
    verify()
