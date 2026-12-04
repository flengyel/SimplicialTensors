"""Test set-partition and permutation shuffles against odd-primary Lie boundaries."""
from collections import Counter
from itertools import permutations, product
from math import comb, factorial, prod

from prime_shuffle_bockstein import orientation, right_comb
from simplicial_tensors.sphere_cuts import cut_word_face


def crossing_word(order):
    """The fixed matching of openings 1,...,p with closings p+1,...,2p."""
    return tuple((i, i + len(order)) for i in order)


def paths_between_orders(source, target):
    """Adjacent temporal slot swaps carrying the source opening order to the target."""
    slots = sorted(range(len(source)), key=source.__getitem__)
    wanted = sorted(range(len(target)), key=target.__getitem__)
    swaps = []
    for first, label in enumerate(wanted):
        index = slots.index(label, first)
        while index > first:
            swaps.append(index)  # one-based temporal cut of the adjacent face
            slots[index - 1], slots[index] = slots[index], slots[index - 1]
            index -= 1
    return swaps


def shuffle_coefficient(word):
    """Coefficient of the integral top Lie lift on an ordered tensor word."""
    p = len(word)
    slot = word.index(max(word))
    return orientation(sorted(word)) * (-1)**(p - 1 - slot) * comb(p - 1, slot)


def swap_adjacent_cuts(word, face):
    def swap(i):
        if i == face:
            return i + 1
        return i - 1 if i == face + 1 else i

    return tuple((swap(a), swap(b)) for a, b in word)


def verify_trace_path(p, orders):
    """Construct the integral cochain; check its transpose and its Bockstein pairing."""
    count = len(orders)
    assert len(set(orders)) == count and count % p == 0
    start = crossing_word(orders[0])
    word = start
    cochain = Counter()
    transpose = Counter()
    pairing = length = 0
    for t, target in enumerate(orders[1:], 1):
        swaps = paths_between_orders(orders[t-1], target)
        temporal_swaps = swaps + [j + p for j in swaps]
        for step, face in enumerate(temporal_swaps, 1):
            after = swap_adjacent_cuts(word, face)
            row = cut_word_face(word, 2*p, face, normalized=True)
            # A doubleton admits just these two ordered splits.
            assert row is not None and row == cut_word_face(after, 2*p, face, normalized=True)
            coefficient = (count - t) * (-1)**(step + face)
            cochain[row] += coefficient
            face_sign = (-1)**face
            transpose[word] += face_sign * coefficient
            transpose[after] += face_sign * coefficient
            numerator = face_sign * (shuffle_coefficient(word) + shuffle_coefficient(after))
            assert numerator % p == 0
            pairing += coefficient * (numerator // p)
            length += 1
            word = after
        assert word == crossing_word(target)
    expected = Counter(crossing_word(order) for order in orders)
    expected[start] -= count
    assert transpose == expected
    assert pairing == -(count // p) * shuffle_coefficient(start) and pairing % p
    return length, sum(value % p != 0 for value in cochain.values()), pairing


def allowed_orders(orders, blocks, cyclic):
    """Shuffle the given block words, optionally allowing all cyclic rotations of each."""
    allowed = []
    for block in blocks:
        choices = {block}
        if cyclic:
            choices = {block[i:] + block[:i] for i in range(len(block))}
        allowed.append((set(block), choices))
    return [w for w in orders if all(tuple(a for a in w if a in labels) in choices
                                     for labels, choices in allowed)]


def set_partitions(labels):
    """Extend each partition by inserting the last label in one block or a new block."""
    if not labels:
        yield ()
        return
    last = (labels[-1],)
    for blocks in set_partitions(labels[:-1]):
        yield (*blocks, last)
        for i, block in enumerate(blocks):
            yield (*blocks[:i], block + last, *blocks[i+1:])


def cycle_orders(block):
    return [(block[0], *tail) for tail in permutations(block[1:])]


def check_stirling_five():
    p = 5
    labels = tuple(range(1, p+1))
    orders = list(permutations(labels))
    combs = [right_comb((*order, p)) for order in permutations(labels[:-1])]
    for cyclic in (False, True):
        samples = Counter()
        for blocks in set_partitions(labels):
            if len(blocks) < 2:
                continue
            choices = [cycle_orders(block) if cyclic else [block] for block in blocks]
            for structure in product(*choices):
                words = allowed_orders(orders, structure, cyclic)
                expected = factorial(p) // prod(factorial(len(block)) for block in blocks)
                if cyclic:
                    expected *= prod(len(block) for block in blocks)
                assert len(words) == expected and expected % p == 0 and expected % (p*p)
                assert all(sum(bracket.get(w, 0) for w in words) == 0 for bracket in combs)
                samples[len(blocks)] += 1
        counts = [samples[k] for k in range(2, 6)]
        assert counts == ([50, 35, 10, 1] if cyclic else [15, 25, 10, 1])
        print(f'p=5, cyclic={cyclic}: verified counts for k=2,3,4,5: {counts}')
        # Hold the underlying partition fixed while varying its species.
        words = allowed_orders(orders, ((1, 2), (3, 4, 5)), cyclic)
        _, support, pairing = verify_trace_path(p, words)
        assert (len(words), support, pairing) == ((60, 396, -12) if cyclic else (10, 78, -2))
        print(f'p=5, cyclic={cyclic}: chosen two-block trace '
              f'has {len(words)} orders, {support} nonzero mod-5 rows, pairing {pairing:+d}.')


def check_singleton(p):
    m = (p+1)//2
    others = tuple(i for i in range(1, p+1) if i != m)
    orders = [others[:i] + (m,) + others[i:] for i in range(p)]
    length, support, pairing = verify_trace_path(p, orders)
    assert support == length == (p-1)**2
    if p <= 7:
        for order in permutations(range(1, p)):
            bracket = right_comb((*order, p))
            assert sum(bracket.get(word, 0) for word in orders) == 0
    print(f'p={p}: median-singleton shuffle uses {support} nonzero rows '
          f'in {length} steps, integral pairing {pairing:+d}.')


def main():
    check_stirling_five()
    for p in (3, 5, 7, 11, 13, 17, 19):
        check_singleton(p)


if __name__ == '__main__':
    main()
