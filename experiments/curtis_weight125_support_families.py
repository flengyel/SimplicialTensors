"""Count certified coefficients of the reflected support reduction by the last two cuts."""
from collections import Counter, defaultdict
from itertools import combinations, product
from math import comb

from curtis_support_prism import matched_lift
from curtis_weight125_alternating_cuts import DEGREE, HIGH, LOW, cut_orders, marked_input
from curtis_weight125_early_orbits import first_period_orders
from simplicial_tensors.sphere_cuts import cut_word_face


def covered_pair(word, first, second):
    """Every cut except the last one occurs in a row missing that last cut."""
    alphabet = set(word)
    covered = set().union(*(row for row in alphabet if second not in row))
    return (covered == set().union(*alphabet) - {second}
            and any(first in row and second in row for row in alphabet))


def verify_small_cofaces(degree, weight):
    alphabet = tuple(combinations(range(1, degree + 1), 3))
    candidates = set()
    incoming = defaultdict(list)
    for word in product(alphabet, repeat=weight):
        if len(set().union(*word)) != degree:
            continue
        if covered_pair(word, 2, 1):
            candidates.add(word)
        lift = matched_lift(word)
        if lift is None:
            continue
        _, upper = lift
        assert matched_lift(upper) is None
        for face in range(degree + 2):
            image = cut_word_face(upper, degree + 1, face, normalized=True)
            if image is not None and covered_pair(image, 2, 1):
                incoming[image].append((face, upper))
    for word in candidates:
        sign, upper = matched_lift(word)
        assert sign == 1 and incoming[word] == [(2, upper)]
    repeated = sum(len(set(word)) < weight for word in candidates)
    assert repeated
    return len(candidates), repeated


def count_families():
    totals = Counter()
    pairs = Counter()
    seeds = list(first_period_orders(marked_input()[1]))
    high_orders = list(cut_orders(HIGH))
    for upper, _ in seeds:
        word = cut_word_face(upper, DEGREE, 1, normalized=True)
        support = len(set(word))
        for high in high_orders:
            for groups in product('LH', repeat=2):
                low_used = groups.count('L')
                if groups == ('L', 'L'):
                    penultimate, last = LOW[-2:]
                elif groups == ('H', 'H'):
                    penultimate, last = high[-2:]
                elif groups == ('L', 'H'):
                    penultimate, last = LOW[-1], high[-1]
                else:
                    penultimate, last = high[-1], LOW[-1]
                copies = comb(len(LOW) + len(HIGH) - 2, len(LOW) - low_used)
                totals[support] += copies
                if covered_pair(word, penultimate, last):
                    pairs[support, ''.join(groups)] += copies
    assert sum(totals.values()) == 2_051_981_164_800
    expected_sectors = {36: 96, 37: 48, 38: 96, 39: 144, 40: 144, 41: 48}
    assert pairs == {(support, 'HH'): sectors * comb(35, 13)
                     for support, sectors in expected_sectors.items()}
    return sum(n for (support, _), n in pairs.items() if support <= 39), sum(
        n for (support, _), n in pairs.items() if support > 39
    )


if __name__ == '__main__':
    low, high = count_families()
    assert (low, high) == (566_913_715_200, 283_456_857_600)
    print(f"Reflected reduction: {low:,} certified nonzero residual coordinates; "
          f"{high:,} certified prism coordinates above the cutoff.")
    for q, expected in [(5, (2664, 648)), (6, (22560, 2160))]:
        counts = verify_small_cofaces(q, 4)
        assert counts == expected
        print(f"Degree {q}: {counts[0]:,} unique matched cofaces, including "
              f"{counts[1]:,} targets with repeated letters.")
