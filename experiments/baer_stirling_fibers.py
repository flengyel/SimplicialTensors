"""Compare two-cycle permutations and two-block partitions on three Baer coordinates."""
from collections import Counter
from functools import cache
from math import comb, factorial

from sympy.functions.combinatorial.numbers import stirling

from baer_species_coordinates import merged_shuffle_coordinate
from baer_species_higher_targets import fiber_sizes, singleton_splits


@cache
def cycles(size):
    """Unsigned first-kind Stirling number [size,2]."""
    if size < 2:
        return 0
    return (size - 1) * cycles(size - 1) + factorial(size - 2)


def partitions(size):
    """Second-kind Stirling number {size,2} on a nonempty fiber."""
    return 2**(size - 1) - 1


def score(sizes, count):
    return sum(mult * count(m) for m, mult in sizes.items())


def cycle_profiles(degree, total):
    """Enumerate all positive fiber-size multisets with this first-kind score."""
    maximum = 1
    while cycles(maximum + 1) <= total:
        maximum += 1

    def visit(m, slots, remaining):
        if m == 1:
            if remaining == 0:
                yield Counter({1: slots})
            return
        value = cycles(m)
        # With h fibers of size m the remaining slots can have size at most m-1.
        previous = cycles(m - 1)
        excess = remaining - slots * previous
        lower = max(0, -(-excess // (value - previous)))
        upper = min(slots, remaining // value)
        for h in range(lower, upper + 1):
            for sizes in visit(m - 1, slots - h, remaining - h * value):
                if h:
                    sizes[m] = h
                yield sizes

    return list(visit(maximum, degree, total))


def realize(sizes, r):
    """Assign all incidences cyclically to the factors, with r distinct cuts apiece."""
    incidences = sum(m * h for m, h in sizes.items())
    weight, remainder = divmod(incidences, r)
    assert remainder == 0 and max(sizes) <= weight
    letters = [[] for _ in range(weight)]
    position = 0
    for cut, size in enumerate(sorted(sizes.elements()), 1):
        for i in range(position, position + size):
            letters[i % weight].append(cut)
        position += size
    assert all(len(set(letter)) == len(letter) == r for letter in letters)
    assert Counter(fiber_sizes(letters).values()) == sizes
    return letters


def check(r, degree, indices, removed, inserted, expected_pairs):
    word, _ = merged_shuffle_coordinate(r, degree, indices)
    original = Counter(fiber_sizes(word).values())
    pair_count = lambda m: comb(m, 2)
    target_pairs = score(original, pair_count)
    original_cycles = score(original, cycles)
    original_partitions = score(original, partitions)

    profiles = cycle_profiles(degree, original_cycles)
    extra = original - Counter((1, 1, 2, 4)) + Counter((3, 3, 3, 3))
    assert len(profiles) == 2 and original in profiles and extra in profiles
    assert sum(extra.elements()) == sum(original.elements()) + 4
    assert sum(extra.elements()) % r and score(extra, pair_count) == target_pairs + 5

    assert Counter(removed) <= original and len(removed) == len(inserted)
    replacement = original - Counter(removed) + Counter(inserted)
    heavier = realize(replacement, r)
    assert len(heavier) == len(word) + 1 and sum(replacement.values()) == degree
    assert score(replacement, partitions) == original_partitions
    assert score(replacement, pair_count) == expected_pairs <= target_pairs
    assert score(replacement, cycles) != original_cycles
    three_blocks = lambda m: stirling(m, 3, kind=2)
    three_cycles = lambda m: stirling(m, 3, kind=1)
    assert score(replacement, three_blocks) > score(original, three_blocks)
    assert score(extra, three_cycles) == score(original, three_cycles) - 2

    parents = list(singleton_splits(word, degree, target_pairs - 1))
    assert len(parents) == 2
    for _, parent in parents:
        sizes = Counter(fiber_sizes(parent).values())
        assert (score(sizes, cycles), score(sizes, partitions)) == (
            original_cycles - 1, original_partitions - 1)
        assert sizes == original - Counter([2]) + Counter([1, 1])
    print(f'pi_{degree+1}(S^{r+1}): first kind gives two histograms, one realizable; '
          f'second kind agrees at weights {len(word)}/{len(heavier)}, '
          f'with pair counts {target_pairs:,}/{expected_pairs:,}.')


def main():
    for m in range(1, 71):
        assert cycles(m) == stirling(m, 2, kind=1)
        assert partitions(m) == stirling(m, 2, kind=2)
    check(9, 42, (18, 2, 1, 1, 1, 2),
          (1, 1, 2, 16, 16, 32, 32), (3, 14, 14, 15, 15, 15, 33), 17054)
    check(9, 43, (18, 2, 1, 1, 1, 1, 2),
          (1, 1, 2, 16, 32, 64, 64), (3, 15, 15, 30, 30, 31, 65), 69166)
    check(10, 43, (10, 18, 1, 1, 1, 1, 2),
          (1, 1, 2, 16, 32, 32, 64, 64), (3, 15, 15, 31, 31, 31, 31, 65), 20555)


if __name__ == '__main__':
    main()
