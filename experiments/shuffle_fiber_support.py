"""Count and verify the cut fibers supporting the shuffle Bockstein at primes 3, 5 and 7."""
import argparse
from collections import Counter
from functools import cache
from math import comb, factorial
from itertools import combinations
from time import perf_counter

from prime_shuffle_bockstein import comb_data, direct_boundary, lie_coordinates, matchings, orientation
from simplicial_tensors.sphere_cuts import cut_face
from sphere_fiber_filtration import cut_pair_count


def support_size(r, p):
    """Number of surviving unordered target multisets for r cuts per letter."""
    count = comb(2*r - 2, r - 1) // 2
    for letters in range(3, p + 1):
        count *= comb(letters*r - 2, r - 1)
    return count


def partial_matching_bins(p):
    """Count by double position using involutions of the preceding positions."""
    n = p - 2
    bins = {}
    for k in range(n + 1):
        prefix = factorial(n+k) // (2**k * factorial(k) * factorial(n-k))
        suffix = factorial(n-k+2) // 2
        bins[n+k+1] = prefix * suffix
    return bins


def observed_targets(p):
    degree = 2*p
    bins = Counter()
    targets = top_matchings = 0
    # Only the 2-element cut sets, face indices and degree matter in this cache.
    image_at = cache(cut_face)
    for matching in matchings(tuple(range(1, degree + 1))):
        top_matchings += 1
        sign = orientation(matching)
        assert cut_pair_count(matching) == 0
        partner = {a: b for a, b in matching}
        partner.update({b: a for a, b in matching})
        for j in range(1, degree):
            a, b = partner[j], partner[j+1]
            # If the two cuts belong to one letter its face vanishes. Otherwise
            # consider exactly one of the two inverse faces by ordering the partners.
            if a == j + 1 or a >= b:
                continue
            targets += 1
            image = tuple(image_at(pair, degree, j) for pair in matching)
            assert cut_pair_count(image) == 1
            other = [pair for pair in matching if j not in pair and j+1 not in pair]
            other.extend([tuple(sorted((a, j+1))), tuple(sorted((b, j)))])
            assert sign == -orientation(sorted(other))
            distinguished = image[-1]
            alternate = image_at(max(other), degree, j)
            if distinguished != alternate:
                # They must also be the last two letters in the TARGET order:
                # that makes their coefficient template independent of the matching.
                assert set(sorted(image)[-2:]) == {distinguished, alternate}
                bins[j] += 1
    return top_matchings, targets, bins


def ordered_coefficients(p):
    """Check the one signed coefficient template shared by all surviving fibers."""
    orders, combs, place = comb_data(p)
    terms = {}
    for order in orders:
        numerator = place[order.index(p-1)] - place[order.index(p-2)]
        assert numerator % p == 0
        if numerator:
            terms[order] = numerator // p
    brackets = lie_coordinates(terms, combs)
    assert len(terms) == (p-1)**2 * factorial(p-2)
    assert len(brackets) == (p-2) * factorial(p-2)
    return Counter(map(abs, terms.values())), Counter(map(abs, brackets.values()))


def direct_five_support():
    """Recover the support histogram from the complete signed integral boundary."""
    orders, combs, _ = comb_data(5)
    coefficients, _, _ = direct_boundary(5, orders, combs)
    letters = list(combinations(range(1, 10), 2))
    multisets = set()
    for code, value in coefficients.items():
        assert value % 5 == 0
        word = []
        for _ in range(5):
            code, index = divmod(code, len(letters))
            word.append(letters[index])
        multisets.add(tuple(sorted(word)))
    counts = Counter()
    for multiset in multisets:
        occupancy = Counter(i for pair in multiset for i in pair)
        double, = (i for i, count in occupancy.items() if count == 2)
        counts[double] += 1
    return counts


def compare_five():
    results = []
    for method, calculate in (("Direct integral boundary", direct_five_support),
                              ("Paired inverse faces", lambda: observed_targets(5)[2])):
        start = perf_counter()
        counts = calculate()
        print(f"{method}: {perf_counter() - start:.3f}s; {sorted(counts.items())}", flush=True)
        results.append(counts)
    assert results[0] == results[1] == partial_matching_bins(5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compare-five", action="store_true",
                        help="time two ways of obtaining the same prime-five support histogram")
    if parser.parse_args().compare_five:
        compare_five()
        return
    for p in (3, 5, 7):
        match_count, total, bins = observed_targets(p)
        assert match_count == factorial(2*p) // (2**p * factorial(p))
        assert total == factorial(2*p-1) // (2**(p-1) * factorial(p-2))
        assert bins == partial_matching_bins(p)
        leaves = sum(bins.values())
        assert leaves == support_size(2, p) == 2**(p-2)*factorial(p-1)
        tensor, bracket = ordered_coefficients(p)
        print(f'p={p}: {match_count:,} top matchings; {leaves:,} of {total:,} '
              f'target multisets survive. By double position: {dict(sorted(bins.items()))}')
        print(f'  {leaves*sum(tensor.values()):,} ordered terms; '
              f'{leaves*sum(bracket.values()):,} right-nested brackets. '
              f'Bracket absolute values per multiset: {dict(sorted(bracket.items()))}')


if __name__ == '__main__':
    main()
