"""Reduce normalized sphere-cut chains by the number of distinct cut sets.

A word may denote an ordered tensor or a left-nested Lie bracket. The
prism uses the same cut substitution in every occurrence of a generator,
so it operates on integral Lie chains. This experiment checks the prism on
small complexes and one control cycle in weight 125 and degree 46.
"""
from collections import Counter
from functools import lru_cache
from itertools import combinations, product

from simplicial_tensors.sphere_cuts import normalized_word_boundary


def degree(word):
    # The union of the cut sets of a normalized word is {1, ..., q}.
    return max(cuts[-1] for cuts in word)


def add_multiple(chain, terms, coefficient):
    for word, value in terms.items():
        chain[word] += coefficient * value
        if not chain[word]:
            del chain[word]


def boundary(chain):
    result = Counter()
    for word, coefficient in chain.items():
        add_multiple(result, normalized_word_boundary(word, degree(word)), coefficient)
    return result


def matched_lift(word):
    """Split one cut level, keeping equal prefixes of the cut sets together."""
    prefixes = sorted({cuts[:length] for cuts in set(word)
                       for length in range(1, len(cuts) + 1)})
    levels = [[] for _ in range(degree(word))]
    for prefix in prefixes:
        levels[prefix[-1] - 1].append(prefix)
    for level, prefix in zip(levels, prefixes):
        if level == [prefix]:
            continue
        cut = prefix[-1]
        if len(levels[cut - 1]) == 1:
            return None  # The distinguished prefix already has a separate level.
        # Leave its peers at `cut` and give this prefix its own next level.
        substitution = {
            cuts: tuple(value + int(value > cut or cuts[:j] == prefix)
                        for j, value in enumerate(cuts, 1))
            for cuts in set(word)
        }
        return (-1) ** cut, tuple(substitution[cuts] for cuts in word)
    return None  # Every prefix is alone in its prescribed position.


@lru_cache(maxsize=4096)
def prism(word, threshold):
    """The signed matched lift corrected by the prisms of its other faces.

    Faces that identify prefixes lower the number of distinct prefixes.
    Among remaining recursive calls, either a shorter initial segment of
    the sorted prefix list is in place, or the same distinguished prefix
    has moved to a later cut level. These three bounded measures give a
    triangular recursion. Returned dictionaries are used read-only.
    """
    if len(set(word)) <= threshold:
        return {}
    lift = matched_lift(word)
    if lift is None:
        return {}
    sign, upper = lift
    faces = normalized_word_boundary(upper, degree(upper))
    assert faces.pop(word) == sign
    result = Counter({upper: sign})
    for other, coefficient in faces.items():
        add_multiple(result, prism(other, threshold), -coefficient * sign)
    return result


def apply_prism(chain, threshold):
    result = Counter()
    for word, coefficient in chain.items():
        add_multiple(result, prism(word, threshold), coefficient)
    return result


def check_small_complexes():
    count = 0
    for sphere, weight, threshold in [(2, 3, 2), (2, 4, 2), (2, 4, 3), (3, 3, 2)]:
        # k distinct r-cut sets have at least r + k - 1 distinct nonempty
        # prefixes. Hence no critical word with k > threshold occurs here.
        for q in range(sphere + 1, sphere + threshold):
            alphabet = tuple(combinations(range(1, q + 1), sphere))
            for word in product(alphabet, repeat=weight):
                if len(set(word)) <= threshold or len(set().union(*word)) != q:
                    continue
                term = {word: 1}
                remainder = Counter(term)
                add_multiple(remainder, boundary(apply_prism(term, threshold)), -1)
                add_multiple(remainder, apply_prism(boundary(term), threshold), -1)
                assert all(len(set(w)) <= threshold for w in remainder)
                count += 1
    assert count == 426
    print(f"Checked 1 - dh - hd on {count} normalized words above the support threshold.")


def check_weight125_control():
    prefix = tuple(range(1, 7))
    marked = tuple(prefix + (7, j) for j in range(8, 47)) + (prefix + (8, 9),)
    marked += (marked[4],) * 85
    assert len(marked) == 125 and degree(marked) == 46
    sign, upper = matched_lift(marked)
    assert sign == 1 and degree(upper) == 47
    cycle = boundary({upper: 1})
    assert Counter(len(set(w)) for w in cycle) == {39: 39, 40: 1}
    # Interpret each term as a left-nested bracket. The marked tensor
    # appears with coefficient one: the first generator occurs just once,
    # and only this face has the marked multiset, so no other face or
    # left insertion in the bracket expansion can contribute to it.
    assert marked.count(marked[0]) == 1 and cycle[marked] == 1
    assert [w for w in cycle if Counter(w) == Counter(marked)] == [marked]
    recovered = apply_prism(cycle, 39)
    assert not boundary(cycle) and recovered == {upper: 1} and boundary(recovered) == cycle
    print("Weight 125, degree 46: recovered one bracket filling the nonzero 40-term "
          "Lie control, with zero integral residual.")


if __name__ == "__main__":
    check_small_complexes()
    check_weight125_control()
