"""Compare pair and triple cut counts on an integral order-three Lie cycle."""
from collections import Counter
from functools import cache

from cut_pair_lie_benchmark import assembled_column, full_column
from odd_cubic_cutoffs import basis, dual_values, prepend_cut, seed_chains


@cache
def levels(word):
    """Excess and triple cuts, invariant under permutations of the three factors."""
    counts = Counter(position for letter in word for position in letter)
    excess = sum(m - 1 for m in counts.values())
    triples = sum(m == 3 for m in counts.values())
    return excess, triples


def weighted_column(word, column):
    """Yield (target, u power, v power, integer coefficient) for each incidence."""
    excess, triples = levels(word)
    for target, coefficient in column.items():
        new_excess, new_triples = levels(target)
        du, dv = new_excess - excess, new_triples - triples
        assert du == 1 and dv in (0, 1)
        yield target, du, dv, coefficient


def weighted_boundary(chain, degree):
    result = Counter()
    for word, scalar in chain.items():
        for target, du, dv, value in weighted_column(word, full_column(word, degree)):
            result[target, du, dv] += scalar * value
    return {entry: value for entry, value in result.items() if value}


def verify(r, filling, cycle):
    degree = r + 3
    assert {levels(w) for w in filling} == {(2*r - 4, r - 2)}
    assert {levels(w) for w in cycle} == {(2*r - 3, r - 2)}
    assert weighted_boundary(filling, degree + 1) == {
        (w, 1, 0): 3*c for w, c in cycle.items()
    }
    assert not weighted_boundary(cycle, degree)

    rows = basis(r, degree)
    max_triples = max(levels(word)[1] for word in rows)
    assert max_triples == r - 2
    # A polynomial mod-3 functional: each row has either zero or one monomial.
    detector = {rows[i]: (max_triples - levels(rows[i])[1], c)
                for i, c in dual_values(r).items()}
    pairing = Counter()
    for word, value in cycle.items():
        if word in detector:
            power, scalar = detector[word]
            pairing[power] += value * scalar
    residue = {k: c % 3 for k, c in pairing.items() if c % 3}
    assert residue == {0: {2: 2, 3: 1, 4: 2}[r]}

    counts = Counter()
    sources = basis(r, degree + 1)
    for word in sources:
        terms = Counter()
        column = assembled_column(word, degree + 1, cutoff=None)
        for target, du, dv, coefficient in weighted_column(word, column):
            counts[du, dv] += 1
            if target in detector:
                power, scalar = detector[target]
                terms[du, dv + power] += coefficient * scalar
        assert all(c % 3 == 0 for c in terms.values())
    print(f"r={r}: {len(sources)} columns, {counts[1, 0]} incidences weighted by u, "
          f"{counts[1, 1]} by uv; H(z)={residue[0]} mod 3.")


def main():
    filling, cycle = seed_chains()
    for r in (2, 3, 4):
        if r > 2:
            filling = prepend_cut(filling, 1)
            cycle = prepend_cut(cycle, -1)
        verify(r, filling, cycle)


if __name__ == "__main__":
    main()
