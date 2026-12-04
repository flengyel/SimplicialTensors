"""Compute the first differential of the 2-local ordinary lower central tower on spheres."""
from functools import cache
from math import comb


def admissible(stem, length, first_max):
    """Yield words of the given length and sum with adjacent indices j <= 2i."""
    if not length:
        if stem == 0:
            yield ()
        return
    for i in range(min(stem, first_max) + 1):
        for tail in admissible(stem - i, length - 1, 2*i):
            yield (i, *tail)


@cache
def reduce_word(word):
    for k, (i, j) in enumerate(zip(word, word[1:])):
        if j > 2*i:
            n = j - 2*i - 1
            terms = set()
            for h in range((n+1)//2):
                if comb(n-h-1, h) % 2:
                    terms ^= reduce_word(word[:k] + (i+n-h, 2*i+1+h) + word[k+2:])
            return frozenset(terms)
    return frozenset({word})


@cache
def d1(word):
    """First lambda differential over F2 in the admissible monomial basis."""
    terms = set()
    for k, i in enumerate(word):
        for j in range(1, i//2 + 1):
            if comb(i-j, j) % 2:
                terms ^= reduce_word(word[:k] + (i-j, j-1) + word[k+1:])
    return frozenset(terms)


def ordinary_basis(r, stem, length):
    # Kan–Mikhailov: integral Lie classes reduce to the odd-ending words
    # in the degrees tested here. No free quadratic class occurs.
    return [word for word in admissible(stem, length, r) if word[-1] % 2]


def echelon(columns):
    pivots = {}
    for value in columns:
        while value:
            pivot = value.bit_length() - 1
            if pivot in pivots:
                value ^= pivots[pivot]
            else:
                pivots[pivot] = value
                break
    return pivots


def in_span(column, pivots):
    while column:
        pivot = column.bit_length() - 1
        if pivot not in pivots:
            return False
        column ^= pivots[pivot]
    return True


def coordinates(words, index):
    return sum(1 << index[word] for word in words)


def check_complex(r, stem, length):
    source = ordinary_basis(r, stem + 1, length - 1)
    middle = ordinary_basis(r, stem, length)
    target = ordinary_basis(r, stem - 1, length + 1)
    middle_index = {word: i for i, word in enumerate(middle)}
    target_index = {word: i for i, word in enumerate(target)}

    # Coordinate lookup also checks that each reduced differential lands in
    # the ordinary Lie subspace, including at the unstable first-index bound.
    incoming = []
    for word in source:
        terms = d1(word)
        incoming.append(coordinates(terms, middle_index))
        twice = set()
        for term in terms:
            twice ^= d1(term)
        assert not twice, word

    image = echelon(incoming)
    outgoing_rank = len(echelon(coordinates(d1(word), target_index) for word in middle))
    nullity = len(middle) - outgoing_rank

    if (r, stem, length) == (14, 33, 3):
        assert source == [(13, 21)] and d1(source[0])
    if (r, stem, length) == (15, 33, 3):
        assert source == [(13, 21), (15, 19)]
        assert d1((15, 19)) == {(15, 15, 3), (15, 11, 7)}
        survivor = (15, 11, 7)
        assert not d1(survivor)
        assert not in_span(1 << middle_index[survivor], image)
        assert nullity - len(image) == 1

    return len(source), len(middle), nullity, len(image)


def main():
    # Include the first possible weight and every subsequent weight until
    # a nonzero group remains on E2 or the stated vanishing bound is reached.
    expected = {
        (9, 33, 3): (0, 14, 0, 0),
        (9, 33, 4): (14, 219, 14, 14),
        (9, 33, 5): (223, 1505, 210, 210),
        (9, 34, 3): (0, 14, 0, 0),
        (9, 34, 4): (13, 223, 13, 13),
        (9, 34, 5): (229, 1614, 217, 217),
        (10, 33, 3): (0, 21, 0, 0),
        (10, 33, 4): (20, 269, 20, 20),
        (10, 33, 5): (277, 1728, 259, 258),
        (14, 33, 2): (0, 2, 0, 0),
        (14, 33, 3): (1, 48, 1, 1),
        (14, 33, 4): (49, 433, 49, 47),
        (15, 33, 2): (0, 2, 0, 0),
        (15, 33, 3): (2, 54, 3, 2),
    }
    print("sphere, stem, length: source, middle, kernel dimension, image rank")
    for (r, stem, length), row in expected.items():
        actual = check_complex(r, stem, length)
        assert row == actual, ((r, stem, length), actual)
        print(f"S^{r+1}, {stem}, {length}: {actual}")

    # Independent check using the full restricted basis, including even tails.
    all_words = list(admissible(33, 3, 15))
    contributors = [w for w in all_words if (15, 15, 1, 1) in d1(w)]
    assert len(all_words) == 113 and contributors == [(15, 16, 2), (15, 17, 1)]


if __name__ == "__main__":
    main()
