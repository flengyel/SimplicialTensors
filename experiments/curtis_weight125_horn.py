"""Use the SimplicialTensors Moore horn filler on a sparse ordinary Lie chain.

The control starts in degree 46 with a nonzero all-face cycle. Search the
inverse cut faces for a lift; measure the last face after horn correction.
Run with PYTHONPATH=src. The final check uses a family of coefficients of the actual Curtis last face.
"""
from collections import Counter
from functools import lru_cache
from itertools import permutations
from math import comb

from curtis_weight125_unit_probe import (
    build_runs, check_candidate, clear_lower_weights, raw_interval_matrix, shuffle_factors,
)

from simplicial_tensors.sphere_cuts import cut_degeneracy, cut_face, cut_face_preimages
from simplicial_tensors.tensor_ops import fill_additive_horn


P = 5
REPETITIONS = (1, 1, 1, 1, 20, 100)


def combine(left, right, scale=1):
    result = left.copy()
    for key, c in right.items():
        value = (result.get(key, 0) + scale*c) % P
        if value:
            result[key] = value
        else:
            result.pop(key, None)
    return result


# Many substitutions in a horn have the same letters. Cache the library's
# individual faces and degeneracies, without expanding any Lie expression.
cut_face_cached = lru_cache(maxsize=131072)(cut_face)
cut_degeneracy_cached = lru_cache(maxsize=131072)(cut_degeneracy)


def substitute(chain, q, i, operation):
    result = Counter()
    for letters, coefficient in chain.items():
        image = []
        for cuts in letters:
            row = operation(cuts, q, i)
            if row is None:
                break
            image.append(row)
        else:
            result[tuple(image)] += coefficient
    return {word: c % P for word, c in result.items() if c % P}


def face(chain, q, i):
    return substitute(chain, q, i, cut_face_cached)


def degeneracy(chain, q, i):
    return substitute(chain, q, i, cut_degeneracy_cached)


def horn_filler(faces, omitted):
    q = len(faces) - 1
    return fill_additive_horn(faces, omitted, zero={},
                              face_at=lambda a, i: face(a, q, i),
                              degeneracy_at=lambda a, i: degeneracy(a, q-1, i),
                              add=combine, subtract=lambda a, b: combine(a, b, -1))


def tensor_expansion(chain):
    """Evaluate the left comb with the prescribed runs in the tensor algebra."""
    result = {}
    for letters, coefficient in chain.items():
        expansion = {letters[:1]: coefficient}
        for letter, n in zip(letters[1:], REPETITIONS):
            following = Counter()
            for j in range(n + 1):
                scale = (-1)**j * comb(n, j) % P
                if scale:
                    for word, c in expansion.items():
                        following[(letter,)*j + word + (letter,)*(n-j)] += scale*c
            expansion = {w: c % P for w, c in following.items() if c % P}
        result = combine(result, expansion)
    return result


def single_face_lift(target, degree):
    """Try moving one kind of terminal letter to the new last cut."""
    j = degree
    for letter in sorted(set(target)):
        for pre in cut_face_preimages(letter, degree+1, j):
            if pre == letter:
                continue
            seed = {tuple(pre if row == letter else row for row in target): (-1)**j % P}
            if all(not face(seed, degree+1, k) for k in range(degree+2) if k != j):
                return seed
    raise ValueError('No single-face seed found in this search.')


def check_control():
    q = 47
    letters = ((1, 2, 3, 4, 5, 6, 7, 46), *(tuple(range(j, j+8))
               for j in (7, 14, 21, 28, 35, 39)))
    target = {letters: 1}
    tensor = tensor_expansion(target)
    assert len(tensor) == 400 and all(len(w) == 125 for w in tensor)
    assert all(not face(target, q-1, i) for i in range(q))
    # All prescribed faces are zero when only the final face is omitted.
    assert horn_filler([{} for _ in range(q+1)], q) == {}
    # Putting a in the final slot and omitting its neighbour gives s_46(a).
    data = [{} for _ in range(q+1)]
    data[q] = target
    canonical = horn_filler(data, q-1)
    assert canonical == degeneracy(target, q-1, q-1)
    assert face(canonical, q, q-1) == face(canonical, q, q) == target
    seed = single_face_lift(letters, q-1)
    faces = [face(seed, q, i) for i in range(q+1)]
    assert faces[q-1] == target and not faces[q]
    z = combine(seed, horn_filler(faces, q), -1)
    assert all(not face(z, q, i) for i in range(q))
    assert tensor_expansion(face(z, q, q)) == combine({}, tensor, -1)
    print('0 from the zero horn; the adjacent horn gives the target on both faces 46 and 47.')
    print('Inverse-face seed minus its horn filler: 47 zero faces, signed final face agrees '
          'on all 400 nonzero ordered coefficients modulo five.')


def check_five_letter_bracket():
    """Holding the first input fixed gives the sum of all 120 words mod 5."""
    terms = Counter()
    for tail in permutations(range(1, 5)):
        bracket = {(0,): 1}
        for letter in tail:
            expanded = Counter()
            for w, c in bracket.items():
                expanded[w + (letter,)] += c
                expanded[(letter,) + w] -= c
            bracket = expanded
        terms.update(bracket)
    assert set(terms) == set(permutations(range(5)))
    assert all(c % P == 1 for c in terms.values())


def check_curtis_projection():
    runs = build_runs()
    check_candidate(runs)
    check_five_letter_bracket()
    # All 120 orders yield the same two lifted partition coefficients modulo
    # five. Hence all run matrices, including their higher terms, are unchanged
    # under any independent within-shard reorderings.
    for run in runs:
        labels = (*run.pair, *range(10, 47))
        local = [tuple(tuple(labels.index(j)+1 for j in cuts) for cuts in shard)
                 for shard in run.shards]
        for shard in local:
            expected = shuffle_factors((shard,))
            assert all(shuffle_factors((order,)) == expected
                       for order in permutations(shard))

    # Let each group of five letters denote the 24-bracket sum above; take
    # the left-nested bracket on the resulting 25 inputs. Each tuple below
    # specifies a substitution into that single multilinear expression.
    word = tuple(cuts for run in runs for shard in run.shards for cuts in shard)
    assert len(set(word)) == 125 and sum(46 in row for row in word) == 25
    assert word[0] == (1, 2, 22, 31, 32, 37, 44, 46)
    upper = (word[0][:-1] + (47,), *word[1:])
    seed = {upper: 1}
    faces = [face(seed, 47, i) for i in range(48)]
    assert [i for i, f in enumerate(faces) if f] == [2, 3, 5, 7, 8, 9, 46]
    z = combine(seed, horn_filler(faces, 47), -1)
    assert len(z) == 5472
    assert all(not face(z, 47, i) for i in range(47))
    multiset = Counter(word)
    last = face(z, 47, 47)
    assert {w: c for w, c in last.items() if Counter(w) == multiset} == {word: 4}
    # In this multiset -d_47 z is exactly the chosen expression. Its straight
    # outer block order has coefficient one, and each inner block can take
    # any order. The target probe above has coefficient one on the same words.
    # A second fully covered word tests whether this particular z is global.
    other_runs = build_runs(seed=1)
    other_word = tuple(row for run in other_runs for block in run.shards for row in block)
    other_target, _ = clear_lower_weights(raw_interval_matrix(other_runs))
    other_multiset = Counter(other_word)
    assert other_target[0, -1] == 1
    assert not any(Counter(w) == other_multiset for w in last)
    print('Second probe: Curtis coefficient 1, candidate boundary coefficient 0.')
    print('Actual Curtis cycle: signed last face agrees on 120^25 ordered words '
          'modulo five. All 47 prescribed faces vanish on the 5,472 signed substitutions.')


if __name__ == '__main__':
    check_control()
    check_curtis_projection()
