"""Determine coefficients of the support-reduced Curtis cycle without truncating it.

The canonical prefix prism is used in reverse cut order. Reduction on a cycle b
is b - boundary(H_rev(b)). A coordinate with a unique possible matched coface
isolates one entry of H_rev(b), or proves that the corresponding residual
coefficient is the original one. This works even for input with repeated rows.
"""
from itertools import product

from curtis_support_prism import apply_prism, boundary, degree, matched_lift
from curtis_weight125_alternating_cuts import marked_input
from curtis_weight125_early_orbits import first_period_orders, swap_cuts
from curtis_weight125_outer_masks import target_coefficients
from curtis_weight125_unit_probe import build_candidate
from simplicial_tensors.sphere_cuts import cut_face_preimages, cut_word_face, normalized_word_boundary


def reversal(word, degree):
    """Reflect cut labels. Boundary R_q = (-1)^q R_(q-1) boundary."""
    return tuple(tuple(degree+1-j for j in reversed(cuts)) for cuts in word)


def only_matched_coface(word, q):
    """Prove all normalized cofaces except the distinguished d2 lift are lower.

    A lower word, in the prefix matching, has a first misplaced lexicographic
    prefix sharing its cut level with another prefix. Only upper words occur in
    H. For surviving d0 or d(q+1) preimages a cut is absent, so they degenerate.
    Each surviving internal d_j preimage assigns each occurrence of j to one
    of the two levels j,j+1; both levels must be used. Choices for repeats are
    independent. The exclusions below therefore include coalesced parents.
    """
    support = set(word)
    assert min(map(len, support)) >= 3 and set().union(*support) == set(range(1, q+1))
    first = [c for c in support if c[0] == 1]
    outside = set().union(*(c for c in support if c[0] != 1))
    double = [c for c in first if c[1] == 2]
    assert double and 2 in outside
    # At j=1 every normalized split has a least child (1,k) with k>=3.
    # Its old second cut occurs in a row lacking 1. The two prefixes at k
    # differ, so (1,k), the second prefix, shares a level.
    assert {c[1] for c in first} <= outside
    # At j>2 the second prefix (1,2) still shares level 2 with (2).
    # At j=2 call the rows beginning (1,2) A and the other rows using 2 B.
    # If any A stays, (1,2) is the second prefix. Either some B stays with it,
    # or the next (third) prefix of an A shares its level with an outside row.
    assert {c[2] for c in double} <= outside
    # If all A move, the second prefix is (1,3). Any B that moves shares this
    # level. Thus all B stay in the only possible upper. This uniformly splits
    # by (1,2) on named rows, leaving the support size unchanged.
    matched = matched_lift(word)
    assert matched is not None
    sign, upper = matched
    assert sign == 1 and len(set(upper)) == len(support)
    assert cut_word_face(upper, q+1, 2, normalized=True) == word
    # Verify ownership of the matched upper independently through its faces.
    for i in range(q+2):
        image = cut_word_face(upper,q+1,i,normalized=True)
        if image is not None and i != 2:
            match = matched_lift(image)
            assert match is None or match[1] != upper
    return upper


def reduced_coordinate(word, target, cutoff=39):
    """Return the unique possible contributing coface and its signed coefficient data."""
    q = degree(word)
    assert len({len(cuts) for cuts in word}) == 1
    assert q < cutoff + len(word[0]), "quotient can contain critical words"
    upper = reversal(only_matched_coface(reversal(word,q),q),q+1)
    pivot = q+1-2
    faces = normalized_word_boundary(upper, q+1)
    assert faces[word] == (-1)**pivot
    # Reflecting levels sends a face i of a q+1 word to face q+1-i.
    # Conjugating the prism by reflection therefore requires the sign (-1)^(q+1).
    reflected_faces = normalized_word_boundary(reversal(upper,q+1), q+1)
    assert dict(faces) == {
        reversal(image,q): (-1)**(q+1) * n for image,n in reflected_faces.items()
    }
    if len(set(word)) <= cutoff:
        # H cannot emit an upper of this support.
        primitive = 0
    else:
        # The triangular prism recurses only on non-pivot faces of matched
        # uppers. No such face can be this word: its sole matched coface
        # already has this word as its pivot. Only the input word's own lift
        # can contribute here, with precisely the signed pivot coefficient.
        primitive = ((-1)**pivot * target) % 5
    return upper, primitive, (target - (-1)**pivot * primitive) % 5


def is_matching_upper(word, q):
    """Independent recognition by checking every face for the reverse match."""
    for i in range(q+1):
        image = cut_word_face(word, q, i, normalized=True)
        if image is None:
            continue
        match = matched_lift(image)
        if match is not None and match[1] == word:
            return True
    return False


def verify_small_word():
    # Repetitions permit a coface to split equal rows and increase support.
    w = ((1,2,4),(1,2,4),(1,3,5),(2,3,4),(2,4,5))
    q = 5
    expected = only_matched_coface(w,q)
    uppers = []
    count = 0
    for i in range(1,q+1):
        for u in product(*(tuple(cut_face_preimages(c,q+1,i)) for c in w)):
            if len(set().union(*u)) != q+1:
                continue
            count += 1
            if is_matching_upper(u,q+1):
                uppers.append((i,u))
    assert uppers == [(2,expected)]
    # Compare with a fully evaluated prism on a genuine, reflected toy cycle.
    # Threshold 3 sends this probe into the upper, while threshold 4 retains it.
    physical = reversal(w,q)
    physical_upper = reversal(expected,q+1)
    cycle = boundary({physical_upper: 1})
    assert not boundary(cycle)
    reflected = {reversal(term,q): coeff for term,coeff in cycle.items()}
    for cutoff in (3,4):
        recovered_upper, primitive, residual = reduced_coordinate(physical, cycle[physical], cutoff)
        assert recovered_upper == physical_upper
        explicit = {reversal(term,q+1): (-1)**(q+1)*coeff for term,coeff in
                    apply_prism(reflected, cutoff).items()}
        assert primitive == explicit.get(physical_upper,0) % 5
        assert residual == (cycle[physical] - boundary(explicit)[physical]) % 5
    return count


def verify():
    print(f"Unique matched coface on all {verify_small_word()} normalized toy cofaces.")
    w, first_lift = marked_input()
    trials = list(first_period_orders(first_lift))
    just_at = cut_word_face(trials[1][0], 47, 1, normalized=True)
    just_above = cut_word_face(trials[3][0], 47, 1, normalized=True)
    assert len(set(just_at)) == 39 and len(set(just_above)) == 40
    for word, expected in (
        (build_candidate(), (1,4,0)),
        (w, (1,0,1)),
        (swap_cuts(w,25,26), (4,0,4)),
        (just_at, (4,0,4)),
        (just_above, (1,4,0)),
    ):
        raw, target = target_coefficients(word)
        assert raw == target
        _,primitive,residual = reduced_coordinate(word,target)
        assert (target,primitive,residual) == expected
        print(f"Support {len(set(word))}: b={target}, H_rev(b) at its unique coface={primitive}, "
              f"reduced b={residual}.")
    return True


if __name__ == '__main__':
    verify()
