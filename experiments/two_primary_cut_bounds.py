"""Check cut bounds for 2-primary sphere groups and two iterated Hopf maps."""
import argparse
from collections import Counter
from itertools import combinations, product
from math import comb
from pathlib import Path

from cut_pair_lie_benchmark import face_matrix, lyndon_coordinates, parity_rank
from filtered_sphere_fibers import apply_face, commutator, magnus_coefficient
from simplicial_tensors.sphere_cuts import cut_word_face
from sphere_adams_comparison import CHART_BLOBS, bidegree, read_chart
from sphere_fiber_filtration import cut_pair_count
from sphere_tensor_fibers import bracket


def normalized_extrema(r, q, w):
    """Least and greatest pair counts of a covering word on w letters of r cuts."""
    if not 1 <= r <= q <= r*w:
        raise ValueError("No covering word of the requested shape")
    low, remainder = divmod(r*w, q)
    minimum = (q-remainder)*comb(low, 2) + remainder*comb(low+1, 2)
    if w == 1:
        return minimum, 0
    full, remainder = divmod(r*w-q, w-1)
    maximum = full*comb(w, 2) + comb(remainder+1, 2)
    return minimum, maximum


def finite_image_cutoffs(r, stem):
    """Give cutoffs whose comparison has image the sphere group, for q=r+stem."""
    q = r + stem
    last_weight = 2**stem
    # A cut above the largest normalized word forces a Moore cycle into the tail.
    target = normalized_extrema(r, q, last_weight)[1] + 1
    # In degree q+1, all words of length m must disappear at the target cutoff.
    lower, upper = last_weight, last_weight + 1
    while normalized_extrema(r, q+1, upper)[0] < target:
        upper *= 2
    while upper - lower > 1:
        middle = (lower + upper) // 2
        if normalized_extrema(r, q+1, middle)[0] < target:
            lower = middle
        else:
            upper = middle
    m = upper
    source = r*comb(m-1, 2) + 1
    return target, m, source


def check_small_extrema():
    for r, q, w in ((1, 3, 4), (2, 4, 4), (2, 5, 4), (3, 5, 4)):
        letters = combinations(range(1, q+1), r)
        observed = [cut_pair_count(word) for word in product(letters, repeat=w)
                    if len(set().union(*word)) == q]
        assert (min(observed), max(observed)) == normalized_extrema(r, q, w)


def hopf_composite(entries, bracket_operation):
    if len(entries) == 1:
        return entries[0]
    # Apply the Hopf map to the two generators omitting the last or penultimate cut.
    return bracket_operation(hopf_composite(entries[:-1], bracket_operation),
                             hopf_composite(entries[:-2] + entries[-1:], bracket_operation))


def check_hopf_composites():
    for power, level, expected_terms in ((2, 7, 8), (3, 35, 128)):
        degree = power + 2
        letters = [(1, j) for j in range(2, degree+1)]
        group_word = hopf_composite([((x, 1),) for x in letters], commutator)
        assert all(not apply_face(group_word, degree, i) for i in range(degree+1))
        leading = hopf_composite([{(x,): 1} for x in letters], bracket)
        assert len(leading) == expected_terms
        assert all(cut_pair_count(term) == level for term in leading)
        assert all(magnus_coefficient(group_word, term) == c for term, c in leading.items())
        for i in range(degree+1):
            face = Counter()
            for term, coefficient in leading.items():
                target = cut_word_face(term, degree, i)
                if target is not None:
                    face[target] += coefficient
            assert not any(face.values())
        print(f"eta^{power} on S^3: {len(leading)} leading terms, pair count {level}, all faces trivial.")
        if power == 2:
            rows, columns = face_matrix(5, reference=True)
            index = {word: i for i, word in enumerate(rows)}
            vector = {index[word]: c for word, c in lyndon_coordinates(leading).items()}
            assert (len(rows), len(columns)) == (243, 1080)
            assert (parity_rank(columns), parity_rank(columns + [vector])) == (224, 225)
            print("Quartic boundary at degree five has mod-two rank 224, or 225 with eta^2.")


def baer_double_bounds():
    """Count the cut pairs in the Lie representatives for the 33-stem of S^10."""
    # The suspended summand in degree 42 on A_9 comes from degree 41 on A_8.
    suspended = normalized_extrema(8, 41, 16)[0] + comb(16, 2)
    # The other summand comes from the Bockstein on degree 43 of L^8 A_18.
    triples = []
    for i in range(1, 19):
        for j in range(1, 2*i + 1):
            k = 25 - i - j
            if 2 <= k <= 2*j and k % 2 == 0:
                pairs = comb(8, 2)*(18-i) + comb(4, 2)*(2*i-j) + (2*j-k)
                triples.append((pairs, (i, j, k)))
    triples.sort()
    assert len(triples) == 51
    assert triples[:2] == [(194, (18, 5, 2)), (200, (18, 3, 4))]
    first_face = triples[0][0] + 1
    higher_weights = normalized_extrema(9, 42, 17)[0]
    assert (suspended, first_face, higher_weights) == (258, 195, 207)
    last_zero = min(suspended, first_face, higher_weights)
    # The chart puts the double in Adams filtration seven, outside filtration eight.
    last_weight = 2**7
    upper = normalized_extrema(9, 42, last_weight)[1] + 1
    assert upper == 8*comb(128, 2) + comb(95, 2) + 1 == 69490
    print(f"All weight-16 Lie classes vanish through Q_{last_zero}.")
    print(f"Only the Bockstein for {triples[0][1]} can contribute from weight 16 at Q_{last_zero+1}.")
    print(f"The sphere double is detected by Q_{upper} from its exact Adams filtration seven.")


def check_adams_cut_bounds(chart_path=None):
    """Check the numerical hypotheses and conclusions of the weight comparison."""
    # (sphere, stem, lowest Adams filtration, last zero for the group and nonzero multiples,
    #  cutoff detecting each lift of a class in the lowest filtration).
    cases = (
        (10, 33, 6, (180, 846), 16594),
        (10, 34, 6, (174, 825, 3575), 16564),
        (11, 33, 5, (222, 1036, 4445), 4404),
        (15, 33, 4, (83, 426, 1917), 1399),
        (16, 33, 3, (96,), 284),
    )
    if chart_path is not None:
        chart = read_chart(chart_path, CHART_BLOBS[-1])
        degrees = [bidegree(name) for name in chart]
        for n, stem, filtration, _, _ in cases:
            assert min(f for sphere, s, f in degrees if (sphere, s) == (n, stem)) == filtration

    for n, stem, filtration, expected_bounds, upper in cases:
        r, q = n - 1, n - 1 + stem
        # First power of two whose words can cover the normalized degree.
        w = 1
        while r*w < q:
            w *= 2
        assert w >= 4 and r*(w//2) < q <= r*w
        assert 2**filtration >= 2*w
        for k, expected in enumerate(expected_bounds):
            weight = (2*w) << k
            assert normalized_extrema(r, q, weight)[0] == expected
            subgroup = ("all classes", "all doubles", "all fourth multiples")[k]
            print(f"pi_{q+1}(S^{n}) at two: {subgroup} map to zero through Q_{expected} "
                  f"(ordinary weight at least {weight}).")
        assert normalized_extrema(r, q, 2**filtration)[1] + 1 == upper
        print(f"Any class of exact Adams filtration {filtration} is detected by Q_{upper}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chart", type=Path, help="also check the minima in Baer's pinned E8_76.csv")
    args = parser.parse_args()
    check_small_extrema()
    assert finite_image_cutoffs(2, 3) == (39, 13, 133)
    for r, stem in ((2, 3), (9, 33), (9, 34), (10, 33), (14, 33), (15, 33)):
        target, m, source = finite_image_cutoffs(r, stem)
        q = r + stem
        assert m > 2**stem and normalized_extrema(r, q+1, m)[0] >= target
        assert source >= target
        print(f"pi_{q+1}(S^{r+1}) as an image: Q_{source} -> Q_{target}.")
    check_hopf_composites()
    assert normalized_extrema(2, 4, 4)[1] == 7
    assert normalized_extrema(2, 5, 8)[1] == 38
    assert normalized_extrema(6, 9, 8)[1] == 150
    baer_double_bounds()
    check_adams_cut_bounds(args.chart)


if __name__ == "__main__":
    main()
